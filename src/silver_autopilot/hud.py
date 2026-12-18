"""Read combat HUD state from a 2560x1440 rendered frame.

The detector uses generic *state shapes* (timer strip or street objective, colored Q halo, golden
reaction gauge, partner portrait saturation, white HP fill, red F prompt), not
character names or skill artwork. Geometry is anchored to the reference layout
observed on 2026-12-15 and scaled proportionally for other 16:9 sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .prompts import EMPTY_PROMPT_STATE, PromptDetector, PromptState
from .telegraph import TelegraphConfig, TelegraphResult, analyze_telegraph
from .boss_status import read_e_button_ready

REF_WIDTH = 2560
REF_HEIGHT = 1440
PARTY_SLOTS = (1, 4, 3, 2)  # clockwise from the top of the partner wheel


@dataclass(frozen=True)
class HudMetrics:
    timer_bright_fraction: float
    timer_dark_fraction: float
    timer_gray_std: float
    timer_digit_count: int
    timer_digit_span: int
    reaction_gold_fraction: float
    reaction_saturation: float
    q_inner_fraction: float
    q_ring_fraction: float
    hp_white_left_fraction: float
    hp_red_left_fraction: float
    portrait_saturation: tuple[float, float, float, float]  # slot 1..4
    execute_score: float
    red_energy: float = 0.0
    yellow_energy: float = 0.0
    objective_score: float = 0.0
    hp_fill_left_fraction: float = 0.0
    lock_score: float = 0.0
    prompt_score: float = 0.0
    # Light/pale ready icons (e.g. Xingxiya's white-blue crescent moon) have
    # low HSV saturation, so the legacy S>90 rule cannot see them.  These
    # fractions intentionally keep a modest saturation floor so bright arena
    # scenery / dark countdown rings do not count as a ready Q.
    q_bright_inner_fraction: float = 0.0
    q_bright_ring_fraction: float = 0.0
    # Mean OpenCV hue (0-179) / saturation of the coloured Q icon pixels;
    # -1 when there are too few.  See ``q_icon_is_background``.
    q_hue: float = -1.0
    q_saturation: float = 0.0


def q_icon_is_background(metrics: HudMetrics, warm_icon: bool | None = None) -> bool:
    """True when the "lit" Q icon is really warm scenery shining through it.

    The Q button is translucent.  长刀 02:50: sunset floor glare and the Boss
    close-up's red backdrop passed the colour test and 6 of 15 Q presses were
    empty.  All of those were warm (hue <=24 or >=170); ready icons are violet
    (134-146), pink (154-168), cyan (95-99) or silver-blue (~118).

    Only Afu's icon is itself orange (``warm_icon=True``).  For her, and for
    unidentified partners, a warm icon must have the full ring and the strong
    saturation of a real button (measured 153-201 vs 93-111 for glare).
    """

    hue = metrics.q_hue
    if hue < 0 or 24.0 < hue < 170.0:
        return False
    if warm_icon is False:
        return True
    return metrics.q_saturation < 130.0 or metrics.q_ring_fraction < 0.50


@dataclass(frozen=True)
class HudSnapshot:
    timer_visible: bool
    reaction_ready: bool
    q_ready: bool
    hp_low: bool
    hp_dead: bool
    execute_prompt: bool
    alive: tuple[bool, bool, bool, bool]  # index = slot - 1
    metrics: HudMetrics
    # "red" / "yellow" once the telegraph detector is calibrated; None means no
    # current attack warning is visible (or the detector is not enabled yet).
    attack_cue: str | None = None
    street_visible: bool = False
    locked: bool = False
    extra_prompt: bool = False
    # New prompt taxonomy (see prompts.py). ``extra_prompt`` is kept as a
    # convenience alias for "any dynamic prompt detected".
    prompt_left_tap: bool = False
    prompt_left_hold: bool = False
    prompt_right_tap: bool = False
    prompt_right_hold: bool = False
    prompt_hold: bool = False
    highlighted_combo: bool = False
    prompt_signature: str = ""
    prompt_detail: dict[str, Any] | None = None
    # Rich semantic telegraph diagnosis (see telegraph.py). ``attack_cue`` is
    # still the actionable cue used by the controller; suppressed boss states
    # appear only here/metrics, never as attack_cue.
    telegraph_observation: str = "none"
    telegraph_confidence: float = 0.0
    telegraph_detail: dict[str, Any] | None = None
    # Fast-layer resource gate (e.g. E skill button glow / Funds bar): when the
    # E button is dim (no energy / no charge), do not waste presses on E.
    # HudReader leaves this True (legacy behaviour); the fast controller sets it.
    e_resource_ok: bool = True
    # Actual highlighted portrait slot (1..4) read from the party wheel by the
    # fast layer; None when unknown (slow HUD path / tests).
    active_slot: int | None = None

    @property
    def battle_visible(self) -> bool:
        """A timed dungeon uses its timer; open-world street fights have no timer
        but show the same “击败所有敌人” objective at the top left."""
        return self.timer_visible or self.street_visible

    def alive_slots(self) -> tuple[int, ...]:
        return tuple(slot for slot in PARTY_SLOTS if self.alive[slot - 1])


@dataclass(frozen=True)
class _CircleMask:
    x: int
    y: int
    radius: int
    mask: np.ndarray


def _circle_mask(cx: int, cy: int, radius: int) -> _CircleMask:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return _CircleMask(cx, cy, radius, (xx * xx + yy * yy) <= radius * radius)


def _ring_mask(cx: int, cy: int, inner: int, outer: int) -> _CircleMask:
    yy, xx = np.ogrid[-outer : outer + 1, -outer : outer + 1]
    d2 = xx * xx + yy * yy
    return _CircleMask(cx, cy, outer, (d2 >= inner * inner) & (d2 <= outer * outer))


class HudReader:
    """Stateless-per-frame detector with precomputed masks and one template."""

    def __init__(
        self,
        width: int = REF_WIDTH,
        height: int = REF_HEIGHT,
        *,
        template_path: Path | None = None,
        enable_prompts: bool = True,
        prompt_detector: PromptDetector | None = None,
        prompt_cache_s: float = 0.10,
        telegraph_config: TelegraphConfig | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("frame dimensions must be positive")
        aspect = width / height
        if abs(aspect - REF_WIDTH / REF_HEIGHT) > 0.06:
            raise ValueError("HudReader currently supports 16:9 frames only")
        self.width = width
        self.height = height
        self.sx = width / REF_WIDTH
        self.sy = height / REF_HEIGHT
        self.scale = min(self.sx, self.sy)

        def x(value: float) -> int:
            return int(round(value * self.sx))

        def y(value: float) -> int:
            return int(round(value * self.sy))

        def r(value: float) -> int:
            return max(1, int(round(value * self.scale)))

        # Top-center timer strip (observed box roughly x=1158..1401, y=215..258).
        self._timer = (x(1150), y(200), x(1410), y(270))
        self._digit_band = (x(1235), y(220), x(1370), y(255))
        self._reaction = _circle_mask(x(283), y(1200), r(45))
        self._q_inner = _circle_mask(x(2268), y(1319), r(30))
        self._q_ring = _ring_mask(x(2268), y(1319), r(40), r(68))
        # Alive/dead portraits: sample only the inner face area, NOT the outer
        # border.  A downed partner is greyed-out inside but keeps a red
        # disabled ring/slash outside; the old r=26 mean saturation picked up
        # that red ring (38.8 on wolf 09:19 dead Bentham/Afu) and kept treating
        # the dead slot as alive.  Inner r=17: dead 5.9 vs alive 31-44 on live
        # frames (and 23 live frames minimum 31.1), so the gap is clean.
        self._party = {
            1: _circle_mask(x(279), y(1092), r(17)),
            4: _circle_mask(x(396), y(1191), r(17)),
            3: _circle_mask(x(316), y(1310), r(17)),
            2: _circle_mask(x(153), y(1217), r(17)),
        }
        # Live 2560x1440 HP bar is rows 1335..1347, columns 1050..1508.
        # The previous box (y 1344..1356, x 1055..1525) was shifted down into
        # the bright arena floor; it reported hp_fill=1.0 even at 40% HP and
        # only saw "low" when HP was already below ~30% (or the floor was
        # dark).  The central HP digits cover columns ~1225..1345, so the
        # measurement splits the bar into text-free left / right segments.
        self._hp_y0, self._hp_y1 = y(1335), y(1347)
        self._hp_x0, self._hp_x1 = x(1050), x(1508)
        self._hp_left_end = x(1225)
        self._hp_right_start = x(1345)
        self._execute_search = (x(250), y(140), x(2250), y(1150))
        # Attack telegraphs are scene-space effects, so this ROI excludes the
        # timer strip, objective, minimap, party wheel, HP/E/Q widgets and the
        # top performance overlay. The red F execution prompt is excluded
        # dynamically after template matching.
        self._danger = (x(480), y(110), x(2110), y(1080))
        dx0, dy0, dx1, dy1 = self._danger
        danger_mask = np.ones((dy1 - dy0, dx1 - dx0), dtype=bool)
        danger_mask[
            max(0, y(195) - dy0) : max(0, y(275) - dy0),
            max(0, x(1145) - dx0) : max(0, x(1415) - dx0),
        ] = False
        self._danger_mask = danger_mask
        self._danger_valid_pixels = int(danger_mask.sum())
        if template_path is None:
            template_path = Path(str(files("silver_autopilot").joinpath("assets/execute_prompt.png")))
        template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise RuntimeError(f"Missing execute-prompt template: {template_path}")
        # Matching a 104 px prompt across two megapixels costs ~60 ms. Half
        # resolution gives a cleaner, faster correlation (positive samples
        # 0.61-0.89; no-prompt frames <0.35 in the recorded probe).
        self._execute_work_scale = 0.5
        tw = max(8, int(round(template.shape[1] * self._execute_work_scale * self.scale)))
        th = max(8, int(round(template.shape[0] * self._execute_work_scale * self.scale)))
        self._template = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)

        # Open-world "随地大小斗" encounters have no countdown timer. They keep
        # the fixed top-left objective phrase “击败所有敌人：N/M”. Match only
        # the bright glyph shapes of the static phrase (the count is outside
        # this crop), so the scenery behind it does not matter much.
        objective_path = Path(str(files("silver_autopilot").joinpath("assets/street_objective.png")))
        objective = cv2.imread(str(objective_path), cv2.IMREAD_GRAYSCALE)
        if objective is None:
            raise RuntimeError(f"Missing street-objective template: {objective_path}")
        objective_mask = (objective > 170).astype(np.float32)
        if abs(self.scale - 1.0) > 0.01:
            objective_mask = cv2.resize(
                objective_mask,
                (max(8, int(round(objective_mask.shape[1] * self.scale))), max(8, int(round(objective_mask.shape[0] * self.scale)))),
                interpolation=cv2.INTER_NEAREST,
            )
        self._objective_mask = objective_mask
        self._objective_search = (x(10), y(290), x(420), y(440))

        # Lock-on marker: white ring + solid bright centre on the target.
        # A middle-click only toggles the lock; pressing it blindly while
        # already locked can leave us unlocked. Detect the marker instead.
        lock_path = Path(str(files("silver_autopilot").joinpath("assets/lock_marker.png")))
        lock_marker = cv2.imread(str(lock_path), cv2.IMREAD_GRAYSCALE)
        if lock_marker is None:
            raise RuntimeError(f"Missing lock-marker template: {lock_path}")
        lock_mask = (lock_marker > 220).astype(np.float32)
        if abs(self.scale - 1.0) > 0.01:
            lock_mask = cv2.resize(
                lock_mask,
                (max(8, int(round(lock_mask.shape[1] * self.scale))), max(8, int(round(lock_mask.shape[0] * self.scale)))),
                interpolation=cv2.INTER_NEAREST,
            )
        self._lock_mask = lock_mask
        self._lock_mask_half = cv2.resize(
            lock_mask,
            (max(4, lock_mask.shape[1] // 2), max(4, lock_mask.shape[0] // 2)),
            interpolation=cv2.INTER_NEAREST,
        )

        # The game's bottom-right "operation prompt" circles show which key
        # the current character's next special action expects. Their big icon
        # differs per character, but the small mouse-left badge is stable.
        prompt_path = Path(str(files("silver_autopilot").joinpath("assets/prompt_left_badge.png")))
        prompt_badge = cv2.imread(str(prompt_path), cv2.IMREAD_GRAYSCALE)
        if prompt_badge is None:
            raise RuntimeError(f"Missing prompt badge template: {prompt_path}")
        if abs(self.scale - 1.0) > 0.01:
            prompt_badge = cv2.resize(
                prompt_badge,
                (max(8, int(round(prompt_badge.shape[1] * self.scale))), max(10, int(round(prompt_badge.shape[0] * self.scale)))),
                interpolation=cv2.INTER_AREA,
            )
        self._prompt_template = prompt_badge
        self._prompt_search = (x(2020), y(980), x(2520), y(1340))
        self._enable_prompts = bool(enable_prompts)
        self._prompt_detector = prompt_detector
        self._prompt_cache_s = max(0.0, float(prompt_cache_s))
        self._last_prompt_at = 0.0
        self._last_prompt_state: PromptState | None = None
        self._telegraph_config = telegraph_config or TelegraphConfig()

    @staticmethod
    def _slice(frame: np.ndarray, mask: _CircleMask) -> np.ndarray:
        return frame[mask.y - mask.radius : mask.y + mask.radius + 1, mask.x - mask.radius : mask.x + mask.radius + 1][mask.mask]

    def analyze(self, frame: np.ndarray) -> HudSnapshot:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("expected BGR uint8 HxWx3 frame")
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            raise ValueError(f"expected {self.width}x{self.height}, got {frame.shape[1]}x{frame.shape[0]}")

        x0, y0, x1, y1 = self._timer
        timer = frame[y0:y1, x0:x1]
        max_channel = timer.max(axis=2)
        timer_gray = cv2.cvtColor(timer, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bright = float((max_channel > 200).mean())
        dark = float((max_channel < 70).mean())
        gray_std = float(timer_gray.std())
        # A brightness-only test was fooled by bright clouds in exploration.
        # The timer has fixed-position digit glyphs (five or six connect
        # separately, depending on the clock icon overlap). Find small glyph
        # components of *neutral-white/grey OR red ink* instead. A plain
        # max-channel threshold merged all glyphs together whenever a gold VFX
        # lit the timer background (observed in the live2 evidence frame).
        dbx0, dby0, dbx1, dby1 = self._digit_band
        digit_band = frame[dby0:dby1, dbx0:dbx1].astype(np.int16)
        blue, green, red = digit_band[..., 0], digit_band[..., 1], digit_band[..., 2]
        max_channel_digit = digit_band.max(axis=2)
        min_channel_digit = digit_band.min(axis=2)
        white_or_grey = (min_channel_digit > 120) & (max_channel_digit > 130)
        red_ink = (red > 150) & ((red - green) > 45) & ((red - blue) > 45)
        digit_mask = (white_or_grey | red_ink).astype(np.uint8)
        n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(digit_mask, 8)
        digit_areas: list[int] = []
        digit_boxes: list[tuple[int, int, int, int]] = []
        w_min = max(2, int(round(4 * self.scale)))
        w_max = max(w_min, int(round(22 * self.scale)))
        h_min = max(3, int(round(10 * self.scale)))
        h_max = max(h_min, int(round(28 * self.scale)))
        a_min = max(4, int(round(25 * self.scale * self.scale)))
        a_max = max(a_min, int(round(400 * self.scale * self.scale)))
        for idx in range(1, n):
            bx, by, bw, bh, ba = (int(value) for value in stats[idx])
            if w_min <= bw <= w_max and h_min <= bh <= h_max and a_min <= ba <= a_max:
                digit_boxes.append((bx, by, bw, bh))
                digit_areas.append(ba)
        # HUD glyphs share one baseline at y≈227 and a height of ~20 px.
        # Flower petals in exploration can accidentally match the size/shape
        # filter (world-scan view06/view07: four 12-17 px blobs at mixed rows).
        # Keeping only glyphs aligned to the timer's baseline removes them
        # while retaining 5-6 real timer digits in every recorded battle frame.
        top_target = int(round(227 * self.sy))
        top_tolerance = max(1, int(round(3 * self.scale)))
        aligned_h_min = max(1, int(round(18 * self.scale)))
        aligned_h_max = max(aligned_h_min, int(round(23 * self.scale)))
        aligned_boxes: list[tuple[int, int, int, int]] = []
        aligned_areas: list[int] = []
        for box, area in zip(digit_boxes, digit_areas):
            _bx, by, _bw, bh = box
            global_top = dby0 + by
            if abs(global_top - top_target) <= top_tolerance and aligned_h_min <= bh <= aligned_h_max:
                aligned_boxes.append(box)
                aligned_areas.append(area)
        digit_boxes = aligned_boxes
        digit_areas = aligned_areas
        timer_digit_count = len(digit_boxes)
        timer_digit_span = (
            max(bx + bw for bx, _by, bw, _bh in digit_boxes) - min(bx for bx, *_ in digit_boxes)
            if digit_boxes
            else 0
        )
        timer_visible = (
            timer_digit_count >= 4
            and timer_digit_span > int(round(70 * self.scale))
            and sum(digit_areas) > int(round(250 * self.scale * self.scale))
        )

        ox0, oy0, ox1, oy1 = self._objective_search
        objective_gray = cv2.cvtColor(frame[oy0:oy1, ox0:ox1], cv2.COLOR_BGR2GRAY)
        objective_binary = (objective_gray > 170).astype(np.float32)
        objective_match = cv2.matchTemplate(objective_binary, self._objective_mask, cv2.TM_CCOEFF_NORMED)
        _, objective_score, _, _ = cv2.minMaxLoc(objective_match)
        street_visible = float(objective_score) >= 0.45

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        reaction_hsv = self._slice(hsv, self._reaction)
        rh, rs, rv = reaction_hsv[:, 0], reaction_hsv[:, 1].astype(np.float32), reaction_hsv[:, 2].astype(np.float32)
        gold = (rh >= 10) & (rh <= 35) & (rs > 110) & (rv > 120)
        reaction_gold = float(gold.mean())
        reaction_saturation = float(rs.mean())
        reaction_ready = reaction_gold > 0.35 and reaction_saturation > 150.0

        q_inner = self._slice(hsv, self._q_inner)
        q_ring = self._slice(hsv, self._q_ring)
        qi = float(((q_inner[:, 1] > 90) & (q_inner[:, 2] > 120)).mean())
        qr = float(((q_ring[:, 1] > 90) & (q_ring[:, 2] > 120)).mean())
        # Some partners' ready Q icon is a pale blue/white glowing moon rather
        # than a saturated hue.  Live wolfF (slot 2 Xingxiya): qi/qr stayed at
        # .02-.13 under the S>90 rule while the Q button was visibly lit for
        # the whole opening window, so she never cast Q.  A modest saturation
        # floor (S>60) plus brightness (V>150) cleanly separates the ready
        # icon from the dark countdown / bright arena background.
        qbi = float(((q_inner[:, 1] > 60) & (q_inner[:, 2] > 150)).mean())
        qbr = float(((q_ring[:, 1] > 60) & (q_ring[:, 2] > 150)).mean())
        # Steady "colored icon + colored ring" is the real Q-ready state (one
        # hue per partner: pink/orange/cyan/purple).  The old qi>.32 & qr>.50
        # thresholds only matched the brighter cast flash: in fightR the
        # button glowed ready for 30.45-45.76, 50.65-61.90, 71.80-94.65 and
        # 115.72-125.98 s while the recorded steady values were qi .22-.63,
        # qr .25-.36 (the old rule fired twice only).  Cooldown frames (grey
        # icon with countdown / empty ring) measured qi 0.00-.20, qr 0.00-.09.
        q_ready = (qi > 0.18 and qr > 0.18) or (qbi > 0.35 and qbr > 0.40)
        q_pixels = np.concatenate([q_inner, q_ring])
        q_pixels = q_pixels[(q_pixels[:, 1] > 60) & (q_pixels[:, 2] > 120)]
        q_hue, q_saturation = -1.0, 0.0
        if len(q_pixels) >= 50:
            # Hue wraps around at red, so average it as an angle.
            angle = np.angle(np.exp(1j * q_pixels[:, 0].astype(np.float64) * np.pi / 90.0).mean())
            q_hue = float(angle * 90.0 / np.pi) % 180.0
            q_saturation = float(q_pixels[:, 1].mean())

        hp = hsv[self._hp_y0 : self._hp_y1, self._hp_x0 : self._hp_x1]
        hs = hp[..., 1].astype(np.int16)
        hv = hp[..., 2].astype(np.int16)
        hh = hp[..., 0].astype(np.int16)
        white_mask = (hs < 65) & (hv > 140)
        # Some characters/states render the filled HP bar golden (observed on
        # the street active partner at 1586/1586). Still a healthy bar: treat
        # bright warm-gold columns as filled too, otherwise hp_low stays true
        # after switching and the controller loops through all four partners.
        gold_fill_mask = (hh >= 10) & (hh <= 35) & (hs > 50) & (hv > 180)
        red_mask = (hs > 75) & (hv > 110) & ((hh < 15) | (hh > 170))
        white_columns = white_mask.mean(axis=0) > 0.5
        gold_columns = gold_fill_mask.mean(axis=0) > 0.5
        fill_columns = white_columns | gold_columns
        red_columns = red_mask.mean(axis=0) > 0.5
        left_len = self._hp_left_end - self._hp_x0
        right_start = self._hp_right_start - self._hp_x0
        bar_w = self._hp_x1 - self._hp_x0

        def _leading_run(flags: np.ndarray, gap: int = 3) -> int:
            """Length of the filled prefix, tolerating 1-2 px specular noise."""
            last = 0
            missing = 0
            for i, flag in enumerate(flags):
                if flag:
                    last = i + 1
                    missing = 0
                else:
                    missing += 1
                    if missing > gap:
                        break
            return last

        # Active partner HP bar.  The left 175 px and right 163 px have no
        # digits over them, so their fill can be read reliably:
        #   * right segment partly lit  -> HP >= ~64%, exact from fill edge;
        #   * left segment partly lit   -> HP <  ~37%, exact from fill edge;
        #   * left full + right empty   -> HP 37..64% (edge hidden under the
        #     giant "1234/1474" text).  Treat this band as LOW so a partner is
        #     rotated out around 60% instead of silently dropping to 30%.
        left_fill_px = _leading_run(fill_columns[:left_len])
        right_fill_px = _leading_run(fill_columns[right_start:bar_w])
        hp_white_left = float(white_columns[:left_len].mean())
        hp_red_left = float(red_columns[:left_len].mean())
        if right_fill_px > 0:
            hp_fill = float(right_start + right_fill_px) / float(bar_w)
            hp_low = False
        elif left_fill_px < left_len - 2:
            hp_fill = float(left_fill_px) / float(bar_w)
            hp_low = True
        else:
            # Conservative midpoint of the digit-occluded 37..64% band.
            hp_fill = 0.50
            hp_low = True
        hp_dead = left_fill_px <= 1 and hp_red_left > 0.25
        # Keep the old public metric name for callers; it now carries the
        # actual whole-bar fill (0..1), not only the left 36% strip.
        hp_fill_left = hp_fill

        saturations: list[float] = []
        for slot in (1, 2, 3, 4):
            pixels = self._slice(hsv, self._party[slot])
            saturations.append(float(pixels[:, 1].mean()))
        # Inner-face saturation: live-frame survey (wolfG/J, 51 full frames)
        # found living partners at 31.1-125; the 09:19 dead/exhausted slot was
        # 5.9 (grey interior + red ring outside).  18 sits safely in between.
        alive = tuple(value > 18.0 for value in saturations)

        gx0, gy0, gx1, gy1 = self._execute_search
        gray = cv2.cvtColor(frame[gy0:gy1, gx0:gx1], cv2.COLOR_BGR2GRAY)
        sw = max(1, int(round(gray.shape[1] * self._execute_work_scale)))
        sh = max(1, int(round(gray.shape[0] * self._execute_work_scale)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        match = cv2.matchTemplate(small, self._template, cv2.TM_CCOEFF_NORMED)
        _, execute_score, _, exec_loc = cv2.minMaxLoc(match)
        execute_prompt = float(execute_score) > 0.48

        # Fast half-res search (~12 ms), then confirm the best candidate at full
        # res so bright scenery rings cannot masquerade as a lock marker.
        lock_small = (small > 220).astype(np.float32)
        lock_match_small = cv2.matchTemplate(lock_small, self._lock_mask_half, cv2.TM_CCOEFF_NORMED)
        _, lock_score_small, _, lock_loc_small = cv2.minMaxLoc(lock_match_small)
        lock_score = 0.0
        if float(lock_score_small) >= 0.48:
            lock_scale_x = gray.shape[1] / sw
            lock_scale_y = gray.shape[0] / sh
            full_x = max(0, int(round(lock_loc_small[0] * lock_scale_x)) - 6)
            full_y = max(0, int(round(lock_loc_small[1] * lock_scale_y)) - 6)
            full_x1 = min(gray.shape[1], full_x + self._lock_mask.shape[1] + 12)
            full_y1 = min(gray.shape[0], full_y + self._lock_mask.shape[0] + 12)
            lock_patch = (gray[full_y:full_y1, full_x:full_x1] > 220).astype(np.float32)
            if lock_patch.shape[0] >= self._lock_mask.shape[0] and lock_patch.shape[1] >= self._lock_mask.shape[1]:
                lock_match_full = cv2.matchTemplate(lock_patch, self._lock_mask, cv2.TM_CCOEFF_NORMED)
                _, lock_score, _, _ = cv2.minMaxLoc(lock_match_full)
        locked = float(lock_score) >= 0.60

        # Dynamic in-combat operation prompts (tap / hold / right-click).
        # Only meaningful once a battle HUD is visible; tutorial/menu/world
        # static legends are excluded.  Matching is relatively expensive
        # (~70-120 ms at 2560x1440), so live frames reuse the last prompt state
        # for a short interval; callers that need every-frame prompt changes
        # can pass ``prompt_cache_s=0`` in tests.
        prompt_state: PromptState = EMPTY_PROMPT_STATE
        if self._enable_prompts and (timer_visible or street_visible):
            if self._prompt_detector is None:
                self._prompt_detector = PromptDetector()
            now_mono = time.monotonic()
            if (
                self._last_prompt_state is not None
                and self._prompt_cache_s > 0
                and now_mono - self._last_prompt_at < self._prompt_cache_s
            ):
                prompt_state = self._last_prompt_state
            else:
                prompt_state = self._prompt_detector.analyze(frame, battle=True)
                self._last_prompt_state = prompt_state
                self._last_prompt_at = now_mono
        extra_prompt = prompt_state.any
        prompt_score = prompt_state.prompt_score

        # Semantic enemy-telegraph classification: true orthogonal attack cross
        # inside the playable arena vs. suppressed boss yellow-armour / red-aura
        # / hit-spark / friendly VFX (see telegraph.py).
        tele: TelegraphResult = analyze_telegraph(frame, self._telegraph_config)
        red_energy = tele.red_energy
        yellow_energy = tele.yellow_energy
        attack_cue = tele.cue

        metrics = HudMetrics(
            timer_bright_fraction=bright,
            timer_dark_fraction=dark,
            timer_gray_std=gray_std,
            timer_digit_count=timer_digit_count,
            timer_digit_span=timer_digit_span,
            reaction_gold_fraction=reaction_gold,
            reaction_saturation=reaction_saturation,
            q_inner_fraction=qi,
            q_ring_fraction=qr,
            q_bright_inner_fraction=qbi,
            q_bright_ring_fraction=qbr,
            q_hue=q_hue,
            q_saturation=q_saturation,
            hp_white_left_fraction=hp_white_left,
            hp_red_left_fraction=hp_red_left,
            hp_fill_left_fraction=hp_fill_left,
            portrait_saturation=(saturations[0], saturations[1], saturations[2], saturations[3]),
            execute_score=float(execute_score),
            red_energy=red_energy,
            yellow_energy=yellow_energy,
            objective_score=float(objective_score),
            lock_score=float(lock_score),
            prompt_score=float(prompt_score),
        )
        return HudSnapshot(
            timer_visible=timer_visible,
            reaction_ready=reaction_ready,
            q_ready=q_ready,
            hp_low=hp_low,
            hp_dead=hp_dead,
            execute_prompt=execute_prompt,
            alive=alive,
            metrics=metrics,
            attack_cue=attack_cue,
            street_visible=street_visible,
            locked=locked,
            extra_prompt=extra_prompt,
            prompt_left_tap=prompt_state.prompt_left_tap,
            prompt_left_hold=prompt_state.prompt_left_hold,
            prompt_right_tap=prompt_state.prompt_right_tap,
            prompt_right_hold=prompt_state.prompt_right_hold,
            prompt_hold=prompt_state.hold,
            highlighted_combo=prompt_state.highlighted_combo,
            prompt_signature=prompt_state.signature,
            prompt_detail=prompt_state.to_dict(),
            telegraph_observation=tele.observation,
            telegraph_confidence=tele.confidence,
            telegraph_detail=tele.to_dict(),
            # Generic, character-agnostic E gate: lit E icon = castable.
            # Prevents empty E presses for all four party members.
            e_resource_ok=read_e_button_ready(frame),
        )
