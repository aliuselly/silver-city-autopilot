"""Semantic enemy-telegraph analysis.

Older builds counted red/yellow pixels over the whole arena.  That treated
ambient boss VFX as attack warnings: the user's boss screenshots show a huge
golden *top-band* light cross (yellow super-armour) and a red swirling aura,
neither of which calls for a guard or a dodge.

A real attack telegraph (the tutorial's red/yellow cross) has a very different
signature inside the playable arena:

* a narrow horizontal beam crossing the middle of the arena,
* a vertical beam intersecting it, and
* a bright hot core at/near the intersection.

The detector requires all three, inside a playable-arena ROI that excludes the
top HUD/overhead band and the bottom widgets.  Golden top-band glow and
diffuse red auras are classified explicitly as suppressed states, never as an
actionable cue.  When in doubt, it fails closed (returns no cue).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class TelegraphResult:
    """One frame's semantic cue diagnosis."""

    cue: str | None = None  # actionable cue: "red" | "yellow" | "blue" | None
    observation: str = "none"  # attack_* | boss_yellow_armor | red_aura | none
    suppressed: str | None = None  # boss_yellow_armor | red_aura | None
    confidence: float = 0.0
    reasons: tuple[str, ...] = ()
    box: tuple[float, float, float, float] | None = None  # normalized x,y,w,h
    center: tuple[float, float] | None = None
    red_energy: float = 0.0  # legacy diagnostic: strict bright red in arena, %
    yellow_energy: float = 0.0  # legacy diagnostic: strict bright yellow in arena, %
    blue_energy: float = 0.0
    arena_red_fraction: float = 0.0  # broad red in arena, %
    arena_warm_fraction: float = 0.0  # broad warm/yellow in arena, %
    top_gold_fraction: float = 0.0  # broad warm/gold in top band, %
    red_cross_score: float = 0.0
    yellow_cross_score: float = 0.0
    blue_cross_score: float = 0.0
    row_fill: float = 0.0
    row_span: float = 0.0
    col_fill: float = 0.0
    col_span: float = 0.0
    core_density: float = 0.0
    h_arm_min: float = 0.0  # shorter horizontal arm, fraction of frame width
    v_arm_min: float = 0.0  # shorter vertical arm, fraction of frame height

    @property
    def actionable(self) -> bool:
        return self.cue in ("red", "yellow", "blue")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cue": self.cue,
            "observation": self.observation,
            "suppressed": self.suppressed,
            "actionable": self.actionable,
            "confidence": round(self.confidence, 3),
            "reasons": list(self.reasons),
            "box": [round(v, 4) for v in self.box] if self.box else None,
            "center": [round(v, 4) for v in self.center] if self.center else None,
            "red_energy": round(self.red_energy, 3),
            "yellow_energy": round(self.yellow_energy, 3),
            "blue_energy": round(self.blue_energy, 3),
            "arena_red_fraction": round(self.arena_red_fraction, 3),
            "arena_warm_fraction": round(self.arena_warm_fraction, 3),
            "top_gold_fraction": round(self.top_gold_fraction, 3),
            "red_cross_score": round(self.red_cross_score, 3),
            "yellow_cross_score": round(self.yellow_cross_score, 3),
            "blue_cross_score": round(self.blue_cross_score, 3),
            "row_fill": round(self.row_fill, 3),
            "row_span": round(self.row_span, 3),
            "col_fill": round(self.col_fill, 3),
            "col_span": round(self.col_span, 3),
            "core_density": round(self.core_density, 3),
            "h_arm_min": round(self.h_arm_min, 3),
            "v_arm_min": round(self.v_arm_min, 3),
        }


@dataclass(frozen=True)
class TelegraphConfig:
    """Tunable thresholds; calibrated from tutorial peaks vs. boss screenshots."""

    # Use a smaller working copy for projection analysis.  Normalized metrics
    # are resolution independent; 1280 px keeps a frame around 15-25 ms.
    work_width: int = 1280
    # Live Boss evidence (2026-12-16): the real warning cross can sit near the
    # top HUD band (y≈0.12-0.15 H) or close to the right edge (x≈0.86 W).  The
    # old .10-.90 / y>=.225 ROI excluded those frames, so a perfectly valid
    # golden cross was suppressed as "yellow armour" and the slam hit the
    # player.  Use the full playable frame for geometry; HUD-like false crosses
    # are still rejected by the four-arm/core checks below (and by the dense-red
    # cutscene veto).
    # Bottom corners are HUD (partner wheel / ability icons): a synthetic ROI
    # spanning to x=.02/y=.86 produced a false red cue at (0.026, 0.847) in
    # fightA. Keep the top/edge attack coverage, trim the bottom HUD corners.
    arena_x0: float = 0.04
    arena_x1: float = 0.96
    arena_y0: float = 0.02
    arena_y1: float = 0.82
    top_band_y1: float = 0.225
    # Projection acceptance gates.  Real crosses observed: row_fill .22-.91,
    # col_fill .09-.41, core ~1.0.  Boss/aura frames stayed at row_fill <=.07.
    # Real yellow crosses measured row_fill .37 (pale-gold live) / .49 (gold
    # live) / .95 (tutorial); gold-impact sparks that accidentally align into a
    # cross peaked at .25.  Requiring a strong horizontal beam rejects those
    # low-fill impacts while the occluded path has its own row-fill gate.
    yellow_min_row_fill: float = 0.30
    yellow_min_row_span: float = 0.32
    yellow_min_col_fill: float = 0.06
    yellow_min_col_span: float = 0.28
    yellow_min_core: float = 0.30
    red_min_row_fill: float = 0.15
    red_min_row_span: float = 0.35
    red_min_col_fill: float = 0.10
    red_min_col_span: float = 0.25
    red_min_core: float = 0.30
    # An attack cross has two-sided arms.  Hit sparks and slash arcs can align
    # into a row+column by accident, but one side is tiny (observed live:
    # right arm 0.01 W on a hit spark, left arm 0.04 W on a red slash arc).
    # 90 tutorial contact-sheet cells: true cross arm-min .219; gold-impact
    # bursts .081-.175; red slash/impact frames also sit below this.  Four-arm
    # symmetry is the main guard against bright hit sparks and burst VFX.
    yellow_min_arm_h: float = 0.195
    yellow_min_arm_v: float = 0.050
    red_min_arm_h: float = 0.120
    red_min_arm_v: float = 0.070
    blue_min_row_fill: float = 0.12
    blue_min_row_span: float = 0.35
    blue_min_col_fill: float = 0.08
    blue_min_col_span: float = 0.28
    blue_min_core: float = 0.30
    blue_min_arm_h: float = 0.10
    blue_min_arm_v: float = 0.07
    # A bright boss body/glow can occlude the exact intersection of a real
    # attack cross (observed live at 8.42s: wide gold-white horizontal beam +
    # tall vertical beam, with the crossing hidden behind the boss and the
    # core completely dark).  Accept such a cross only when horizontal beam is
    # strong and both vertical arms are long; this is much stricter than just
    # finding a bright dot.
    occluded_min_row_fill: float = 0.18
    occluded_min_arm_h: float = 0.16
    occluded_min_arm_v: float = 0.20
    # A genuine cross is made of thin beams.  Gold-impact / burst frames can
    # align into a row+column too, but their vertical "beam" is actually a
    # broad filled explosion (col_fill ~0.65 of ROI height), whereas real
    # crosses observed live/tutorial stay at col_fill .10-.22.  Reject columns
    # that are mostly filled (blast-like).
    # The upper cap exists to reject broad filled explosions.  The live top
    # cross at 94.98s has a real vertical beam filling ~.38 of the ROI and is
    # clipped by the top border; frame-clipped beams may use .55, while a
    # free-standing column keeps the original .35 cap (rejects gold bursts).
    max_col_fill: float = 0.35
    max_col_fill_edge: float = 0.55
    # No live blue-telegraph sample has been validated.  Blue projection
    # diagnostics are kept, but they are NOT turned into an action cue unless
    # this is explicitly enabled (default off; false-positive-prone on
    # friendly/purple VFX).
    enable_blue_cue: bool = False
    # Boss-state suppression.  Boss screenshots: top gold 7.6% / 9.3%, while
    # live frames with gold HUD bars stayed <=1.8%; red aura frames: 1.9-3.4%.
    top_gold_threshold: float = 4.0
    red_aura_threshold: float = 1.2
    # If most of the arena is red, it is a red AoE / hit-light show (or the
    # boss's red phase), not a clean attack-cross telegraph.  Observed: the
    # user's prompt screenshot with dense red VFX has arena red fraction 36.8%,
    # while the real red-cross tutorial frame is ~10% and live hit slashes
    # 2.5-6.5%.  Such saturated frames are fail-closed to red_aura.
    red_max_arena_fraction: float = 20.0
    # A true structured red cross should still win over a red-tinted low-HP /
    # hit vignette.  Observed live 210.23s: red cross with 37.9% red-covered
    # arena (previously vetoed); red cinematics are >60%.  Keep this separate
    # from red_max_arena_fraction so an accepted cross can survive moderate red
    # ambience, while cutscenes remain fail-closed.
    red_cross_max_arena_fraction: float = 40.0
    # Ultimate close-up / red-phase cinematics are full of orange-red flames
    # that can align into a fake gold cross (live 206-208s).  Do not emit a
    # yellow cue when >40% of the arena is already red; normal yellow attacks
    # live at 0-1% red, and the red-phase yellow cross at 110.85s was 27.9%.
    yellow_cross_max_arena_red_fraction: float = 40.0
    yellow_arena_haze: float = 0.75
    # fightS forensics: 16 of 26 live yellow triggers were a top-HUD artefact
    # (bright Boss HP-bar/nameplate pixels projecting into a horizontal +
    # vertical "cross" at y=0.0847-0.0889).  Those frames had top_gold_fraction
    # only 0.42-2.68, whereas validated top-band golden crosses measured
    # 6.00-16.17 (and user-confirmed boss_golden_cross.jpg 8.25).  Reject a
    # top-band candidate that lacks a strong golden top-band glow; real
    # mid-arena yellow crosses (with a following HP drop when unanswered in
    # fightT) are not affected by this top-only veto.
    yellow_top_hud_max_y: float = 0.10
    yellow_top_hud_min_top_gold: float = 4.0
    # 长刀 02:50 run (900 frames, hand-labelled): 180 of 219 yellow cues were
    # the sunset sky, sunlit masonry or golden floor glare.  Those are broad
    # bright areas; a real warning is made of *thin* beams that outshine the
    # pixels on both sides.  Require that local contrast before accepting a
    # yellow candidate (37/39 true crosses kept, 5/180 false ones left).
    yellow_require_thin_beam: bool = True
    beam_min_contrast: float = 20.0
    # (side-sample distance as a fraction of width, min row cover, min column
    # cover).  Distant crosses have hairline beams; point-blank ones are far
    # thicker and need a wider sample but also a stricter cover.
    beam_yellow_scales: tuple[tuple[float, float, float], ...] = (
        (1.0 / 96.0, 0.40, 0.25),
        (1.0 / 24.0, 0.50, 0.25),
    )
    beam_red_scale: tuple[float, float, float] = (0.029, 0.25, 0.25)
    # Boss HP bar / nameplate (normalised x0, x1, y1): always a thin bright row.
    beam_boss_bar: tuple[float, float, float] = (0.33, 0.68, 0.10)


DEFAULT_CONFIG = TelegraphConfig()


def _resize_for_analysis(frame: np.ndarray, work_width: int) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if w <= work_width:
        return frame, 1.0
    scale = work_width / float(w)
    resized = cv2.resize(frame, (work_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return resized, scale


def _projection_cross(
    mask: np.ndarray,
    *,
    threshold_row_fill: float,
    threshold_row_span: float,
    threshold_col_fill: float,
    threshold_col_span: float,
    threshold_core: float,
    threshold_arm_h: float = 0.0,
    threshold_arm_v: float = 0.0,
    occluded_row_fill: float = 99.0,
    occluded_arm_h: float = 99.0,
    occluded_arm_v: float = 99.0,
    max_col_fill: float = 0.35,
    max_col_fill_edge: float = 0.55,
) -> tuple[float, float, float, float, float, float, float, float, tuple[float, float] | None, float]:
    """Find a bright orthogonal cross in ``mask`` (cropped to the arena ROI).

    Returns ``(cross_score, row_fill, row_span, col_fill, col_span, core,
    h_arm_min, v_arm_min, center_in_roi, confidence)``.
    ``center_in_roi`` is (x, y) in ROI pixels.
    """

    h, w = mask.shape
    if h < 24 or w < 24:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0
    m = mask.astype(np.float32)
    rows = m.sum(axis=1)
    cols = m.sum(axis=0)
    peak_row = int(np.argmax(rows))
    row_fill = float(rows[peak_row] / max(1, w))
    if row_fill < threshold_row_fill:
        return 0.0, row_fill, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0
    xs = np.flatnonzero(mask[peak_row])
    if xs.size < 2:
        return 0.0, row_fill, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0
    row_span = float((int(xs[-1]) - int(xs[0]) + 1) / max(1, w))
    if row_span < threshold_row_span:
        return 0.0, row_fill, row_span, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0

    # Intersection must lie on/near the horizontal beam.  Consider the columns
    # that are hot on the peak row plus the strongest columns overall.
    band = mask[max(0, peak_row - 2) : min(h, peak_row + 3)]
    band_cols = np.flatnonzero(band.any(axis=0))
    top_cols = np.argsort(cols)[-12:][::-1]
    candidate_cols = list(dict.fromkeys([*band_cols.tolist(), *top_cols.tolist()]))
    if not candidate_cols:
        return 0.0, row_fill, row_span, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0

    # Core window scales with work resolution (about 1.1% of width each side).
    cr = max(4, int(round(w * 0.012)))
    rr = max(4, int(round(h * 0.012)))
    best: dict[str, Any] | None = None
    best_regular: dict[str, Any] | None = None
    for cx in candidate_cols:
        cx = int(cx)
        col_fill = float(cols[cx] / max(1, h))
        if col_fill < threshold_col_fill:
            continue
        ys = np.flatnonzero(mask[:, cx])
        if ys.size < 2:
            continue
        col_span = float((int(ys[-1]) - int(ys[0]) + 1) / max(1, h))
        if col_span < threshold_col_span:
            continue
        if not (int(xs[0]) <= cx <= int(xs[-1])):
            continue
        left_arm = float((cx - int(xs[0])) / max(1, w))
        right_arm = float((int(xs[-1]) - cx) / max(1, w))
        above_arm = float((peak_row - int(ys[0])) / max(1, h))
        below_arm = float((int(ys[-1]) - peak_row) / max(1, h))
        h_arm_min = min(left_arm, right_arm)
        v_arm_min = min(above_arm, below_arm)
        # A real Boss cross may be clipped by the frame edge / top HUD band:
        # the horizontal beam runs off-screen to the right (live 90.80s) or
        # the vertical beam starts above the top border (live 59.32s/94.98s,
        # user images 2/3).  Allow a short arm only when that side visibly
        # reaches the ROI border and the opposite arm is still long.  Do NOT
        # globally lower the arm minimum: that would accept HP-bar ornaments
        # as a fake vertical beam (user image 2, x≈.14).
        left_clipped = int(xs[0]) <= 2
        right_clipped = int(xs[-1]) >= w - 3
        top_clipped = int(ys[0]) <= 2
        bottom_clipped = int(ys[-1]) >= h - 3
        clipped = left_clipped or right_clipped or top_clipped or bottom_clipped
        if col_fill > (max_col_fill_edge if clipped else max_col_fill):
            continue

        def _arms_ok(min_h: float, min_v: float) -> bool:
            h_ok = (
                h_arm_min >= min_h
                or (left_clipped and right_arm >= min_h)
                or (right_clipped and left_arm >= min_h)
            )
            v_ok = (
                v_arm_min >= min_v
                or (top_clipped and below_arm >= min_v)
                or (bottom_clipped and above_arm >= min_v)
            )
            return h_ok and v_ok

        # Keep potentially-occluded candidates alive even if their horizontal
        # arm is slightly shorter than the visible-core threshold.
        if not _arms_ok(min(threshold_arm_h, occluded_arm_h), min(threshold_arm_v, occluded_arm_v)):
            continue
        y0, y1 = max(0, peak_row - rr), min(h, peak_row + rr + 1)
        x0, x1 = max(0, cx - cr), min(w, cx + cr + 1)
        core = float(mask[y0:y1, x0:x1].mean())
        # Two acceptance paths:
        #  1) visible intersection: hot core (the usual tutorial/clear frame);
        #  2) occluded intersection: beam + both vertical arms are long and the
        #     horizontal beam is strong, while the exact crossing is covered by
        #     a bright character/boss body.
        near_row = mask[max(0, peak_row - 3) : min(h, peak_row + 4), max(0, cx - 2) : min(w, cx + 3)]
        arms_visible_ok = _arms_ok(threshold_arm_h, threshold_arm_v)
        visible_ok = arms_visible_ok and bool(near_row.any()) and core >= threshold_core
        occluded_ok = (
            row_fill >= occluded_row_fill
            and _arms_ok(occluded_arm_h, occluded_arm_v)
        )
        if not (visible_ok or occluded_ok):
            continue
        effective_core = core if visible_ok else max(core, 0.42)
        score = (
            0.32 * min(1.0, row_fill / 0.20)
            + 0.22 * min(1.0, row_span / 0.25)
            + 0.24 * min(1.0, col_fill / 0.10)
            + 0.10 * min(1.0, col_span / 0.25)
            + 0.12 * min(1.0, effective_core / 0.55)
        )
        candidate = {
                "score": score,
                "row_fill": row_fill,
                "row_span": row_span,
                "col_fill": col_fill,
                "col_span": col_span,
                "core": core,
                "occluded": bool(occluded_ok and not visible_ok),
                "center": (float(cx), float(peak_row)),
                "h_arm_min": h_arm_min,
                "v_arm_min": v_arm_min,
                "clipped": clipped,
            }
        if best is None or score > best["score"]:
            best = candidate
        # Prefer an unclipped four-arm candidate.  Edge-clipping is a fallback
        # for real top/right-edge Boss crosses; it must not let a bright frame
        # border / slash at x≈.02 steal the reported centre from a clean
        # central cross (live 106.48s).
        regular_arms = (
            (h_arm_min >= threshold_arm_h and v_arm_min >= threshold_arm_v)
            or (h_arm_min >= occluded_arm_h and v_arm_min >= occluded_arm_v)
        )
        if regular_arms and (best_regular is None or score > best_regular["score"]):
            best_regular = candidate
    if best_regular is not None:
        best = best_regular
    if best is None:
        return 0.0, row_fill, row_span, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0
    confidence = float(max(0.55, min(0.99, 0.48 + 0.52 * best["score"])))
    return (
        float(best["score"]),
        float(best["row_fill"]),
        float(best["row_span"]),
        float(best["col_fill"]),
        float(best["col_span"]),
        float(best["core"]),
        float(best["h_arm_min"]),
        float(best["v_arm_min"]),
        best["center"],
        confidence,
    )


def _has_thin_beams(
    work: np.ndarray,
    arena: tuple[slice, slice],
    cfg: TelegraphConfig,
    *,
    red: bool = False,
) -> bool:
    """True when a horizontal and a vertical beam outshine both their sides.

    Broad bright regions (sky, walls, floor glare) have no contrast against
    pixels a few steps away, so they fail however bright they are.
    """

    img = cv2.GaussianBlur(work, (3, 3), 0).astype(np.float32)
    lum = 0.6 * img[..., 2] + 0.4 * img[..., 1]
    H, W = lum.shape
    b, g, r = (work[..., i].astype(np.int16) for i in range(3))
    if red:
        colour = (r - g > 60) & (r - b >= 30) & (r >= 150)
    else:
        colour = (r - g <= 60) & (r - b >= 10) & (r >= 150)
    bar_x0, bar_x1, bar_y1 = cfg.beam_boss_bar
    colour[: int(round(H * bar_y1)), int(round(W * bar_x0)) : int(round(W * bar_x1))] = False

    for offset, min_row, min_col in (cfg.beam_red_scale,) if red else cfg.beam_yellow_scales:
        d = max(3, int(round(W * offset)))
        pad = cv2.copyMakeBorder(lum, d, d, d, d, cv2.BORDER_REPLICATE)
        mid_x, mid_y = slice(d, d + W), slice(d, d + H)
        contrast = lum - np.maximum(pad[:H, mid_x], pad[2 * d :, mid_x])
        # Real beams waver by a few pixels; tolerate that across the beam only.
        row_mask = ((contrast > cfg.beam_min_contrast) & colour)[arena].astype(np.uint8)
        row_mask = cv2.dilate(row_mask, np.ones((5, 1), np.uint8))
        if float(row_mask.mean(axis=1).max()) < min_row:
            continue
        contrast = lum - np.maximum(pad[mid_y, :W], pad[mid_y, 2 * d :])
        col_mask = ((contrast > cfg.beam_min_contrast) & colour)[arena].astype(np.uint8)
        col_mask = cv2.dilate(col_mask, np.ones((1, 5), np.uint8))
        if float(col_mask.mean(axis=0).max()) >= min_col:
            return True
    return False


def _center_box(cx: float, cy: float, width: int, height: int) -> tuple[float, float, float, float]:
    """Normalized box around an attack-cross intersection."""

    nx, ny = cx / max(1, width), cy / max(1, height)
    bw, bh = 0.26, 0.34
    x = min(max(0.0, nx - bw / 2), max(0.0, 1.0 - bw))
    y = min(max(0.0, ny - bh / 2), max(0.0, 1.0 - bh))
    return (round(x, 4), round(y, 4), bw, bh)


def analyze_telegraph(
    frame_bgr: np.ndarray,
    config: TelegraphConfig | None = None,
) -> TelegraphResult:
    """Classify one BGR frame into actionable cross vs. suppressed boss state."""

    cfg = config or DEFAULT_CONFIG
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3 or frame_bgr.size == 0:
        return TelegraphResult(reasons=("无有效画面",))
    frame = frame_bgr[..., :3]
    work, _scale = _resize_for_analysis(frame, cfg.work_width)
    H, W = work.shape[:2]
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int16)
    s = hsv[..., 1].astype(np.int16)
    v = hsv[..., 2].astype(np.int16)

    # Broad diagnostics (also used for suppressed-state classification).
    x0, x1 = int(round(W * cfg.arena_x0)), int(round(W * cfg.arena_x1))
    y0, y1 = int(round(H * cfg.arena_y0)), int(round(H * cfg.arena_y1))
    ty1 = int(round(H * cfg.top_band_y1))
    arena = (slice(y0, y1), slice(x0, x1))
    top = (slice(0, max(1, ty1)), slice(x0, x1))
    ah, asat, av = h[arena], s[arena], v[arena]
    th, tsat, tv = h[top], s[top], v[top]

    warm_broad = (ah >= 10) & (ah <= 42) & (asat > 55) & (av > 170)
    red_broad = ((ah <= 12) | (ah >= 168)) & (asat > 70) & (av > 110)
    top_warm = (th >= 10) & (th <= 42) & (tsat > 55) & (tv > 170)
    arena_red_fraction = float(red_broad.mean() * 100.0)
    arena_warm_fraction = float(warm_broad.mean() * 100.0)
    top_gold_fraction = float(top_warm.mean() * 100.0) if top_warm.size else 0.0

    # Strict "hot" masks inside the arena ROI for cross projection.
    # Yellow: saturated warm gold, not white HUD text.
    # Yellow attacks have two visual stages: saturated gold arms and a very
    # bright warm-white/gold core+beam (observed live: a pale gold-white cross
    # that the old saturation-only mask completely missed).  Include warm-white
    # pixels while excluding neutral HUD whites (R≈G≈B).
    work_b, work_g, work_r = (
        work[..., 0].astype(np.int16),
        work[..., 1].astype(np.int16),
        work[..., 2].astype(np.int16),
    )
    rb_ar, gb_ar = work_r[arena], work_g[arena]
    bb_ar = work_b[arena]
    warm_white = (av >= 190) & (rb_ar >= 190) & (gb_ar >= 160) & ((rb_ar - bb_ar) >= 16) & ((gb_ar - bb_ar) >= 6)
    yellow_hot = ((ah >= 12) & (ah <= 38) & (asat > 90) & (av > 180)) | warm_white
    red_hot = ((ah <= 12) | (ah >= 168)) & (asat > 95) & (av > 160)
    blue_hot = (ah >= 96) & (ah <= 122) & (asat > 125) & (av > 160) & ((work_b[arena] - work_r[arena]) > 35)

    # Legacy diagnostics approximating the old colour-energy numbers (kept so
    # logs and the "能量" readouts remain comparable across versions).
    yellow_strict = (ah >= 13) & (ah <= 35) & (asat > 100) & (av > 180)
    red_strict = ((ah <= 10) | (ah >= 170)) & (asat > 120) & (av > 150)
    yellow_energy = float(yellow_strict.mean() * 100.0)
    red_energy = float(red_strict.mean() * 100.0)
    blue_energy = float(blue_hot.mean() * 100.0)

    yscore, yr_fill, yr_span, yc_fill, yc_span, ycore, yh_arm, yv_arm, ycenter, yconf = _projection_cross(
        yellow_hot,
        threshold_row_fill=cfg.yellow_min_row_fill,
        threshold_row_span=cfg.yellow_min_row_span,
        threshold_col_fill=cfg.yellow_min_col_fill,
        threshold_col_span=cfg.yellow_min_col_span,
        threshold_core=cfg.yellow_min_core,
        threshold_arm_h=cfg.yellow_min_arm_h,
        threshold_arm_v=cfg.yellow_min_arm_v,
        occluded_row_fill=cfg.occluded_min_row_fill,
        occluded_arm_h=cfg.occluded_min_arm_h,
        occluded_arm_v=cfg.occluded_min_arm_v,
        max_col_fill=cfg.max_col_fill,
        max_col_fill_edge=cfg.max_col_fill_edge,
    )
    rscore, rr_fill, rr_span, rc_fill, rc_span, rcore, rh_arm, rv_arm, rcenter, rconf = _projection_cross(
        red_hot,
        threshold_row_fill=cfg.red_min_row_fill,
        threshold_row_span=cfg.red_min_row_span,
        threshold_col_fill=cfg.red_min_col_fill,
        threshold_col_span=cfg.red_min_col_span,
        threshold_core=cfg.red_min_core,
        threshold_arm_h=cfg.red_min_arm_h,
        threshold_arm_v=cfg.red_min_arm_v,
        occluded_row_fill=cfg.occluded_min_row_fill,
        occluded_arm_h=cfg.occluded_min_arm_h,
        occluded_arm_v=cfg.occluded_min_arm_v,
        max_col_fill=cfg.max_col_fill,
        max_col_fill_edge=cfg.max_col_fill_edge,
    )
    if cfg.enable_blue_cue:
        bscore, br_fill, br_span, bc_fill, bc_span, bcore, bh_arm, bv_arm, bcenter, bconf = _projection_cross(
            blue_hot,
            threshold_row_fill=cfg.blue_min_row_fill,
            threshold_row_span=cfg.blue_min_row_span,
            threshold_col_fill=cfg.blue_min_col_fill,
            threshold_col_span=cfg.blue_min_col_span,
            threshold_core=cfg.blue_min_core,
            threshold_arm_h=cfg.blue_min_arm_h,
            threshold_arm_v=cfg.blue_min_arm_v,
            occluded_row_fill=cfg.occluded_min_row_fill,
            occluded_arm_h=cfg.occluded_min_arm_h,
            occluded_arm_v=cfg.occluded_min_arm_v,
            max_col_fill=cfg.max_col_fill,
            max_col_fill_edge=cfg.max_col_fill_edge,
        )
    else:
        bscore, br_fill, br_span, bc_fill, bc_span, bcore, bh_arm, bv_arm, bcenter, bconf = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0,
        )

    def _win(cue: str, obs: str, score: float, center: tuple[float, float] | None, conf: float, label: str) -> TelegraphResult:
        box = None
        norm_center = None
        if center is not None:
            cx, cy = center
            # ROI-local center -> full normalized coordinates.
            gx = (x0 + cx) / max(1, W)
            gy = (y0 + cy) / max(1, H)
            norm_center = (round(gx, 4), round(gy, 4))
            box = _center_box(x0 + cx, y0 + cy, W, H)
        return TelegraphResult(
            cue=cue,
            observation=obs,
            suppressed=None,
            confidence=round(conf, 3),
            reasons=(
                label,
                "检测到战场中部的横向亮束、纵向亮束与交点亮核，符合攻击十字结构。",
                "无十字的金色霸体/光晕与环绕气息不会被当作预警；贴顶部/边缘但几何完整的金色十字仍按黄色预警。",
            ),
            box=box,
            center=norm_center,
            red_energy=round(red_energy, 3),
            yellow_energy=round(yellow_energy, 3),
            blue_energy=round(blue_energy, 3),
            arena_red_fraction=round(arena_red_fraction, 3),
            arena_warm_fraction=round(arena_warm_fraction, 3),
            top_gold_fraction=round(top_gold_fraction, 3),
            red_cross_score=round(rscore, 3),
            yellow_cross_score=round(yscore, 3),
            blue_cross_score=round(bscore, 3),
            row_fill=round(yr_fill if cue == "yellow" else rr_fill if cue == "red" else br_fill, 3),
            row_span=round(yr_span if cue == "yellow" else rr_span if cue == "red" else br_span, 3),
            col_fill=round(yc_fill if cue == "yellow" else rc_fill if cue == "red" else bc_fill, 3),
            col_span=round(yc_span if cue == "yellow" else rc_span if cue == "red" else bc_span, 3),
            core_density=round(ycore if cue == "yellow" else rcore if cue == "red" else bcore, 3),
            h_arm_min=round(yh_arm if cue == "yellow" else rh_arm if cue == "red" else bh_arm, 3),
            v_arm_min=round(yv_arm if cue == "yellow" else rv_arm if cue == "red" else bv_arm, 3),
        )

    # Top-only HUD-artefact veto (see config comment): normalised y < 0.10
    # with a weak golden top band is the Boss HP bar/nameplate, not a cross.
    if (
        yscore > 0
        and ycenter is not None
        and (y0 + ycenter[1]) / max(1, H) < cfg.yellow_top_hud_max_y
        and top_gold_fraction < cfg.yellow_top_hud_min_top_gold
    ):
        yscore = 0.0

    if yscore > 0 and cfg.yellow_require_thin_beam:
        red_beams = rscore > 0 and _has_thin_beams(work, arena, cfg, red=True)
        # Red first: golden scenery used to steal real red crosses, so the bot
        # parried an unblockable attack.
        if red_beams or not _has_thin_beams(work, arena, cfg):
            yscore = 0.0
            if not red_beams:
                # Do not turn a rejected golden background into a red dodge.
                rscore = 0.0

    # A real cross beats ambient suppression.  Yellow has priority over red
    # when both appear, mirroring the previous controller policy.
    if (
        yscore > 0
        and ycenter is not None
        and arena_red_fraction <= cfg.yellow_cross_max_arena_red_fraction
    ):
        return _win("yellow", "attack_yellow", yscore, ycenter, yconf, "检测到真正的黄色攻击十字 → 可化解")
    if rscore > 0 and rcenter is not None and arena_red_fraction <= cfg.red_cross_max_arena_fraction:
        return _win("red", "attack_red", rscore, rcenter, rconf, "检测到真正的红色攻击十字 → 应闪避")
    if bscore > 0 and bcenter is not None:
        return _win("blue", "attack_blue", bscore, bcenter, bconf, "检测到蓝色强攻十字 → 需打断（默认仅提示）")

    base = dict(
        cue=None,
        red_energy=round(red_energy, 3),
        yellow_energy=round(yellow_energy, 3),
        blue_energy=round(blue_energy, 3),
        arena_red_fraction=round(arena_red_fraction, 3),
        arena_warm_fraction=round(arena_warm_fraction, 3),
        top_gold_fraction=round(top_gold_fraction, 3),
        red_cross_score=round(rscore, 3),
        yellow_cross_score=round(yscore, 3),
        blue_cross_score=round(bscore, 3),
        row_fill=round(max(yr_fill, rr_fill, br_fill), 3),
        row_span=round(max(yr_span, rr_span, br_span), 3),
        col_fill=round(max(yc_fill, rc_fill, bc_fill), 3),
        col_span=round(max(yc_span, rc_span, bc_span), 3),
        core_density=round(max(ycore, rcore, bcore), 3),
        h_arm_min=round(max(yh_arm, rh_arm, bh_arm), 3),
        v_arm_min=round(max(yv_arm, rv_arm, bv_arm), 3),
    )

    if top_gold_fraction >= cfg.top_gold_threshold:
        return TelegraphResult(
            observation="boss_yellow_armor",
            suppressed="boss_yellow_armor",
            confidence=round(min(0.98, 0.62 + top_gold_fraction / 40.0), 3),
            reasons=(
                "识别为 Boss 黄色霸体 / 金色光晕（无攻击十字；已抑制，不按右键）",
                f"顶部金色光带占比 {top_gold_fraction:.2f}%（阈值 {cfg.top_gold_threshold:.1f}%），但未形成带亮束+亮核的十字，按状态/氛围抑制。",
                "战场 ROI 内没有形成横纵交叉 + 亮核的攻击十字，按真实攻击预警的接受门槛未通过。",
            ),
            box=(0.0, 0.0, 1.0, round(cfg.top_band_y1, 3)),
            **base,
        )
    if rscore > 0 and arena_red_fraction > cfg.red_max_arena_fraction:
        return TelegraphResult(
            observation="red_aura",
            suppressed="red_aura",
            confidence=0.72,
            reasons=(
                "红色覆盖过大（红色 AoE / 受击光效 / 气息），已抑制，不按 Shift",
                f"战场内红色占比 {arena_red_fraction:.2f}%（>{cfg.red_max_arena_fraction:.0f}%），即使局部有交叉亮线也不作为单次红色预警。",
                "真实红色攻击十字应是一条清晰横向亮束 + 纵向亮束 + 亮核；不确定时不闪避。",
            ),
            box=(round(cfg.arena_x0, 3), round(cfg.arena_y0, 3), round(cfg.arena_x1 - cfg.arena_x0, 3), round(cfg.arena_y1 - cfg.arena_y0, 3)),
            **base,
        )
    if arena_red_fraction >= cfg.red_aura_threshold:
        return TelegraphResult(
            observation="red_aura",
            suppressed="red_aura",
            confidence=round(min(0.95, 0.6 + arena_red_fraction / 18.0), 3),
            reasons=(
                "识别为红色气息/氛围（已抑制，不按 Shift）",
                f"战场内红色像素占比 {arena_red_fraction:.2f}%，但未形成贯穿战场的横向亮束 + 纵向亮束 + 交点亮核。",
                "红色气息与受击氛围不满足红色十字预警的几何门槛。",
            ),
            box=(round(cfg.arena_x0, 3), round(cfg.arena_y0, 3), round(cfg.arena_x1 - cfg.arena_x0, 3), round(cfg.arena_y1 - cfg.arena_y0, 3)),
            **base,
        )
    if arena_warm_fraction >= cfg.yellow_arena_haze:
        return TelegraphResult(
            observation="yellow_haze",
            suppressed="boss_yellow_armor",
            confidence=0.62,
            reasons=(
                "识别为金色氛围/黄色光晕（已抑制，不按右键）",
                f"战场内暖金色占比 {arena_warm_fraction:.2f}%，但没有形成真实攻击十字的横纵亮束和亮核。",
            ),
            **base,
        )
    return TelegraphResult(
        observation="none",
        confidence=0.0,
        reasons=("未检测到符合门槛的红/黄/蓝攻击十字。",),
        **base,
    )
