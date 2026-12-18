"""Dynamic in-combat operation-prompt detection.

This replaces the old single ``prompt_left_badge.png`` rule, which was wrong in
several ways:

* the old template was actually the *right-button* badge cropped from the
  shield prompt (so the controller clicked left when the game meant right);
* the old right-bottom ROI missed the ``HOLD + LMB`` label at bottom-centre;
* it treated every hit as a 0.055 s tap, breaking hold-to-charge / hold-to-fire
  combo steps;
* it had no notion of prompt type, arrows or step changes.

The templates and thresholds here were calibrated on the user's new screenshots
(image-6/image-7) plus earlier live frames.  The detector is fail-closed: an
unknown badge or unrecognised arrow never produces an action.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .knowledge import asset_dir

REF_W, REF_H = 2560, 1440

# Reference-coordinate ROIs.
ROIS: dict[str, tuple[int, int, int, int]] = {
    "cluster": (1890, 940, 2560, 1400),
    "bottom_center": (1400, 1230, 1860, 1400),
}
EXCLUSIONS: list[tuple[int, int, int, int]] = [
    (2360, 680, 2560, 880),  # static combat legend 锁定 / 化解 / 闪避
]
EXCLUSIONS_WORLD: list[tuple[int, int, int, int]] = [
    (2440, 1060, 2560, 1400),  # static world legend 抓取 / 观察 / 跳跃 ...
]

BADGE_TEMPLATES: dict[str, str] = {
    "badge_left_combo_i6.png": "left",
    "badge_left_combo_i7.png": "left",
    "badge_left_hold_i6.png": "left",
    "badge_right_hint_i6.png": "right",
}
BADGE_SCALES = (0.9, 1.0, 1.1)
BADGE_PEAK_MIN = 0.52
BADGE_ACCEPT_MIN = 0.66
BADGE_BUTTON_MARGIN = 0.08

ARROW_TEMPLATE = "arrow_down_double_i6.png"
ARROW_SCALES = (0.9, 1.0, 1.1, 1.2)
ARROW_PEAK_MIN = 0.50
ARROW_ACCEPT_MIN = 0.60
ARROW_CENTER_OFFSET = (-5.0, 35.0)

HOLD_TEMPLATE = "hold_text_i6.png"
HOLD_THRESHOLD = 0.80
HOLD_BWRITE_THR = 170


@dataclass
class PromptBadge:
    button: str
    x0: int
    y0: int
    x1: int
    y1: int
    score: float
    left_score: float
    right_score: float
    roi: str
    side: dict[str, float] = field(default_factory=dict)
    hold_label: bool = False
    arrow: bool = False

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def as_dict(self) -> dict[str, Any]:
        return {
            "button": self.button,
            "box": [self.x0, self.y0, self.x1, self.y1],
            "box_norm": [round(self.x0 / REF_W, 4), round(self.y0 / REF_H, 4), round((self.x1 - self.x0) / REF_W, 4), round((self.y1 - self.y0) / REF_H, 4)],
            "center": [round(self.cx, 1), round(self.cy, 1)],
            "center_norm": [round(self.cx / REF_W, 4), round(self.cy / REF_H, 4)],
            "score": round(self.score, 3),
            "left_score": round(self.left_score, 3),
            "right_score": round(self.right_score, 3),
            "roi": self.roi,
            "side": self.side,
            "hold_label": self.hold_label,
            "arrow": self.arrow,
            "hold": self.hold_label or self.arrow,
        }


@dataclass(frozen=True)
class PromptState:
    prompt_left_tap: bool = False
    prompt_left_hold: bool = False
    prompt_right_tap: bool = False
    prompt_right_hold: bool = False
    hold: bool = False
    highlighted_combo: bool = False
    prompt_score: float = 0.0
    arrow: dict[str, Any] | None = None
    badges: tuple[dict[str, Any], ...] = ()
    hold_labels: tuple[dict[str, Any], ...] = ()
    prompts: tuple[dict[str, Any], ...] = ()
    signature: str = ""
    notes: tuple[str, ...] = ()

    @property
    def any(self) -> bool:
        return bool(
            self.prompt_left_tap
            or self.prompt_left_hold
            or self.prompt_right_tap
            or self.prompt_right_hold
            or self.highlighted_combo
        )

    @property
    def kinds(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.prompt_right_tap:
            out.append("右键短按")
        if self.prompt_right_hold:
            out.append("右键长按")
        if self.prompt_left_hold:
            out.append("长按左键")
        if self.prompt_left_tap:
            out.append("左键短按")
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_left_tap": self.prompt_left_tap,
            "prompt_left_hold": self.prompt_left_hold,
            "prompt_right_tap": self.prompt_right_tap,
            "prompt_right_hold": self.prompt_right_hold,
            "hold": self.hold,
            "highlighted_combo": self.highlighted_combo,
            "prompt_score": round(self.prompt_score, 3),
            "arrow": self.arrow,
            "badges": list(self.badges),
            "hold_labels": list(self.hold_labels),
            "prompts": list(self.prompts),
            "signature": self.signature,
            "notes": list(self.notes),
            "kinds": list(self.kinds),
        }


EMPTY_PROMPT_STATE = PromptState()


def _load_gray(path: Path) -> np.ndarray:
    tpl = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if tpl is None:
        raise FileNotFoundError(f"Missing prompt template: {path}")
    return tpl


def _peaks(res: np.ndarray, thresh: float, n: int, suppress: int) -> list[tuple[float, int, int]]:
    out: list[tuple[float, int, int]] = []
    r = res.copy()
    for _ in range(n):
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx < thresh:
            break
        out.append((float(mx), int(loc[0]), int(loc[1])))
        x0, y0 = max(0, loc[0] - suppress), max(0, loc[1] - suppress)
        r[y0 : loc[1] + suppress, x0 : loc[0] + suppress] = -1
    return out


def _warm_mask(bgr: np.ndarray) -> np.ndarray:
    c = bgr.astype(np.int16)
    B, G, R = c[..., 0], c[..., 1], c[..., 2]
    return (R > 110) & (R - B > 15) & (R - G > 5)


def side_features(patch_bgr: np.ndarray) -> dict[str, float]:
    """Beige highlight side of a mouse badge (top 55% of badge pixels)."""

    warm = _warm_mask(patch_bgr)
    hh, ww = warm.shape
    top = warm[: max(1, int(hh * 0.55))]
    left = float(top[:, : max(1, ww // 2)].mean())
    right = float(top[:, ww // 2 :].mean())
    return {"left": round(left, 3), "right": round(right, 3)}


def _rect_in_exclusion(cx: float, cy: float, exclusions: list[tuple[int, int, int, int]]) -> bool:
    return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in exclusions)


def has_button_side_evidence(button: str, side: dict[str, float] | None) -> bool:
    """Reject cluster-ROI matches that only look like a tiny badge hint.

    A real dynamic prompt badge sits next to the mouse graphic: the side
    feature for the pressed button is clearly dominant (measured fixtures:
    right = {left .295, right .603}; left = {left .444, right .139}).  Random
    UI/VFX matches in the large cluster ROI (e.g. fightM 34.21-34.87 s) had
    side = {left 0.0, right 0.0}; accepting them caused unnecessary
    right-clicks before attacks.
    """
    if not side:
        return False
    left = float(side.get("left", 0.0))
    right = float(side.get("right", 0.0))
    if button == "right":
        return right >= 0.22 and right >= left + 0.08
    if button == "left":
        return left >= 0.22 and left >= right + 0.05
    return False


class PromptDetector:
    """Match prompt badges, double-arrow and HOLD label on a 2560x1440 reference frame."""

    def __init__(self, template_dir: Path | None = None) -> None:
        self._dir = Path(template_dir) if template_dir else asset_dir("prompts")
        self._badge_tpl: dict[str, tuple[np.ndarray, str]] = {}
        for name, button in BADGE_TEMPLATES.items():
            self._badge_tpl[name] = (_load_gray(self._dir / name), button)
        self._arrow = _load_gray(self._dir / ARROW_TEMPLATE)
        hold = _load_gray(self._dir / HOLD_TEMPLATE)
        self._hold_bin = (hold > HOLD_BWRITE_THR).astype(np.float32)
        # Pre-resize every template/scale once (saves tens of ms per frame).
        self._badge_scaled: list[tuple[str, str, float, np.ndarray]] = []
        for name, (tpl, button) in self._badge_tpl.items():
            for s in BADGE_SCALES:
                self._badge_scaled.append((name, button, s, cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)))
        self._arrow_scaled: list[tuple[float, np.ndarray]] = [
            (s, cv2.resize(self._arrow, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)) for s in ARROW_SCALES
        ]

    def _find_badges(self, gray: np.ndarray, exclusions: list[tuple[int, int, int, int]]) -> list[PromptBadge]:
        raw: list[tuple[float, int, int, int, int, str, str, str]] = []
        for roi_name, (rx0, ry0, rx1, ry1) in ROIS.items():
            sub = gray[ry0:ry1, rx0:rx1]
            for tname, button, scale, ts in self._badge_scaled:
                th, tw = ts.shape
                if sub.shape[0] < th or sub.shape[1] < tw:
                    continue
                res = cv2.matchTemplate(sub, ts, cv2.TM_CCOEFF_NORMED)
                for sc, lx, ly in _peaks(res, BADGE_PEAK_MIN, 6, 18):
                    x, y = rx0 + lx, ry0 + ly
                    cx, cy = x + tw / 2, y + th / 2
                    if _rect_in_exclusion(cx, cy, exclusions):
                        continue
                    raw.append((sc, x, y, tw, th, tname, button, roi_name))
        raw.sort(key=lambda t: t[0], reverse=True)
        clusters: list[dict[str, Any]] = []
        for sc, x, y, w, h, tname, button, roi_name in raw:
            cx, cy = x + w / 2, y + h / 2
            hit = None
            for cl in clusters:
                if abs(cl["cx"] - cx) <= 16 and abs(cl["cy"] - cy) <= 16 and cl["roi"] == roi_name:
                    hit = cl
                    break
            if hit is None:
                hit = {"cx": cx, "cy": cy, "roi": roi_name, "tpl": {}, "bbox": (x, y, w, h), "best_score": sc}
                clusters.append(hit)
            elif sc > hit["best_score"]:
                hit["bbox"] = (x, y, w, h)
                hit["cx"], hit["cy"] = cx, cy
                hit["best_score"] = sc
            hit["tpl"][tname] = max(sc, hit["tpl"].get(tname, 0.0))
        badges: list[PromptBadge] = []
        for cl in clusters:
            left_score = max((v for k, v in cl["tpl"].items() if BADGE_TEMPLATES[k] == "left"), default=0.0)
            right_score = cl["tpl"].get("badge_right_hint_i6.png", 0.0)
            best = max(left_score, right_score)
            if best < BADGE_ACCEPT_MIN:
                continue
            if right_score >= left_score + BADGE_BUTTON_MARGIN and right_score >= BADGE_ACCEPT_MIN:
                button = "right"
            elif left_score >= BADGE_ACCEPT_MIN:
                button = "left"
            else:
                button = "unknown"
            x, y, w, h = cl["bbox"]
            badges.append(
                PromptBadge(
                    button=button,
                    x0=x,
                    y0=y,
                    x1=x + w,
                    y1=y + h,
                    score=best,
                    left_score=left_score,
                    right_score=right_score,
                    roi=cl["roi"],
                )
            )
        return badges

    def _find_arrow(self, gray: np.ndarray, exclusions: list[tuple[int, int, int, int]]) -> dict[str, Any] | None:
        best: dict[str, Any] | None = None
        rx0, ry0, rx1, ry1 = ROIS["cluster"]
        sub = gray[ry0:ry1, rx0:rx1]
        for scale, ts in self._arrow_scaled:
            th, tw = ts.shape
            if sub.shape[0] < th or sub.shape[1] < tw:
                continue
            res = cv2.matchTemplate(sub, ts, cv2.TM_CCOEFF_NORMED)
            for sc, lx, ly in _peaks(res, ARROW_PEAK_MIN, 3, 25):
                x, y = rx0 + lx, ry0 + ly
                cx, cy = x + tw / 2, y + th / 2
                if _rect_in_exclusion(cx, cy, exclusions):
                    continue
                if best is None or sc > best["score"]:
                    best = {
                        "score": float(sc),
                        "box": [x, y, x + tw, y + th],
                        "center": [round(cx, 1), round(cy, 1)],
                        "scale": scale,
                    }
        if best is not None and best["score"] < ARROW_ACCEPT_MIN:
            return None
        return best

    def _find_hold(self, gray: np.ndarray, exclusions: list[tuple[int, int, int, int]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for roi_name, (rx0, ry0, rx1, ry1) in ROIS.items():
            sub = gray[ry0:ry1, rx0:rx1]
            th, tw = self._hold_bin.shape
            if sub.shape[0] < th or sub.shape[1] < tw:
                continue
            res = cv2.matchTemplate((sub > HOLD_BWRITE_THR).astype(np.float32), self._hold_bin, cv2.TM_CCOEFF_NORMED)
            for sc, lx, ly in _peaks(res, HOLD_THRESHOLD, 4, 20):
                x, y = rx0 + lx, ry0 + ly
                cx, cy = x + tw / 2, y + th / 2
                if _rect_in_exclusion(cx, cy, exclusions):
                    continue
                out.append({"score": float(sc), "box": [x, y, x + tw, y + th], "roi": roi_name})
        return out

    def analyze(self, frame: np.ndarray, *, battle: bool = True) -> PromptState:
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or frame.size == 0:
            return PromptState(notes=("无有效画面",))
        if not battle:
            return PromptState(notes=("非战斗画面：不解析动态键鼠提示（静态键位图例已排除）",))
        bgr = frame[..., :3]
        if bgr.shape[1] != REF_W or bgr.shape[0] != REF_H:
            bgr = cv2.resize(bgr, (REF_W, REF_H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        exclusions = list(EXCLUSIONS)  # only used when battle gate passed
        badges = self._find_badges(gray, exclusions)
        arrow = self._find_arrow(gray, exclusions)
        holds = self._find_hold(gray, exclusions)

        # Associate HOLD text with the badge directly below it.
        for lab in holds:
            lx0, ly0, lx1, ly1 = lab["box"]
            lcx = (lx0 + lx1) / 2
            best = None
            for b in badges:
                if abs(b.cx - lcx) <= 48 and (ly1 - 10) <= b.cy <= ly1 + 64:
                    d = abs(b.cx - lcx) + 0.3 * abs(b.cy - ly1)
                    if best is None or d < best[0]:
                        best = (d, b)
            if best is not None:
                best[1].hold_label = True
                lab["button"] = best[1].button
                lab["badge_box"] = [best[1].x0, best[1].y0, best[1].x1, best[1].y1]
            else:
                lab["button"] = "unknown"

        # Associate the double-down arrow with the nearest badge.
        if arrow is not None:
            acx, acy = arrow["center"]
            best = None
            for b in badges:
                d = float(np.hypot(b.cx - acx, b.cy - acy))
                if d <= 95 and (best is None or d < best[0]):
                    best = (d, b)
            if best is not None:
                best[1].arrow = True
                arrow["badge_box"] = [best[1].x0, best[1].y0, best[1].x1, best[1].y1]
                arrow["badge_button"] = best[1].button
                arrow["circle_center_estimate"] = [
                    round(acx + ARROW_CENTER_OFFSET[0] * arrow["scale"], 1),
                    round(acy + ARROW_CENTER_OFFSET[1] * arrow["scale"], 1),
                ]
            else:
                arrow = None

        for b in badges:
            patch = bgr[b.y0 : b.y1, b.x0 : b.x1]
            if patch.size:
                b.side = side_features(patch)
        # Require mouse-side evidence; this removes badge-shaped VFX/UI matches
        # that produced spurious prompt_right_tap -> unnecessary right-clicks.
        badges = [b for b in badges if has_button_side_evidence(b.button, b.side)]
        if arrow is not None and arrow.get("badge_box") is not None:
            if not any([b.x0, b.y0, b.x1, b.y1] == arrow["badge_box"] for b in badges):
                arrow = None

        prompts: list[dict[str, Any]] = []
        left_tap = left_hold = right_tap = right_hold = False
        for b in badges:
            hold_flag = b.hold_label or b.arrow
            kind = f"prompt_{b.button}_{'hold' if hold_flag else 'tap'}"
            if kind == "prompt_left_tap":
                left_tap = True
            elif kind == "prompt_left_hold":
                left_hold = True
            elif kind == "prompt_right_tap":
                right_tap = True
            elif kind == "prompt_right_hold":
                right_hold = True
            norm = [round(b.x0 / REF_W, 4), round(b.y0 / REF_H, 4), round((b.x1 - b.x0) / REF_W, 4), round((b.y1 - b.y0) / REF_H, 4)]
            prompts.append(
                {
                    "kind": kind,
                    "button": b.button,
                    "hold": hold_flag,
                    "roi": b.roi,
                    "box_norm": norm,
                    "center_norm": [round(b.cx / REF_W, 4), round(b.cy / REF_H, 4)],
                    "score": round(b.score, 3),
                    "hold_label": b.hold_label,
                    "arrow": b.arrow,
                }
            )
        for lab in holds:
            norm = [round(lab["box"][0] / REF_W, 4), round(lab["box"][1] / REF_H, 4), round((lab["box"][2] - lab["box"][0]) / REF_W, 4), round((lab["box"][3] - lab["box"][1]) / REF_H, 4)]
            prompts.append(
                {
                    "kind": f"hold_label_{lab.get('button', 'unknown')}",
                    "button": lab.get("button", "unknown"),
                    "hold": True,
                    "roi": lab["roi"],
                    "box_norm": norm,
                    "score": round(lab["score"], 3),
                }
            )

        scores = [b.score for b in badges] + [h["score"] for h in holds]
        if arrow is not None:
            scores.append(arrow["score"])
        prompt_score = max(scores, default=0.0)
        norm_arrow = None
        if arrow is not None:
            norm_arrow = dict(arrow)
            ax0, ay0, ax1, ay1 = arrow["box"]
            norm_arrow["box_norm"] = [
                round(ax0 / REF_W, 4),
                round(ay0 / REF_H, 4),
                round((ax1 - ax0) / REF_W, 4),
                round((ay1 - ay0) / REF_H, 4),
            ]
            norm_arrow["center_norm"] = [round(arrow["center"][0] / REF_W, 4), round(arrow["center"][1] / REF_H, 4)]
        norm_holds = []
        for lab in holds:
            item = dict(lab)
            item["box_norm"] = [round(lab["box"][0] / REF_W, 4), round(lab["box"][1] / REF_H, 4), round((lab["box"][2] - lab["box"][0]) / REF_W, 4), round((lab["box"][3] - lab["box"][1]) / REF_H, 4)]
            norm_holds.append(item)
        # Signature = one entry per mouse button, from the strongest badge,
        # quantised to 5% of the screen.  Exclude hold_label pseudo-entries
        # (they flicker independently of the badge) and do not change the
        # signature when a badge flips between tap and hold.  Without this,
        # the same prompt was re-held up to 5 times (fightN: 59 holds / 30
        # episodes) and a tap/hold flicker retriggered the loop.
        best_by_button: dict[str, tuple[float, float, float]] = {}
        for b in badges:
            qx = round(b.cx / REF_W / 0.05) * 0.05
            qy = round(b.cy / REF_H / 0.05) * 0.05
            prev = best_by_button.get(b.button)
            if prev is None or b.score > prev[0]:
                best_by_button[b.button] = (b.score, qx, qy)
        sig_parts = [f"{btn}:{qx:.2f},{qy:.2f}" for btn, (_, qx, qy) in sorted(best_by_button.items())]
        signature = "|".join(sig_parts)
        notes: list[str] = []
        if holds and any(l.get("button") == "unknown" for l in holds):
            notes.append("检测到 HOLD 字样但下方没有可识别的鼠标徽章")
        return PromptState(
            prompt_left_tap=left_tap,
            prompt_left_hold=left_hold,
            prompt_right_tap=right_tap,
            prompt_right_hold=right_hold,
            hold=bool(left_hold or right_hold or holds),
            highlighted_combo=bool(arrow is not None and arrow.get("badge_button") in ("left", "right")),
            prompt_score=round(float(prompt_score), 3),
            arrow=norm_arrow,
            badges=tuple(b.as_dict() for b in badges),
            hold_labels=tuple(norm_holds),
            prompts=tuple(prompts),
            signature=signature,
            notes=tuple(notes),
        )
