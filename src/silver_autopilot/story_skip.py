"""Detect and pace the two clicks needed to skip Silver Palace story scenes.

The story screen has a small white double-arrow at the top-right; clicking it
opens a confirmation panel whose right-hand button says "跳过剧情".  Both
controls are drawn over a changing scene, so the detector matches bright
glyph masks (not the background) on a fixed 1280x720 working copy.

Only the one-click persistent worker uses :class:`StorySkipPilot`, and only
when its live "auto skip story" option is enabled.  The module itself never
sends input; the worker owns the input backend and focus checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .knowledge import asset_dir

REFERENCE_WIDTH = 1280
REFERENCE_HEIGHT = 720
BRIGHT_THRESHOLD = 160

# Pixel ROIs on the 1280x720 reference copy.  The controls sit at the same
# relative positions on every 16:9 game frame.
ICON_ROI = (1140, 15, 1270, 100)
CONFIRM_ROI = (690, 520, 980, 610)
ICON_MIN_SCORE = 0.68
CONFIRM_MIN_SCORE = 0.52


@dataclass(frozen=True)
class StorySkipButton:
    """One detected story-skip control in original-frame pixel coordinates."""

    kind: str  # "open" (top-right skip icon) or "confirm" ("跳过剧情")
    x: int
    y: int
    score: float


@dataclass(frozen=True)
class StorySkipDecision:
    """A click the worker should send now."""

    kind: str
    x: int
    y: int
    score: float
    message: str


def _prepare(frame: np.ndarray | None) -> tuple[np.ndarray, int, int] | None:
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or frame.size == 0:
        return None
    height, width = frame.shape[:2]
    if width < 320 or height < 180:
        return None
    small = frame[..., :3]
    if (width, height) != (REFERENCE_WIDTH, REFERENCE_HEIGHT):
        small = cv2.resize(
            small, (REFERENCE_WIDTH, REFERENCE_HEIGHT), interpolation=cv2.INTER_AREA
        )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return gray, width, height


@lru_cache(maxsize=4)
def _template(name: str) -> np.ndarray:
    image = cv2.imread(str(asset_dir("story", name)), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise FileNotFoundError(f"story skip template missing: {name}")
    # Keep only the bright UI glyph; the moving/dim scene behind it must not
    # affect the match score.
    return (image >= BRIGHT_THRESHOLD).astype(np.float32)


def _find(
    gray: np.ndarray,
    template: np.ndarray,
    roi: tuple[int, int, int, int],
    min_score: float,
    *,
    kind: str,
    width: int,
    height: int,
) -> StorySkipButton | None:
    x0, y0, x1, y1 = roi
    region = gray[y0:y1, x0:x1]
    if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
        return None
    binary = (region >= BRIGHT_THRESHOLD).astype(np.float32)
    result = cv2.matchTemplate(binary, template, cv2.TM_CCOEFF_NORMED)
    _min_v, max_v, _min_loc, max_loc = cv2.minMaxLoc(result)
    score = float(max_v)
    if score < min_score:
        return None
    cx = x0 + max_loc[0] + template.shape[1] / 2.0
    cy = y0 + max_loc[1] + template.shape[0] / 2.0
    return StorySkipButton(
        kind=kind,
        x=int(round(cx * width / REFERENCE_WIDTH)),
        y=int(round(cy * height / REFERENCE_HEIGHT)),
        score=round(score, 3),
    )


def detect_story_skip_button(frame: np.ndarray | None) -> StorySkipButton | None:
    """Return the currently visible skip control, preferring the confirmation.

    Returns ``None`` on normal exploration, menus and battle frames, or when
    only normal dialogue (no skip control) is on screen.
    """

    prepared = _prepare(frame)
    if prepared is None:
        return None
    gray, width, height = prepared
    # A confirmation panel is only ever shown after the first tap.  Prefer its
    # distinct text so the worker never taps the old top-right position again.
    confirm = _find(
        gray,
        _template("skip_confirm.png"),
        CONFIRM_ROI,
        CONFIRM_MIN_SCORE,
        kind="confirm",
        width=width,
        height=height,
    )
    if confirm is not None:
        return confirm
    return _find(
        gray,
        _template("skip_button.png"),
        ICON_ROI,
        ICON_MIN_SCORE,
        kind="open",
        width=width,
        height=height,
    )


class StorySkipPilot:
    """Pace repeated detections into the two-step skip interaction."""

    def __init__(
        self,
        *,
        open_gap_s: float = 0.45,
        confirm_gap_s: float = 0.90,
        forget_s: float = 1.20,
    ) -> None:
        self.open_gap_s = max(0.05, float(open_gap_s))
        self.confirm_gap_s = max(0.05, float(confirm_gap_s))
        self.forget_s = max(0.1, float(forget_s))
        self.state = "idle"
        self.last_seen_at = -1.0e9
        self.next_allowed_at = 0.0

    def reset(self) -> None:
        self.state = "idle"
        self.last_seen_at = -1.0e9
        self.next_allowed_at = 0.0

    def update(self, now: float, button: StorySkipButton | None) -> StorySkipDecision | None:
        now = float(now)
        if button is None:
            if now - self.last_seen_at >= self.forget_s:
                self.state = "idle"
            return None
        self.last_seen_at = now
        if now < self.next_allowed_at:
            return None
        if button.kind == "open":
            self.state = "wait_confirm"
            self.next_allowed_at = now + self.open_gap_s
            return StorySkipDecision(
                kind="open",
                x=button.x,
                y=button.y,
                score=button.score,
                message="剧情跳过：点击右上角跳过按钮",
            )
        if button.kind == "confirm":
            self.state = "cooldown"
            self.next_allowed_at = now + self.confirm_gap_s
            return StorySkipDecision(
                kind="confirm",
                x=button.x,
                y=button.y,
                score=button.score,
                message="剧情跳过：确认「跳过剧情」",
            )
        return None
