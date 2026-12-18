"""Read the ACTUAL active partner from the highlighted portrait ring.

Controller switch events are not proof of a switch: taps during Q / execution
animations can be swallowed, and Morgane's Q auto-switches to slot 3.  The
active portrait has a bright white halo; scoring white pixels in an annulus
around each portrait recovered the real active slot 35/35 in the DPS audit.

Geometry is defined on the 2560x1440 reference frame and scaled to the input.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

REF_W = 2560
REF_H = 1440
CENTERS: dict[int, tuple[int, int]] = {
    1: (279, 1092),
    4: (396, 1191),
    3: (316, 1310),
    2: (153, 1217),
}
INNER_R = 21.0
OUTER_R = 64.0


def read_active_slot(frame: np.ndarray, *, min_margin: float = 0.02) -> dict[str, Any]:
    """Return {'slot': int|None, 'pred': int|None, 'margin': float, 'scores': {...}}."""
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
        return {"slot": None, "pred": None, "margin": 0.0, "scores": {}}
    h, w = frame.shape[:2]
    if w < 64 or h < 64:
        return {"slot": None, "pred": None, "margin": 0.0, "scores": {}}
    scale = w / float(REF_W)
    r0 = max(2, int(round(INNER_R * scale)))
    r1 = max(r0 + 2, int(round(OUTER_R * scale)))
    yy, xx = np.ogrid[-r1 : r1 + 1, -r1 : r1 + 1]
    d2 = xx * xx + yy * yy
    annulus = (d2 >= r0 * r0) & (d2 <= r1 * r1)
    try:
        hsv = cv2.cvtColor(frame[..., :3], cv2.COLOR_BGR2HSV)
    except Exception:
        return {"slot": None, "pred": None, "margin": 0.0, "scores": {}}
    scores: dict[int, float] = {}
    for slot, (bx, by) in CENTERS.items():
        cx = int(round(bx * scale))
        cy = int(round(by * scale))
        x0, y0 = cx - r1, cy - r1
        x1, y1 = cx + r1 + 1, cy + r1 + 1
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            scores[slot] = 0.0
            continue
        patch = hsv[y0:y1, x0:x1]
        sat = patch[..., 1].astype(np.int16)
        val = patch[..., 2].astype(np.int16)
        white = ((val > 190) & (sat < 75)).astype(np.float32)
        scores[slot] = round(float(white[annulus].mean()), 4)
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    pred = int(ordered[0][0]) if ordered else None
    margin = round(float(ordered[0][1] - ordered[1][1]), 4) if len(ordered) >= 2 else 0.0
    slot = pred if (pred is not None and margin >= min_margin) else None
    return {"slot": slot, "pred": pred, "margin": margin, "scores": scores}
