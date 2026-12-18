"""Boss HUD status readers shared by the fast controller and offline audits.

Research-backed layout (2560x1440, top centre):
  * white bar   = Boss HP
  * gold bar    = stun / tenacity buildup (fills; full -> Execution prompt F)
  * four round icons below = resonance indicators (Glacies / Ferrugo /
    Ignis / Gravitas colours; a filled gauge triggers the elemental effect)
  * "xNNN%" right of the HP bar = vulnerability / damage-taken multiplier.

The numbers here are deliberately labelled as *approximate HUD reads*; they are
evidence for strategy/audit, not game-internal values.  The E-button reader is
generic for every character: a bright/white E icon means castable, a dim/grey
icon means the character's own resource/cooldown is not ready.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np


_OBJECTIVE_RE = re.compile(r"击败所有敌人\s*[:：]?\s*(\d+)\s*/\s*(\d+)")


def parse_objective_count(text: str) -> tuple[int, int] | None:
    """Parse the top-left objective line ``击败所有敌人：x/N`` -> (defeated, total).

    Multi-enemy fights (督察的管制 is single; 乱党的骚动 is 3 enemies) need the
    count because the top HP bar only shows the currently locked enemy.
    """
    if not text:
        return None
    compact = re.sub(r"\s+", "", str(text))
    m = _OBJECTIVE_RE.search(compact)
    if not m:
        return None
    defeated, total = int(m.group(1)), int(m.group(2))
    # Single-enemy fights show 0/1.  The live OCR occasionally hallucinated a
    # second trailing digit ("0/11", "0/17"), which must not flip the report
    # into multi-enemy mode; real multi-enemy stages seen so far have <= 6.
    if total <= 0 or total > 8 or defeated < 0 or defeated > total:
        return None
    return defeated, total


def read_e_button_ready(frame: np.ndarray, *, threshold: float = 0.015) -> bool:
    """True when the bottom-right E skill icon is lit (castable).

    Calibrated on 2560x1440: Bentham ready icon 0.048-0.058, low-Funds/cooldown
    0.001-0.007; Feys ~0.14; Morgane ~0.06; Alf ready ~0.027-0.034.  Threshold
    0.015 separates all observed ready states from the dim state (an earlier
    0.035 threshold wrongly blocked Alf's ready icons and cost DPS in fightJ).
    Returns False for non-2560x1440 frames.
    """
    if frame is None or frame.shape[:2] != (1440, 2560):
        return False
    roi = frame[1140:1270, 2340:2500]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float((gray > 170).mean()) >= threshold


def _bar_fill(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    return round(float(mask.mean()), 3)


def read_boss_status(frame: np.ndarray, *, ocr: Any = None, read_vulnerability: bool = False) -> dict[str, Any]:
    """Read approximate Boss HP / stun / resonance / vulnerability indicators."""
    out: dict[str, Any] = {
        "available": False,
        "hp_fill": None,
        "stun_fill": None,
        "vulnerability_pct": None,
        "resonance": [],
    }
    if frame is None or frame.shape[:2] != (1440, 2560):
        return out
    out["available"] = True

    # White HP bar: x 900..1680, y 93..113 (avoid name/glow rows).
    white = frame[93:113, 900:1680]
    gray = cv2.cvtColor(white, cv2.COLOR_BGR2GRAY)
    out["hp_fill"] = _bar_fill(gray.mean(axis=0) > 150)

    # Gold stun/tenacity bar: x 930..1670, y 124..132.  Filled pixels are pale
    # yellow (R>G>B, bright); empty track is dark with a thin bright border.
    gold = frame[124:132, 930:1670]
    b = gold[:, :, 0].astype(np.int16)
    g = gold[:, :, 1].astype(np.int16)
    r = gold[:, :, 2].astype(np.int16)
    mask = (r > 160) & (g > 120) & (r > b + 20)
    out["stun_fill"] = _bar_fill(mask)

    # Four resonance indicators (left -> right below the bars).
    icons = []
    for cx, cy in ((1441, 163), (1492, 163), (1542, 163), (1592, 163)):
        patch = frame[cy - 13 : cy + 13, cx - 13 : cx + 13]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        icons.append(
            {
                "hue": int(round(float(hsv[:, :, 0].mean()))),
                "sat": round(float(hsv[:, :, 1].mean()), 1),
                "val": round(float(hsv[:, :, 2].mean()), 1),
            }
        )
    out["resonance"] = icons

    if read_vulnerability and ocr is not None:
        try:
            crop = frame[60:140, 1680:1980]
            crop = cv2.resize(crop, (600, 160), interpolation=cv2.INTER_CUBIC)
            tmp = Path(tempfile.gettempdir()) / "silver_autopilot_vuln_crop.png"
            cv2.imwrite(str(tmp), crop)
            blocks = ocr.recognize(tmp)
            text = " ".join(str(getattr(x, "text", "")) for x in blocks)
            m = re.search(r"[×xX]\s*(\d{2,3})\s*%", text)
            if m:
                out["vulnerability_pct"] = int(m.group(1))
            out["vulnerability_raw"] = text[:60]
        except Exception as exc:  # OCR must never break the controller
            out["vulnerability_error"] = f"{type(exc).__name__}: {exc}"
    return out
