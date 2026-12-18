"""Character identity recognition for the lower-left partner wheel.

Thin application wrapper around the calibrated engine in
``portraits_engine.py``.  Identity is attached to the portrait, not inferred
from the slot number alone; the same character is recognized wherever they
are positioned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .knowledge import asset_dir
from .portraits_engine import load_templates, recognize_selector, recognize_wheel

SLOT_NAMES = {1: "顶（1号位）", 2: "左（2号位）", 3: "下（3号位）", 4: "右（4号位）"}
_DEFAULT_NAMES = {"feisi": "菲斯", "moge": "摩戈", "afu": "阿芙", "bianqin": "边沁", "zhentan": "侦探", "xinqiya2": "馨西亚二世"}


class PortraitRecognizer:
    def __init__(
        self,
        template_dir: Path | None = None,
        *,
        user_template_dir: Path | None = None,
    ) -> None:
        self.template_dir = Path(template_dir) if template_dir else asset_dir("portraits")
        if user_template_dir is None:
            try:
                from .app_paths import AppPaths

                user_template_dir = AppPaths.discover().data / "portraits"
            except Exception:
                user_template_dir = None
        self.user_template_dir = Path(user_template_dir) if user_template_dir else None
        self._templates: list[dict[str, Any]] | None = None

    def reload_templates(self) -> None:
        """Drop cached templates (after a tutorial enrollment / app update)."""
        self._templates = None

    @property
    def templates(self) -> list[dict[str, Any]]:
        if self._templates is None:
            bundled = load_templates(self.template_dir)
            user_templates: list[dict[str, Any]] = []
            user_dir = self.user_template_dir
            if user_dir is not None and (user_dir / "manifest.json").exists():
                try:
                    user_templates = load_templates(user_dir)
                except Exception:
                    user_templates = []
            if user_templates:
                # User-enrolled characters live under <portable>/data/portraits
                # so they survive rebuilds.  A user template with the same key
                # replaces the bundled one (fresh sample/correction).
                merged = {t["key"]: t for t in bundled}
                for tpl in user_templates:
                    merged[tpl["key"]] = tpl
                bundled = list(merged.values())
            self._templates = bundled
        return self._templates

    def recognize_wheel(self, frame: np.ndarray) -> dict[str, Any]:
        h, w = frame.shape[:2]
        try:
            raw = recognize_wheel(frame, self.templates, geometry="auto")
        except Exception as exc:
            return {
                "source": "wheel",
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
                "slots": [],
                "notes": ["轮盘头像识别失败；不会按固定站位冒充角色身份。"],
            }
        slots: list[dict[str, Any]] = []
        for item in raw.get("slots", []):
            idx = int(item.get("slot_index", 1))
            accepted = bool(item.get("accepted"))
            cid = item.get("best_role") if accepted else None
            tpl_name = next((t.get("name") for t in self.templates if t.get("key") == cid), None)
            slots.append(
                {
                    "slot": idx,
                    "slot_label": SLOT_NAMES.get(idx, f"{idx}号位"),
                    "character_id": cid,
                    "name": (tpl_name or item.get("name") or _DEFAULT_NAMES.get(cid or "", "未识别")) if accepted else "未识别",
                    "accepted": accepted,
                    "confidence": round(float(item.get("confidence", 0.0)), 3),
                    "top_score": round(float(item.get("top_score", 0.0)), 3),
                    "second_score": round(float(item.get("second_score", 0.0)), 3),
                    "margin": round(float(item.get("margin", 0.0)), 3),
                    "gray": bool(item.get("gray", False)),
                    "alive": not bool(item.get("gray", False)),
                    "mode": item.get("mode", "color"),
                    "center": item.get("center", [0, 0]),
                    "radius": item.get("radius", 0),
                    "role_scores": item.get("role_scores", {}),
                }
            )
        slots.sort(key=lambda s: s["slot"])
        return {
            "source": "wheel",
            "available": True,
            "anchors_source": raw.get("anchors_source", "nominal"),
            "scale": raw.get("scale", 1.0),
            "slots": slots,
            "notes": (
                []
                if all(s["accepted"] for s in slots)
                else ["有槽位未通过置信度/拒识门槛：按未知处理，不强行归到四人之一。"]
            ),
        }

    def recognize_selector(self, frame: np.ndarray) -> dict[str, Any]:
        try:
            raw = recognize_selector(frame, self.templates)
        except Exception as exc:
            return {"source": "selector", "available": False, "error": str(exc), "slots": []}
        slots = []
        for item in raw.get("slots", []):
            idx = int(item.get("slot_index", 1))
            accepted = bool(item.get("accepted"))
            slots.append(
                {
                    "slot": idx,
                    "character_id": item.get("best_role") if accepted else None,
                    "name": (item.get("name") or _DEFAULT_NAMES.get(item.get("best_role") or "", "未识别")) if accepted else "未识别",
                    "accepted": accepted,
                    "confidence": round(float(item.get("confidence", 0.0)), 3),
                    "top_score": round(float(item.get("top_score", 0.0)), 3),
                    "gray": bool(item.get("gray", False)),
                }
            )
        return {"source": "selector", "available": True, "slots": slots, "circles": raw.get("circles", [])}


def build_party_from_library(
    recognized: dict[str, Any],
    library: Any,
) -> list[dict[str, Any]]:
    """Attach full character cards to recognized wheel slots."""

    out: list[dict[str, Any]] = []
    by_slot = {s["slot"]: s for s in recognized.get("slots", [])}
    for slot in (1, 2, 3, 4):
        item = by_slot.get(slot, {})
        cid = item.get("character_id")
        card = library.get(cid) if cid else None
        out.append(
            {
                "slot": slot,
                "slot_label": SLOT_NAMES.get(slot, f"{slot}号位"),
                "character_id": cid if card else None,
                "name": card["name"] if card else (item.get("name") or "未识别"),
                "accepted": bool(card),
                "confidence": item.get("confidence", 0.0),
                "alive": item.get("alive", True),
                "gray": item.get("gray", False),
                "center": item.get("center", [0, 0]),
                "radius": item.get("radius", 0),
                "role": card.get("role", "") if card else "",
                "color": card.get("color", "#7D8A9A") if card else "#556171",
            }
        )
    return out
