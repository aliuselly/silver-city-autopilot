"""In-app tutorial enrollment for a new / low-confidence character.

P2 one-click gate: when a wheel portrait cannot be recognised, the user can
upload that character's in-game tutorial screenshot.  This module extracts the
highlighted tutorial avatar into a user template under
``<portable>/data/portraits/`` (survives rebuilds), creates a custom character
card when needed, and appends OCR-parsed tutorial steps to the library.

It deliberately writes nothing to the bundled ``assets`` tree and never touches
the user profile.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .app_paths import AppPaths
from .knowledge import CharacterLibrary
from .ocr import RapidOcrEngine, parse_tutorial
from .portraits_engine import sample_avatar, save_template_rgba


def find_tutorial_avatar(img: np.ndarray) -> tuple[float, float, float]:
    """Find the gold-highlighted avatar in the top selector row of a tutorial."""
    h, w = img.shape[:2]
    top = img[: int(h * 0.22)]
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    minr, maxr = max(8, int(h * 0.015)), int(h * 0.055)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, w // 40),
        param1=100,
        param2=30,
        minRadius=minr,
        maxRadius=maxr,
    )
    if circles is None:
        raise RuntimeError("教程页顶部没有找到角色头像圆圈")
    best: tuple[float, float, float, float] | None = None
    for x, y, r in circles[0]:
        roi = top[
            max(0, int(y - r * 1.4)) : int(y + r * 1.4),
            max(0, int(x - r * 1.4)) : int(x + r * 1.4),
        ]
        if roi.size == 0:
            continue
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        gold = ((hh >= 10) & (hh <= 38) & (ss > 90) & (vv > 140)).mean()
        if best is None or gold > best[0]:
            best = (float(gold), float(x), float(y), float(r))
    if best is None:
        raise RuntimeError("教程页顶部没有候选头像")
    return best[1], best[2], best[3] * 0.82  # inner portrait, skip the gold ring


def _user_manifest(user_dir: Path) -> dict[str, Any]:
    path = user_dir / "manifest.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("roles"), list):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"roles": []}


def enroll_character_from_tutorial(
    image_path: str | Path,
    *,
    paths: AppPaths,
    library: CharacterLibrary,
    name: str = "",
    character_id: str = "",
    ocr_engine: Any | None = None,
) -> dict[str, Any]:
    """Extract a portrait template + tutorial steps from a tutorial screenshot.

    Returns ``{character_id, name, steps, template_path, created}``.
    Raises ``ValueError`` for unreadable image / no title name / no avatar.
    """

    path = Path(image_path)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片：{path.name}")
    h, w = img.shape[:2]
    engine = ocr_engine or RapidOcrEngine()
    blocks = engine.recognize(path)

    clean_name = name.strip()
    if not clean_name:
        cands = [
            b
            for b in blocks
            if b.center[1] < h * 0.10
            and 2 <= len(b.text.strip()) <= 10
            and re.search(r"[\u4e00-\u9fff]", b.text)
        ]
        cands.sort(key=lambda b: b.center[1])
        if not cands:
            raise ValueError("没能从教程页顶部识别角色名；请换一张显示完整角色名的教程截图")
        clean_name = cands[0].text.strip()

    existing = library.by_name(clean_name)
    if character_id.strip():
        cid = character_id.strip()
    elif existing is not None:
        cid = str(existing["id"])
    else:
        card = library.add_custom_character(name=clean_name, role="自定义角色（教程补录）")
        cid = str(card["id"])
    created = existing is None and not character_id.strip()

    x, y, r = find_tutorial_avatar(img)
    user_dir = paths.data / "portraits"
    user_dir.mkdir(parents=True, exist_ok=True)
    template_path = user_dir / f"{cid}.png"
    patch = sample_avatar(img, x, y, r)
    save_template_rgba(patch, template_path)

    manifest = _user_manifest(user_dir)
    roles = [role for role in manifest.get("roles", []) if role.get("key") != cid]
    roles.append(
        {
            "key": cid,
            "name": clean_name,
            "file": f"{cid}.png",
            "source": {
                "kind": "tutorial-screenshot",
                "center": [x, y],
                "crop_radius": r,
                "image": path.name,
            },
            "sha256": hashlib.sha256(template_path.read_bytes()).hexdigest(),
        }
    )
    manifest["roles"] = roles
    (user_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    parsed = parse_tutorial(blocks, image_size=(w, h), character_names={clean_name: cid})
    steps = parsed.get("steps") or []
    if steps:
        try:
            library.add_steps(
                cid,
                steps,
                source_id="user_upload",
                notes=f"教程截图补录（{path.name}）",
                replace=False,
            )
        except Exception:
            # The portrait is the critical part for recognition; steps are a
            # bonus and must not roll back a successful template enrollment.
            pass
    library.reload()
    return {
        "character_id": cid,
        "name": clean_name,
        "steps": len(steps),
        "template_path": str(template_path),
        "created": created,
    }
