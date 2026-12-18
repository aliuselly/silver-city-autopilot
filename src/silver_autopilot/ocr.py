"""Offline tutorial OCR and step extraction.

The OCR engine is loaded lazily so analysis pages that do not need OCR stay
fast and tests can inject a deterministic fake engine.  RapidOCR ships its
Chinese models inside the package; the portable build bundles them, so no
network or user-profile cache is required at runtime.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol


@dataclass(frozen=True)
class OcrBlock:
    text: str
    confidence: float
    box: tuple[tuple[float, float], ...]  # four (x, y) points

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs = [pt[0] for pt in self.box]
        ys = [pt[1] for pt in self.box]
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2, y + h / 2

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3])


class OcrEngine(Protocol):
    def recognize(self, image_path: str | Path) -> list[OcrBlock]: ...


class RapidOcrEngine:
    """Lazy wrapper around RapidOCR (onnxruntime)."""

    def __init__(self) -> None:
        self._engine: Any = None

    def _ensure(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image_path: str | Path) -> list[OcrBlock]:
        engine = self._ensure()
        result, _elapse = engine(str(image_path))
        blocks: list[OcrBlock] = []
        for item in result or []:
            try:
                box, text, conf = item
                pts = tuple((float(pt[0]), float(pt[1])) for pt in box)
                blocks.append(OcrBlock(str(text).strip(), float(conf), pts))
            except Exception:
                continue
        return blocks

    def recognize_line(self, image: Any) -> str:
        """Recognise a single pre-cropped text line (rec-only, no detection).

        RapidOCR's full detect+recognise path costs ~0.55-1.0 s per call on
        this machine; for the fixed-position in-battle HP digits a tight crop
        plus ``use_det=False, use_cls=False, use_rec=True`` takes ~11-15 ms.
        Accepts a BGR numpy array or a path; returns the joined text.
        """
        engine = self._ensure()
        result, _elapse = engine(
            image, use_det=False, use_cls=False, use_rec=True
        )
        texts: list[str] = []
        for item in result or []:
            if isinstance(item, (list, tuple)):
                # rec-only usually gives [text, score]; det gives [box,text,score]
                if len(item) >= 2 and isinstance(item[-2], str):
                    texts.append(item[-2])
                elif len(item) >= 3 and isinstance(item[1], str):
                    texts.append(item[1])
        return " ".join(texts)


# --------------------------------------------------------------------------- parser
_CHIP_RE = re.compile(
    r"^(?:"
    r"普攻\s*\d+\s*段|"
    r"普攻\d*段?|"
    r"技能\s*\d*\s*段?|"
    r"派生攻击(?:\s*\d+\s*段)?|"
    r"重击|"
    r"绝技(?:[·・].*)?|"
    r"蓄力攻击(?:[·・].*)?|"
    r"连招教学|"
    r"长按|"
    r"[EQ]"
    r")$"
)

_HEADING_KEYWORDS = ("教学", "连招", "绝技", "蓄力攻击", "重击")
_DESCRIPTION_HINTS = ("造成", "获得", "消耗", "叠加", "持续", "释放", "进入", "提供", "提升", "恢复", "累积", "清除", "牵引", "伤害", "护盾")


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _looks_like_chip(text: str) -> bool:
    return bool(_CHIP_RE.match(_norm(text)))


def _looks_like_heading(text: str) -> bool:
    t = _norm(text)
    if _looks_like_chip(t):
        return False
    if "教学" in t:
        return True
    if t.startswith(("普攻·", "技能·", "连招", "绝技·", "蓄力攻击·", "重击·")):
        return True
    return False


def _looks_like_step_label(text: str) -> bool:
    """Step labels such as '普攻1段' or '重击' that OCR recognized as a heading."""

    t = _norm(text)
    if _looks_like_chip(t):
        return True
    return bool(re.fullmatch(r"(?:普攻|技能|派生攻击|重击|绝技|蓄力攻击)(?:\d+段)?", t))


def _cluster_rows(items: list[OcrBlock]) -> list[list[OcrBlock]]:
    """Group chip blocks on the same visual row (tolerance scales with glyph height)."""

    if not items:
        return []
    ordered = sorted(items, key=lambda b: (b.center[1], b.center[0]))
    rows: list[list[OcrBlock]] = []
    med_h = sorted(b.height for b in ordered)[len(ordered) // 2]
    # "长按" is rendered as a small bubble ABOVE the icon it modifies, so a
    # single combo row (e.g. 技能 → 技能 → 长按) spans two text baselines.
    # Use a tolerance around two glyph heights; separate combo rows are much
    # farther apart than that.
    tol = max(18.0, med_h * 2.2)
    for block in ordered:
        placed = False
        for row in rows:
            cy = sum(b.center[1] for b in row) / len(row)
            if abs(block.center[1] - cy) <= tol:
                row.append(block)
                placed = True
                break
        if not placed:
            rows.append([block])
    rows.sort(key=lambda r: sum(b.center[1] for b in r) / len(r))
    for row in rows:
        row.sort(key=lambda b: b.center[0])
    return rows


def _join_description(parts: Iterable[str]) -> str:
    texts = [_norm(p) for p in parts if _norm(p)]
    if not texts:
        return ""
    # OCR sometimes splits a line at a Chinese word boundary.  Join without a
    # separator for CJK; keep a space only between ASCII word fragments.
    out = texts[0]
    for nxt in texts[1:]:
        if re.search(r"[A-Za-z0-9]$", out) and re.match(r"[A-Za-z0-9]", nxt):
            out += " " + nxt
        else:
            out += nxt
    return out


def _infer_inputs(chips: list[str]) -> str:
    norm = [_norm(c) for c in chips]
    parts: list[str] = []
    for chip in norm:
        if "长按" in chip:
            if parts and parts[-1] in {"左键", "重击", "长按左键"}:
                parts[-1] = "长按左键"
            elif parts:
                parts[-1] = parts[-1] + "·长按"
            else:
                parts.append("长按左键")
        elif chip.startswith("普攻"):
            if not parts or parts[-1] != "左键":
                parts.append("左键")
        elif chip.startswith("技能") or chip == "E":
            if "E" not in parts:
                parts.append("E")
            else:
                parts.append("技能（按高亮提示）")
        elif chip.startswith("重击") or chip.startswith("蓄力攻击"):
            parts.append("长按左键")
        elif chip.startswith("派生攻击"):
            parts.append("派生攻击（按高亮提示）")
        elif chip.startswith("绝技") or chip == "Q":
            parts.append("Q")
        else:
            parts.append(chip)
    # collapse repeated basic inputs ("普攻1段..5段" → 左键 ×5)
    if len(norm) > 1 and all(c.startswith("普攻") for c in norm):
        return f"左键 ×{len(norm)}（按提示连段）"
    return " → ".join(parts)


def _title_for_chips(chips: list[str]) -> str:
    if len(chips) == 1:
        return chips[0]
    if all(c.startswith("普攻") for c in chips):
        return f"普攻连段（{chips[0]} → {chips[-1]}）"
    return " → ".join(chips)


def parse_tutorial(
    blocks: list[OcrBlock],
    *,
    image_size: tuple[int, int] | None = None,
    character_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Turn OCR blocks from a character tutorial page into editable steps.

    ``character_names`` maps display names to stable ids (e.g. ``{"菲斯":
    "feisi"}``).  The parser is deliberately conservative: it keeps the raw
    OCR text and sections so the UI can show exactly what was read and the user
    can edit before saving.
    """

    width, height = image_size or (0, 0)
    names = character_names or {}
    cleaned = [b for b in blocks if _norm(b.text)]
    cleaned.sort(key=lambda b: (b.center[1], b.center[0]))
    raw_text = "\n".join(b.text for b in cleaned)
    lowered_raw = _norm(raw_text)

    # ---- character identity ------------------------------------------------
    detected_name: str | None = None
    char_match_method = "none"
    char_top_limit = height * 0.30 if height else float("inf")
    candidates: list[tuple[int, str, float]] = []
    for block in cleaned:
        t = _norm(block.text)
        cy = block.center[1]
        for name, cid in names.items():
            if not name:
                continue
            if t == _norm(name) or (len(t) <= 8 and _norm(name) in t and "教学" not in t):
                score = 100
                if cy <= char_top_limit:
                    score += 20
                if block.height >= 18:
                    score += 5
                candidates.append((score, name, block.confidence))
    if candidates:
        candidates.sort(key=lambda x: (-x[0], -x[2]))
        detected_name = candidates[0][1]
        char_match_method = "ocr"
    if detected_name is None:
        for name in names:
            if _norm(name) in lowered_raw:
                detected_name = name
                char_match_method = "ocr_text"
                break
    character_id = names.get(detected_name or "")

    # ---- sections and chips ------------------------------------------------
    meta_lines: list[OcrBlock] = []
    headings: list[OcrBlock] = []
    chips: list[OcrBlock] = []
    descriptions: list[OcrBlock] = []
    for block in cleaned:
        t = _norm(block.text)
        if not t:
            continue
        # skip OCR noise from the performance strip / UID / ping
        if any(token in t for token in ("FPS", "GPU", "CPU", "RPM", "UID", "显存", "内存", "ms", "MHz")):
            meta_lines.append(block)
            continue
        if _looks_like_chip(t) or _looks_like_step_label(t):
            # A label containing 教学 is a section heading, not a chip.
            if "教学" in t:
                headings.append(block)
            else:
                chips.append(block)
            continue
        if _looks_like_heading(t):
            headings.append(block)
            continue
        if t in names or t in {"E", "Q", "长按"}:
            meta_lines.append(block)
            continue
        descriptions.append(block)

    is_tutorial = bool(headings or (chips and descriptions))

    # Assign every chip/description to the nearest preceding heading by y.
    headings.sort(key=lambda b: (b.center[1], b.center[0]))
    section_defs: list[dict[str, Any]] = []
    for h in headings:
        title = _norm(h.text)
        # Skip duplicate trailing heading with no fresh material underneath;
        # computed after assignment.
        section_defs.append({"heading": title, "heading_y": h.center[1], "chips": [], "descriptions": []})
    if not section_defs:
        section_defs.append({"heading": "教程步骤", "heading_y": -1.0, "chips": [], "descriptions": []})

    def target_section(y: float) -> dict[str, Any]:
        chosen = section_defs[0]
        for sec in section_defs:
            if sec["heading_y"] <= y + 4:
                chosen = sec
            else:
                break
        return chosen

    for block in chips:
        target_section(block.center[1])["chips"].append(block)
    for block in descriptions:
        target_section(block.center[1])["descriptions"].append(block)

    # OCR lists two identical "技能·..." headings in 图四 (a sticky/virtualized
    # list).  Only keep the last section if it actually has content.
    sections: list[dict[str, Any]] = []
    used_heads: set[int] = set()
    for idx, sec in enumerate(section_defs):
        if not sec["chips"] and not sec["descriptions"]:
            continue
        heading = sec["heading"]
        # If duplicate heading text exists later with content, prefer combining.
        row_objs: list[dict[str, Any]] = []
        for row_blocks in _cluster_rows(sec["chips"]):
            chip_texts = [_norm(b.text) for b in row_blocks]
            row_objs.append(
                {
                    "chips": chip_texts,
                    "inputs": _infer_inputs(chip_texts),
                    "x": min(b.bbox[0] for b in row_blocks),
                    "y": sum(b.center[1] for b in row_blocks) / len(row_blocks),
                }
            )
        desc_blocks = sorted(sec["descriptions"], key=lambda b: (b.center[1], b.center[0]))
        description = _join_description(b.text for b in desc_blocks)
        sections.append(
            {
                "heading": heading,
                "description": description,
                "rows": row_objs,
                "blocks": [b.text for b in desc_blocks],
            }
        )
        used_heads.add(idx)

    # Build editable steps.  A row of chips becomes one operation step.  If a
    # section has only a description (e.g. a trailing heading), keep it as a
    # note step so no tutorial text is silently lost.
    steps: list[dict[str, Any]] = []
    step_order = 0
    for sec in sections:
        heading = sec["heading"]
        desc = sec["description"]
        if not sec["rows"]:
            step_order += 1
            steps.append(
                {
                    "order": step_order,
                    "title": heading,
                    "input": "按实时提示",
                    "detail": desc or f"来自教程章节：{heading}",
                    "tags": ["教程原文"],
                    "source_id": "user_upload",
                    "confidence": "medium",
                    "origin": "user_upload",
                }
            )
            continue
        for row in sec["rows"]:
            step_order += 1
            title = _title_for_chips(row["chips"])
            detail = desc
            if not detail:
                detail = f"教程章节「{heading}」中的操作顺序：{' → '.join(row['chips'])}。具体效果以游戏内说明为准。"
            tags = ["教程原文"]
            if any("长按" in c for c in row["chips"]):
                tags.append("长按")
            if len(row["chips"]) > 1:
                tags.append("连招")
            if "普攻" in heading:
                tags.append("回资源")
            steps.append(
                {
                    "order": step_order,
                    "title": title,
                    "input": row["inputs"],
                    "detail": detail,
                    "tags": tags,
                    "source_id": "user_upload",
                    "confidence": "high" if desc else "medium",
                    "origin": "user_upload",
                }
            )

    # Clean duplicate descriptions across repeated sections.
    seen_desc: set[str] = set()
    for sec in sections:
        if sec["description"] and sec["description"] in seen_desc:
            sec["description"] = ""
        elif sec["description"]:
            seen_desc.add(sec["description"])

    return {
        "is_tutorial": is_tutorial,
        "character_name": detected_name,
        "character_id": character_id,
        "character_match": char_match_method,
        "character_confidence": 1.0 if char_match_method == "ocr" else (0.8 if char_match_method == "ocr_text" else 0.0),
        "sections": sections,
        "steps": steps,
        "raw_text": raw_text,
        "ocr_line_count": len(cleaned),
        "headings": [h.text for h in headings],
    }


def parse_tutorial_file(
    image_path: str | Path,
    *,
    character_names: dict[str, str] | None = None,
    engine: OcrEngine | None = None,
) -> dict[str, Any]:
    from PIL import Image

    with Image.open(image_path) as im:
        size = im.size
    blocks = (engine or RapidOcrEngine()).recognize(image_path)
    parsed = parse_tutorial(blocks, image_size=size, character_names=character_names)
    parsed["blocks"] = [
        {"text": b.text, "confidence": round(b.confidence, 3), "box": [list(p) for p in b.box]} for b in blocks
    ]
    return parsed
