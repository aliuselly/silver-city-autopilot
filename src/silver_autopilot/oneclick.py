"""Pure decision helpers for the P2 one-click home flow.

Kept free of Qt so the confidence gate, party validation and plan generation
can be unit-tested without showing a window or reading the game.
"""

from __future__ import annotations

from typing import Any

# A slot with an accepted template still needs an explicit user confirmation
# when its confidence is below this value.  The 20:25 live hub screenshot gave
# 93% / 59% / 54% / 35% for the four correct portraits, so 50% asks the user
# to confirm the low-confidence slot instead of silently trusting it.
CONFIDENCE_CONFIRM_MIN = 0.50


def confidence_percent(value: Any) -> int:
    try:
        return int(round(float(value) * 100))
    except (TypeError, ValueError):
        return 0


def slot_gate_reason(slot: dict[str, Any]) -> str:
    """Return a human gate reason for one recognition slot, or '' if safe."""
    if not slot.get("accepted") or not slot.get("character_id"):
        return "未通过识别门槛（可能是未收录的新角色）"
    try:
        conf = float(slot.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    if conf < CONFIDENCE_CONFIRM_MIN:
        return f"低置信 {confidence_percent(conf)}%（低于 {int(CONFIDENCE_CONFIRM_MIN * 100)}%）"
    return ""


def gate_reasons(recognition: dict[str, Any] | None) -> dict[int, str]:
    """Map slot -> reason for every slot that requires explicit confirmation."""
    if not recognition or not recognition.get("available"):
        return {i: "未找到左下角搭档轮盘" for i in (1, 2, 3, 4)}
    reasons: dict[int, str] = {}
    for slot in recognition.get("slots", []):
        idx = int(slot.get("slot") or 0)
        reason = slot_gate_reason(slot)
        if reason:
            reasons[idx] = reason
    return reasons


def needs_confirmation(recognition: dict[str, Any] | None) -> bool:
    """True when the one-click flow must stop and ask before proceeding."""
    if not recognition or not recognition.get("available"):
        return True
    slot_rows = recognition.get("slots") or []
    if len(slot_rows) < 4:
        return True
    if int(recognition.get("accepted_count", 0)) < 4:
        return True
    return bool(gate_reasons(recognition))


def suggested_ids(recognition: dict[str, Any] | None) -> list[str | None]:
    """Only accepted recognitions become suggestions; no guessing by slot."""
    ids: list[str | None] = [None, None, None, None]
    if not recognition or not recognition.get("available"):
        return ids
    for slot in recognition.get("slots", []):
        idx = int(slot.get("slot") or 0)
        if 1 <= idx <= 4 and slot.get("accepted") and slot.get("character_id"):
            ids[idx - 1] = str(slot["character_id"])
    return ids


def validate_party_ids(ids: list[str | None], library: Any) -> list[str]:
    """Return blocking errors for a manually confirmed four-slot party."""
    errors: list[str] = []
    if len(ids) != 4:
        return ["队伍必须是 4 个位置"]
    known = [cid for cid in ids if cid]
    if not known:
        errors.append("至少选择 1 名已收录角色；全部未知无法生成有效方案")
    seen: set[str] = set()
    for idx, cid in enumerate(ids, 1):
        if not cid:
            continue
        if library.get(cid) is None:
            errors.append(f"{idx} 号位角色不在角色库：{cid}")
        if cid in seen:
            errors.append(f"{idx} 号位与前面重复选择了同一角色")
        seen.add(cid)
    return errors


def build_plan_for_party(
    ids: list[str | None],
    library: Any,
    *,
    scenario: str = "boss",
    notes: str = "",
    analysis_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a planner plan for the confirmed party; raises on invalid party."""
    errors = validate_party_ids(ids, library)
    if errors:
        raise ValueError("；".join(errors))
    from . import planner as planner_engine

    return planner_engine.build_plan(
        ids,
        library,
        scenario=scenario,
        user_notes=notes,
        analysis_context=analysis_context,
    )
