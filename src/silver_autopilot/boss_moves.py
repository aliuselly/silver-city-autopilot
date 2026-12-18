"""Human-readable Boss move breakdown + WASD dodge direction selection."""

from __future__ import annotations

from typing import Any

from .telegraph import TelegraphResult

MOVE_INFO: dict[str, dict[str, Any]] = {
    "attack_yellow": {
        "name": "金色攻击十字（大范围斩 / 跳砸）",
        "tag": "YELLOW",
        "action": "短促右键化解（约 0.10s，一次）",
        "short_action": "右键短促化解",
        "detail": "带横纵亮束+亮核的金色十字；顶部/贴边也算。若正在长按提示先松手；不要连按、不要长按右键。",
        "tone": "yellow",
        "confidence": "high",
    },
    "attack_red": {
        "name": "红色攻击十字（不可化解）",
        "tag": "RED",
        "action": "WASD 侧向 + Shift 闪避",
        "short_action": "WASD+Shift 闪避",
        "detail": "红色十字是红闪；不要右键硬接。按 Boss→玩家方向选择垂直/远离方向移动并 Shift；4 秒最多 2 次。",
        "tone": "red",
        "confidence": "high",
    },
    "attack_blue": {
        "name": "蓝色强攻提示（白—淡紫光环）",
        "tag": "BLUE",
        "action": "用更强力攻击打断（未标定，仅记录）",
        "short_action": "强攻打断（未标定）",
        "detail": "官方只要求更强力攻击，未指定固定键；当前不自动响应。",
        "tone": "blue",
        "confidence": "low",
    },
    "boss_yellow_armor": {
        "name": "金色晶体 / 金色光晕（无攻击十字）",
        "tag": "STATE",
        "action": "不防御，继续输出",
        "short_action": "不按防御",
        "detail": "这是霸体/阶段 VFX，不是可化解攻击；看到的是金体或顶部金带，没有横纵亮束+亮核。",
        "tone": "gold",
        "confidence": "medium",
    },
    "red_aura": {
        "name": "红雾 / 受击红闪 / 红橙演出（无十字）",
        "tag": "STATE",
        "action": "不按防御；等明确红闪再 Shift",
        "short_action": "不按防御",
        "detail": "红色气息与受击反馈不是红闪预警；秒按 Shift 会浪费体力。红 slash 是命中/攻击 VFX，不是前摇证据。",
        "tone": "red",
        "confidence": "medium",
    },
    "yellow_haze": {
        "name": "金色氛围 / 光晕（无十字）",
        "tag": "STATE",
        "action": "不按防御，继续输出",
        "short_action": "不按防御",
        "detail": "暖金色环境光/光晕但没有攻击十字结构，不触发右键。",
        "tone": "gold",
        "confidence": "medium",
    },
    "none": {
        "name": "未检测到攻击预警",
        "tag": "—",
        "action": "正常输出 / 看提示",
        "short_action": "—",
        "detail": "继续普攻/E/Q 或跟随高亮提示；等待下一个明确信号。",
        "tone": "muted",
        "confidence": "low",
    },
}


def move_name(observation: str) -> str:
    return str((MOVE_INFO.get(observation) or MOVE_INFO["none"]).get("name", observation))


def choose_dodge_move(center: list[float] | tuple[float, float] | None) -> dict[str, Any]:
    """Pick a WASD direction for the red-flash Shift dodge.

    This is a geometric heuristic, not a claim about hidden hitbox shapes:
    estimate Boss position from the cross centre, approximate the player at
    screen lower-centre, and move **perpendicular and away** from the
    Boss→player line (horizontal attack line => vertical S/W; vertical line =>
    A/D).  If no centre is known, fall back to S (back-step) so the dodge is
    never purely stationary.
    """

    if not center or len(center) < 2:
        return {
            "key": "S",
            "label": "S（后撤）",
            "reason": "无十字中心位置，默认后撤步 + Shift；避免原地硬吃。",
            "confidence": "low",
            "boss_center": None,
        }
    bx, by = float(center[0]), float(center[1])
    # Screen lower-centre is a practical proxy for the player's position in
    # third-person lock-on combat; the health bar sits below the character.
    px, py = 0.5, 0.64
    dx, dy = px - bx, py - by
    if abs(dx) >= abs(dy):
        # Boss mostly to the left/right: attack line is largely horizontal,
        # so leave it vertically. Prefer moving away from the boss.
        key = "S" if dy >= 0 else "W"
        label = "S（后撤/纵向）" if key == "S" else "W（前压/纵向）"
        reason = f"Boss 偏{'左' if dx > 0 else '右'}（{bx:.2f},{by:.2f}），横向距离为主 → 沿垂直方向离开攻击线。"
    else:
        # Boss mostly above/below: leave the vertical line sideways, away from
        # the boss's x.
        key = "D" if dx >= 0 else "A"
        label = "D（右移）" if key == "D" else "A（左移）"
        reason = f"Boss 偏{'上' if dy > 0 else '下'}（{bx:.2f},{by:.2f}），纵向距离为主 → 沿水平方向侧移离开攻击线。"
    return {"key": key, "label": label, "reason": reason, "confidence": "medium", "boss_center": [bx, by]}


def describe_observation(
    observation: str,
    *,
    center: list[float] | tuple[float, float] | None = None,
    confidence: float | None = None,
    cue: str | None = None,
) -> dict[str, Any]:
    info = dict(MOVE_INFO.get(observation) or MOVE_INFO["none"])
    info["observation"] = observation
    info["center"] = list(center) if center else None
    info["confidence"] = confidence if confidence not in (None, 0) else info.get("confidence", "low")
    if observation == "attack_red":
        info["dodge"] = choose_dodge_move(center)
        info["action"] = f"{info['dodge']['label']} + Shift 闪避"
        info["short_action"] = f"{info['dodge']['key']}+Shift"
    return info


def describe_telegraph(result: TelegraphResult) -> dict[str, Any]:
    return describe_observation(
        result.observation,
        center=list(result.center) if result.center else None,
        confidence=result.confidence,
        cue=result.cue,
    )
