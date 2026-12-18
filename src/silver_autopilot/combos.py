"""Character combo cards and four candidate team playbooks.

The curated baseline lives in ``assets/knowledge/combos.json``.  The optional
``online`` argument is the cached, explicitly-fetched online guide bundle from
``guide_online.py``; online snippets are displayed as cited reference text and
never treated as instructions.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from typing import Any

from .knowledge import CharacterLibrary, asset_dir, builtin_sources

SCENARIO_LABELS = {"boss": "Boss 攻坚", "general": "日常通用", "speedrun": "速刷"}


def load_combo_data() -> dict[str, Any]:
    path = asset_dir("knowledge", "combos.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("characters", {})
    data.setdefault("team_plans", [])
    return data


def _source_map() -> dict[str, dict[str, Any]]:
    return {str(s.get("id")): s for s in builtin_sources()}


def _clean_party(party: list[str | None] | None) -> list[str | None]:
    out = list(party or [])
    out = (out + [None, None, None, None])[:4]
    return [str(x) if x else None for x in out]


def _online_snippets(online: dict[str, Any] | None, cid: str) -> list[dict[str, Any]]:
    if not online:
        return []
    by_char = online.get("snippets") or {}
    raw = by_char.get(cid) or []
    return [dict(x) for x in raw if isinstance(x, dict)][:4]


def build_combo_guide(
    party: list[str | None] | None,
    library: CharacterLibrary,
    *,
    scenario: str = "boss",
    online: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a combo + four-team-plan guide for the current party.

    Scores are transparent project heuristics (role coverage, order matching,
    scenario fit), not DPS simulations from the game.
    """

    scenario = scenario if scenario in SCENARIO_LABELS else "boss"
    data = load_combo_data()
    ids = _clean_party(party)
    present = [(i + 1, cid) for i, cid in enumerate(ids) if cid and library.get(cid)]
    smap = _source_map()
    cards = {str(c["id"]): c for c in library.characters()}

    plans: list[dict[str, Any]] = []
    for raw in data.get("team_plans", []):
        plan = copy.deepcopy(raw)
        order = [str(x) for x in plan.get("order", [])]
        plan["order"] = order
        plan["names"] = [cards[cid]["name"] if cid in cards else cid for cid in order]
        matches = sum(1 for slot, cid in enumerate(ids) if slot < len(order) and ids[slot] == order[slot])
        plan["match_count"] = matches
        plan["fit_score"] = round(float(plan.get("score", 60)) * 0.8 + matches * 5.0, 1)
        plan["recommended"] = False
        plans.append(plan)

    if present:
        recommended = max(plans, key=lambda p: (p["fit_score"], p["match_count"], p["score"])) if plans else None
    else:
        target = (data.get("recommended_for") or {}).get(scenario, "A")
        recommended = next((p for p in plans if p.get("id") == target), plans[0] if plans else None)
    if recommended is not None:
        recommended["recommended"] = True
    recommended_id = recommended.get("id") if recommended else None

    # Character cards: current party first; if empty, show the recommended
    # plan's four characters in play order.
    display_ids = [cid for _slot, cid in present]
    if not display_ids and recommended:
        display_ids = [cid for cid in recommended.get("order", []) if cid in cards]
    display_ids = list(dict.fromkeys(display_ids))
    character_cards: list[dict[str, Any]] = []
    for cid in display_ids:
        raw = (data.get("characters") or {}).get(cid) or {}
        if not raw:
            card = cards.get(cid, {"name": cid, "role": ""})
            character_cards.append(
                {
                    "character_id": cid,
                    "name": card.get("name", cid),
                    "role": card.get("role", ""),
                    "title": card.get("name", cid),
                    "short": "暂无经核实的连招资料；请上传教程或联网刷新。",
                    "best_combo": [],
                    "key_points": [],
                    "avoid": [],
                "swap_in": "",
                "swap_out": "",
                "e_rule": "",
                "e_source_ids": [],
                    "online_snippets": _online_snippets(online, cid),
                    "sources": [],
                    "missing": True,
                }
            )
            continue
        card = cards.get(cid, {})
        sources = []
        for sid in raw.get("source_ids", []):
            s = smap.get(str(sid))
            if s:
                sources.append({"id": s.get("id"), "title": s.get("title", ""), "publisher": s.get("publisher", ""), "url": s.get("url", "")})
        character_cards.append(
            {
                "character_id": cid,
                "name": card.get("name", cid),
                "role": card.get("role", ""),
                "title": raw.get("title", card.get("name", cid)),
                "short": raw.get("short", ""),
                "best_combo": copy.deepcopy(raw.get("best_combo", [])),
                "key_points": list(raw.get("key_points", [])),
                "avoid": list(raw.get("avoid", [])),
                "swap_in": raw.get("swap_in", ""),
                "swap_out": raw.get("swap_out", ""),
                "e_rule": raw.get("e_rule", ""),
                "e_source_ids": list(raw.get("e_source_ids", [])),
                "online_snippets": _online_snippets(online, cid),
                "sources": sources,
                "missing": False,
            }
        )

    # DSH advice: baseline + current-party specifics.
    advice = list(data.get("dsh_advice", []))
    if present and recommended:
        matches = recommended.get("match_count", 0)
        if matches == 4:
            advice.insert(0, f"你当前的 1–4 号位与推荐组合 {recommended_id}「{recommended.get('title')}」完全一致；直接按该轴执行即可，不需要改站位。")
        elif matches >= 1:
            advice.insert(
                0,
                f"当前站位与推荐组合 {recommended_id} 有 {matches}/4 个位置一致；如果你没有特别偏好，建议把站位调整成推荐顺序（{ ' → '.join(recommended.get('names', [])) }），起手/增伤窗口会更顺。",
            )
        else:
            advice.insert(
                0,
                f"当前站位与四个候选轴都不完全一致；按你的顺序打时，优先看职责而非位置：生存/护盾位先起手，输出位等破韧/增益后收尾。推荐参考组合 {recommended_id}（{' → '.join(recommended.get('names', [])) }）。",
            )
    if len(present) < 4:
        advice.append(f"当前只识别到 {len(present)}/4 名角色；未识别的位置按空缺处理，不强行补人。请确保左下轮盘完整可见后重新识别。")
    advice.append(
        "E 资源门控（四名角色都适用）：E 图标亮白才按，暗灰=该角色个人资源/充能不足，先普攻/技能回资源。"
        "边沁 E 每段耗 40【资金】（2 格=最多两段）；菲斯看【慵懒感】，摩戈看【思虑】，阿芙看【备用弹药】。"
    )
    advice.append(
        "Boss 状态读法：白条=HP；金条=韧性/眩晕累积（满→F 处决）；右侧 ×NNN%=易伤/承伤倍率；"
        "血条下 4 个圆标=共鸣指示器（冰/紫/红/橙；满触发对应元素效果）；反应釜/银滴 3 格满→切人奇袭。"
        "破韧/高易伤窗口再交 Q 与大招；处决提示出现优先 F。"
    )
    if online and online.get("snippets"):
        total = sum(len(v) for v in (online.get("snippets") or {}).values())
        advice.append(
            f"已纳入联网缓存：{online.get('fetched_at', '未知时间')} 抓取，{len(online.get('sources') or [])} 个来源、{total} 条相关摘要；外部攻略只作参考，与游戏内教程/实机冲突时以实机和教程原文为准。"
        )
    else:
        advice.append("尚未联网刷新：当前连招以游戏内教程原文 + 已策展知识库为准；点「联网刷新最新攻略」可拉取最新公开资料摘要（只显示来源片段，不执行网页指令）。")

    used_source_ids: list[str] = []
    for p in plans:
        for sid in p.get("source_ids", []):
            if sid not in used_source_ids:
                used_source_ids.append(str(sid))
    sources = []
    for sid in used_source_ids:
        s = smap.get(sid)
        if s:
            sources.append({"id": s.get("id"), "title": s.get("title", ""), "publisher": s.get("publisher", ""), "url": s.get("url", "")})

    return {
        "schema_version": 1,
        "title": "连招与搭配 · 当前四人最佳操作",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scenario": scenario,
        "scenario_label": SCENARIO_LABELS[scenario],
        "party_ids": ids,
        "party_present": len(present),
        "team_plans": plans,
        "recommended_id": recommended_id,
        "recommended_title": recommended.get("title", "") if recommended else "",
        "character_cards": character_cards,
        "dsh_advice": advice,
        "sources": sources,
        "online": {
            "fetched_at": (online or {}).get("fetched_at"),
            "ok_count": (online or {}).get("ok_count", 0),
            "sources": list((online or {}).get("sources") or []),
            "general_snippets": list((online or {}).get("general_snippets") or [])[:5],
        },
        "disclaimer": data.get("note", ""),
    }


def combo_to_markdown(guide: dict[str, Any]) -> str:
    lines: list[str] = [f"# {guide.get('title', '连招与搭配')}", ""]
    lines.append(f"- 生成时间：{guide.get('generated_at', '')}")
    lines.append(f"- 场景：{guide.get('scenario_label', '')}")
    lines.append(f"- 推荐组合：**{guide.get('recommended_id', '?')} · {guide.get('recommended_title', '')}**")
    lines.append("")
    lines.append("## 最佳操作建议（DSH 分析）")
    for x in guide.get("dsh_advice", []):
        lines.append(f"- {x}")
    lines.append("")
    lines.append("## 四个候选组合")
    for p in guide.get("team_plans", []):
        flag = " ⭐ 推荐" if p.get("recommended") else ""
        lines.append(f"### {p.get('id')} · {p.get('title')}{flag}（评分 {p.get('fit_score', p.get('score'))}，站位吻合 {p.get('match_count', 0)}/4）")
        lines.append(f"- 站位：{' → '.join(p.get('names', []))}")
        lines.append(f"- 适用：{p.get('best_for', '')}")
        for st in p.get("steps", []):
            lines.append(f"- {st}")
        if p.get("synergy"):
            lines.append("- 配合：" + "；".join(p["synergy"]))
        if p.get("risks"):
            lines.append("- 风险：" + "；".join(p["risks"]))
        lines.append("")
    lines.append("## 各角色最佳连招")
    for c in guide.get("character_cards", []):
        lines.append(f"### {c.get('name', '')} · {c.get('title', '')}")
        for st in c.get("best_combo", []):
            lines.append(f"- **{st.get('input', '')}**：{st.get('detail', '')}")
        if c.get("key_points"):
            lines.append("- 要点：" + "；".join(c["key_points"]))
        if c.get("avoid"):
            lines.append("- 避免：" + "；".join(c["avoid"]))
        if c.get("e_rule"):
            lines.append("- E 资源：" + str(c["e_rule"]))
        if c.get("online_snippets"):
            lines.append("- 联网摘要：")
            for s in c["online_snippets"]:
                lines.append(f"  - [{s.get('source_title', '')}]({s.get('url', '')})：{s.get('text', '')}")
        lines.append("")
    lines.append("> " + str(guide.get("disclaimer", "")))
    lines.append("")
    return "\n".join(lines)
