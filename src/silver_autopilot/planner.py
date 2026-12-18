"""Rule-based team battle-plan generator.

The planner is deterministic and fully offline.  It combines:

* per-character tutorial steps and public-guide playbook notes (bundled JSON);
* the user's optional preference text;
* the scenario (Boss / general / speedrun);
* the latest screenshot-analysis context, when available.

It never invents numeric stats or hidden mechanics.  Unknown characters and
missing tutorial pages produce explicit caveats and a lower confidence score.
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any

from .knowledge import CharacterLibrary, builtin_principles, builtin_sources

PLAN_SCENARIOS: dict[str, str] = {
    "boss": "Boss 攻坚",
    "general": "日常通用",
    "speedrun": "速刷",
}

_SPECIFIC: dict[str, dict[str, Any]] = {
    "feisi": {
        "opening": "普攻 1–4 段起手攒【慵懒感】；不要开场就把 E 交空，给 Boss 大招或全队掉血留出护盾资源。",
        "rotation": [
            "普攻 1–4 段：攒【慵懒感】",
            "E：向后闪避并扔手雷，进入【非饱和努力·射击】",
            "看金圈 + 双箭头 / HOLD：长按左键射击，不按成短点",
            "【小憩时间】满：按实时提示释放压力 → 范围伤害 + 全队护盾",
        ],
        "swap_in": "Boss 高伤害阶段前，或全队血线需要护盾时切入；反应釜就绪时入场奇袭同样有效。",
        "swap_out": "护盾/【小憩时间】释放后让位给输出；保留下一次 E 的资源给危险窗口，不要一次交空。",
        "priority": "团队保险（先起手，危险窗口留资源）",
        "position": "起手护盾位",
    },
    "moge": {
        "opening": "先站场用普攻 4–5 段叠【苦痛】，再 E 持续输出；重击清层前尽量确认接近 10 层，Q 留给全队爆发窗口。",
        "rotation": [
            "普攻 4–5 段：叠【苦痛】，第 3 段可小幅牵引敌人",
            "E【触碰真实】：持续消耗【思虑】，输出并叠【苦痛】",
            "约 10 层【苦痛】：长按左键重击清层，额外伤害并抬全队振幅系数",
            "Q：巨花持续攻击 → 爆炸范围伤害 + 全队【直面真实】",
        ],
        "swap_in": "敌人苦痛层数已叠起、或全队增伤窗口前切入；反应釜就绪时奇袭可补资源。",
        "swap_out": "重击清层或 Q 结束后切走；层数不到 10 时不必抢重击，继续普攻/E 铺垫。",
        "priority": "站场持续输出 / 苦痛铺垫与全队增伤",
        "position": "站场铺垫位",
    },
    "afu": {
        "opening": "用普攻/技能先铺【备用弹药】；等敌人韧性将破或反应釜窗口再打【零号霰弹】和长按派生。",
        "rotation": [
            "普攻 1–3 段 → 派生攻击（长按按提示）",
            "E → 派生攻击（长按）→ 重击（长按）",
            "【备用弹药】满：进【零号霰弹】，消耗全部备用弹药射击并积攒【专属弹药】",
            "消耗【专属弹药】打出“拙稚的一击”",
        ],
        "swap_in": "敌人快破韧 / 反应釜就绪 / 队友增益铺好后入场；E 后要跟住长按提示，不要在派生中切走。",
        "swap_out": "弹药倾泻与长按连段结束后让 4 号位主 C 收尾；她的连段被换人会中断。",
        "priority": "破韧与副 C（等破韧 / 弹药窗口）",
        "position": "破韧副 C 位",
    },
    "bianqin": {
        "opening": "作为主 C 放在 3/4 号位，等破韧或全队增益后进场；起手先普攻补【资金】，不要空按 E。",
        "rotation": [
            "普攻补【资金】（起手资源不足时先补）",
            "E 1 段：消耗 1 格【资金】 → 累积 2 点【流动资产】",
            "E 2 段：资金足够再按 → 继续累积【流动资产】",
            "公开攻略的进阶节奏：长按左键开规则场域/连段 → Q 收尾（需客户端实机确认）",
        ],
        "swap_in": "敌人被破韧/眩晕、全队增伤与反应釜就绪时切入；保证【资金】够打两段 E。",
        "swap_out": "Q / 场域窗口结束后可切回辅助补资源；不要把 E 打空后立刻换走，留下次进场资源。",
        "priority": "主 C 收尾（等破韧、增益与资源到位）",
        "position": "主 C 收尾位",
    },
}

_ARCHETYPE_BY_ROLE = {
    "support": {
        "opening": "用普攻/基础技能先铺资源与增益，把护盾/治疗留给危险窗口。",
        "rotation": ["普攻积攒个人资源", "技能在危险窗口或增益窗口释放", "看实时提示跟连长按/派生动作", "资源交完后换输出位"],
        "swap_in": "队伍需要护盾/回复/增益时切入；反应釜就绪时可入场奇袭。",
        "swap_out": "关键增益或护盾释放后让位给输出。",
        "priority": "团队保险",
    },
    "breaker": {
        "opening": "先用低风险普攻/技能铺垫破韧资源，等敌人韧性将破时打完整连段。",
        "rotation": ["普攻/技能铺垫破韧", "看实时提示跟连招（长按/派生）", "破韧后接处决与队友爆发", "资源打空后换人"],
        "swap_in": "敌人将破韧、或反应釜就绪时切入。",
        "swap_out": "破韧/处决窗口结束后让主输出收尾。",
        "priority": "破韧与窗口制造",
    },
    "dps": {
        "opening": "先用普攻/蓄力铺个人资源，确认队友增益或破韧窗口后再交技能/绝技。",
        "rotation": ["普攻/蓄力回个人资源", "技能按资源与提示释放", "提示连招优先跟住，不打断长按", "窗口结束换人"],
        "swap_in": "破韧、全队增益或反应釜就绪后切入。",
        "swap_out": "关键爆发打完后切回辅助补资源；不要空资源硬按 E。",
        "priority": "主要输出",
    },
}


def _archetype(card: dict[str, Any]) -> str:
    if card.get("id") in _SPECIFIC:
        return {"feisi": "support", "moge": "dps", "afu": "breaker", "bianqin": "dps"}.get(str(card.get("id")), "dps")
    role = str(card.get("role", "")) + str(card.get("role_detail", ""))
    if any(k in role for k in ("生存", "辅助", "治疗", "护盾", "盾")):
        return "support"
    if any(k in role for k in ("破韧", "破势", "控制")):
        return "breaker"
    return "dps"


def _playbook(card: dict[str, Any]) -> dict[str, Any]:
    cid = card.get("id")
    base = _SPECIFIC.get(str(cid))
    if base:
        return base
    return _ARCHETYPE_BY_ROLE[_archetype(card)]


def _clean_notes(text: str) -> str:
    return " ".join((text or "").strip().split())


def _scenario_pack(scenario: str) -> dict[str, Any]:
    if scenario == "speedrun":
        return {
            "opening_tail": "速刷时尽量让蓄力动作与换人重叠，但不要为抢时间跳过真实红黄十字的应对。",
            "loop": [
                "起手用 1 号位快速铺资源/增益，2 号位接反应釜奇袭，3/4 号位在破韧窗口交爆发。",
                "蓄力攻击或长按技能开始后，若反应釜就绪，可在按住中按换人键触发协同战斗（保持原左键按住计时）。",
                "提示串优先：出现金圈 + 双箭头 / HOLD 就长按左键；普通左键高亮再短点；不要为贪普攻错过连招。",
                "预留给 4 号位的收尾资源；全队残血时先保命，不硬抢输出。",
            ],
            "defense_note": "速刷不是无脑贪刀：带横纵亮束+亮核的红/金攻击十字（含顶部/贴边）仍按规则应对；无十字的 Boss 金色霸体/光晕、红色气息不响应。",
        }
    if scenario == "general":
        return {
            "opening_tail": "日常按“谁需要资源/谁有增益”来决定换人，不必严格卡死顺序。",
            "loop": [
                "日常通用：1 号位普攻/技能起手，先铺个人资源与反应釜；有额外高亮提示就先跟提示。",
                "反应釜至少 1 格就绪时，把奇袭切给能衔接当前窗口的角色（不要一见满就无脑切）。",
                "当前角色提示串走完后，等 0.45s 再换下一个可用搭档；低血时优先切到有护盾/回复的队友。",
                "E 消耗个人资源：先普攻或完成的长按/蓄力回资源，再考虑下一次 E。",
            ],
            "defense_note": "只对带横纵亮束+亮核的红/金攻击十字响应（含顶部/贴边金色十字）；无十字的金色霸体/光晕、红色气息与受击火花都不触发防御。",
        }
    return {
        "opening_tail": "Boss 战先把“不误判、不空资源”放在输出前面：1 号位铺资源/护盾，2 号位叠层或副输出，3 号位破韧/爆发，4 号位收尾。",
        "loop": [
            "起手：1 号位普攻/蓄力铺资源，不要开场把 E 全部交空；2 号位接场叠「苦痛」等持续资源。",
            "窗口：敌人被破韧/眩晕或全队增益亮起时，3 号位打破韧/副 C 连段，4 号位主 C 收尾；出现 F 处决提示优先处决。",
            "换人：反应釜就绪就把奇袭切给能衔接窗口的人；蓄力/长按中换人可触发协同战斗（保持按住左键）；谐振槽不随换人转移。",
            "资源：E 消耗血条上方个人资源；普通攻击与完成的蓄力/长按会回资源。提示要求长按时用长按，不要求时再轻点左键。",
            "Boss 防御：带横纵亮束+亮核的红/金攻击十字（含顶部/贴边）→ 黄色短促化解 / 红色 Shift；无十字的金色霸体/光晕、红色气息、受击火花与红 slash 一律忽略。",
        ],
        "defense_note": "金色十字（即使贴顶部/贴边）是真实黄色预警，按短促化解；无十字的金色晶体/光晕（霸体）、红雾、红色受击火花、红 slash 与蓝紫自身特效不触发 Shift 或右键；不确定就不响应。",
    }


def _defense_rules() -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for raw in builtin_principles().get("defense_rules", []):
        rules.append(
            {
                "id": raw.get("id", ""),
                "title": raw.get("title", ""),
                "action": raw.get("action", ""),
                "detail": raw.get("detail", ""),
                "source_ids": list(raw.get("source_ids", [])),
            }
        )
    # Always append an explicit fail-closed line (even if knowledge JSON is
    # replaced by a user).
    if not any("不确定" in r["title"] for r in rules):
        rules.append(
            {
                "id": "uncertain_fail_closed",
                "title": "不确定 / 能量虽高但无十字 → 不触发防御",
                "action": "继续输出；等下一次明确信号",
                "detail": "颜色能量只作遥测。检测不到对称横纵光束与亮核/遮蔽核，或红色覆盖过大时一律不作为攻击预警。",
                "source_ids": ["user_boss_cue_feedback", "bluestacks_combat"],
            }
        )
    return rules


def _prompt_rules() -> list[str]:
    return [
        "长按左键（金圈 + 双箭头 + 左键徽章，或底部 HOLD + 左键）：按住左键（mouse_down(left)），至少保持 0.55s；提示消失即松开，最长 1.2s；绝不 0.055s 短点连打。",
        "普通高亮左键提示：轻点左键跟随；同一提示按签名去重、间隔 ≥0.22s，不盲连点。",
        "右键类提示：一次短按右键约 0.08s 并重新观察；不要当成长按。loop1 复合提示先右键短按一次，再按住左键。",
        "提示期间不插入普通普攻/E/Q/前进/换人；提示串结束约 0.45s 后才考虑切到下一个可用搭档。",
        "长按期间遇真实红/黄攻击十字：先松开左键，再 Shift 或短促右键；失焦/暂停/F9 也立即松开全部输入。",
        "只跟随高亮操作提示；静态键位图例（右侧锁定/化解/闪避、世界抓取/观察）不当作动态提示。",
    ]


def _sources_for(source_ids: list[str]) -> list[dict[str, Any]]:
    by_id = {str(s["id"]): s for s in builtin_sources()}
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for sid in source_ids:
        if sid in seen or sid not in by_id:
            continue
        seen.add(sid)
        s = by_id[sid]
        out.append(
            {
                "id": s.get("id"),
                "title": s.get("title", ""),
                "publisher": s.get("publisher", ""),
                "url": s.get("url", ""),
                "kind": s.get("kind", "guide"),
            }
        )
    return out


def build_plan(
    party: list[str | None],
    library: CharacterLibrary,
    *,
    scenario: str = "boss",
    user_notes: str = "",
    analysis_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scenario = scenario if scenario in PLAN_SCENARIOS else "boss"
    flags = _scenario_pack(scenario)
    notes = _clean_notes(user_notes)
    cards: list[dict[str, Any] | None] = []
    for i in range(4):
        cid = party[i] if i < len(party) else None
        cards.append(library.get(cid) if cid else None)
    present = [(i + 1, c) for i, c in enumerate(cards) if c is not None]
    names = " / ".join(c["name"] for _slot, c in present) if present else "空队伍"
    title = f"{PLAN_SCENARIOS[scenario]} · {names} 作战方案"

    # ---- user preference detection ----------------------------------------
    emphasised: set[str] = set()
    preference_note = ""
    if notes:
        preference_note = f"已纳入你的补充偏好：“{notes[:120]}”。"
        for slot, card in present:
            if card["name"] in notes:
                emphasised.add(str(card["id"]))
        # Heuristic: notes that mention main-carry/priority designate a named
        # role, or the last/4th present character as focus.
        if any(k in notes for k in ("主C", "主c", "核心", "优先", "主打")):
            for slot, card in present:
                if card["name"] in notes or not emphasised:
                    emphasised.add(str(card["id"]))

    # ---- per-slot cards ----------------------------------------------------
    slots: list[dict[str, Any]] = []
    opening: list[dict[str, Any]] = []
    missing_steps: list[str] = []
    all_source_ids: list[str] = ["user_boss_cue_feedback", "bluestacks_combat", "gamesgg_combat", "ludens_combat"]
    for slot, card in enumerate(cards, start=1):
        if card is None:
            slots.append(
                {
                    "slot": slot,
                    "character_id": None,
                    "name": "待补位",
                    "role": "空位",
                    "role_detail": "",
                    "position_label": ["起手位", "铺垫 / 副输出位", "主爆发 / 破韧位", "收尾 / 保险位"][slot - 1],
                    "tagline": "",
                    "resource": "—",
                    "opening": "未选择角色；请先在配队页 1–4 号位放入一名搭档。",
                    "rotation": [],
                    "steps": [],
                    "swap_in": "",
                    "swap_out": "",
                    "priority": "待补位",
                    "tips": [],
                    "missing": ["未配置角色。"],
                }
            )
            opening.append(
                {
                    "order": slot,
                    "slot": slot,
                    "title": f"{slot}号位 · 待补位",
                    "detail": "该位置为空；补上角色后重新生成方案。程序不会修改游戏内配队。",
                }
            )
            continue
        pb = _playbook(card)
        cid = str(card["id"])
        position = str(pb.get("position") or ["起手位", "铺垫 / 副输出位", "主爆发 / 破韧位", "收尾 / 保险位"][slot - 1])
        if cid in emphasised:
            position = "核心输出位（用户指定）" if _archetype(card) != "support" else "核心辅助位（用户指定）"
        opening_text = str(pb.get("opening") or "")
        if cid in emphasised and notes:
            opening_text += "（按你的补充，优先保证 TA 的资源与出手窗口。）"
        rotation = list(pb.get("rotation") or [])
        if not rotation:
            rotation = [str(s.get("title", "")) for s in card.get("steps", [])[:4] if s.get("title")]
        missing = list(card.get("missing") or [])
        if not card.get("steps"):
            missing_steps.append(str(card.get("name")))
        for sid in card.get("source_ids", []):
            if sid not in all_source_ids:
                all_source_ids.append(str(sid))
        steps = copy.deepcopy(card.get("steps") or [])
        slots.append(
            {
                "slot": slot,
                "character_id": cid,
                "name": card.get("name", "?"),
                "role": card.get("role", ""),
                "role_detail": card.get("role_detail", ""),
                "position_label": position,
                "tagline": card.get("tagline", ""),
                "resource": card.get("resource", "—"),
                "opening": opening_text,
                "rotation": rotation,
                "steps": steps,
                "swap_in": str(pb.get("swap_in") or ""),
                "swap_out": str(pb.get("swap_out") or ""),
                "priority": str(pb.get("priority") or ""),
                "tips": list(card.get("tips") or []),
                "missing": missing,
            }
        )
        opening.append(
            {
                "order": slot,
                "slot": slot,
                "title": f"{slot}号位 · {card['name']}（{position}）",
                "detail": opening_text,
            }
        )

    if present and scenario in ("boss", "general", "speedrun"):
        opening.append(
            {
                "order": len(opening) + 1,
                "slot": None,
                "title": "每轮先看预警与提示",
                "detail": flags["opening_tail"],
            }
        )

    # ---- synergy ------------------------------------------------------------
    synergy: list[str] = []
    roles = [str(c.get("role", "")) for _s, c in present]
    if present:
        support_n = sum(1 for r in roles if any(k in r for k in ("生存", "辅助", "治疗")))
        breaker_n = sum(1 for r in roles if "破韧" in r)
        dps_n = len(present) - support_n - breaker_n
        synergy.append(
            f"职责配置：{len(present)} 名已配置（生存/辅助 {support_n}、破韧 {breaker_n}、其他输出/共鸣 {max(0, dps_n)}）；按“起手生存/辅助 → 铺垫 → 破韧/副 C → 主 C 收尾”的次序最稳。"
        )
        known_ids = {str(c["id"]) for _s, c in present}
        if known_ids == {"feisi", "moge", "afu", "bianqin"}:
            synergy.append(
                "当前四人（菲斯/摩戈/阿芙/边沁）是重力/腐化/燃烧/凝结四属性混编，不是官方同属性最优队；优点是护盾、持续、破韧与共鸣主 C 职责齐全，缺点是吃不到同属性集中增益。先按现有配队把职责打顺，不必为了“凑队”强行改配队（程序也不会改）。"
            )
            synergy.append(
                "推荐轴：1 号位菲斯先铺【慵懒感】并留 E/小憩时间护盾 → 2 号位摩戈站场叠【苦痛】→ 3 号位阿芙在破韧/反应釜窗口打零号霰弹与长按派生 → 4 号位边沁在敌人破韧/全队增益后打 E 两段与收尾爆发。"
            )
            synergy.append(
                "摩戈的 Q【直面真实】与菲斯护盾都服务全队：菲斯盾留给 Boss 高伤害窗口，摩戈 Q 覆盖 3/4 号位的爆发；阿芙负责先把敌人打晕/破韧，再让边沁收尾。"
            )
        elif any("破韧" in r for r in roles) and any(_archetype(c) == "dps" for _s, c in present):
            synergy.append("队内同时有破韧位与输出位：让破韧位先制造眩晕/易伤窗口，再由输出位交 E/Q；处决提示出现时先处决。")
        if support_n and dps_n:
            synergy.append("有生存/辅助位时，把护盾/回复留在 Boss 高伤害阶段，不要开场全部交掉；辅助位也可在反应釜就绪时入场打奇袭。")
    synergy.append("反应釜/入场资源（Silverdrip）：造成伤害、成功化解和处决会充能，最多储 3 格；至少 1 格就绪时换人触发入场奇袭。不要一见满就无脑切，切给能接当前窗口的角色。")
    synergy.append("协同战斗：先用蓄力攻击或蓄力/长按技能，再在按住中换人；退场角色留场完成动作，新角色同时入场。先换人再蓄力不会触发。")
    synergy.append("谐振槽是个人资源：换人不会把进度转给下一名角色；接近满槽的角色可多留场触发属性效果，别把它和反应釜混为一谈。")
    synergy.append("角色身份按左下角头像识别（顶=1、左=2、下=3、右=4），不是按站位写死；把某人从 1 号位换到 4 号位时，他的操作卡仍跟着角色本人。")

    # ---- caveats ------------------------------------------------------------
    caveats: list[str] = []
    if preference_note:
        caveats.append(preference_note + " 若与公开攻略/自动策略冲突，以你的实机判断优先；可在补充偏好中写得更具体。")
    if missing_steps:
        caveats.append("以下角色还没有操作步骤，请上传对应教程截图：" + "、".join(missing_steps) + "。")
    for slot, card in present:
        for miss in (card.get("missing") or [])[:2]:
            caveats.append(f"{card['name']}：{miss}")
    caveats.append("2026-12-16 实机复核：顶部/贴边的金色十字是真实黄色攻击预警（图 2/3 本身已有 65 伤害与掉血），不应按霸体忽略；无十字的金色晶体/光晕（霸体）、红色气息、受击红闪与红 slash 才不触发防御。Boss 换成其他布局时请继续上传截图校验。")
    caveats.append("程序目前不直接读取个人资源条、苦痛层数、反应釜 I/II/III 格数或隐藏冷却；E 的“回能 4 次短攻击”是输入侧近似，不是读取真实能量。")
    caveats.append("蓝色强攻提示没有可靠实机样本：当前只记录，不自动响应；需要打断时请手动处理或等后续标定。")
    caveats.append("阿芙绝技/奇袭的弹药数量、边沁 0 命 E 两段的总资产、蓝光颜色等公开资料存在版本冲突；方案只采用与当前客户端教程一致的机制，未确认处按提示操作。")
    caveats.append("本方案是输入侧与队伍层面的建议，不保证胜负；自动战斗仅使用通用控制，角色专属连招主要依赖实时高亮提示跟随。")
    ctx = analysis_context or {}
    if ctx:
        tele = ctx.get("telegraph") or {}
        if tele.get("observation") in ("boss_yellow_armor", "red_aura", "yellow_haze"):
            caveats.append(
                f"最近一次图片分析显示「{tele.get('label', '霸体/气息')}」——按已抑制处理，不触发右键/Shift；该样本只用于校准，不等于当前战斗的预警状态。"
            )
        if ctx.get("prompt_label"):
            caveats.append(f"最近一次图片分析识别到操作提示：{ctx['prompt_label']}；以实时提示为准。")
    if len(present) < 4:
        caveats.append(f"当前只配置了 {len(present)}/4 名角色；空位不会由程序自动补人或修改游戏配队。")

    # ---- confidence ---------------------------------------------------------
    score = 0.52 + 0.09 * len(present) - 0.06 * len(missing_steps)
    if all(c.get("steps") for _s, c in present):
        score += 0.04
    if scenario == "boss":
        score -= 0.02  # boss mechanics still less validated than training battles
    score = max(0.2, min(0.92, round(score, 2)))
    level = "high" if score >= 0.78 else ("medium" if score >= 0.55 else "low")
    label = {"high": "高", "medium": "中", "low": "低"}[level]
    confidence = {"level": level, "label": label, "score": score, "reasons": [
        f"{len(present)}/4 名角色已配置，{4 - len(missing_steps)} 名已有教程步骤" if present else "未配置角色",
        "Boss 实机样本仅覆盖有限 Boss/阶段，未验证所有关卡" if scenario == "boss" else "通用/速刷规则来自公开攻略与已有训练场样本",
    ]}

    summary = (
        f"按当前 {len(present)} 人配置，从 1 号位起手铺资源/增益，依次进入铺垫、破韧或副输出、收尾主 C；"
        f"出现带亮束+亮核的红/金攻击十字才响应（含顶部/贴边金色十字），无十字的金色霸体/光晕与红色气息不触发防御；长按/短按/右键提示按实时画面跟随。"
    )
    if emphasised and present:
        names_e = "、".join(c["name"] for _s, c in present if str(c["id"]) in emphasised)
        summary += f" 已按你的补充偏好优先照顾：{names_e}。"

    character_sources = {str(c["id"]): list(c.get("source_ids") or []) for _s, c in present}
    sources = _sources_for(all_source_ids)
    return {
        "schema_version": 1,
        "title": title,
        "scenario": scenario,
        "scenario_label": PLAN_SCENARIOS[scenario],
        "summary": summary,
        "confidence": confidence,
        "slots": slots,
        "opening": opening,
        "loop": list(flags["loop"]),
        "defense": _defense_rules(),
        "prompt_rules": _prompt_rules(),
        "synergy": synergy,
        "caveats": caveats,
        "sources": sources,
        "character_sources": character_sources,
        "user_notes": notes,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def plan_to_markdown(plan: dict[str, Any]) -> str:
    """Export a saved plan as a readable Markdown document."""

    lines: list[str] = []
    lines.append(f"# {plan.get('title', '白银战术台 · 作战方案')}")
    lines.append("")
    lines.append(f"- 场景：{plan.get('scenario_label', plan.get('scenario', ''))}")
    conf = plan.get("confidence") or {}
    if isinstance(conf, dict):
        lines.append(f"- 综合置信：{conf.get('label', '?')}（{conf.get('score', '?')}）")
    else:
        lines.append(f"- 综合置信：{conf}")
    lines.append(f"- 生成时间：{plan.get('generated_at', '')}")
    lines.append("")
    lines.append(str(plan.get("summary", "")))
    lines.append("")
    lines.append("## 一、起手顺序")
    for item in plan.get("opening", []):
        lines.append(f"{item.get('order', '?')}. **{item.get('title', '')}**：{item.get('detail', '')}")
    lines.append("")
    lines.append("## 二、按位置作战卡（角色身份随头像走）")
    for slot in plan.get("slots", []):
        lines.append(f"### {slot.get('slot', '?')} 号位 · {slot.get('name', '?')}（{slot.get('position_label', '')} / {slot.get('role', '')}）")
        if slot.get("character_id") is None:
            lines.append("- 待补位。")
            continue
        lines.append(f"- 资源：{slot.get('resource', '—')}")
        if slot.get("opening"):
            lines.append(f"- 起手：{slot.get('opening')}")
        if slot.get("steps"):
            lines.append("- 操作步骤：")
            for st in slot["steps"]:
                lines.append(f"  - **{st.get('title', '')}** [{st.get('input', '')}]：{st.get('detail', '')}")
        if slot.get("rotation"):
            lines.append("- 实战节奏：")
            for item in slot["rotation"]:
                lines.append(f"  - {item}")
        if slot.get("swap_in"):
            lines.append(f"- 切入：{slot.get('swap_in')}")
        if slot.get("swap_out"):
            lines.append(f"- 切出：{slot.get('swap_out')}")
        if slot.get("priority"):
            lines.append(f"- 优先级：{slot.get('priority')}")
        if slot.get("missing"):
            lines.append("- 待补全：" + "；".join(str(x) for x in slot["missing"]))
        lines.append("")
    lines.append("## 三、核心循环")
    for x in plan.get("loop", []):
        lines.append(f"- {x}")
    lines.append("")
    lines.append("## 四、预警与防御规则")
    for d in plan.get("defense", []):
        if isinstance(d, dict):
            lines.append(f"- **{d.get('title', '')}** → {d.get('action', '')}：{d.get('detail', '')}")
        else:
            lines.append(f"- {d}")
    lines.append("")
    lines.append("## 五、实时操作提示规则")
    for x in plan.get("prompt_rules", []):
        lines.append(f"- {x}")
    lines.append("")
    lines.append("## 六、队伍协同")
    for x in plan.get("synergy", []):
        lines.append(f"- {x}")
    lines.append("")
    lines.append("## 七、不确定项与边界")
    for x in plan.get("caveats", []):
        lines.append(f"- {x}")
    lines.append("")
    lines.append("## 八、来源")
    for s in plan.get("sources", []):
        url = s.get("url") or "(本地教程 / 用户提供)"
        lines.append(f"- {s.get('title', '')} · {s.get('publisher', '')} — {url}")
    lines.append("")
    return "\n".join(lines)
