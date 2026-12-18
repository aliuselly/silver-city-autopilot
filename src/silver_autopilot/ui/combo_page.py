"""Combo Lab: one-click current-party identification, online guide refresh,
four candidate team playbooks and per-character combos."""

from __future__ import annotations

import traceback
import time
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ..capture import ScreenCapture
from ..combos import build_combo_guide, combo_to_markdown
from ..guide_online import fetch_online_guides, load_online_cache
from ..win32_input import find_window_by_title, focus_window, foreground_window
from . import theme as T
from .pages import ToastBar, _btn, _bullets, _clear_layout, _label
from .widgets import Card, HLine, InfoBanner, PageHeader, Pill, PortraitBadge, SectionTitle


class _OnlineWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, paths, parent=None) -> None:
        super().__init__(parent)
        self._paths = paths

    def run(self) -> None:  # noqa: D401
        try:
            self.succeeded.emit(fetch_online_guides(self._paths))
        except Exception as exc:  # pragma: no cover - network edge
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def _soft_card(margins=(14, 12, 14, 12), spacing=6) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("CardSoft")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return frame, lay


class ComboPage(QWidget):
    def __init__(self, host) -> None:
        super().__init__()
        self.host = host
        self.online: dict[str, Any] | None = load_online_cache(self.host.paths)
        self.ident_result: dict[str, Any] | None = None
        self.guide: dict[str, Any] | None = None
        self._worker: _OnlineWorker | None = None
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(14)
        top = QHBoxLayout()
        top.addWidget(
            PageHeader(
                "COMBO LAB · 连招与搭配",
                "把四个人的招式，排成一套节奏。",
                "一键识别当前队伍 → 联网拉取最新公开攻略摘要 → 每个角色的最佳连招 → 四个候选团队轴，最后给出当前四人最推荐的操作方式。外部攻略仅作参考，冲突时以游戏内教程与实机为准。",
            ),
            1,
        )
        top.addWidget(Pill("按轮盘头像 · 不按站位猜", "gold"), 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(top)

        act = Card(margins=(20, 14, 20, 14), spacing=10)
        row = QHBoxLayout()
        row.setSpacing(9)
        self.identify_btn = _btn("一键识别并适配当前队伍（左下轮盘）", object_name="Primary", icon="users", icon_color="#15120D")
        self.identify_btn.clicked.connect(self.identify_current_party)
        row.addWidget(self.identify_btn)
        self.online_btn = _btn("联网刷新最新攻略", object_name="Ghost", icon="book")
        self.online_btn.clicked.connect(self.refresh_online)
        row.addWidget(self.online_btn)
        self.export_btn = _btn("导出连招攻略", object_name="Ghost")
        self.export_btn.clicked.connect(self.export_markdown)
        row.addWidget(self.export_btn)
        row.addStretch(1)
        self.online_pill = Pill("尚未联网", "muted")
        row.addWidget(self.online_pill)
        act.body.addLayout(row)
        self.action_hint = _label(
            "识别按钮会短暂隐藏本窗口（约 1–2 秒）让游戏露出、只截左下角轮盘后自动恢复；按钮不会发送任何键鼠。联网按钮才会访问白名单公开攻略页，不登录、不发送账号信息。",
            wrap=True,
        )
        self.action_hint.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        act.body.addWidget(self.action_hint)
        self.toast = ToastBar("", "muted")
        act.body.addWidget(self.toast)
        root.addWidget(act)

        self.dynamic = QVBoxLayout()
        self.dynamic.setSpacing(14)
        root.addLayout(self.dynamic, 1)
        self._rebuild()

    def refresh(self) -> None:
        self.online = load_online_cache(self.host.paths) or self.online
        self._rebuild()

    def _scenario(self) -> str:
        s = str(self.host.store.state.get("scenario", "boss"))
        return s if s in ("boss", "general", "speedrun") else "boss"

    def _rebuild(self) -> None:
        _clear_layout(self.dynamic)
        try:
            self.guide = build_combo_guide(
                self.host.store.party_ids(),
                self.host.library,
                scenario=self._scenario(),
                online=self.online,
            )
        except Exception:
            traceback.print_exc()
            self.dynamic.addWidget(InfoBanner("连招资料加载失败；请查看程序日志。", tone="red"))
            return
        g = self.guide
        if self.online and self.online.get("fetched_at"):
            self.online_pill.set_pill(f"已联网缓存 · {str(self.online['fetched_at'])[:16]}", "green")
        else:
            self.online_pill.set_pill("尚未联网 · 使用内置资料", "muted")

        # Identification result -------------------------------------------------
        if self.ident_result is not None:
            res = self.ident_result
            if res.get("available"):
                bits = []
                for s in res.get("slots", []):
                    slot = s.get("slot")
                    name = s.get("name") or "未识别"
                    conf = int(round(float(s.get("confidence") or 0) * 100))
                    bits.append(f"{slot}号位 {name}{'' if s.get('accepted') else '（未通过）'} {conf}%")
                tone = "green" if res.get("accepted_count", 0) == 4 else "yellow"
                self.dynamic.addWidget(InfoBanner(f"当前队伍识别（顶=1 / 左=2 / 下=3 / 右=4）：{' · '.join(bits)}。{res.get('message', '')}", tone=tone, icon="users"))
            else:
                self.dynamic.addWidget(InfoBanner(str(res.get("message", "未识别到轮盘")), tone="red", icon="users"))

        # DSH advice --------------------------------------------------------------
        self.dynamic.addWidget(SectionTitle("DSH 分析 · 当前组合怎样打最完美", "基于角色职责、资源与窗口的确定性建议；评分是启发式，不是游戏 DPS 模拟"))
        advice_card = Card(margins=(18, 12, 18, 12), spacing=6)
        advice_card.add_layout(_bullets(g.get("dsh_advice", [])))
        self.dynamic.addWidget(advice_card)

        # Current lineup ----------------------------------------------------------
        self.dynamic.addWidget(SectionTitle("当前四人", "身份来自左下轮盘；未识别位置显示为空，不会按站位硬猜"))
        line = QHBoxLayout()
        line.setSpacing(10)
        party_ids = g.get("party_ids") or [None, None, None, None]
        cards = {str(c["id"]): c for c in self.host.library.characters()}
        for slot in range(1, 5):
            cid = party_ids[slot - 1] if slot - 1 < len(party_ids) else None
            card, lay = _soft_card((12, 10, 12, 10), 4)
            head = QHBoxLayout()
            head.setSpacing(8)
            badge = PortraitBadge(slot=slot, size=46)
            badge.set_character(cards.get(cid or "") if cid else None)
            head.addWidget(badge)
            col = QVBoxLayout()
            col.setSpacing(1)
            col.addWidget(_label(f"{slot} 号位 · {cards.get(cid or '', {}).get('name', '待识别')}", wrap=True))
            rr = _label(cards.get(cid or "", {}).get("role", "—"), wrap=True)
            rr.setStyleSheet(f"color: {T.GOLD}; font-size: 10px;")
            col.addWidget(rr)
            head.addLayout(col, 1)
            lay.addLayout(head)
            pname = next((p.get("name") for p in (self.ident_result or {}).get("party", []) if p.get("slot") == slot), None)
            if pname:
                sub = _label(f"识别置信 {int(round(float(next((p.get('confidence', 0) for p in (self.ident_result or {}).get('party', []) if p.get('slot') == slot), 0)) * 100))}%", wrap=True)
                sub.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
                lay.addWidget(sub)
            line.addWidget(card, 1)
        self.dynamic.addLayout(line)

        # Four candidate team plans ----------------------------------------------
        self.dynamic.addWidget(
            SectionTitle(
                "四个候选组合 · 哪套最适合你现在",
                "评分 = 组合基础分 × 0.8 + 当前 1–4 号位吻合数 × 5（满分约 100）；推荐轴用金色标记",
            )
        )
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        for i, plan in enumerate(g.get("team_plans", [])):
            card, lay = _soft_card((16, 12, 16, 12), 5)
            head = QHBoxLayout()
            head.setSpacing(8)
            title = _label(f"{plan.get('id')} · {plan.get('title', '')}", wrap=True)
            title.setStyleSheet(f"color: {T.TEXT}; font-size: 14px; font-weight: 600;")
            head.addWidget(title, 1)
            if plan.get("recommended"):
                head.addWidget(Pill("推荐", "gold"), 0, Qt.AlignmentFlag.AlignTop)
            head.addWidget(Pill(f"{plan.get('fit_score', plan.get('score', 0))}", "muted"), 0, Qt.AlignmentFlag.AlignTop)
            lay.addLayout(head)
            order = _label(" → ".join([f"{j+1} {n}" for j, n in enumerate(plan.get("names", []))]), wrap=True)
            order.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 12px; font-weight: 600;")
            lay.addWidget(order)
            meta = _label(f"匹配 {plan.get('match_count', 0)}/4 个位置 · 适用：{plan.get('best_for', '')}", wrap=True)
            meta.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px;")
            lay.addWidget(meta)
            lay.addLayout(_bullets(plan.get("steps", []), size=11))
            if plan.get("synergy"):
                s = _label("配合：" + "；".join(plan["synergy"]), wrap=True)
                s.setStyleSheet(f"color: {T.GREEN}; font-size: 11px;")
                lay.addWidget(s)
            if plan.get("risks"):
                r = _label("风险：" + "；".join(plan["risks"]), wrap=True)
                r.setStyleSheet(f"color: #E6B07A; font-size: 11px;")
                lay.addWidget(r)
            grid.addWidget(card, i // 2, i % 2)
            card.setSizePolicy(card.sizePolicy().horizontalPolicy(), card.sizePolicy().verticalPolicy())
        self.dynamic.addLayout(grid)

        # Character combos ---------------------------------------------------------
        self.dynamic.addWidget(SectionTitle("各角色最佳连招", "优先游戏内教程原文 + 经核实公开资料；写清输入、资源与避免事项"))
        cgrid = QGridLayout()
        cgrid.setHorizontalSpacing(12)
        cgrid.setVerticalSpacing(12)
        for i, ch in enumerate(g.get("character_cards", [])):
            card, lay = _soft_card((16, 12, 16, 12), 5)
            head = QHBoxLayout()
            head.setSpacing(9)
            badge = PortraitBadge(size=40)
            badge.set_character(cards.get(ch.get("character_id", "")))
            head.addWidget(badge)
            col = QVBoxLayout()
            col.setSpacing(1)
            t = _label(f"{ch.get('name', '')} · {ch.get('title', '')}", wrap=True)
            t.setStyleSheet(f"color: {T.TEXT}; font-size: 14px; font-weight: 600;")
            col.addWidget(t)
            sub = _label(f"{ch.get('role', '')} · {ch.get('short', '')}", wrap=True)
            sub.setStyleSheet(f"color: {T.GOLD}; font-size: 10px;")
            col.addWidget(sub)
            head.addLayout(col, 1)
            lay.addLayout(head)
            combo_items = [f"{c.get('input', '')}：{c.get('detail', '')}" for c in ch.get("best_combo", [])]
            if combo_items:
                lay.addLayout(_bullets(combo_items, size=11))
            if ch.get("e_rule"):
                er = _label("E 资源门控：" + str(ch["e_rule"]), wrap=True)
                er.setStyleSheet(f"color: {T.BLUE}; font-size: 11px;")
                lay.addWidget(er)
            if ch.get("key_points"):
                kp = _label("要点：" + "；".join(ch["key_points"]), wrap=True)
                kp.setStyleSheet(f"color: {T.GREEN}; font-size: 11px;")
                lay.addWidget(kp)
            if ch.get("avoid"):
                av = _label("避免：" + "；".join(ch["avoid"]), wrap=True)
                av.setStyleSheet(f"color: #E6B07A; font-size: 11px;")
                lay.addWidget(av)
            if ch.get("online_snippets"):
                onl = _label("联网摘要（参考）：", wrap=True)
                onl.setStyleSheet(f"color: {T.BLUE}; font-size: 11px; font-weight: 600;")
                lay.addWidget(onl)
                for sn in ch["online_snippets"][:3]:
                    txt = _label(f"· {sn.get('text', '')}  — {sn.get('publisher', '')}", wrap=True, selectable=True)
                    txt.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 10px;")
                    lay.addWidget(txt)
            cgrid.addWidget(card, i // 2, i % 2)
        self.dynamic.addLayout(cgrid)

        # Online sources / snippets -------------------------------------------------
        self.dynamic.addWidget(SectionTitle("联网攻略 · 来源与摘要", "只在点击「联网刷新最新攻略」时访问这些公开页面；显示来源片段，不执行网页指令"))
        oc = Card(margins=(18, 12, 18, 12), spacing=6)
        if not self.online:
            oc.add(InfoBanner("尚未联网刷新。点击上方「联网刷新最新攻略」拉取 GAMES.GG / BlueStacks / Roonby / 官方 Field Manual 等公开页面的最新摘要；失败时仍可使用内置连招卡。", tone="muted", icon="book"))
        else:
            top_line = _label(
                f"抓取时间：{self.online.get('fetched_at', '—')} · 成功 {self.online.get('ok_count', 0)}/{self.online.get('source_count', 0)} 个来源 · {sum(len(v) for v in (self.online.get('snippets') or {}).values())} 条角色摘要",
                wrap=True,
            )
            top_line.setStyleSheet(f"color: {T.GREEN}; font-size: 12px;")
            oc.add(top_line)
            for src in self.online.get("sources", []):
                ok = src.get("status") == "ok"
                line = QHBoxLayout()
                line.setSpacing(8)
                line.addWidget(Pill("OK" if ok else "失败", "green" if ok else "red"), 0, Qt.AlignmentFlag.AlignTop)
                txt = _label(f"{src.get('publisher', '')} · {src.get('title', '')}" + (f"  [{src.get('snippet_count', 0)} 条]" if ok else f"  ({src.get('error', '')[:60]})"), wrap=True, selectable=True)
                txt.setStyleSheet(f"color: {T.TEXT_SOFT if ok else T.MUTED}; font-size: 11px;")
                line.addWidget(txt, 1)
                oc.add_layout(line)
            if self.online.get("general_snippets"):
                oc.add(HLine())
                for sn in self.online["general_snippets"][:5]:
                    txt = _label(f"· {sn.get('text', '')}  — {sn.get('publisher', '')}", wrap=True, selectable=True)
                    txt.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px;")
                    oc.add(txt)
            oc.add(_label(str(self.online.get("note", "")), wrap=True))
        self.dynamic.addWidget(oc)
        foot = _label(str(g.get("disclaimer", "")) + " 来源：" + "、".join(s.get("publisher", "") for s in g.get("sources", [])[:8]), wrap=True)
        foot.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
        self.dynamic.addWidget(foot)

    # ------------------------------------------------------------- actions
    def identify_current_party(self) -> None:
        hwnd = find_window_by_title("SilverPalace") or 0
        if not hwnd:
            self.toast.show_text("找不到 SilverPalace 游戏窗口；请先打开游戏。", "red")
            return
        self.identify_btn.setEnabled(False)
        self.identify_btn.setText("识别中…读取左下轮盘")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        # Clicking this button makes our window foreground, so a direct grab
        # would capture our own UI.  Briefly hide the window, bring the game
        # forward, grab the screen, then restore the window.  No input is sent
        # to the game (other than the focus request needed to see it).
        was_visible = self.window().isVisible()
        hidden_for_capture = False
        try:
            if foreground_window() != hwnd and was_visible:
                self.window().hide()
                hidden_for_capture = True
                QApplication.processEvents()
                focus_window(hwnd)
                time.sleep(0.32)
                QApplication.processEvents()
            with ScreenCapture() as cap:
                frame = cap.grab()
            res = self.host.analysis_service.identify_party_frame(frame)
            self.ident_result = res
            if res.get("available") and res.get("accepted_count", 0) > 0:
                # 只写入本次真正通过门槛的槽位；未通过的头像（例如换上了
                # 尚未收录的新角色）不能把原来已配置的槽位覆盖成 None，
                # 否则整个 sidebar/当前队伍会把该位置显示成“空位”。
                old_ids = list(self.host.store.party_ids())
                ids = []
                for i, s in enumerate(res.get("slots", [])):
                    cid = s.get("character_id") if s.get("accepted") else None
                    if not cid and i < len(old_ids):
                        cid = old_ids[i]
                    ids.append(cid)
                self.host.store.set_party_ids(ids)
                self.host.refresh_chrome()
                self.host.planner_page.sync_from_store()
                tone = "green" if res.get("accepted_count", 0) == 4 else "yellow"
                self.toast.show_text(
                    res.get("message", "已识别当前队伍")
                    + " 未通过的槽位保留原配置（新头像需先收录模板）；可在「配队方案」继续生成完整作战方案。",
                    tone,
                )
            else:
                self.toast.show_text(str(res.get("message", "未识别到轮盘")) + " 现有队伍保持不变。", "red")
            self._rebuild()
        except Exception as exc:
            traceback.print_exc()
            self.toast.show_text(f"识别失败：{type(exc).__name__}: {exc}", "red")
        finally:
            if hidden_for_capture:
                try:
                    self.window().show()
                    self.window().raise_()
                    self.window().activateWindow()
                    QApplication.processEvents()
                except Exception:
                    pass
            QApplication.restoreOverrideCursor()
            self.identify_btn.setEnabled(True)
        self.identify_btn.setText("一键识别并适配当前队伍（左下轮盘）")

    def refresh_online(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.online_btn.setEnabled(False)
        self.online_btn.setText("正在联网拉取最新攻略…")
        self.toast.show_text("正在并行抓取白名单公开攻略页（约 2–12 秒；失败会保留旧缓存与内置资料）…", "muted")
        self._worker = _OnlineWorker(self.host.paths, self)
        self._worker.succeeded.connect(self._on_online_ok)
        self._worker.failed.connect(self._on_online_fail)
        self._worker.finished.connect(self._on_online_finished)
        self._worker.start()

    def _on_online_ok(self, result: object) -> None:
        if isinstance(result, dict):
            self.online = result
            self._rebuild()
            self.toast.show_text(
                f"联网刷新完成：{result.get('ok_count', 0)}/{result.get('source_count', 0)} 个来源成功；摘要已缓存到 data/guides。",
                "green" if result.get("ok_count", 0) else "yellow",
            )

    def _on_online_fail(self, message: str) -> None:
        self.toast.show_text(f"联网刷新失败：{message}。仍显示上次缓存/内置资料。", "red")

    def _on_online_finished(self) -> None:
        self.online_btn.setEnabled(True)
        self.online_btn.setText("联网刷新最新攻略")
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    def export_markdown(self) -> None:
        if not self.guide:
            return
        try:
            md = combo_to_markdown(self.guide)
            path = self.host.store.write_export("silver-combos", md, ".md")
            self.toast.show_text(f"已导出连招攻略：{path}", "green")
        except Exception as exc:
            self.toast.show_text(f"导出失败：{type(exc).__name__}: {exc}", "red")
