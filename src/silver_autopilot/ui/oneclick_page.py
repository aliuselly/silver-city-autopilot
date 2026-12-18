"""P2 home page: one-click party recognition -> low-confidence gate ->
plan generation -> auto-start the 30fps battle loop when the player enters a
fight manually.

No menu navigation / gacha / lineup changes are automated.  The only inputs
sent are the same in-battle inputs as F8, and only after a battle HUD is
confirmed while the game is foreground.
"""

from __future__ import annotations

import time
import traceback
import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..capture import ScreenCapture
from ..oneclick import (
    CONFIDENCE_CONFIRM_MIN,
    build_plan_for_party,
    confidence_percent,
    gate_reasons,
    needs_confirmation,
    slot_gate_reason,
    suggested_ids,
    validate_party_ids,
)
from ..tutorial_enroll import enroll_character_from_tutorial
from ..win32_input import find_window_by_title, focus_window, foreground_window
from . import theme as T
from .live_worker import LiveWorker
from .pages import ToastBar, _btn, _bullets, _clear_layout, _is_admin, _label
from .widgets import Card, HLine, InfoBanner, PageHeader, Pill, PortraitBadge, SectionTitle

RETRY_CODE = 2
UNKNOWN_SENTINEL = "__unknown__"


class PartyGateDialog(QDialog):
    """Low-confidence confirmation / correction / tutorial-enrollment gate.

    Never accepts a slot silently: every unresolved slot starts on a
    "请选择" placeholder; accepted low-confidence suggestions are preselected
    but the user still has to click "确认并继续".
    """

    def __init__(
        self,
        recognition: dict[str, Any],
        *,
        library: Any,
        host: Any,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("确认当前队伍 · 一键作战")
        self.setModal(True)
        self.setMinimumWidth(820)
        self._library = library
        self._host = host
        self._paths = host.paths
        self.result_ids: list[str | None] | None = None
        self._reasons = gate_reasons(recognition)
        self._slots_raw = {int(s.get("slot") or 0): s for s in recognition.get("slots", [])}
        self._combos: dict[int, QComboBox] = {}
        self._row_status: dict[int, QLabel] = {}
        self._status_labels: dict[int, QLabel] = {}
        self._selected: dict[int, str | None] = {}
        for slot in (1, 2, 3, 4):
            raw = self._slots_raw.get(slot, {})
            cid = raw.get("character_id") if raw.get("accepted") else None
            self._selected[slot] = str(cid) if cid else None
        self._build()

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 22, 26, 20)
        root.setSpacing(12)
        title = _label("确认当前队伍")
        title.setStyleSheet(f"color: {T.TEXT}; font-family: '{T.FONT_SERIF}'; font-size: 25px; font-weight: 600;")
        root.addWidget(title)
        reasons = "；".join(f"{slot}号位：{why}" for slot, why in sorted(self._reasons.items()))
        intro = _label(
            ("以下位置需要你确认后才继续：" + reasons + "。")
            if reasons
            else "请检查四个位置；可搜索 / 手动指定角色，或上传教程截图收录新角色。",
            wrap=True,
        )
        intro.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 12px;")
        root.addWidget(intro)
        hint = _label(
            "不会按站位猜人：未确定的位置必须选择角色或明确选『未知（通用策略）』；至少需要 1 名已收录角色。",
            wrap=True,
        )
        hint.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        root.addWidget(hint)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        search_row.addWidget(_label("搜索", object_name="Muted"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("输入角色名 / 定位 / ID 筛选下方下拉列表…")
        self.search.textChanged.connect(self._apply_filter)
        search_row.addWidget(self.search, 1)
        root.addLayout(search_row)

        self.rows_card = Card(margins=(14, 12, 14, 12), spacing=8)
        for slot in (1, 2, 3, 4):
            row = QHBoxLayout()
            row.setSpacing(10)
            raw = self._slots_raw.get(slot, {})
            cid = raw.get("character_id") if raw.get("accepted") else None
            card = self._library.get(cid) if cid else None
            badge = PortraitBadge(slot=slot, size=42)
            badge.set_character(card)
            row.addWidget(badge)
            names_col = QVBoxLayout()
            names_col.setSpacing(1)
            slot_label = _label(f"{slot} 号位")
            slot_label.setStyleSheet(f"color: {T.TEXT}; font-size: 12px; font-weight: 600;")
            names_col.addWidget(slot_label)
            status = _label(slot_gate_reason(raw) if raw else "无识别结果")
            status.setStyleSheet(
                f"color: {T.GOLD_BRIGHT if (raw and slot_gate_reason(raw)) else T.MUTED}; font-size: 10px;"
            )
            status.setWordWrap(True)
            names_col.addWidget(status)
            self._row_status[slot] = status
            row.addLayout(names_col)
            combo = QComboBox()
            combo.setMinimumWidth(300)
            combo.setMinimumHeight(34)
            combo.setMaxVisibleItems(16)
            combo.currentIndexChanged.connect(
                lambda _idx, s=slot: self._on_combo_changed(s)
            )
            self._combos[slot] = combo
            row.addWidget(combo, 1)
            self.rows_card.body.addLayout(row)
        root.addWidget(self.rows_card)

        upload_row = QHBoxLayout()
        upload_row.setSpacing(8)
        self.upload_btn = _btn("上传教程截图收录新角色…", object_name="Ghost", icon="upload")
        self.upload_btn.clicked.connect(self._upload_tutorial)
        upload_row.addWidget(self.upload_btn)
        self.upload_status = _label("教程头像会写入便携目录 data/portraits，重建程序不会丢。", wrap=True)
        self.upload_status.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
        upload_row.addWidget(self.upload_status, 1)
        root.addLayout(upload_row)

        self.error_label = _label("", wrap=True)
        self.error_label.setStyleSheet(f"color: {'#FFB3B6'}; font-size: 11px;")
        root.addWidget(self.error_label)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        retry = _btn("重新识别队伍", object_name="Ghost")
        retry.clicked.connect(lambda: self.done(RETRY_CODE))
        actions.addWidget(retry)
        actions.addStretch(1)
        cancel = _btn("取消，不启动", object_name="Ghost")
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        self.confirm_btn = _btn("确认并继续 · 生成方案并待战", object_name="Primary", icon="play", icon_color="#15120D")
        self.confirm_btn.clicked.connect(self._confirm)
        actions.addWidget(self.confirm_btn)
        root.addLayout(actions)

        self._fill_all_combos()

    # --------------------------------------------------------------- combos
    def _character_rows(self, query: str) -> list[dict[str, Any]]:
        q = query.strip().lower()
        rows = self._library.characters()
        if not q:
            return rows
        out = []
        for card in rows:
            hay = " ".join(
                str(card.get(k, "")) for k in ("name", "role", "id", "role_detail", "tagline")
            ).lower()
            if q in hay:
                out.append(card)
        return out

    def _fill_combo(self, slot: int, query: str, keep: str | None) -> None:
        combo = self._combos[slot]
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("— 请选择 —", None)
        combo.addItem("未知（本次按通用策略）", UNKNOWN_SENTINEL)
        rows = self._character_rows(query)
        seen: set[str] = set()
        for card in rows:
            cid = str(card.get("id", ""))
            seen.add(cid)
            name = str(card.get("name", cid))
            role = str(card.get("role", "") or "")
            combo.addItem(f"{name}  ·  {role}" if role else name, cid)
        # Never lose a current selection just because the search filter hides it.
        if keep and keep != UNKNOWN_SENTINEL and keep not in seen:
            card = self._library.get(keep)
            if card:
                combo.addItem(f"{card.get('name', keep)}  ·  {card.get('role', '')}", keep)
        if keep is None:
            combo.setCurrentIndex(0)
        else:
            idx = combo.findData(keep)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def _fill_all_combos(self) -> None:
        q = self.search.text() if hasattr(self, "search") else ""
        for slot in (1, 2, 3, 4):
            self._fill_combo(slot, q, self._selected.get(slot))
        self._refresh_status()

    def _apply_filter(self, text: str) -> None:
        for slot in (1, 2, 3, 4):
            self._fill_combo(slot, text, self._selected.get(slot))

    def _on_combo_changed(self, slot: int) -> None:
        data = self._combos[slot].currentData()
        self._selected[slot] = None if data in (None, UNKNOWN_SENTINEL) else str(data)
        self._refresh_status()

    def _refresh_status(self) -> None:
        for slot in (1, 2, 3, 4):
            raw = self._slots_raw.get(slot, {})
            selected = self._selected.get(slot)
            raw_cid = raw.get("character_id") if raw.get("accepted") else None
            if selected is None:
                data = self._combos[slot].currentData()
                if data == UNKNOWN_SENTINEL:
                    text, color = "将按未知角色 / 通用策略处理", T.MUTED
                else:
                    text, color = "待选择（不会猜角色）", T.GOLD_BRIGHT
            elif raw_cid and selected == raw_cid:
                why = slot_gate_reason(raw)
                text = f"识别：{raw.get('name', selected)} · {confidence_percent(raw.get('confidence'))}%"
                if why:
                    text += " · 待你确认"
                color = T.GOLD_BRIGHT if why else T.MUTED
            else:
                card = self._library.get(selected)
                text, color = f"手动指定：{card.get('name', selected) if card else selected}", T.TEXT_SOFT
            self._row_status[slot].setText(text)
            self._row_status[slot].setStyleSheet(f"color: {color}; font-size: 10px;")
        ids = [
            None if self._combos[s].currentData() in (None, UNKNOWN_SENTINEL) else str(self._combos[s].currentData())
            for s in (1, 2, 3, 4)
        ]
        errors = validate_party_ids(ids, self._library)
        placeholders = [
            s for s in (1, 2, 3, 4) if self._combos[s].currentData() is None
        ]
        if placeholders:
            self.error_label.setText(
                "还有未决定的槽位：" + "、".join(f"{s}号位" for s in placeholders)
                + "。请选择角色，或明确选『未知（本次按通用策略）』。"
            )
            self.confirm_btn.setEnabled(False)
        elif errors:
            self.error_label.setText("；".join(errors))
            self.confirm_btn.setEnabled(False)
        else:
            self.error_label.setText("")
            self.confirm_btn.setEnabled(True)

    def _upload_tutorial(self) -> None:
        start = str(self._paths.uploads if self._paths.uploads.exists() else Path.cwd())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择角色教程截图（页首显示角色名、头像高亮）",
            start,
            "图片 (*.png *.jpg *.jpeg *.webp);;所有文件 (*.*)",
        )
        if not path:
            return
        self.upload_btn.setEnabled(False)
        self.upload_status.setText("正在读取教程页、提取头像并写入角色库…")
        self.upload_status.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 10px;")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            res = enroll_character_from_tutorial(
                path,
                paths=self._paths,
                library=self._library,
            )
            self._host.analysis_service.reload_portraits()
            self._library.reload()
            self._host.refresh_chrome()
            # choose a target slot: first explicitly empty/unaccepted position;
            # otherwise the first slot whose suggestion is low confidence.
            target = None
            for slot in (1, 2, 3, 4):
                raw = self._slots_raw.get(slot, {})
                if not raw.get("accepted") or self._combos[slot].currentData() in (None, UNKNOWN_SENTINEL):
                    target = slot
                    break
            if target is None:
                for slot in sorted(self._reasons):
                    target = slot
                    break
            if target is None:
                target = 1
            self._selected[target] = str(res["character_id"])
            self._fill_all_combos()
            self._combos[target].setCurrentIndex(self._combos[target].findData(str(res["character_id"])))
            self._on_combo_changed(target)
            self.upload_status.setText(
                f"已收录「{res['name']}」（{res['steps']} 步教程）→ 已填入 {target} 号位；模板保存在 data/portraits。"
            )
            self.upload_status.setStyleSheet(f"color: {T.GREEN}; font-size: 10px;")
        except Exception as exc:
            traceback.print_exc()
            self.upload_status.setText(f"收录失败：{type(exc).__name__}: {exc}")
            self.upload_status.setStyleSheet(f"color: {'#FFB3B6'}; font-size: 10px;")
            QMessageBox.warning(self, "教程收录失败", f"{type(exc).__name__}: {exc}")
        finally:
            QApplication.restoreOverrideCursor()
            self.upload_btn.setEnabled(True)
            QApplication.processEvents()

    def _confirm(self) -> None:
        ids: list[str | None] = []
        for slot in (1, 2, 3, 4):
            data = self._combos[slot].currentData()
            ids.append(None if data in (None, UNKNOWN_SENTINEL) else str(data))
        errors = validate_party_ids(ids, self._library)
        if errors:
            self.error_label.setText("；".join(errors))
            return
        self.result_ids = ids
        self.accept()


class OneClickPage(QWidget):
    def __init__(self, host) -> None:
        super().__init__()
        self.host = host
        self.worker: LiveWorker | None = None
        self._recognition: dict[str, Any] | None = None
        self._last_hwnd: int | None = None
        self._plan: dict[str, Any] | None = None
        self._worker_armed = False
        self._worker_saw_battle = False
        self._finishing = False
        self._event_lines: list[str] = []
        self._build()
        QTimer.singleShot(180, self.refresh_status)

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(16)

        header_row = QHBoxLayout()
        header_row.addWidget(
            PageHeader(
                "ONE-CLICK SORTIE · 一键作战",
                "按一下，剩下的交给战术台。",
                "识别当前队伍 → 低置信才询问 → 生成/更新方案 → 你切回游戏手动进入战斗。之后每场自动开打，结束/失焦只暂停，直到 F9、手动停止、关程序或关游戏；换角未达 90% 置信度时该槽位自动使用通用策略。",
            ),
            1,
        )
        right = QVBoxLayout()
        right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.window_pill = Pill("检测游戏窗口…", "muted")
        right.addWidget(self.window_pill, 0, Qt.AlignmentFlag.AlignRight)
        hint = _label("本地识别 · 不读写游戏内存", object_name="Muted")
        hint.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        right.addWidget(hint, 0, Qt.AlignmentFlag.AlignRight)
        header_row.addLayout(right)
        root.addLayout(header_row)

        steps_card = Card(margins=(18, 12, 18, 12), spacing=8)
        steps_row = QHBoxLayout()
        steps_row.setSpacing(8)
        self.step_pills: list[Pill] = []
        labels = ["01 识别轮盘", "02 低置信确认", "03 生成方案", "04 持续自动战斗"]
        for i, label in enumerate(labels):
            p = Pill(label, "gold" if i == 0 else "muted")
            self.step_pills.append(p)
            steps_row.addWidget(p)
            if i < len(labels) - 1:
                arrow = QLabel("→")
                arrow.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 12px;")
                steps_row.addWidget(arrow)
        steps_row.addStretch(1)
        self.step_hint = _label("低置信/未识别才会停下来询问；高置信直接继续。", object_name="Muted")
        self.step_hint.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        steps_row.addWidget(self.step_hint)
        steps_card.body.addLayout(steps_row)
        root.addWidget(steps_card)

        body = QHBoxLayout()
        body.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(14)

        hero = Card(margins=(26, 22, 26, 22), spacing=13)
        hero.body.addWidget(SectionTitle("一键出战", "先确认一次队伍，之后持续自动待命 / 开战"))
        self.go_btn = _btn(
            "一键作战 · 识别队伍并准备开打",
            object_name="Primary",
            icon="play",
            icon_color="#15120D",
        )
        self.go_btn.setMinimumHeight(56)
        self.go_btn.setStyleSheet("font-size: 16px; font-weight: 600; padding: 14px 20px;")
        self.go_btn.clicked.connect(self._one_click)
        hero.body.addWidget(self.go_btn)
        story_row = QHBoxLayout()
        story_row.setSpacing(10)
        self.story_skip_cb = QCheckBox("自动跳过剧情（默认启用）")
        self.story_skip_cb.setToolTip(
            "仅在一键持续运行且游戏在前台时生效：识别右上角跳过按钮并点击，"
            "再确认「跳过剧情」。运行中取消勾选会立即停止剧情点击，重新勾选会恢复。"
        )
        self.story_skip_cb.setChecked(
            bool(self.host.store.state.get("settings", {}).get("auto_skip_story", True))
        )
        self.story_skip_cb.toggled.connect(self._on_story_skip_toggled)
        story_row.addWidget(self.story_skip_cb)
        self.story_skip_state = _label("")
        self.story_skip_state.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
        story_row.addWidget(self.story_skip_state, 1)
        hero.body.addLayout(story_row)
        self._update_story_skip_state_label()
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.fix_btn = _btn("手动修正队伍", object_name="Ghost", icon="users")
        self.fix_btn.clicked.connect(self._manual_edit)
        btn_row.addWidget(self.fix_btn)
        self.reid_btn = _btn("重新识别", object_name="Ghost", icon="image")
        self.reid_btn.clicked.connect(self._one_click)
        btn_row.addWidget(self.reid_btn)
        self.stop_btn = _btn("停止并释放输入", object_name="Danger", icon="stop")
        self.stop_btn.clicked.connect(self.stop_worker)
        self.stop_btn.setVisible(False)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch(1)
        hero.body.addLayout(btn_row)
        self.toast = ToastBar("", "muted")
        hero.body.addWidget(self.toast)
        self.banner = InfoBanner(
            "点击「一键作战」：只读抓取当前游戏画面识别左下轮盘。低置信不会静默接受；确认后生成方案并待战。",
            tone="gold",
            icon="shield",
        )
        hero.body.addWidget(self.banner)
        self.slots_row = QHBoxLayout()
        self.slots_row.setSpacing(10)
        self.slots_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        hero.body.addLayout(self.slots_row)
        self._render_slots(None)

        self.live_frame = Card(object_name="CardSoft", margins=(16, 12, 16, 12), spacing=6)
        live_head = QHBoxLayout()
        self.live_title = _label("自动战斗")
        self.live_title.setStyleSheet(f"color: {T.TEXT}; font-size: 13px; font-weight: 600;")
        live_head.addWidget(self.live_title)
        live_head.addStretch(1)
        self.live_pill = Pill("待命", "muted")
        live_head.addWidget(self.live_pill)
        live_head.addStretch(0)
        self.live_state = _label("尚未启动。", wrap=True)
        self.live_state.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 12px; font-weight: 600;")
        self.live_tactics = _label("实时策略：—", wrap=True)
        self.live_tactics.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 10px;")
        self.live_action = _label("上一手：—", wrap=True)
        self.live_action.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px;")
        self.live_moves = _label("", wrap=True)
        self.live_moves.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
        self.live_log = _label("", wrap=True, selectable=True)
        self.live_log.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 10px;")
        self.report_label = _label("", wrap=True, selectable=True)
        self.report_label.setStyleSheet(
            f"color: {T.TEXT_SOFT}; font-size: 11px; background: #101923; border: 1px solid {T.BORDER_SOFT}; border-radius: 7px; padding: 8px 10px;"
        )
        self.report_label.setVisible(False)
        self.live_frame.body.addLayout(live_head)
        self.live_frame.body.addWidget(self.live_state)
        self.live_frame.body.addWidget(self.live_tactics)
        self.live_frame.body.addWidget(self.live_action)
        self.live_frame.body.addWidget(self.live_moves)
        self.live_frame.body.addWidget(self.live_log)
        self.live_frame.body.addWidget(self.report_label)
        self.live_frame.setVisible(False)
        hero.body.addWidget(self.live_frame)
        left.addWidget(hero)

        gate_card = Card(margins=(22, 18, 22, 18), spacing=8)
        gate_card.body.addWidget(SectionTitle("什么时候会停下来问你？", "只有识别不够确定时；其余全部自动"))
        gate_card.body.addLayout(
            _bullets(
                [
                    "任一位置未通过识别门槛（未收录的新头像）→ 必须手动选择，或上传该角色教程截图收录；绝不按站位猜人。",
                    f"识别置信低于 {int(CONFIDENCE_CONFIRM_MIN * 100)}% → 展示四个位置与置信，点一次「确认并继续」即可；可搜索角色或上传教程补录。",
                    f"四个位置全部识别且置信 ≥{int(CONFIDENCE_CONFIRM_MIN * 100)}% → 不弹窗，直接生成方案并进入待战。",
                    "持续运行中会在场间 / 战前复核左下轮盘：头像换成无法可靠识别的新角色，或新角色置信不足 90% → 该槽位改用通用战斗策略；达到 90% 才启用新角色专属出招。",
                ]
            )
        )
        left.addWidget(gate_card)
        left.addStretch(1)
        body.addLayout(left, 7)

        right_col = QVBoxLayout()
        right_col.setSpacing(14)
        plan_card = Card(margins=(20, 16, 20, 16), spacing=8)
        plan_card.body.addWidget(SectionTitle("本次作战方案", "随确认的队伍自动生成并保存到 data/plans"))
        self.plan_title = _label("尚未生成方案")
        self.plan_title.setStyleSheet(f"color: {T.TEXT}; font-family: '{T.FONT_SERIF}'; font-size: 17px; font-weight: 600;")
        self.plan_title.setWordWrap(True)
        plan_card.body.addWidget(self.plan_title)
        self.plan_meta = _label("", wrap=True)
        self.plan_meta.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 11px;")
        plan_card.body.addWidget(self.plan_meta)
        self.plan_summary = _label("完成一次一键识别后，这里会显示队伍、开场与核心节奏摘要。", wrap=True)
        self.plan_summary.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px; line-height: 1.5;")
        plan_card.body.addWidget(self.plan_summary)
        open_plan = _btn("在高级模式查看完整方案", object_name="Ghost")
        open_plan.clicked.connect(lambda: self.host.navigate("planner"))
        plan_card.body.addWidget(open_plan)
        right_col.addWidget(plan_card)

        rules_card = Card(margins=(20, 16, 20, 16), spacing=8)
        rules_card.body.addWidget(SectionTitle("一键的边界", "打得更稳，但不越界"))
        rules_card.body.addLayout(
            _bullets(
                [
                    "只读画面识别；战斗键鼠只在战斗 HUD 确认且游戏前台时发送；剧情跳过只在识别到专用按钮且游戏前台时发送左键。",
                    "不会点菜单、不会自动进入考核/战斗；你手动进场并开始战斗。",
                    "失焦 → 立即释放全部按键并暂停，切回游戏后自动继续；F9 / 停止按钮 → 结束本次持续会话。",
                    "每场结束或 HUD 持续消失 → 回到待命，下一场检测到战斗 HUD 会自动开打；直到 F9、手动停止、关闭程序或游戏关闭。",
                    "「自动跳过剧情」默认勾选；仅在一键持续运行且游戏前台时点跳过并确认。运行中取消勾选立即禁用，重新勾选立即恢复。",
                    "低置信不静默接受；教程收录只写 data/portraits 与角色库，不碰游戏文件。",
                ]
            )
        )
        right_col.addWidget(rules_card)

        boss_card = Card(margins=(20, 16, 20, 16), spacing=8)
        boss_card.body.addWidget(SectionTitle("Boss 作战参考", "你发来的历练 / 重案回顾列表"))
        boss_card.body.addLayout(
            _bullets(
                [
                    "历练：狼王的狩猎（Lv30，已通关）；督察的管制、乱党的骚动、滚石的炮火（待测，右侧还有更多）。",
                    "重案回顾：永恒与瞬息 Lv60「瓶中小人胚胎」按大 Boss 参考（右侧还有更多）。",
                    "换 Boss 后先跑一键识别确认当前队伍；日志保存在 data/logs。复盘帧默认关闭（成品不录像）；调试时用 SILVER_RECORD_FRAMES=1 开启。",
                ],
                size=11,
            )
        )
        right_col.addWidget(boss_card)
        right_col.addStretch(1)
        body.addLayout(right_col, 5)
        root.addLayout(body, 1)

    # --------------------------------------------------------------- display
    def refresh_status(self) -> None:
        hwnd = find_window_by_title("SilverPalace") or 0
        if hwnd:
            self.window_pill.set_pill("● 已找到 SilverPalace 窗口", "green")
        else:
            self.window_pill.set_pill("未找到 SilverPalace 窗口", "red")
        self._refresh_plan()
        if self._recognition is None:
            self._render_slots(None)

    def _refresh_plan(self, plan: dict[str, Any] | None = None) -> None:
        if plan is None:
            rows = self.host.store.list_plans(1)
            plan = rows[0] if rows else None
        self._plan = plan
        if not plan:
            self.plan_title.setText("尚未生成方案")
            self.plan_meta.setText("")
            self.plan_summary.setText("完成一次一键识别后，这里会显示队伍、开场与核心节奏摘要。")
            return
        self.plan_title.setText(str(plan.get("title", "作战方案")))
        names = [str(s.get("name", "?")) for s in plan.get("slots", [])]
        self.plan_meta.setText(
            f"队伍：{' / '.join(names)}  ·  场景：{plan.get('scenario_label', plan.get('scenario', '—'))}"
        )
        self.plan_summary.setText(str(plan.get("summary", "")))

    def _render_slots(self, rec: dict[str, Any] | None) -> None:
        _clear_layout(self.slots_row)
        ids = self.host.store.party_ids()
        rec_slots = {int(s.get("slot") or 0): s for s in (rec or {}).get("slots", [])}
        for slot in (1, 2, 3, 4):
            raw = rec_slots.get(slot, {})
            if rec is not None:
                cid = raw.get("character_id") if raw.get("accepted") else None
                conf = raw.get("confidence") if raw else None
                why = slot_gate_reason(raw) if raw else "未识别"
            else:
                cid = ids[slot - 1]
                conf = None
                why = ""
            card = self.host.library.get(cid) if cid else None
            box = QFrame()
            box.setObjectName("CardSoft")
            box.setMinimumWidth(130)
            lay = QVBoxLayout(box)
            lay.setContentsMargins(10, 9, 10, 9)
            lay.setSpacing(4)
            badge = PortraitBadge(slot=slot, size=42)
            badge.set_character(card, confidence=conf)
            lay.addWidget(badge, 0, Qt.AlignmentFlag.AlignHCenter)
            name = _label(card.get("name", "未识别") if card else "未识别")
            name.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            name.setStyleSheet(
                f"color: {T.TEXT if card else T.MUTED}; font-size: 12px; font-weight: 600;"
            )
            lay.addWidget(name)
            role_text = (card.get("role", "") if card else "") or ("待确认" if why else "—")
            role = _label(role_text, wrap=True)
            role.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            role.setStyleSheet(f"color: {T.MUTED}; font-size: 9px;")
            lay.addWidget(role)
            if rec is not None:
                if why:
                    status_text, status_color = why.replace("未通过识别门槛", "待确认"), T.GOLD_BRIGHT
                else:
                    status_text = f"已识别 {confidence_percent(conf)}%"
                    status_color = T.GREEN
                status = _label(status_text, wrap=True)
                status.setAlignment(Qt.AlignmentFlag.AlignHCenter)
                status.setStyleSheet(f"color: {status_color}; font-size: 9px;")
                lay.addWidget(status)
            self.slots_row.addWidget(box, 1)

    def _set_busy(self, busy: bool, label: str = "") -> None:
        self.go_btn.setEnabled(not busy and self.worker is None)
        self.fix_btn.setEnabled(not busy and self.worker is None)
        self.reid_btn.setEnabled(not busy and self.worker is None)
        if busy:
            self.go_btn.setText(label or "处理中…")
        elif self.worker is None:
            self.go_btn.setText("一键作战 · 识别队伍并准备开打")

    def _update_story_skip_state_label(self) -> None:
        enabled = bool(self.story_skip_cb.isChecked())
        state = "已启用 · 一键持续运行且游戏前台时生效" if enabled else "已禁用 · 一键运行中也不会点剧情跳过"
        self.story_skip_state.setText(state)
        self.story_skip_state.setStyleSheet(
            f"color: {T.GREEN if enabled else T.MUTED}; font-size: 10px;"
        )

    def _on_story_skip_toggled(self, checked: bool) -> None:
        enabled = bool(checked)
        settings = self.host.store.state.setdefault("settings", {})
        settings["auto_skip_story"] = enabled
        try:
            self.host.store.save_state()
        except Exception:
            traceback.print_exc()
        self._update_story_skip_state_label()
        worker = self.worker
        if worker is not None:
            # Live update: takes effect on the next worker loop; unchecking
            # immediately prevents any further story-skip click.
            worker.set_story_skip_enabled(enabled)

    # ------------------------------------------------------------- recognition
    def _capture_party_frame(self) -> tuple[int, Any]:
        hwnd = find_window_by_title("SilverPalace") or 0
        if not hwnd:
            raise RuntimeError("没有找到 SilverPalace 游戏窗口；请先打开游戏")
        was_visible = self.window().isVisible()
        hidden = False
        try:
            if foreground_window() != hwnd and was_visible:
                self.window().hide()
                hidden = True
                QApplication.processEvents()
                focus_window(hwnd)
                time.sleep(0.32)
                QApplication.processEvents()
            with ScreenCapture() as cap:
                frame = cap.grab()
        finally:
            if hidden:
                try:
                    self.window().show()
                    self.window().raise_()
                    self.window().activateWindow()
                    QApplication.processEvents()
                except Exception:
                    pass
        return hwnd, frame

    def _recognize_now(self) -> tuple[int, dict[str, Any]]:
        hwnd, frame = self._capture_party_frame()
        self._last_hwnd = hwnd
        rec = self.host.analysis_service.identify_party_frame(frame)
        self._recognition = rec
        self._render_slots(rec)
        return hwnd, rec

    def _sync_steps(self, active: int) -> None:
        for i, pill in enumerate(self.step_pills):
            pill.set_pill(pill.text(), "gold" if i <= active else "muted")

    # ----------------------------------------------------------------- actions
    def _one_click(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.toast.show_text("后台会话正在运行；请先等本局结束或点「停止并释放输入」。", "gold")
            return
        if not _is_admin():
            self.toast.show_text(
                "后台战斗助手需要管理员权限：请关闭后重新双击 SilverTactics.exe 并在 UAC 点“是”。",
                "red",
            )
            return
        self._set_busy(True, "正在识别当前队伍…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            _hwnd, rec = self._recognize_now()
        except Exception as exc:
            traceback.print_exc()
            self.toast.show_text(f"识别失败：{type(exc).__name__}: {exc}", "red")
            self.banner.set_tone("red")
            self.banner.set_text("识别失败：请确认游戏窗口已打开且左下角轮盘可见。")
            self._set_busy(False)
            return
        finally:
            QApplication.restoreOverrideCursor()
            QApplication.processEvents()

        if not rec.get("available"):
            self._set_busy(False)
            self.toast.show_text(str(rec.get("message", "未找到左下角搭档轮盘")), "red")
            self.banner.set_tone("red")
            self.banner.set_text(
                "没有找到左下角搭档轮盘：请先进入游戏探索/战斗前场景，让左下轮盘完整可见后再点一键。"
            )
            return
        self.banner.set_tone("green" if not needs_confirmation(rec) else "yellow")
        self.banner.set_text(str(rec.get("message", "已识别当前队伍")))
        self.toast.show_text(str(rec.get("message", "")), "green" if rec.get("accepted_count", 0) == 4 else "yellow")
        self._set_busy(False)

        if needs_confirmation(rec):
            self._sync_steps(1)
            dlg = PartyGateDialog(rec, library=self.host.library, host=self.host, parent=self.window())
            code = dlg.exec()
            if code == RETRY_CODE:
                QTimer.singleShot(0, self._one_click)
                return
            if code != QDialog.DialogCode.Accepted or not dlg.result_ids:
                self.toast.show_text("已取消，未启动后台助手。", "gold")
                return
            ids = list(dlg.result_ids)
        else:
            ids = suggested_ids(rec)
        self._apply_and_start(ids, rec)

    def _manual_edit(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.toast.show_text("后台会话正在运行；请先等本局结束或停止。", "gold")
            return
        rec = self._recognition
        if not rec or not rec.get("available"):
            # Build a synthetic recognition from the stored party so the user
            # can correct it even when the wheel cannot be read right now.
            ids = self.host.store.party_ids()
            slots = []
            for i, cid in enumerate(ids, 1):
                card = self.host.library.get(cid) if cid else None
                slots.append(
                    {
                        "slot": i,
                        "character_id": cid,
                        "name": card["name"] if card else "未识别",
                        "accepted": bool(card),
                        "confidence": 1.0 if card else 0.0,
                        "role": card.get("role", "") if card else "",
                    }
                )
            rec = {"available": True, "accepted_count": sum(1 for s in slots if s["accepted"]), "slots": slots}
            self._recognition = rec
        dlg = PartyGateDialog(rec, library=self.host.library, host=self.host, parent=self.window())
        code = dlg.exec()
        if code == RETRY_CODE:
            QTimer.singleShot(0, self._one_click)
            return
        if code != QDialog.DialogCode.Accepted or not dlg.result_ids:
            return
        if not _is_admin():
            self.toast.show_text(
                "队伍已保存，但后台助手需要管理员权限；请以管理员身份重新打开 SilverTactics.exe。",
                "red",
            )
            return
        self._apply_and_start(list(dlg.result_ids), self._recognition, hwnd=self._last_hwnd)

    def _stop_other_workers(self) -> None:
        dp = getattr(self.host, "dashboard_page", None)
        if dp is None:
            return
        w = getattr(dp, "worker", None)
        if w is not None and w.isRunning():
            w.stop()
            w.wait(2500)
            QApplication.processEvents()
            try:
                dp._on_worker_finished()
            except Exception:
                pass

    def _party_names_for_traits(self, ids: list[str | None]) -> list[str | None]:
        names: list[str | None] = []
        for cid in ids:
            card = self.host.library.get(cid) if cid else None
            names.append(str(card.get("name")) if card and card.get("name") else None)
        return names

    def _apply_and_start(
        self,
        ids: list[str | None],
        rec: dict[str, Any] | None = None,
        *,
        hwnd: int | None = None,
    ) -> None:
        errors = validate_party_ids(ids, self.host.library)
        if errors:
            self.toast.show_text("队伍无效：" + "；".join(errors), "red")
            return
        target_hwnd = int(hwnd or self._last_hwnd or find_window_by_title("SilverPalace") or 0)
        if not target_hwnd:
            self.toast.show_text("找不到 SilverPalace 窗口；未启动。", "red")
            return
        self.host.store.set_party_ids(ids)
        self.host.refresh_chrome()
        try:
            self.host.planner_page.sync_from_store()
            scenario = str(self.host.store.state.get("scenario", "boss"))
            plan = build_plan_for_party(
                ids,
                self.host.library,
                scenario=scenario,
                notes="",
                analysis_context=self.host.last_analysis,
            )
            plan = self.host.store.save_plan(plan)
            self.host.planner_page.current_plan = plan
            self._refresh_plan(plan)
        except Exception as exc:
            traceback.print_exc()
            self.toast.show_text(f"方案生成失败：{type(exc).__name__}: {exc}", "red")
            return

        self._stop_other_workers()
        self._event_lines = []
        self._worker_armed = False
        self._worker_saw_battle = False
        self._finishing = False
        self.worker = LiveWorker(
            target_hwnd,
            self.host.paths.logs,
            self.host.store.state.get("settings", {}),
            party_ids=ids,
            party_provider=self.host.store.party_ids,
            party_names_provider=self._party_names_for_traits,
            party_observer=self.host.analysis_service,
            story_skip_enabled=bool(
                self.host.store.state.get("settings", {}).get("auto_skip_story", True)
            ),
            auto_arm=True,
        )
        self.worker.update.connect(self._on_worker_update)
        self.worker.event.connect(self._on_worker_event)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.finished_clean.connect(self._on_worker_finished)
        self.worker.start()

        self._sync_steps(3)
        self._set_busy(True, "持续自动作战已待命 · 进入战斗即开打")
        self.go_btn.setEnabled(False)
        self.fix_btn.setEnabled(False)
        self.reid_btn.setEnabled(False)
        self.stop_btn.setVisible(True)
        self.stop_btn.setEnabled(True)
        self.live_frame.setVisible(True)
        self.live_pill.set_pill("● 待战", "gold")
        self.live_state.setText("已就绪 · 请切回游戏并手动进入战斗；之后每场自动开打，结束/失焦只会暂停。F9 停止本次会话。")
        self.live_action.setText("上一手：—")
        self.live_moves.setText("")
        self.live_log.setText("")
        self.report_label.setText("")
        self.report_label.setVisible(False)
        self.plan_meta.setText(
            self.plan_meta.text() + "  ·  持续自动战斗已待命"
        )
        self.banner.set_tone("green")
        self.banner.set_text(
            "队伍与方案已就绪。请切回游戏手动进入战斗——检测到 HUD 后自动开打（30fps），之后每场自动待命/开战。失焦只暂停；F9 或「停止」结束本次持续会话。"
        )
        self.toast.show_text(
            "一键准备完成：持续自动作战已待命；切回游戏进入战斗即自动开打，剧情跳过按复选框实时生效。",
            "green",
        )
        QTimer.singleShot(550, lambda: self._refocus_game_if_waiting(target_hwnd))

    def _refocus_game_if_waiting(self, hwnd: int) -> None:
        if self.worker is not None and self.worker.isRunning():
            try:
                if find_window_by_title("SilverPalace"):
                    focus_window(hwnd)
            except Exception:
                pass

    # -------------------------------------------------------------- worker ui
    def _on_worker_update(self, data: dict[str, Any]) -> None:
        state = str(data.get("state", "OFF"))
        enabled = bool(data.get("enabled", False))
        persistent = bool(data.get("auto_arm", True))
        if not self._worker_armed and not enabled and state == "OFF":
            # Initial worker announcement: keep the "待战 / 请切回游戏" copy
            # until the auto-arm watcher actually arms.
            return
        if enabled:
            self._worker_armed = True
        if state == "ACTIVE":
            self._worker_saw_battle = True
        state_text = {
            "WAITING": "持续待命 · 下一场检测到 HUD 自动开打",
            "ACTIVE": "自动战斗中 · 已锁定战场（F9 或停止按钮结束本次会话）",
            "HUD_OCCLUDED": "战斗过场 / 遮挡 · 暂停新动作",
            "HUD_GAP": "战斗 HUD 暂不可见 · 已暂停输入，等返回继续",
            "ENDED": "本场结束 · 持续待命中，下一场检测到 HUD 自动开打",
            "FOCUS_LOST": "失焦已暂停 · 已释放输入，切回游戏后自动继续",
            "EMERGENCY": "F9 急停 · 已释放输入",
            "OFF": "已停止 · 本次持续会话结束" if persistent else "已停手",
        }.get(state, state)
        if self.worker is not None and self.worker.isRunning():
            self.live_state.setText(state_text)
            pill_kind = (
                "战斗" if state == "ACTIVE"
                else "待命" if state in ("WAITING", "ENDED", "OFF")
                else "暂停" if state in ("HUD_GAP", "HUD_OCCLUDED", "FOCUS_LOST")
                else "停止"
            )
            pill_tone = (
                "green" if state == "ACTIVE"
                else "gold" if state in ("WAITING", "ENDED", "HUD_GAP", "HUD_OCCLUDED", "FOCUS_LOST")
                else "red"
            )
            self.live_pill.set_pill(
                f"● {pill_kind}",
                pill_tone,
            )
            self.live_action.setText("上一手：" + str(data.get("last_action", "—")))
            tactics_text = str(data.get("tactics") or "")
            if tactics_text:
                generic = data.get("generic_slots") or []
                suffix = (
                    " ｜ 当前通用槽位：" + "、".join(f"{s}号位" for s in generic)
                    if generic else " ｜ 四槽均有专属策略"
                )
                self.live_tactics.setText("实时策略：" + tactics_text + suffix)
            moves = data.get("moves") or []
            if moves:
                lines = []
                for m in moves[-3:]:
                    lines.append(f"{float(m.get('t', 0)):5.1f}s  {m.get('name', '')} → {m.get('action', '')}")
                self.live_moves.setText("最近判定：" + " ｜ ".join(lines))
            if state == "ACTIVE":
                self.banner.set_tone("green")
                self.banner.set_text("自动战斗中：检测到战斗 HUD 后已自动出手；结束后回待命并等下一场。F9 或「停止」结束本次会话。")
            elif state in ("HUD_GAP", "HUD_OCCLUDED"):
                self.banner.set_tone("yellow")
                self.banner.set_text("战斗过场 / HUD 暂不可见：已暂停输入；HUD 返回会继续，持续消失则回待命并等下一场。")
            elif state == "ENDED":
                self.banner.set_tone("green")
                self.banner.set_text("本场结束：已释放输入并回待命；无需再点启动，下一场检测到战斗 HUD 会自动开打。")
            elif state == "FOCUS_LOST":
                self.banner.set_tone("yellow")
                self.banner.set_text("游戏失焦：已释放全部输入并暂停；切回游戏后自动继续。F9 可结束持续会话。")
            elif state == "EMERGENCY":
                self.banner.set_tone("yellow")
                self.banner.set_text("F9 已结束本次持续会话：所有输入已释放；需要再次自动战斗时请重新点「一键作战」。")

    def stop_worker(self) -> None:
        if self.worker is None:
            return
        self.toast.show_text("正在停止并释放全部输入…", "gold")
        self.stop_btn.setEnabled(False)
        self._stop_worker_internal()

    def _stop_worker_internal(self) -> None:
        w = self.worker
        if w is not None and w.isRunning():
            w.stop()

    def _on_worker_event(self, text: str) -> None:
        self._event_lines.append(text)
        self._event_lines = self._event_lines[-30:]
        self.live_log.setText("\n".join(self._event_lines[-6:]))
        if "自动开战" in text or "开始自动战斗" in text:
            self.toast.show_text(text, "green")
        elif "剧情跳过：" in text and "点击" in text:
            self.toast.show_text(text, "gold")
        elif "战前复核：" in text and "通用槽位 " in text and "无 ·" not in text:
            self.toast.show_text(text, "gold")

    def _on_worker_failed(self, message: str) -> None:
        traceback_text = str(message)
        self.toast.show_text(traceback_text[:400], "red")
        self.banner.set_tone("red")
        self.banner.set_text("后台助手启动失败：" + traceback_text.splitlines()[0][:200])
        self._reset_controls_after_worker()

    def _on_worker_finished(self) -> None:
        self.worker = None
        self._finishing = False
        if self._worker_armed:
            self._show_report()
        self._reset_controls_after_worker()

    def _show_report(self) -> None:
        """Read the just-finished run's summary and show a compact battle report."""
        try:
            logs = sorted(
                self.host.paths.logs.glob("ui-run-*.jsonl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not logs:
                return
            records: list[dict[str, Any]] = []
            for line in logs[0].read_text(encoding="utf-8", errors="ignore").splitlines():
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
            summary = next(
                (r for r in reversed(records) if r.get("kind") == "summary"), None
            )
            events = [r for r in records if r.get("kind") == "event"]
            starts = [float(r["t"]) for r in events if r.get("event") == "battle_start"]
            ends = [float(r["t"]) for r in events if r.get("event") == "battle_end"]
            focus = [float(r["t"]) for r in events if r.get("event") == "focus_lost"]
            lines: list[str] = []
            if summary:
                acts = summary.get("actions") or {}
                fps = summary.get("effective_fps", 0.0)
                secs = summary.get("enabled_seconds", 0.0)
                boss = summary.get("boss_min_hp")
                enemy_total = int(summary.get("enemy_total", 0) or 0)
                enemy_defeated = int(summary.get("enemy_defeated", 0) or 0)
                continuous = bool(summary.get("continuous"))
                battle_starts = int(summary.get("battle_starts", len(starts)) or 0)
                head = (
                    f"{'本次持续会话战报' if continuous else '本局战报'}"
                    f" · 有效 fps {fps} · 自动时段 {secs:.0f}s"
                )
                if continuous:
                    head += f" · 开战 {battle_starts} 场"
                if enemy_total > 1:
                    # Multi-enemy (乱党的骚动): the top bar is only the locked
                    # target; the objective count is the real progress.
                    head += f" · 击败敌人 {enemy_defeated}/{enemy_total}"
                elif isinstance(boss, (int, float)) and boss > 0:
                    head += f" · Boss 最低 {boss * 100:.1f}%"
                lines.append(head)
                yellow_fu = sum(v for k, v in acts.items() if "黄后补防" in k)
                low_sw = sum(v for k, v in acts.items() if "低血切人" in k)
                lines.append(
                    f"Q {acts.get('绝技 Q', 0)} · E 长按 {acts.get('技能 E 长按', 0)}"
                    f" · 黄补防 {yellow_fu} · 低血切人 {low_sw}"
                )
                if continuous:
                    skip_clicks = int(summary.get("story_skip_clicks", 0) or 0)
                    lines.append(
                        f"剧情跳过点击 {skip_clicks} 次 · 失焦暂停 {len(focus)} 次"
                        f" · 结束原因 {summary.get('terminal_reason', '—')}"
                    )
                else:
                    timeline = ""
                    if starts:
                        timeline += f"开打 {starts[-1]:.0f}s"
                    if ends:
                        timeline += f" · 结束 {ends[-1]:.0f}s"
                    if focus:
                        timeline += f" · 失焦停手 {focus[-1]:.0f}s"
                    if timeline:
                        lines.append(timeline)
                frames_written = int(
                    ((summary.get("recorded_frames") or {}).get("written", 0)) or 0
                )
                if frames_written > 0:
                    lines.append(
                        f"日志：{logs[0].name}（完整 summary 在末行；调试复盘帧 {frames_written} 张在 data/evidence/runs）"
                    )
                else:
                    lines.append(f"日志：{logs[0].name}（完整 summary 在末行；复盘帧未开启）")
            else:
                lines.append(f"本局日志已保存：{logs[0].name}（未找到 summary）")
            self.report_label.setText("\n".join(lines))
            self.report_label.setVisible(True)
        except Exception:
            traceback.print_exc()

    def _reset_controls_after_worker(self) -> None:
        self._set_busy(False)
        self.fix_btn.setEnabled(True)
        self.reid_btn.setEnabled(True)
        self.stop_btn.setVisible(False)
        self.stop_btn.setEnabled(True)
        if self.live_frame.isVisible():
            self.live_pill.set_pill("● 已停手", "muted")

    def shutdown(self) -> None:
        w = self.worker
        if w is not None and w.isRunning():
            w.stop()
            w.wait(2800)
