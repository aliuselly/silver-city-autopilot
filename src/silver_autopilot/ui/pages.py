"""The five desktop pages: dashboard, image analysis, character library,
team planner, and sources/settings."""

from __future__ import annotations

import json
import ctypes
import traceback
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSpacerItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..analysis import AnalysisService
from ..knowledge import CharacterLibrary, builtin_principles, builtin_sources
from ..store import AppStore
from ..win32_input import find_window_by_title, foreground_window, window_rect
from . import theme as T
from .live_worker import LiveWorker
from .widgets import (
    AnalysisImageView,
    Card,
    DropZone,
    HLine,
    InfoBanner,
    PageHeader,
    Pill,
    PortraitBadge,
    SectionTitle,
    StepRow,
    VLine,
    hspacer,
    repolish,
    vspacer,
)


def _label(text: str, *, object_name: str | None = None, wrap: bool = False, selectable: bool = False) -> QLabel:
    lab = QLabel(text)
    if object_name:
        lab.setObjectName(object_name)
    lab.setWordWrap(wrap)
    if selectable:
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


def _btn(text: str, *, object_name: str | None = None, icon: str | None = None, icon_color: str = T.TEXT) -> QPushButton:
    b = QPushButton(text)
    if object_name:
        b.setObjectName(object_name)
    if icon:
        b.setIcon(T.qicon(icon, icon_color))
        b.setIconSize(QSize(16, 16))
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def _clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        child = item.layout()
        if child is not None:
            _clear_layout(child)


def _bullets(items: list[str], *, color: str = T.TEXT_SOFT, size: int = 12) -> QVBoxLayout:
    lay = QVBoxLayout()
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(7)
    for text in items:
        row = QHBoxLayout()
        row.setSpacing(8)
        dot = QLabel("•")
        dot.setStyleSheet(f"color: {T.GOLD}; font-size: {size}px;")
        dot.setFixedWidth(10)
        row.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop)
        t = _label(text, wrap=True, selectable=True)
        t.setStyleSheet(f"color: {color}; font-size: {size}px;")
        row.addWidget(t, 1)
        lay.addLayout(row)
    return lay


class ToastBar(QFrame):
    """Small in-program status line used instead of external dialogs/consoles."""

    def __init__(self, text: str = "", tone: str = "muted", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.addWidget(self.label)
        self.set_tone(tone)
        self.setVisible(bool(text))

    def set_tone(self, tone: str) -> None:
        colors = {
            "muted": (T.MUTED, T.SURFACE_SOFT, T.BORDER_SOFT),
            "gold": (T.GOLD_BRIGHT, T.GOLD_DEEP, "#5B4828"),
            "green": (T.GREEN, T.GREEN_SOFT, "#235441"),
            "red": ("#FFB3B6", T.RED_SOFT, "#643038"),
            "blue": (T.BLUE, T.BLUE_SOFT, "#285265"),
        }
        fg, bg, border = colors.get(tone, colors["muted"])
        self.setStyleSheet(f"QFrame {{ background: {bg}; border: 1px solid {border}; border-radius: 8px; }} QLabel {{ color: {fg}; font-size: 12px; }}")

    def show_text(self, text: str, tone: str = "muted") -> None:
        self.label.setText(text)
        self.set_tone(tone)
        self.setVisible(bool(text))


def _confidence_label(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value or "—")
    if v >= 0.8:
        return f"{v * 100:.0f}% 高"
    if v >= 0.5:
        return f"{v * 100:.0f}% 中"
    return f"{v * 100:.0f}% 低"


def _is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


# ============================================================================
# 1. 作战台
# ============================================================================
class DashboardPage(QWidget):
    def __init__(self, host) -> None:
        super().__init__()
        self.host: "MainWindow" = host
        self.worker: LiveWorker | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_image_path: str | None = None
        self._build()
        QTimer.singleShot(150, self.refresh_window_state)

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(18)

        header_row = QHBoxLayout()
        header = PageHeader(
            "COMMAND DECK · 作战台",
            "读懂战场，再出手。",
            "语义十字预警只响应真正的攻击提示；含顶部/贴边金色十字与红色十字；无十字的金色霸体/光晕与红色气息只记录、不触发。",
        )
        header_row.addWidget(header, 1)
        right = QVBoxLayout()
        right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.mode_pill = Pill("语义十字引擎 v3", "gold")
        right.addWidget(self.mode_pill, 0, Qt.AlignmentFlag.AlignRight)
        hint = _label("本地优先 · 联网仅按钮触发", object_name="Muted")
        right.addWidget(hint, 0, Qt.AlignmentFlag.AlignRight)
        header_row.addLayout(right)
        root.addLayout(header_row)

        # Stat cards ---------------------------------------------------------
        stats = QHBoxLayout()
        stats.setSpacing(14)
        self.win_card, self.win_value, self.win_hint = self._stat_card("游戏窗口", "检测中…", "SilverPalace · 只读识别")
        self.win_value.setStyleSheet(f"color: {T.TEXT}; font-size: 18px; font-weight: 600;")
        self.engine_card, self.engine_value, self.engine_hint = self._stat_card(
            "预警引擎", "语义十字 v3", "顶部/贴边金十字 → 识别；无十字霸体/红气息 → 抑制"
        )
        self.engine_value.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 18px; font-weight: 600;")
        self.team_card, self.team_value, self.team_hint = self._stat_card("当前队伍", "4 / 4 已配置", "1 菲斯 · 2 摩戈 · 3 阿芙 · 4 边沁")
        stats.addWidget(self.win_card, 1)
        stats.addWidget(self.engine_card, 1)
        stats.addWidget(self.team_card, 1)
        root.addLayout(stats)

        body = QHBoxLayout()
        body.setSpacing(16)
        # live panel ---------------------------------------------------------
        live_card = Card(margins=(22, 18, 22, 18), spacing=12)
        live_card.body.addWidget(SectionTitle("实时战场", "读取画面只做识别；真正出手需要启动后台助手并在游戏内按 F8 / F9"))
        self.preview = AnalysisImageView()
        self.preview.setMinimumHeight(330)
        self.preview.set_placeholder("尚未读取战场画面", "点击「读取当前画面」做一次只读快照；或去「图片分析」查看已上传截图。")
        live_card.body.addWidget(self.preview, 1)
        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.grab_btn = _btn("读取当前画面", object_name="Ghost", icon="image")
        self.grab_btn.clicked.connect(self._grab_once)
        self.worker_btn = _btn("启动后台战斗助手", object_name="Primary", icon="play", icon_color="#15120D")
        self.worker_btn.clicked.connect(self._toggle_worker)
        controls.addWidget(self.grab_btn)
        controls.addWidget(self.worker_btn)
        controls.addStretch(1)
        self.dashboard_toast = ToastBar("", "muted")
        controls.addWidget(self.dashboard_toast, 1)
        live_card.body.addLayout(controls)
        self.live_banner = InfoBanner(
            "后台助手启动后：切回游戏窗口 → F8 开启/关闭 → F9 随时急停。失焦、HUD 持续丢失和退出都会释放全部输入。",
            tone="gold",
            icon="shield",
        )
        live_card.body.addWidget(self.live_banner)
        body.addWidget(live_card, 7)

        # right column -------------------------------------------------------
        right_col = QVBoxLayout()
        right_col.setSpacing(14)
        judge = Card(margins=(20, 16, 20, 16), spacing=10)
        judge.body.addWidget(SectionTitle("当前判定", "来自最近一次画面 / 后台助手快照"))
        self.judge_rows: dict[str, QLabel] = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for i, (key, title) in enumerate(
            [
                ("cue", "攻击预警"),
                ("suppress", "霸体 / 气息"),
                ("prompt", "操作提示"),
                ("party", "角色识别"),
                ("hud", "战斗 HUD"),
                ("worker", "后台助手"),
            ]
        ):
            k = _label(title, object_name="Muted")
            k.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
            v = _label("—", wrap=True)
            v.setStyleSheet(f"color: {T.TEXT}; font-size: 12px; font-weight: 500;")
            grid.addWidget(k, i, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(v, i, 1, Qt.AlignmentFlag.AlignTop)
            grid.setColumnStretch(1, 1)
            self.judge_rows[key] = v
        judge.body.addLayout(grid)
        judge.body.addWidget(HLine())
        self.latest_action = _label("上一手：—", object_name="Soft", wrap=True)
        self.latest_action.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px;")
        judge.body.addWidget(self.latest_action)
        right_col.addWidget(judge)

        moves_card = Card(margins=(20, 16, 20, 16), spacing=8)
        moves_card.body.addWidget(SectionTitle("Boss 招数拆解 · 实时", "最近 8 条：预警 → 推荐反应；实际无伤/受击以录像与 HP 为准"))
        self.move_rows = QVBoxLayout()
        self.move_rows.setSpacing(6)
        self.move_placeholder = _label("启动后台助手后，这里会按时间显示每次 Boss 招数判定与推荐应对；金十字→右键短促化解，红闪→WASD+Shift 侧闪，无十字金体/红雾不按防御。", wrap=True)
        self.move_placeholder.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        self.move_rows.addWidget(self.move_placeholder)
        moves_card.body.addLayout(self.move_rows)
        right_col.addWidget(moves_card)

        principles = Card(margins=(20, 16, 20, 16), spacing=10)
        principles.body.addWidget(SectionTitle("本场原则", "比连招更重要的是不误判、不空资源"))
        principles.body.addLayout(
            _bullets(
                [
                    "带横纵亮束+亮核的红/金攻击十字（含顶部或贴边金色十字）才响应；无十字的金色霸体/光晕、红雾与受击红闪不触发防御。",
                    "红色十字 → 按 Boss 方向 WASD + Shift 侧闪（4 秒最多 2 次）；黄色十字 → 短促右键化解一次，不连按。",
                    "E 后出现金圈 + 双箭头 / HOLD → 长按左键；普通高亮左键 → 轻点；动态右键提示才按右键；提示串走完再换人。",
                ]
            )
        )
        btn_row = QHBoxLayout()
        go_plan = _btn("生成配队方案", object_name="Primary")
        go_plan.clicked.connect(lambda: self.host.navigate("planner"))
        go_analyze = _btn("去图片分析", object_name="Ghost")
        go_analyze.clicked.connect(lambda: self.host.navigate("analyze"))
        btn_row.addWidget(go_plan)
        btn_row.addWidget(go_analyze)
        btn_row.addStretch(1)
        principles.body.addLayout(btn_row)
        right_col.addWidget(principles)
        right_col.addStretch(1)
        body.addLayout(right_col, 5)
        root.addLayout(body, 1)

    def _stat_card(self, title: str, value: str, hint: str) -> tuple[Card, QLabel, QLabel]:
        card = Card(margins=(18, 14, 18, 14), spacing=5)
        t = _label(title)
        t.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        v = _label(value)
        v.setStyleSheet(f"color: {T.TEXT}; font-size: 18px; font-weight: 600;")
        h = _label(hint, wrap=True)
        h.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 11px;")
        card.body.addWidget(t)
        card.body.addWidget(v)
        card.body.addWidget(h)
        return card, v, h

    # --------------------------------------------------------------- behaviours
    def refresh_window_state(self) -> None:
        hwnd = find_window_by_title("SilverPalace") or 0
        if hwnd:
            try:
                rect = window_rect(hwnd)
                w, h = rect[2] - rect[0], rect[3] - rect[1]
                self.win_value.setText("已找到 SilverPalace")
                self.win_value.setStyleSheet(f"color: {T.GREEN}; font-size: 18px; font-weight: 600;")
                self.win_hint.setText(f"{w}×{h} · 全屏窗口已就绪")
            except Exception:
                self.win_value.setText("已找到 SilverPalace")
                self.win_hint.setText("窗口存在；点击读取当前画面验证")
        else:
            self.win_value.setText("未检测到游戏窗口")
            self.win_value.setStyleSheet(f"color: {T.MUTED}; font-size: 18px; font-weight: 600;")
            self.win_hint.setText("打开游戏后点「读取当前画面」或重新进入本页")
        self.refresh_party()

    def refresh_party(self) -> None:
        ids = self.host.store.party_ids()
        cards = [self.host.library.get(cid) for cid in ids]
        names = [f"{i} {c['name'] if c else '空位'}" for i, c in enumerate(cards, 1)]
        self.team_hint.setText(" · ".join(names))
        self.team_value.setText(f"{sum(1 for c in cards if c)} / 4 已配置")
        if self._last_result:
            self._apply_analysis_to_ui(self._last_result)

    def _grab_once(self) -> None:
        hwnd = find_window_by_title("SilverPalace") or 0
        if not hwnd:
            self.dashboard_toast.show_text("没有找到 SilverPalace 窗口。请先打开游戏。", "red")
            return
        try:
            from ..capture import ScreenCapture

            with ScreenCapture() as screen:
                frame = screen.grab()
            in_game = foreground_window() == hwnd
            result = self.host.analysis_service.analyze_frame(frame, image_name="当前画面", image_path="")
            self._last_result = result
            self._last_image_path = None
            self.host.set_last_analysis(result, None)
            self._apply_analysis_to_ui(result)
            if in_game:
                self.dashboard_toast.show_text("已读取当前游戏画面（只读，没有发送任何输入）。", "green")
            else:
                self.dashboard_toast.show_text(
                    "已抓取主屏；检测到游戏当前不在前台，画面可能是本程序。请切回游戏后用「后台助手」或延迟抓取。", "gold"
                )
        except Exception as exc:
            self.dashboard_toast.show_text(f"读取失败：{type(exc).__name__}: {exc}", "red")

    def set_analysis_preview(self, result: dict[str, Any], image_path: str | None) -> None:
        self._last_result = result
        self._last_image_path = image_path
        if image_path and Path(image_path).exists():
            self.preview.set_image(image_path)
        else:
            self.preview.set_image(None)
            self.preview.set_placeholder("已读取当前画面", "预览在读取时未保存；判定结果见右侧。")
        self._apply_analysis_to_ui(result)

    def _apply_analysis_to_ui(self, result: dict[str, Any]) -> None:
        if not self._last_result:
            return
        tele = result.get("telegraph") or {}
        label = tele.get("label", "—")
        cue = tele.get("cue")
        self.judge_rows["cue"].setText(label)
        color = tele.get("color", T.TEXT)
        self.judge_rows["cue"].setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")
        obs = tele.get("observation", "none")
        if obs in ("boss_yellow_armor", "yellow_haze"):
            sup = "黄色霸体 / 金色光晕（无十字）· 已忽略，不按右键"
            self.judge_rows["suppress"].setText(sup)
            self.judge_rows["suppress"].setStyleSheet(f"color: {T.GOLD}; font-size: 12px;")
        elif obs == "red_aura":
            self.judge_rows["suppress"].setText("红色气息 / 受击光效 · 已忽略，不闪避")
            self.judge_rows["suppress"].setStyleSheet(f"color: {T.RED}; font-size: 12px;")
        else:
            self.judge_rows["suppress"].setText("未发现需抑制的霸体 / 气息")
            self.judge_rows["suppress"].setStyleSheet(f"color: {T.MUTED}; font-size: 12px;")
        pl = result.get("prompt_label", "")
        self.judge_rows["prompt"].setText(pl or ("无动态提示" if result.get("battle_visible") else "—"))
        self.judge_rows["prompt"].setStyleSheet(
            f"color: {T.GOLD_BRIGHT if pl else T.MUTED}; font-size: 12px; font-weight: {600 if pl else 400};"
        )
        party = result.get("party") or []
        names = [f"{p.get('slot') or ''} {p.get('name', '?')}".strip() for p in party if p.get("accepted")]
        self.judge_rows["party"].setText(" / ".join(names) if names else "—")
        self.judge_rows["hud"].setText(
            ("战斗 HUD 已确认" if result.get("battle_visible") else ("教程页 / 非战斗" if result.get("scene") == "tutorial" else "未确认战斗 HUD"))
        )
        if image_path := self._last_image_path:
            self.preview.set_image(image_path)
            self.preview.set_overlays(result.get("overlays", []))
        self.latest_action.setText(f"上一手：{result.get('summary', '—')}")

    def _toggle_worker(self) -> None:
        oc = getattr(self.host, "oneclick_page", None)
        if oc is not None and oc.worker is not None and oc.worker.isRunning():
            self.dashboard_toast.show_text(
                "一键作战的后台会话正在运行；请先到「一键作战」停止它，再使用高级模式的 F8 助手。",
                "gold",
            )
            return
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker_btn.setText("正在停止…")
            self.worker_btn.setEnabled(False)
            self.dashboard_toast.show_text("正在停止后台助手并释放全部输入…", "gold")
            return
        hwnd = find_window_by_title("SilverPalace") or 0
        if not hwnd:
            self.dashboard_toast.show_text("没有找到 SilverPalace 窗口；后台助手未启动。", "red")
            return
        if not _is_admin():
            self.dashboard_toast.show_text(
                "后台战斗助手需要管理员权限：请关闭本程序后重新双击 SilverTactics.exe，并在 UAC 弹窗点“是”（本程序默认以管理员运行，不再使用 .cmd 启动器）。",
                "red",
            )
            self.judge_rows["worker"].setText("需要管理员权限")
            self.judge_rows["worker"].setStyleSheet(f"color: {T.RED}; font-size: 12px;")
            return
        self.worker = LiveWorker(
            hwnd,
            self.host.paths.logs,
            self.host.store.state.get("settings", {}),
            party_ids=self.host.store.party_ids(),
            party_provider=self.host.store.party_ids,
            party_names_provider=lambda ids: [
                (self.host.library.get(cid) or {}).get("name") if cid else None
                for cid in ids
            ],
        )
        self.worker.update.connect(self._on_worker_update)
        self.worker.event.connect(self._on_worker_event)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.finished_clean.connect(self._on_worker_finished)
        self.worker_btn.setText("停止后台助手")
        self.dashboard_toast.show_text("后台助手已启动：请切回游戏窗口，按 F8 开始 / 关闭，F9 急停。", "gold")
        self.judge_rows["worker"].setText("已启动，等待 F8")
        self.judge_rows["worker"].setStyleSheet(f"color: {T.GOLD}; font-size: 12px;")
        self.worker.start()

    def _on_worker_update(self, data: dict[str, Any]) -> None:
        state = data.get("state", "OFF")
        enabled = data.get("enabled", False)
        self.judge_rows["worker"].setText(f"{'运行中' if enabled else '待命'} · {state}")
        self.judge_rows["worker"].setStyleSheet(
            f"color: {T.GREEN if enabled else T.GOLD}; font-size: 12px;"
        )
        self.latest_action.setText(f"上一手：{data.get('last_action', '—')}")
        obs = data.get("observation", "none")
        if obs in ("boss_yellow_armor", "yellow_haze"):
            self.judge_rows["suppress"].setText("黄色霸体 / 金色光晕（无十字）· 已忽略，不按右键")
            self.judge_rows["suppress"].setStyleSheet(f"color: {T.GOLD}; font-size: 12px;")
        elif obs == "red_aura":
            self.judge_rows["suppress"].setText("红色气息 / 受击光效 · 已忽略，不闪避")
            self.judge_rows["suppress"].setStyleSheet(f"color: {T.RED}; font-size: 12px;")
        cue = data.get("attack_cue")
        if cue == "yellow":
            self.judge_rows["cue"].setText("黄色攻击十字 · 可化解")
            self.judge_rows["cue"].setStyleSheet(f"color: {T.YELLOW}; font-size: 12px; font-weight: 600;")
        elif cue == "red":
            self.judge_rows["cue"].setText("红色攻击十字 · 应闪避")
            self.judge_rows["cue"].setStyleSheet(f"color: {T.RED}; font-size: 12px; font-weight: 600;")
        elif enabled:
            self.judge_rows["cue"].setText("无攻击预警")
            self.judge_rows["cue"].setStyleSheet(f"color: {T.MUTED}; font-size: 12px;")
        pl = data.get("prompt_label", "")
        if enabled:
            self.judge_rows["prompt"].setText(pl or "无动态提示")
            self.judge_rows["prompt"].setStyleSheet(
                f"color: {T.GOLD_BRIGHT if pl else T.MUTED}; font-size: 12px; font-weight: {600 if pl else 400};"
            )
            self.judge_rows["hud"].setText("战斗 HUD 已确认" if data.get("timer_visible") else "等待 / 战斗中")
            self.judge_rows["hud"].setStyleSheet(f"color: {T.TEXT}; font-size: 12px;")
        moves = data.get("moves") or []
        if moves:
            _clear_layout(self.move_rows)
            tone_color = {"yellow": T.YELLOW, "red": T.RED, "gold": T.GOLD_BRIGHT, "blue": T.BLUE, "muted": T.TEXT_SOFT}
            for m in moves[-7:][::-1]:
                row = QHBoxLayout()
                row.setSpacing(6)
                t = _label(f"{float(m.get('t', 0)):6.1f}s", object_name="Muted")
                t.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
                t.setFixedWidth(46)
                row.addWidget(t, 0, Qt.AlignmentFlag.AlignTop)
                text = f"{m.get('name', '')} → {m.get('action', '')}"
                if isinstance(m.get("dodge"), dict):
                    text += f"（{m['dodge'].get('key', '')}：{m['dodge'].get('reason', '')}）"
                lab = _label(text, wrap=True)
                lab.setStyleSheet(f"color: {tone_color.get(str(m.get('tone', 'muted')), T.TEXT_SOFT)}; font-size: 11px;")
                row.addWidget(lab, 1)
                self.move_rows.addLayout(row)

    def _on_worker_event(self, text: str) -> None:
        self.dashboard_toast.show_text(text, "muted")

    def _on_worker_failed(self, message: str) -> None:
        self.dashboard_toast.show_text(message, "red")
        self.judge_rows["worker"].setText("启动失败")
        self.judge_rows["worker"].setStyleSheet(f"color: {T.RED}; font-size: 12px;")

    def _on_worker_finished(self) -> None:
        self.worker = None
        self.worker_btn.setText("启动后台战斗助手")
        self.worker_btn.setEnabled(True)
        self.judge_rows["worker"].setText("未启动")
        self.judge_rows["worker"].setStyleSheet(f"color: {T.MUTED}; font-size: 12px;")

    def shutdown(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2500)


# ============================================================================
# 2. 图片分析
# ============================================================================
class AnalyzePage(QWidget):
    def __init__(self, host) -> None:
        super().__init__()
        self.host: "MainWindow" = host
        self.current_result: dict[str, Any] | None = None
        self.current_image_path: str | None = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(16)
        top = QHBoxLayout()
        header = PageHeader(
            "VISION LAB · 图片分析",
            "把画面交给程序，让它说清楚看到了什么。",
            "战斗实机：预警语义 / 角色头像识别 / 实时提示；角色教程：离线 OCR 提取操作步骤，可一键存入角色库。",
        )
        top.addWidget(header, 1)
        actions = QVBoxLayout()
        actions.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.upload_btn = _btn("上传图片", object_name="Primary", icon="upload", icon_color="#15120D")
        self.upload_btn.clicked.connect(self.prompt_upload)
        actions.addWidget(self.upload_btn, 0, Qt.AlignmentFlag.AlignRight)
        saved_pill = Pill("自动保存到 data/analyses", "muted")
        actions.addWidget(saved_pill, 0, Qt.AlignmentFlag.AlignRight)
        top.addLayout(actions)
        root.addLayout(top)

        samples_row = QHBoxLayout()
        samples_row.setSpacing(8)
        lab = _label("示例：", object_name="Muted")
        samples_row.addWidget(lab)
        for title, filename in [
            ("Boss 金色范围斩", "boss_golden_cross.jpg"),
            ("Boss 金色晶体/霸体", "boss_gold_armor.jpg"),
            ("Boss 红色气息", "boss_red_aura.jpg"),
            ("菲斯教程（图4）", "feisi_tutorial.jpg"),
            ("摩戈教程（图5）", "moge_tutorial.jpg"),
        ]:
            b = _btn(title, object_name="Ghost")
            b.setStyleSheet(f"QPushButton {{ padding: 5px 10px; font-size: 11px; }}")
            b.clicked.connect(lambda checked=False, f=filename: self.load_sample(f))
            samples_row.addWidget(b)
        samples_row.addStretch(1)
        root.addLayout(samples_row)

        split = QHBoxLayout()
        split.setSpacing(16)
        # left: canvas --------------------------------------------------------
        left_card = Card(margins=(16, 16, 16, 14), spacing=10)
        self.drop_zone = DropZone()
        self.drop_zone.clicked.connect(self.prompt_upload)
        self.drop_zone.fileDropped.connect(self._on_dropped)
        left_card.body.addWidget(self.drop_zone)
        self.image_view = AnalysisImageView()
        self.image_view.setMinimumHeight(520)
        self.image_view.setVisible(False)
        left_card.body.addWidget(self.image_view, 1)
        under = QHBoxLayout()
        under.setSpacing(10)
        self.file_label = _label("尚未选择图片", object_name="Muted", wrap=True)
        self.file_label.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        under.addWidget(self.file_label, 1)
        self.overlay_check = QCheckBox("显示识别框")
        self.overlay_check.setChecked(True)
        self.overlay_check.stateChanged.connect(self._refresh_overlay_visibility)
        under.addWidget(self.overlay_check)
        self.replace_btn = _btn("更换图片", object_name="Ghost")
        self.replace_btn.clicked.connect(self.prompt_upload)
        self.replace_btn.setVisible(False)
        under.addWidget(self.replace_btn)
        left_card.body.addLayout(under)
        self.toast = ToastBar("", "muted")
        left_card.body.addWidget(self.toast)
        split.addWidget(left_card, 6)

        # right: results ------------------------------------------------------
        right_card = Card(margins=(20, 16, 20, 16), spacing=10)
        right_card.setMinimumWidth(430)
        self.result_title = SectionTitle("识别结果", "上传或拖入图片后，这里会显示完整判断与可执行动作")
        right_card.body.addWidget(self.result_title)
        self.result_scroll_host = QVBoxLayout()
        self.result_scroll_host.setContentsMargins(0, 0, 0, 0)
        self.result_scroll_host.setSpacing(10)
        right_card.body.addLayout(self.result_scroll_host)
        self._render_empty()
        split.addWidget(right_card, 5)
        root.addLayout(split, 1)

    # --------------------------------------------------------------- data flows
    def _render_empty(self) -> None:
        _clear_layout(self.result_scroll_host)
        box = QFrame()
        box.setObjectName("CardSoft")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(8)
        ico = QLabel()
        ico.setPixmap(T.icon_pixmap("eye", 30, T.GOLD, 1.5))
        lay.addWidget(ico)
        lay.addWidget(_label("等待一张截图", object_name="SectionTitle"))
        lay.addWidget(
            _label(
                "可以上传：Boss 战截图、普通战斗、带高亮提示的画面，或菲斯/摩戈这类角色教程页。所有分析都在本程序内显示，图片存入 data/uploads。",
                object_name="Muted",
                wrap=True,
            )
        )
        self.result_scroll_host.addWidget(box)
        self.result_scroll_host.addStretch(1)

    def prompt_upload(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要分析的图片",
            str(self.host.paths.uploads if self.host.paths.uploads.exists() else Path.cwd()),
            "图片 (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self.load_path(path, copy_to_uploads=True)

    def _on_dropped(self, path: str) -> None:
        self.load_path(path, copy_to_uploads=True)

    def load_sample(self, filename: str) -> None:
        stored = self.host.store.import_bundled_sample(filename)
        if stored is None:
            self.toast.show_text(f"示例图片不存在：{filename}", "red")
            return
        self.load_path(stored, copy_to_uploads=False, display_name=filename)

    def load_path(self, path: str | Path, *, copy_to_uploads: bool = True, display_name: str | None = None) -> None:
        try:
            original_name = display_name or Path(path).name
            if copy_to_uploads:
                stored = self.host.store.save_upload(path)
            else:
                stored = Path(path)
            self.current_image_path = str(stored)
            self.drop_zone.setVisible(False)
            self.image_view.setVisible(True)
            self.replace_btn.setVisible(True)
            self.overlay_check.setVisible(True)
            self.image_view.set_image(stored)
            self.file_label.setText(f"{original_name}  ·  已复制到程序 data/uploads  ·  {stored.name}")
            self.toast.show_text("正在分析：预警结构 / 角色头像 / 动态提示 / OCR…（通常 2–6 秒）", "gold")
            self.upload_btn.setEnabled(False)
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            QGuiApplication.processEvents()
            result = self.host.analysis_service.analyze_path(stored, name=original_name)
            saved = self.host.store.save_analysis(result)
            self.current_result = saved
            self.host.set_last_analysis(saved, str(stored))
            self._render_result(saved)
            self.toast.show_text(f"分析完成：{saved.get('summary', '')}（已保存，记录 ID {saved.get('id', '')}）", "green")
        except Exception as exc:
            traceback.print_exc()
            self.toast.show_text(f"分析失败：{type(exc).__name__}: {exc}", "red")
        finally:
            self.upload_btn.setEnabled(True)
            QGuiApplication.restoreOverrideCursor()
            QGuiApplication.processEvents()

    def _refresh_overlay_visibility(self) -> None:
        if not self.current_result:
            return
        if self.overlay_check.isChecked():
            self.image_view.set_overlays(self.current_result.get("overlays", []))
        else:
            self.image_view.set_overlays([])

    # --------------------------------------------------------------- rendering
    def _render_result(self, result: dict[str, Any]) -> None:
        _clear_layout(self.result_scroll_host)
        tele = result.get("telegraph") or {}
        obs = tele.get("observation", "none")
        tone = {"attack_yellow": "yellow", "attack_red": "red", "attack_blue": "blue", "boss_yellow_armor": "gold", "yellow_haze": "gold", "red_aura": "red"}.get(obs, "muted")
        # ---- verdict card
        verdict = QFrame()
        verdict.setObjectName("CardSoft")
        vl = QVBoxLayout(verdict)
        vl.setContentsMargins(16, 14, 16, 14)
        vl.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(Pill("预警语义", "muted"))
        top.addWidget(Pill(result.get("scene_label", "—"), "blue"))
        top.addStretch(1)
        conf = tele.get("confidence", 0)
        top.addWidget(Pill(f"置信 {_confidence_label(conf)}" if conf else "无预警", "muted"))
        vl.addLayout(top)
        tl = _label(tele.get("label", "无攻击预警"))
        tl.setStyleSheet(f"color: {tele.get('color', T.TEXT)}; font-family: '{T.FONT_SERIF}'; font-size: 21px; font-weight: 600;")
        tl.setWordWrap(True)
        vl.addWidget(tl)
        act = _label(tele.get("action", ""))
        act.setWordWrap(True)
        act.setStyleSheet(f"color: {T.TEXT}; font-size: 13px; font-weight: 500;")
        vl.addWidget(act)
        for reason in (tele.get("reasons") or [])[:3]:
            rl = _label("· " + reason, wrap=True)
            rl.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px;")
            vl.addWidget(rl)
        if result.get("notes"):
            for note in result["notes"][:3]:
                nl = _label("注：" + note, wrap=True)
                nl.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
                vl.addWidget(nl)
        self.result_scroll_host.addWidget(verdict)
        self.image_view.set_overlays(result.get("overlays", []) if self.overlay_check.isChecked() else [])

        # ---- tutorial result
        tutorial = result.get("tutorial")
        if tutorial:
            self._render_tutorial(tutorial)

        # ---- battle / boss evidence
        if result.get("battle_visible") or (result.get("party") and result.get("party_source") == "wheel"):
            self._render_battle(result)

        self.result_scroll_host.addStretch(1)

    def _section_card(self, title: str, caption: str = "") -> tuple[QFrame, QVBoxLayout]:
        box = QFrame()
        box.setObjectName("CardSoft")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(16, 13, 16, 13)
        lay.setSpacing(8)
        lay.addWidget(SectionTitle(title, caption))
        return box, lay

    def _render_tutorial(self, tutorial: dict[str, Any]) -> None:
        cid = tutorial.get("character_id")
        box, lay = self._section_card(
            f"教程步骤 · {tutorial.get('character_name') or '未知角色'}",
            f"OCR 读取 {tutorial.get('ocr_line_count', 0)} 行；字符身份：{tutorial.get('character_match', 'none')}",
        )
        steps = tutorial.get("steps") or []
        if not steps:
            lay.addWidget(InfoBanner("这页教程没有解析出可执行步骤；可查看 OCR 原文后手动编辑角色卡。", tone="yellow", icon="warning"))
        for step in steps:
            lay.addWidget(
                StepRow(
                    int(step.get("order", 0)),
                    str(step.get("title", "")),
                    str(step.get("detail", "")),
                    input_hint=str(step.get("input", "")),
                    color=T.GOLD,
                    tags=[str(x) for x in step.get("tags", [])][:4],
                )
            )
        for sec in tutorial.get("sections", []):
            if sec.get("heading") and sec.get("description"):
                cap = _label(f"{sec['heading']}：{sec['description']}", wrap=True)
                cap.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
                lay.addWidget(cap)
        btnrow = QHBoxLayout()
        append_btn = _btn("追加到角色卡", object_name="Primary", icon="check", icon_color="#15120D")
        append_btn.clicked.connect(lambda: self._save_tutorial(tutorial, replace=False))
        replace_btn = _btn("覆盖为教程步骤", object_name="Ghost")
        replace_btn.clicked.connect(lambda: self._save_tutorial(tutorial, replace=True))
        btnrow.addWidget(append_btn)
        btnrow.addWidget(replace_btn)
        btnrow.addStretch(1)
        lay.addLayout(btnrow)
        # raw OCR collapsible
        raw = str(tutorial.get("raw_text", "")).strip()
        if raw:
            toggle = _btn("查看 OCR 原文", object_name="Link")
            raw_edit = QPlainTextEdit()
            raw_edit.setReadOnly(True)
            raw_edit.setPlainText(raw)
            raw_edit.setFixedHeight(150)
            raw_edit.setVisible(False)
            toggle.clicked.connect(lambda: (raw_edit.setVisible(not raw_edit.isVisible()), toggle.setText("收起 OCR 原文" if raw_edit.isVisible() else "查看 OCR 原文")))
            lay.addWidget(toggle)
            lay.addWidget(raw_edit)
        if cid:
            card = self.host.library.get(cid)
            if card:
                note = _label(f"当前角色卡：{card.get('name')} · {card.get('role', '')} · 已 {len(card.get('steps', []))} 步", object_name="Muted", wrap=True)
                note.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
                lay.addWidget(note)
        self.result_scroll_host.addWidget(box)

    def _save_tutorial(self, tutorial: dict[str, Any], *, replace: bool) -> None:
        cid = tutorial.get("character_id")
        if not cid:
            self.toast.show_text("没能识别出这页教程属于哪位角色；请上传显示角色名的完整教程页。", "red")
            return
        steps = tutorial.get("steps") or []
        if not steps:
            self.toast.show_text("没有可保存的步骤。", "red")
            return
        try:
            card = self.host.library.add_steps(
                str(cid),
                steps,
                source_id="user_upload",
                notes=f"来自上传教程截图（{self.file_label.text().split('  ·  ')[0]}）",
                replace=replace,
            )
            self.host.refresh_chrome()
            self.host.characters_page.reload(select_id=str(cid))
            self.toast.show_text(f"已{'覆盖' if replace else '追加'}到 {card.get('name')} 角色卡：现有 {len(card.get('steps', []))} 步。可到「角色与操作库」编辑。", "green")
        except Exception as exc:
            self.toast.show_text(f"保存失败：{type(exc).__name__}: {exc}", "red")

    def _render_battle(self, result: dict[str, Any]) -> None:
        hud = result.get("hud") or {}
        prompt = result.get("prompts") or {}
        # ---- HUD card
        box, lay = self._section_card("场景与 HUD", "识别依据；不直接读取内存 / 隐藏数值")
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        entries = [
            ("战斗 HUD", "已确认" if hud.get("battle_visible") else "未确认"),
            ("计时器", "可见" if hud.get("timer_visible") else "—"),
            ("锁定", "已锁" if hud.get("locked") else "未锁 / 未识别"),
            ("反应釜", "就绪" if hud.get("reaction_ready") else "蓄能"),
            ("Q", "就绪" if hud.get("q_ready") else "未就绪"),
            ("HP", "低血" if hud.get("hp_low") else ("倒下" if hud.get("hp_dead") else "正常")),
        ]
        for i, (k, v) in enumerate(entries):
            kl = _label(k, object_name="Muted")
            kl.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
            vl = _label(v)
            vl.setStyleSheet(f"color: {T.TEXT}; font-size: 12px;")
            grid.addWidget(kl, i // 3, (i % 3) * 2)
            grid.addWidget(vl, i // 3, (i % 3) * 2 + 1)
        lay.addLayout(grid)
        self.result_scroll_host.addWidget(box)

        # ---- prompt card
        if result.get("prompt_label") or prompt.get("any") or prompt.get("kinds"):
            pbox, play = self._section_card("实时操作提示", "旧版把右键徽章当左键短点、漏掉底部 HOLD；现已按类型识别")
            pl = _label(result.get("prompt_label") or " / ".join(prompt.get("kinds", [])))
            pl.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 15px; font-weight: 600;")
            pl.setWordWrap(True)
            play.addWidget(pl)
            if prompt.get("highlighted_combo"):
                play.addWidget(InfoBanner("检测到金色连招圈 + 双箭头：这是长按左键（重击/蓄力类）提示，应按住直到提示消失。", tone="gold", icon="spark"))
            if prompt.get("prompt_left_hold"):
                play.addWidget(InfoBanner("响应：mouse_down(left) → 至少保持 0.55s，提示消失即松开（最长 1.2s）；期间不普攻/E/Q/前进，遇红黄预警先松手。", tone="green", icon="check"))
            elif prompt.get("prompt_right_tap"):
                play.addWidget(InfoBanner("检测到右键类提示：一次短按右键（0.08s），按签名去重，不连点。", tone="blue", icon="shield"))
            elif prompt.get("prompt_left_tap"):
                play.addWidget(InfoBanner("普通左键高亮提示：轻点左键并等待下一步，间隔 ≥0.22s；提示串结束 0.45s 后再换人。", tone="green", icon="check"))
            raw_badges = prompt.get("badges") or []
            if raw_badges:
                txt = "；".join(
                    f"{'左键' if b.get('button') == 'left' else '右键'}徽章 {b.get('score', 0):.2f} · {'长按' if b.get('hold') else '短按'}"
                    for b in raw_badges
                )
                bl = _label("检测到：" + txt, wrap=True)
                bl.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
                play.addWidget(bl)
            self.result_scroll_host.addWidget(pbox)

        # ---- party card
        party = result.get("party") or []
        box, lay = self._section_card("角色识别 · 按头像而不是按站位", "轮盘：顶=1号位、左=2号位、下=3号位、右=4号位；角色身份与位置解耦")
        if not party:
            lay.addWidget(InfoBanner("这帧没有识别到轮盘；如果是特写裁剪图，请上传包含左下角搭档轮盘的整屏截图。", tone="muted", icon="eye"))
        else:
            row = QHBoxLayout()
            row.setSpacing(10)
            for p in party:
                card = self.host.library.get(p.get("character_id")) if p.get("character_id") else None
                cell = QFrame()
                cell.setObjectName("CardSoft")
                cl = QVBoxLayout(cell)
                cl.setContentsMargins(8, 8, 8, 8)
                cl.setSpacing(4)
                badge = PortraitBadge(slot=p.get("slot") if p.get("slot") is not None else None, size=48)
                badge.set_character(card, active=False, dimmed=p.get("alive") is False, confidence=p.get("confidence"))
                cl.addWidget(badge, 0, Qt.AlignmentFlag.AlignCenter)
                nm = _label(p.get("name", "?"))
                nm.setAlignment(Qt.AlignmentFlag.AlignCenter)
                nm.setStyleSheet(f"color: {T.TEXT}; font-size: 12px; font-weight: 600;")
                cl.addWidget(nm)
                conf = float(p.get("confidence", 0) or 0)
                sub = _label(f"{p.get('slot_label', '')} · {conf * 100:.0f}%" if p.get("slot") else f"教程角色 · {conf * 100:.0f}%")
                sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
                sub.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
                sub.setWordWrap(True)
                cl.addWidget(sub)
                row.addWidget(cell, 1)
            lay.addLayout(row)
            suggested = result.get("suggested_slots")
            if suggested and any(suggested):
                use = _btn("按识别队伍生成配队方案", object_name="Primary", icon="plan", icon_color="#15120D")
                use.clicked.connect(lambda: self._use_party(suggested))
                lay.addWidget(use)
        self.result_scroll_host.addWidget(box)

        # ---- evidence card
        box, lay = self._section_card("判定依据", "语义十字：两侧对称横纵光束 + 交点亮核 / 遮蔽核；颜色能量只作遥测")
        metrics = [
            ("黄色十字分", tele_num(result, "yellow_cross_score")),
            ("红色十字分", tele_num(result, "red_cross_score")),
            ("顶部金色占比", tele_num(result, "top_gold_fraction") + "%"),
            ("战场红色占比", tele_num(result, "arena_red_fraction") + "%"),
            ("横臂填充 / 跨度", f"{result.get('telegraph', {}).get('row_fill', 0):.2f} / {result.get('telegraph', {}).get('row_span', 0):.2f}"),
            ("纵臂填充 / 跨度", f"{result.get('telegraph', {}).get('col_fill', 0):.2f} / {result.get('telegraph', {}).get('col_span', 0):.2f}"),
            ("交点核密度", f"{result.get('telegraph', {}).get('core_density', 0):.2f}"),
            ("横/纵短臂", f"{result.get('telegraph', {}).get('h_arm_min', 0):.2f} / {result.get('telegraph', {}).get('v_arm_min', 0):.2f}"),
        ]
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(4)
        for i, (k, v) in enumerate(metrics):
            kl = _label(k)
            kl.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
            vl = _label(str(v))
            vl.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px; font-family: Consolas, monospace;")
            g.addWidget(kl, i // 2, (i % 2) * 2)
            g.addWidget(vl, i // 2, (i % 2) * 2 + 1)
        lay.addLayout(g)
        self.result_scroll_host.addWidget(box)

    def _use_party(self, ids: list[str | None]) -> None:
        self.host.store.set_party_ids(ids)
        self.host.refresh_chrome()
        self.host.planner_page.sync_from_store()
        self.host.navigate("planner")
        self.host.planner_page.generate()


def tele_num(result: dict[str, Any], key: str) -> str:
    t = result.get("telegraph") or {}
    try:
        return f"{float(t.get(key, 0)):.2f}"
    except Exception:
        return "0"


# ============================================================================
# 3. 角色与操作库
# ============================================================================
class CharacterEditDialog(QDialog):
    def __init__(self, card: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"编辑角色卡 · {card.get('name', '')}")
        self.setMinimumWidth(680)
        self.card = card
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(12)
        root.addWidget(_label("编辑角色卡", object_name="SectionTitle"))
        hint = _label("步骤每行一条：标题 | 输入方式 | 详细说明。修改会写入程序目录 data/characters_user.json，不覆盖内置数据。", object_name="Muted", wrap=True)
        root.addWidget(hint)
        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        self.name_edit = QLineEdit(card.get("name", ""))
        self.role_edit = QLineEdit(card.get("role", ""))
        self.tagline_edit = QLineEdit(card.get("tagline", ""))
        self.resource_edit = QLineEdit(card.get("resource", ""))
        for i, (label, widget) in enumerate(
            [("角色名", self.name_edit), ("定位", self.role_edit), ("一句话思路", self.tagline_edit), ("个人资源", self.resource_edit)]
        ):
            form.addWidget(_label(label, object_name="Muted"), i, 0)
            form.addWidget(widget, i, 1)
        form.setColumnStretch(1, 1)
        root.addLayout(form)
        root.addWidget(_label("角色说明", object_name="Muted"))
        self.summary_edit = QPlainTextEdit(card.get("summary", ""))
        self.summary_edit.setFixedHeight(84)
        root.addWidget(self.summary_edit)
        root.addWidget(_label("操作步骤（每行：标题 | 输入方式 | 详细说明）", object_name="Muted"))
        self.steps_edit = QPlainTextEdit()
        self.steps_edit.setFixedHeight(160)
        self.steps_edit.setPlainText(
            "\n".join(
                f"{s.get('title', '')} | {s.get('input', '')} | {s.get('detail', '')}".replace("\n", " ")
                for s in card.get("steps", [])
            )
        )
        root.addWidget(self.steps_edit)
        root.addWidget(_label("实战要点（每行一条）", object_name="Muted"))
        self.tips_edit = QPlainTextEdit("\n".join(card.get("tips", [])))
        self.tips_edit.setFixedHeight(84)
        root.addWidget(self.tips_edit)
        root.addWidget(_label("待补全 / 不确定（每行一条）", object_name="Muted"))
        self.missing_edit = QPlainTextEdit("\n".join(card.get("missing", [])))
        self.missing_edit.setFixedHeight(60)
        root.addWidget(self.missing_edit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存到角色库")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _accept(self) -> None:
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "缺少角色名", "角色名不能为空。")
            return
        self.accept()

    def result_fields(self) -> dict[str, Any]:
        old_by_title = {str(s.get("title", "")): s for s in self.card.get("steps", [])}
        steps: list[dict[str, Any]] = []
        for raw in self.steps_edit.toPlainText().splitlines():
            line = raw.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split("|", 2)]
            while len(parts) < 3:
                parts.append("")
            title, inp, detail = parts[0], parts[1], parts[2]
            if not title and not detail:
                continue
            old = old_by_title.get(title, {})
            steps.append(
                {
                    "title": title or "未命名步骤",
                    "input": inp or old.get("input", ""),
                    "detail": detail or old.get("detail", ""),
                    "tags": old.get("tags", []),
                    "source_id": old.get("source_id", "manual_edit"),
                    "confidence": old.get("confidence", "medium"),
                }
            )
        return {
            "id": self.card.get("id"),
            "name": self.name_edit.text().strip(),
            "role": self.role_edit.text().strip(),
            "tagline": self.tagline_edit.text().strip(),
            "resource": self.resource_edit.text().strip(),
            "summary": self.summary_edit.toPlainText().strip(),
            "steps": steps,
            "tips": [line.strip() for line in self.tips_edit.toPlainText().splitlines() if line.strip()],
            "missing": [line.strip() for line in self.missing_edit.toPlainText().splitlines() if line.strip()],
        }


class _CharacterRow(QFrame):
    clicked = Signal(str)

    def __init__(self, card: dict[str, Any], selected: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.card = card
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setObjectName("CharacterRow")
        self.setStyleSheet(
            f"QFrame#CharacterRow {{ background: {'#211C14' if selected else '#0E151E'}; border: 1px solid {'#7B653D' if selected else T.BORDER_SOFT}; border-radius: 11px; }}"
            f"QFrame#CharacterRow:hover {{ border-color: #5A4B30; background: #141C25; }}"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)
        badge = PortraitBadge(size=44)
        badge.set_character(card)
        lay.addWidget(badge)
        col = QVBoxLayout()
        col.setSpacing(2)
        nm = _label(card.get("name", "?"))
        nm.setStyleSheet(f"color: {T.GOLD_BRIGHT if selected else T.TEXT}; font-size: 14px; font-weight: 600;")
        col.addWidget(nm)
        role = _label(f"{card.get('role', '')}{' · 自定义' if card.get('custom') else ''}")
        role.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        col.addWidget(role)
        cnt = _label(f"{len(card.get('steps', []))} 步操作")
        cnt.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 10px;")
        col.addWidget(cnt)
        lay.addLayout(col, 1)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(str(self.card.get("id")))
        super().mouseReleaseEvent(event)


class CharactersPage(QWidget):
    def __init__(self, host) -> None:
        super().__init__()
        self.host: "MainWindow" = host
        self.selected_id: str | None = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(16)
        top = QHBoxLayout()
        top.addWidget(
            PageHeader(
                "ROSTER & ROTATIONS · 角色与操作库",
                "每个角色，都有自己的一套节奏。",
                "菲斯、摩戈、阿芙、边沁四张角色卡；上传教程截图可自动提取连招步骤，所有改动保存在程序 data/ 目录。",
            ),
            1,
        )
        btns = QVBoxLayout()
        btns.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        up = _btn("上传教程截图", object_name="Primary", icon="upload", icon_color="#15120D")
        up.clicked.connect(lambda: self.host.navigate("analyze"))
        btns.addWidget(up, 0, Qt.AlignmentFlag.AlignRight)
        newb = _btn("新建自定义角色", object_name="Ghost")
        newb.clicked.connect(self._new_custom)
        btns.addWidget(newb, 0, Qt.AlignmentFlag.AlignRight)
        top.addLayout(btns)
        root.addLayout(top)
        split = QHBoxLayout()
        split.setSpacing(16)
        left = Card(margins=(12, 12, 12, 12), spacing=8)
        left.setFixedWidth(300)
        self.list_layout = QVBoxLayout()
        self.list_layout.setSpacing(8)
        left.body.addLayout(self.list_layout)
        left.body.addStretch(1)
        split.addWidget(left)
        self.detail = Card(margins=(24, 20, 24, 20), spacing=12)
        self.detail_layout = QVBoxLayout()
        self.detail_layout.setSpacing(12)
        self.detail.body.addLayout(self.detail_layout)
        split.addWidget(self.detail, 1)
        root.addLayout(split, 1)
        self.reload()

    def reload(self, select_id: str | None = None) -> None:
        self.host.library.reload()
        cards = self.host.library.characters()
        if select_id:
            self.selected_id = select_id
        if not self.selected_id or not any(c["id"] == self.selected_id for c in cards):
            self.selected_id = cards[0]["id"] if cards else None
        _clear_layout(self.list_layout)
        for card in cards:
            row = _CharacterRow(card, card["id"] == self.selected_id)
            row.clicked.connect(self._select)
            self.list_layout.addWidget(row)
        self._render_detail()

    def _select(self, cid: str) -> None:
        self.selected_id = cid
        self.reload(select_id=cid)

    def _render_detail(self) -> None:
        _clear_layout(self.detail_layout)
        card = self.host.library.get(self.selected_id)
        if card is None:
            self.detail_layout.addWidget(_label("尚未选择角色", object_name="SectionTitle"))
            return
        # header
        head = QHBoxLayout()
        head.setSpacing(16)
        badge = PortraitBadge(size=92)
        badge.set_character(card)
        head.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
        info = QVBoxLayout()
        info.setSpacing(4)
        name_row = QHBoxLayout()
        name = _label(card.get("name", ""))
        name.setStyleSheet(f"color: {T.TEXT}; font-family: '{T.FONT_SERIF}'; font-size: 27px; font-weight: 600;")
        name_row.addWidget(name)
        name_row.addWidget(Pill(card.get("role", "—"), "gold"))
        name_row.addWidget(Pill(f"置信 {card.get('confidence', '—')}", "muted"))
        if card.get("custom"):
            name_row.addWidget(Pill("自定义", "purple"))
        name_row.addStretch(1)
        info.addLayout(name_row)
        tag = _label(card.get("tagline", ""), wrap=True)
        tag.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 13px;")
        info.addWidget(tag)
        meta = _label(f"{card.get('role_detail', '')}   ·   {card.get('element', '')}   ·   资源：{card.get('resource', '')}", wrap=True)
        meta.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        info.addWidget(meta)
        head.addLayout(info, 1)
        self.detail_layout.addLayout(head)
        summary = _label(card.get("summary", ""), wrap=True, selectable=True)
        summary.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 12px; line-height: 1.5;")
        self.detail_layout.addWidget(summary)
        actions = QHBoxLayout()
        edit = _btn("编辑角色卡", object_name="Ghost", icon="edit")
        edit.clicked.connect(self._edit)
        actions.addWidget(edit)
        upload = _btn("上传教程补充", object_name="Ghost", icon="upload")
        upload.clicked.connect(lambda: self.host.navigate("analyze"))
        actions.addWidget(upload)
        slot_label = _label("放入队伍：", object_name="Muted")
        actions.addWidget(slot_label)
        for slot in (1, 2, 3, 4):
            b = _btn(f"{slot}号位", object_name="Ghost")
            b.clicked.connect(lambda checked=False, s=slot: self._set_slot(s))
            actions.addWidget(b)
        actions.addStretch(1)
        self.detail_layout.addLayout(actions)
        self.detail_layout.addWidget(HLine())
        # steps
        self.detail_layout.addWidget(SectionTitle("操作步骤", f"{len(card.get('steps', []))} 步 · 教程原文与公开攻略综合；可在编辑器中调整"))
        steps_box = QVBoxLayout()
        steps_box.setSpacing(10)
        for step in card.get("steps", []):
            steps_box.addWidget(
                StepRow(
                    int(step.get("order", 0)),
                    str(step.get("title", "")),
                    str(step.get("detail", "")),
                    input_hint=str(step.get("input", "")),
                    color=T.GOLD,
                    tags=[str(t) for t in step.get("tags", [])][:4],
                )
            )
        self.detail_layout.addLayout(steps_box)
        if card.get("tips"):
            self.detail_layout.addWidget(SectionTitle("实战要点"))
            self.detail_layout.addLayout(_bullets(card.get("tips", [])))
        if card.get("missing"):
            self.detail_layout.addWidget(SectionTitle("待补全 / 不确定"))
            self.detail_layout.addLayout(_bullets(card.get("missing", []), color=T.MUTED))
        if card.get("user_notes"):
            note = _label("用户补充：" + str(card.get("user_notes")), wrap=True)
            note.setStyleSheet(f"color: {T.BLUE}; font-size: 11px;")
            self.detail_layout.addWidget(note)
        srcs = {s["id"]: s for s in builtin_sources()}
        chip_row = QHBoxLayout()
        chip_row.setSpacing(6)
        chip_row.addWidget(_label("来源：", object_name="Muted"))
        for sid in card.get("source_ids", []):
            title = srcs.get(sid, {}).get("title", "用户上传教程截图" if sid in ("user_upload", "manual_edit") else sid)
            chip = Pill(str(title)[:24], "muted")
            chip.setToolTip(str(title))
            chip_row.addWidget(chip)
        chip_row.addStretch(1)
        self.detail_layout.addLayout(chip_row)
        self.detail_layout.addStretch(1)

    def _edit(self) -> None:
        card = self.host.library.get(self.selected_id)
        if not card:
            return
        dlg = CharacterEditDialog(card, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                self.host.library.save_card(dlg.result_fields())
                self.reload(select_id=card["id"])
                self.host.refresh_chrome()
            except Exception as exc:
                QMessageBox.warning(self, "保存失败", f"{type(exc).__name__}: {exc}")

    def _set_slot(self, slot: int) -> None:
        if not self.selected_id:
            return
        self.host.store.set_party(slot, self.selected_id)
        self.host.refresh_chrome()
        self.host.planner_page.sync_from_store()
        self.host.navigate("planner")

    def _new_custom(self) -> None:
        name, ok = QInputDialog.getText(self, "新建自定义角色", "角色名（可稍后上传教程截图建立步骤）：")
        if not ok or not name.strip():
            return
        card = self.host.library.add_custom_character(name=name.strip())
        self.reload(select_id=card["id"])
        self.host.refresh_chrome()


# ============================================================================
# 4. 配队方案
# ============================================================================
class _SlotEditor(QFrame):
    changed = Signal()

    def __init__(self, slot: int, host, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.slot = slot
        self.host = host
        self.setObjectName("CardSoft")
        self.setStyleSheet(
            f"QFrame#CardSoft {{ background: {T.SURFACE_SOFT}; border: 1px solid {T.BORDER_SOFT}; border-radius: 12px; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(5)
        top = QHBoxLayout()
        num = QLabel(f"0{slot}")
        num.setStyleSheet(f"color: {T.GOLD_DIM}; font-family: {T.FONT_SERIF}; font-size: 20px; font-weight: 600;")
        top.addWidget(num)
        top.addStretch(1)
        lab = QLabel({1: "起手位", 2: "铺垫位", 3: "爆发位", 4: "收尾位"}.get(slot, ""))
        lab.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 10px;")
        top.addWidget(lab)
        lay.addLayout(top)
        self.badge = PortraitBadge(slot=slot, size=54)
        self.badge.set_character(None)
        lay.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignCenter)
        self.combo = QComboBox()
        self.combo.setStyleSheet("QComboBox { padding: 6px 8px; font-size: 12px; }")
        self.combo.currentIndexChanged.connect(self._on_change)
        lay.addWidget(self.combo)
        self.role = QLabel("")
        self.role.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
        self.role.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.role)
        self.populate()

    def populate(self, selected_id: str | None = None) -> None:
        self.combo.blockSignals(True)
        current = selected_id if selected_id is not None else self.combo.currentData()
        self.combo.clear()
        self.combo.addItem("— 空位 —", None)
        cards = self.host.library.characters()
        for card in cards:
            self.combo.addItem(f"{card.get('name')} · {card.get('role', '')}", card["id"])
        idx = self.combo.findData(current)
        self.combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo.blockSignals(False)
        self._refresh_badge()

    def _refresh_badge(self) -> None:
        cid = self.combo.currentData()
        card = self.host.library.get(cid) if cid else None
        self.badge.set_character(card)
        self.role.setText(card.get("role_detail") or card.get("role", "") if card else "未选择角色")

    def _on_change(self) -> None:
        self._refresh_badge()
        self.changed.emit()

    def set_character(self, cid: str | None) -> None:
        self.populate(cid)

    def character_id(self) -> str | None:
        return self.combo.currentData()


class PlannerPage(QWidget):
    def __init__(self, host) -> None:
        super().__init__()
        self.host: "MainWindow" = host
        self.current_plan: dict[str, Any] | None = None
        self.scenario = "boss"
        self._building = False
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(14)
        top = QHBoxLayout()
        top.addWidget(
            PageHeader(
                "TEAM TACTICS · 配队方案",
                "四个人，不是四套孤立的连招。",
                "把角色按头像放进 1–4 号位，结合角色教程步骤、实战提示与公开攻略，生成可执行的起手、循环、换人和防御规则。",
            ),
            1,
        )
        top.addWidget(Pill("按角色身份 · 不按固定站位", "gold"), 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(top)

        setup = Card(margins=(20, 14, 20, 14), spacing=10)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(_label("场景", object_name="Muted"))
        self.scenario_group = QButtonGroup(self)
        self.scenario_group.setExclusive(True)
        self.scenario_buttons: dict[str, QPushButton] = {}
        for key, label in [("boss", "Boss 攻坚"), ("general", "日常通用"), ("speedrun", "速刷")]:
            b = _btn(label, object_name="Segment")
            b.setCheckable(True)
            b.clicked.connect(lambda checked=False, k=key: self._set_scenario(k))
            self.scenario_group.addButton(b)
            self.scenario_buttons[key] = b
            row.addWidget(b)
        row.addSpacing(8)
        row.addWidget(_label("补充偏好", object_name="Muted"))
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("可选，例如：想让摩戈主 C；优先保命；别乱换人…")
        row.addWidget(self.notes_edit, 1)
        gen = _btn("生成作战方案", object_name="Primary", icon="spark", icon_color="#15120D")
        gen.clicked.connect(self.generate)
        row.addWidget(gen)
        setup.body.addLayout(row)
        slots_row = QHBoxLayout()
        slots_row.setSpacing(12)
        self.slot_editors: list[_SlotEditor] = []
        for slot in (1, 2, 3, 4):
            ed = _SlotEditor(slot, self.host)
            ed.changed.connect(self._on_slots_changed)
            slots_row.addWidget(ed, 1)
            self.slot_editors.append(ed)
        setup.body.addLayout(slots_row)
        hintrow = QHBoxLayout()
        sync = _btn("从最近一次图片分析同步队伍", object_name="Link")
        sync.clicked.connect(self._sync_from_analysis)
        hintrow.addWidget(sync)
        go_combos = _btn("识别当前队伍 / 看连招搭配", object_name="Link")
        go_combos.clicked.connect(lambda: self.host.navigate("combos"))
        hintrow.addWidget(go_combos)
        hintrow.addStretch(1)
        self.save_btn = _btn("保存方案", object_name="Ghost", icon="check")
        self.save_btn.clicked.connect(self.save)
        hintrow.addWidget(self.save_btn)
        self.export_btn = _btn("导出 Markdown 到 data/exports", object_name="Ghost")
        self.export_btn.clicked.connect(self.export)
        hintrow.addWidget(self.export_btn)
        setup.body.addLayout(hintrow)
        self.toast = ToastBar("", "muted")
        setup.body.addWidget(self.toast)
        root.addWidget(setup)

        results = Card(margins=(22, 18, 22, 18), spacing=12)
        self.plan_layout = QVBoxLayout()
        self.plan_layout.setSpacing(12)
        results.body.addLayout(self.plan_layout)
        root.addWidget(results, 1)
        self._render_placeholder()

    def _render_placeholder(self) -> None:
        _clear_layout(self.plan_layout)
        self.plan_layout.addWidget(
            InfoBanner("先选好 1–4 号位角色，再点「生成作战方案」。方案会说明：谁起手、谁来收尾、何时换人、什么时候该按右键/Shift，以及哪些素材还不够。", tone="gold", icon="spark")
        )

    def sync_from_store(self) -> None:
        if self._building:
            return
        self._building = True
        try:
            ids = self.host.store.party_ids()
            for ed, cid in zip(self.slot_editors, ids):
                ed.set_character(cid)
            scenario = str(self.host.store.state.get("scenario", "boss"))
            self._set_scenario(scenario if scenario in self.scenario_buttons else "boss", regenerate=False)
        finally:
            self._building = False

    def refresh_library(self) -> None:
        ids = [ed.character_id() for ed in self.slot_editors]
        for ed, cid in zip(self.slot_editors, ids):
            ed.populate(cid)

    def _set_scenario(self, key: str, *, regenerate: bool = True) -> None:
        self.scenario = key
        for k, b in self.scenario_buttons.items():
            b.setChecked(k == key)
        self.host.store.state["scenario"] = key
        self.host.store.save_state()
        if regenerate and not self._building:
            self.generate()

    def _on_slots_changed(self) -> None:
        if self._building:
            return
        ids = [ed.character_id() for ed in self.slot_editors]
        self.host.store.set_party_ids(ids)
        self.host.refresh_chrome()

    def _sync_from_analysis(self) -> None:
        result = self.host.last_analysis
        ids = (result or {}).get("suggested_slots")
        if not ids or not any(ids):
            self.toast.show_text("最近一次分析没有识别出轮盘队伍；请先在「图片分析」上传带左下角轮盘的战斗整屏截图。", "red")
            return
        self.host.store.set_party_ids(ids)
        self.host.refresh_chrome()
        self.sync_from_store()
        self.generate()
        self.toast.show_text("已从最近一次分析的轮盘头像同步 1–4 号位（按角色身份，不按位置猜测）。", "green")

    def generate(self) -> None:
        ids = [ed.character_id() for ed in self.slot_editors]
        if not any(ids):
            self.toast.show_text("四个位置都是空的；请至少为一名角色选择位置。", "red")
            return
        self.host.store.set_party_ids(ids)
        try:
            from .. import planner as planner_engine
        except Exception as exc:
            self.toast.show_text(f"方案引擎尚未就绪：{type(exc).__name__}: {exc}", "red")
            return
        try:
            plan = planner_engine.build_plan(
                ids,
                self.host.library,
                scenario=self.scenario,
                user_notes=self.notes_edit.text().strip(),
                analysis_context=self.host.last_analysis,
            )
            self.current_plan = self.host.store.save_plan(plan)
            self._render_plan(self.current_plan)
            self.toast.show_text("方案已生成并自动保存到 data/plans；可继续调整偏好后重新生成。", "green")
            self.host.refresh_chrome()
        except Exception as exc:
            traceback.print_exc()
            self.toast.show_text(f"生成方案失败：{type(exc).__name__}: {exc}", "red")

    def save(self) -> None:
        if not self.current_plan:
            self.generate()
            return
        self.host.store.save_plan(self.current_plan)
        self.toast.show_text("方案已保存。", "green")

    def export(self) -> None:
        if not self.current_plan:
            self.generate()
        if not self.current_plan:
            return
        try:
            from ..planner import plan_to_markdown

            md = plan_to_markdown(self.current_plan)
            path = self.host.store.write_export(f"silver-tactics-{self.scenario}", md, ".md")
            self.toast.show_text(f"已导出到程序目录：{path}", "green")
        except Exception as exc:
            self.toast.show_text(f"导出失败：{type(exc).__name__}: {exc}", "red")

    def _render_plan(self, plan: dict[str, Any]) -> None:
        self._clear_plan()
        head = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(4)
        title = _label(plan.get("title", "作战方案"))
        title.setStyleSheet(f"color: {T.TEXT}; font-family: '{T.FONT_SERIF}'; font-size: 24px; font-weight: 600;")
        title.setWordWrap(True)
        col.addWidget(title)
        summ = _label(plan.get("summary", ""), wrap=True, selectable=True)
        summ.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 12px;")
        col.addWidget(summ)
        head.addLayout(col, 1)
        right = QVBoxLayout()
        right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        right.addWidget(Pill(str(plan.get("scenario_label", self.scenario)), "gold"))
        conf = plan.get("confidence")
        if isinstance(conf, dict):
            conf_txt = _confidence_label(conf.get("score", 0))
        else:
            conf_txt = _confidence_label(conf if isinstance(conf, (int, float)) else 0.6)
        right.addWidget(Pill(f"综合置信 {conf_txt}", "muted"))
        head.addLayout(right)
        self.plan_layout.addLayout(head)
        self.plan_layout.addWidget(HLine())

        # Opening -------------------------------------------------------------
        self._section_label("起手顺序", "按当前 1→4 号位排；可按冷却/资源状态提前或延后")
        opening = plan.get("opening") or []
        for item in opening:
            if isinstance(item, str):
                item = {"title": "", "detail": item}
            self.plan_layout.addWidget(
                StepRow(
                    int(item.get("order", 0) or 0),
                    str(item.get("title") or "起手"),
                    str(item.get("detail") or ""),
                    color=T.GOLD,
                )
            )

        # Slots ---------------------------------------------------------------
        self._section_label("按位置作战卡", "角色身份随头像走；换位置后同一角色的操作卡仍跟随该角色")
        slots = plan.get("slots") or []
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        for i, slot in enumerate(slots):
            card = QFrame()
            card.setObjectName("CardSoft")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 12, 14, 12)
            cl.setSpacing(6)
            head_row = QHBoxLayout()
            cid = slot.get("character_id")
            char = self.host.library.get(cid) if cid else None
            badge = PortraitBadge(slot=slot.get("slot"), size=46)
            badge.set_character(char)
            head_row.addWidget(badge)
            namecol = QVBoxLayout()
            namecol.setSpacing(0)
            nm = _label(f"{slot.get('name') or '待补位'}")
            nm.setStyleSheet(f"color: {T.TEXT}; font-size: 15px; font-weight: 600;")
            namecol.addWidget(nm)
            sub = _label(f"{slot.get('position_label', '')} · {slot.get('role', '')}")
            sub.setStyleSheet(f"color: {T.GOLD}; font-size: 10px;")
            namecol.addWidget(sub)
            head_row.addLayout(namecol, 1)
            cl.addLayout(head_row)
            if slot.get("opening"):
                op = _label(str(slot.get("opening")), wrap=True)
                op.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 12px;")
                cl.addWidget(op)
            steps = slot.get("steps") or []
            if steps:
                for s in steps[:5]:
                    if isinstance(s, dict):
                        title_txt = str(s.get("title", ""))
                        inp = str(s.get("input", ""))
                    else:
                        title_txt, inp = str(s), ""
                    row = QHBoxLayout()
                    row.setSpacing(5)
                    row.addWidget(_label("›", object_name="GoldText"))
                    tt = _label(title_txt, wrap=True)
                    tt.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px;")
                    row.addWidget(tt, 1)
                    if inp:
                        ip = _label(inp)
                        ip.setStyleSheet(f"color: {T.GOLD_BRIGHT}; font-size: 9px; background: {T.SURFACE_HI}; border-radius: 4px; padding: 1px 4px;")
                        row.addWidget(ip, 0, Qt.AlignmentFlag.AlignTop)
                    cl.addLayout(row)
            rotation = slot.get("rotation") or []
            if rotation:
                rot = QLabel("节奏：" + " → ".join(str(x) for x in rotation[:5]))
                rot.setWordWrap(True)
                rot.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
                cl.addWidget(rot)
            swap_bits = []
            if slot.get("swap_in"):
                swap_bits.append("切入：" + str(slot.get("swap_in")))
            if slot.get("swap_out"):
                swap_bits.append("切出：" + str(slot.get("swap_out")))
            if swap_bits:
                sw = _label("；".join(swap_bits), wrap=True)
                sw.setStyleSheet(f"color: {T.BLUE}; font-size: 10px;")
                cl.addWidget(sw)
            missing = slot.get("missing") or []
            if missing:
                ms = _label("待补：" + "；".join(str(x) for x in missing[:2]), wrap=True)
                ms.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 10px;")
                cl.addWidget(ms)
            grid.addWidget(card, i // 2, i % 2)
        self.plan_layout.addLayout(grid)

        # Defensive rules -----------------------------------------------------
        defense = plan.get("defense") or []
        if defense:
            self._section_label("预警与防御规则", "核心：真实十字才响应；不确定就不触发")
            for d in defense:
                if isinstance(d, str):
                    d = {"title": d, "detail": "", "action": ""}
                t = str(d.get("title", ""))
                action = str(d.get("action", ""))
                detail = str(d.get("detail", ""))
                is_gold = any(k in t for k in ("霸体", "气息", "金十字", "金色"))
                frame = QFrame()
                frame.setObjectName("CardSoft")
                fl = QHBoxLayout(frame)
                fl.setContentsMargins(12, 8, 12, 8)
                fl.setSpacing(8)
                dot = QLabel("◆")
                dot.setStyleSheet(f"color: {T.GOLD if is_gold else T.RED}; font-size: 10px;")
                fl.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop)
                txt = QVBoxLayout()
                txt.setSpacing(2)
                h = QHBoxLayout()
                tl = _label(t)
                tl.setStyleSheet(f"color: {T.TEXT}; font-size: 12px; font-weight: 600;")
                tl.setWordWrap(True)
                h.addWidget(tl, 1)
                if action:
                    al = _label(action)
                    al.setStyleSheet(f"color: {T.GOLD_BRIGHT if is_gold else '#FFB3B6'}; font-size: 10px;")
                    al.setWordWrap(True)
                    h.addWidget(al, 0, Qt.AlignmentFlag.AlignTop)
                txt.addLayout(h)
                if detail:
                    dl = _label(detail, wrap=True)
                    dl.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
                    txt.addWidget(dl)
                fl.addLayout(txt, 1)
                self.plan_layout.addWidget(frame)

        # Prompt rules ---------------------------------------------------------
        prompt_rules = plan.get("prompt_rules") or []
        if prompt_rules:
            self._section_label("实时操作提示规则", "E 后的连招高亮、HOLD、右键提示都按实时状态响应")
            self.plan_layout.addLayout(_bullets([str(x) for x in prompt_rules]))

        # Loop / synergy -------------------------------------------------------
        for key, title, caption in [
            ("loop", "核心循环", "普攻/蓄力回资源 → 技能消耗 → 提示连招 → 换人协同"),
            ("synergy", "队伍协同", "反应釜、协同战斗、谐振与职责搭配"),
        ]:
            items = plan.get(key) or []
            if items:
                self._section_label(title, caption)
                self.plan_layout.addLayout(_bullets([str(x) for x in items]))

        # Caveats --------------------------------------------------------------
        caveats = plan.get("caveats") or []
        if caveats:
            self._section_label("不确定项与边界", "别把未验证的机制当成确定事实")
            cb = QFrame()
            cb.setObjectName("CardSoft")
            cl = QVBoxLayout(cb)
            cl.setContentsMargins(14, 10, 14, 10)
            cl.addLayout(_bullets([str(x) for x in caveats], color=T.MUTED, size=11))
            self.plan_layout.addWidget(cb)

        # Sources --------------------------------------------------------------
        sources = plan.get("sources") or []
        if sources:
            self._section_label("依据与来源", "公开攻略只作参考；角色机制优先采用游戏内教程原文")
            for s in sources:
                if not isinstance(s, dict):
                    continue
                frame = QFrame()
                frame.setObjectName("CardSoft")
                fl = QVBoxLayout(frame)
                fl.setContentsMargins(10, 7, 10, 7)
                fl.setSpacing(2)
                t = _label(f"{s.get('title', '')}  ·  {s.get('publisher', '')}", wrap=True)
                t.setMinimumWidth(0)
                t.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px; font-weight: 500;")
                fl.addWidget(t)
                raw_url = str(s.get("url") or "用户上传 / 游戏内教程（本地资料，无外链）")
                u = _label(raw_url if len(raw_url) <= 88 else raw_url[:86] + "…", wrap=True, selectable=True)
                u.setToolTip(raw_url)
                u.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
                fl.addWidget(u)
                self.plan_layout.addWidget(frame)
        self.plan_layout.addStretch(1)

    def _section_label(self, title: str, caption: str = "") -> None:
        self.plan_layout.addWidget(SectionTitle(title, caption))

    def _clear_plan(self) -> None:
        _clear_layout(self.plan_layout)


# ============================================================================
# 5. 资料与设置
# ============================================================================
class SourcesPage(QWidget):
    def __init__(self, host) -> None:
        super().__init__()
        self.host: "MainWindow" = host
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 24, 32, 24)
        root.setSpacing(16)
        root.addWidget(
            PageHeader(
                "FIELD NOTES · 资料与设置",
                "知道依据，也知道边界。",
                "角色机制优先采用游戏内教程原文；公开攻略用于一般战斗原则与配队。未验证的结论在方案中明确标为不确定。",
            )
        )
        split = QHBoxLayout()
        split.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(14)
        settings = Card(margins=(20, 16, 20, 16), spacing=10)
        settings.body.addWidget(SectionTitle("战斗与提示设置", "保存到 data/state.json；下次启动继续生效"))
        self.checks: dict[str, QCheckBox] = {}
        cfg = self.host.store.state.get("settings", {})
        for key, label, default in [
            ("enable_telegraph", "语义十字预警（只响应真正的红/黄攻击十字）", True),
            ("follow_prompts", "跟随实时操作提示（长按左键 / 短按 / 右键）", True),
            ("suppress_boss_states", "抑制无十字的 Boss 金色霸体/光晕、红色气息（不触发防御）", True),
        ]:
            cb = QCheckBox(label)
            cb.setChecked(bool(cfg.get(key, default)))
            cb.stateChanged.connect(self._save_settings)
            self.checks[key] = cb
            settings.body.addWidget(cb)
        note = _label("说明：霸体/气息抑制是语义分类的一部分，建议保持勾选。「蓝光强攻」尚未标定，当前只做记录，不自动响应。", wrap=True)
        note.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        settings.body.addWidget(note)
        settings.body.addWidget(HLine())
        path_title = _label("数据目录（全部在程序目录内）", object_name="Muted")
        path_title.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        settings.body.addWidget(path_title)
        path_edit = QLineEdit(str(self.host.paths.data))
        path_edit.setReadOnly(True)
        path_edit.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px; background: #0D141D;")
        settings.body.addWidget(path_edit)
        dirs = _label("data/uploads 上传图片 · data/analyses 分析记录 · data/plans 方案 · data/logs 日志 · data/exports 导出 · data/characters_user.json 角色编辑", wrap=True)
        dirs.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 10px;")
        settings.body.addWidget(dirs)
        left.addWidget(settings)

        safety = Card(margins=(20, 16, 20, 16), spacing=8)
        safety.body.addWidget(SectionTitle("边界与安全", "外置视觉 + 标准键鼠，不碰游戏内部"))
        safety.body.addLayout(
            _bullets(
                [
                    "只观察合成后的游戏画面，通过标准 Windows 键盘/鼠标输入操作；不读改游戏内存、不注入 DLL、不改网络或反作弊。",
                    "不修改游戏安装、画质/分辨率/Helios/帧生成设置，也不修改你的配队。",
                    "自动战斗需要管理员权限（游戏通常以高完整性运行）；本程序只发送白名单键鼠，F9 随时释放全部输入。",
                    "线上游戏自动化可能违反服务条款并带来封号风险；请只在低风险场景、你自行判断后使用。",
                ],
                size=11,
            )
        )
        left.addWidget(safety)
        left.addStretch(1)
        split.addLayout(left, 5)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        src_head = SectionTitle("攻略与资料", "来源将随配队方案一起引用；外部网页仅作为数据")
        right_col.addWidget(src_head)
        sources = builtin_sources()
        for s in sources:
            card = QFrame()
            card.setObjectName("CardSoft")
            card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 10, 14, 10)
            cl.setSpacing(3)
            top = QHBoxLayout()
            title = _label(str(s.get("title", "")))
            title.setWordWrap(True)
            title.setMinimumWidth(0)
            title.setStyleSheet(f"color: {T.TEXT}; font-size: 12px; font-weight: 600;")
            top.addWidget(title, 1)
            kind_labels = {"in_game_tutorial": "游戏教程", "guide": "公开攻略", "overview": "系统概览", "field_report": "实机反馈"}
            top.addWidget(Pill(kind_labels.get(str(s.get("kind", "guide")), "资料"), "muted"), 0, Qt.AlignmentFlag.AlignTop)
            cl.addLayout(top)
            who = _label(f"{s.get('publisher', '')} · {s.get('date', '')} · 可信度 {s.get('reliability', '—')}")
            who.setStyleSheet(f"color: {T.GOLD_DIM}; font-size: 10px;")
            cl.addWidget(who)
            note = _label(str(s.get("notes", "")), wrap=True)
            note.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px;")
            cl.addWidget(note)
            url = str(s.get("url", ""))
            shown = url if len(url) <= 88 else url[:86] + "…"
            ul = _label(shown if shown else "用户提供 / 游戏内教程 · 无外链", wrap=True, selectable=True)
            ul.setToolTip(url)
            ul.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
            cl.addWidget(ul)
            right_col.addWidget(card)
        right_col.addStretch(1)
        split.addLayout(right_col, 5)
        root.addLayout(split, 1)
        footer = _label("Silver Tactics · 白银战术台 v0.2 portable  ·  数据与模型随程序目录保存  ·  离线运行", object_name="Muted")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(footer)

    def _save_settings(self) -> None:
        settings = self.host.store.state.setdefault("settings", {})
        for key, cb in self.checks.items():
            settings[key] = bool(cb.isChecked())
        self.host.store.save_state()
