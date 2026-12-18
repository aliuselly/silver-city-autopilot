"""Frameless desktop shell: title bar, navigation rail and stacked pages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..analysis import AnalysisService
from ..app_paths import AppPaths
from ..knowledge import CharacterLibrary
from ..store import AppStore
from . import theme as T
from .combo_page import ComboPage
from .oneclick_page import OneClickPage
from .pages import AnalyzePage, CharactersPage, DashboardPage, PlannerPage, SourcesPage
from .widgets import Pill, PortraitBadge, hspacer, repolish


NAV_ITEMS = [
    ("home", "play", "一键作战", "识别 → 低置信确认 → 方案 → 进场自动开打"),
    ("dashboard", "dashboard", "作战台", "实时状态与只读快照"),
    ("analyze", "image", "图片分析", "预警 / 头像 / 提示 / OCR"),
    ("characters", "users", "角色与操作库", "教程提取与角色卡"),
    ("planner", "plan", "配队方案", "按位置与角色生成打法"),
    ("combos", "spark", "连招与搭配", "当前队伍 / 联网攻略 / 四个组合"),
    ("sources", "book", "资料与设置", "攻略来源与边界"),
]

# P2: old pages are folded under "高级模式"; only 一键作战 is shown by default.
ADVANCED_KEYS = {"dashboard", "analyze", "characters", "planner", "combos", "sources"}


class BrandMark(QWidget):
    def __init__(self, size: int = 38, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        T.draw_brand_mark(p, QRectF(0, 0, self._size, self._size))
        p.end()


class TitleBar(QFrame):
    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._window = window
        self._drag_offset: QPoint | None = None
        self.setObjectName("TitleBar")
        self.setFixedHeight(64)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(20, 0, 12, 0)
        lay.setSpacing(12)
        lay.addWidget(BrandMark(38))
        brand = QVBoxLayout()
        brand.setSpacing(0)
        name = QLabel("白银战术台")
        name.setStyleSheet(f"color: {T.TEXT}; font-family: '{T.FONT_SERIF}'; font-size: 20px; font-weight: 600; letter-spacing: 1px;")
        brand.addWidget(name)
        sub = QLabel("SILVER TACTICS  ·  PORTABLE COMMAND DECK")
        sub.setStyleSheet(f"color: {T.GOLD_DIM}; font-size: 8px; font-weight: 600; letter-spacing: 1.5px;")
        brand.addWidget(sub)
        lay.addLayout(brand)
        lay.addSpacing(24)
        line = QFrame()
        line.setFixedSize(1, 26)
        line.setStyleSheet(f"background: {T.BORDER};")
        lay.addWidget(line)
        self.crumb = QLabel("作战台")
        self.crumb.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        lay.addWidget(self.crumb)
        lay.addStretch(1)
        local = Pill("● 本地优先 · 按钮联网", "green")
        lay.addWidget(local)
        lay.addSpacing(8)
        self.min_btn = self._win_btn("minimize", "最小化")
        self.max_btn = self._win_btn("maximize", "最大化 / 还原")
        self.close_btn = self._win_btn("close", "关闭", close=True)
        self.min_btn.clicked.connect(window.showMinimized)
        self.max_btn.clicked.connect(window.toggle_maximized)
        self.close_btn.clicked.connect(window.close)
        lay.addWidget(self.min_btn)
        lay.addWidget(self.max_btn)
        lay.addWidget(self.close_btn)

    def _win_btn(self, icon: str, tip: str, *, close: bool = False) -> QPushButton:
        b = QPushButton()
        b.setObjectName("CloseButton" if close else "WinButton")
        b.setFixedSize(32, 30)
        b.setIcon(T.qicon(icon, T.MUTED, T.TEXT, 15))
        b.setIconSize(QSize(15, 15))
        b.setToolTip(tip)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        return b

    def set_page(self, text: str) -> None:
        self.crumb.setText(text)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 52:
            self._drag_offset = event.globalPosition().toPoint() - self._window.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton and not self._window.isMaximized():
            self._window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._window.toggle_maximized()
        super().mouseDoubleClickEvent(event)


class Sidebar(QFrame):
    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._window = window
        self.setObjectName("Sidebar")
        self.setFixedWidth(224)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(4)
        lab = QLabel("作 战 空 间")
        lab.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 9px; font-weight: 600; letter-spacing: 2px;")
        lay.addWidget(lab)
        lay.addSpacing(4)
        self.nav_buttons: dict[str, QPushButton] = {}
        for key, icon, title, tip in NAV_ITEMS:
            b = QPushButton(title)
            b.setObjectName("Nav")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setIcon(T.qicon(icon, T.MUTED, T.GOLD_BRIGHT, 20))
            b.setIconSize(QSize(20, 20))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(tip)
            b.clicked.connect(lambda checked=False, k=key: self._window.navigate(k))
            self.nav_buttons[key] = b
            if key in ADVANCED_KEYS:
                b.setVisible(False)
            lay.addWidget(b)
        self.adv_btn = QPushButton("高级模式 ▸")
        self.adv_btn.setObjectName("Link")
        self.adv_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.adv_btn.setToolTip("展开旧版页面：作战台 / 图片分析 / 角色库 / 配队方案 / 连招 / 资料")
        self.adv_btn.setStyleSheet(
            f"color: {T.MUTED}; font-size: 11px; text-align: left; padding: 8px 10px;"
        )
        self.adv_btn.clicked.connect(self._window.toggle_advanced)
        lay.addWidget(self.adv_btn)
        lay.addSpacing(16)
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {T.BORDER_SOFT};")
        lay.addWidget(line)
        lay.addSpacing(10)
        team_label = QLabel("当前队伍")
        team_label.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 9px; font-weight: 600; letter-spacing: 2px;")
        lay.addWidget(team_label)
        self.team_rows = QVBoxLayout()
        self.team_rows.setSpacing(6)
        lay.addLayout(self.team_rows)
        lay.addStretch(1)
        engine = QFrame()
        engine.setStyleSheet(
            f"QFrame {{ background: #101821; border: 1px solid {T.BORDER_SOFT}; border-radius: 11px; }}"
        )
        el = QVBoxLayout(engine)
        el.setContentsMargins(12, 10, 12, 10)
        el.setSpacing(4)
        top = QHBoxLayout()
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {T.GREEN}; font-size: 9px;")
        top.addWidget(dot)
        et = QLabel("语义十字 v3")
        et.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 11px; font-weight: 600;")
        top.addWidget(et)
        top.addStretch(1)
        el.addLayout(top)
        desc = QLabel("霸体 / 红气息已抑制\n只认对称横纵光束 + 亮核")
        desc.setStyleSheet(f"color: {T.MUTED}; font-size: 10px; line-height: 1.5;")
        el.addWidget(desc)
        lay.addWidget(engine)
        ver = QLabel("v0.2.0  ·  PORTABLE")
        ver.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ver.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 8px; letter-spacing: 1px; margin-top: 4px;")
        lay.addWidget(ver)

    def set_active(self, key: str) -> None:
        for k, b in self.nav_buttons.items():
            b.setChecked(k == key)

    def set_advanced(self, open_: bool) -> None:
        self.adv_btn.setText("收起高级模式 ▾" if open_ else "高级模式 ▸")
        for key in ADVANCED_KEYS:
            btn = self.nav_buttons.get(key)
            if btn is not None:
                btn.setVisible(open_)

    def refresh_team(self) -> None:
        while self.team_rows.count():
            item = self.team_rows.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        ids = self._window.store.party_ids()
        for slot, cid in enumerate(ids, 1):
            card = self._window.library.get(cid) if cid else None
            row = QFrame()
            row.setCursor(Qt.CursorShape.PointingHandCursor)
            row.setStyleSheet("QFrame { background: transparent; border: none; border-radius: 7px; } QFrame:hover { background: #131D29; }")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(4, 3, 4, 3)
            rl.setSpacing(8)
            badge = PortraitBadge(slot=slot, size=30)
            badge.set_character(card)
            rl.addWidget(badge)
            col = QVBoxLayout()
            col.setSpacing(0)
            nm = QLabel(card["name"] if card else "空位")
            nm.setStyleSheet(f"color: {T.TEXT if card else T.MUTED_DIM}; font-size: 11px; font-weight: 500;")
            col.addWidget(nm)
            role = QLabel(card.get("role", "") if card else "未配置")
            role.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 9px;")
            col.addWidget(role)
            rl.addLayout(col, 1)
            arrow = QLabel("›")
            arrow.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 13px;")
            rl.addWidget(arrow)
            row.mouseReleaseEvent = lambda ev, w=row: self._window.navigate("planner")  # type: ignore[method-assign]
            self.team_rows.addWidget(row)


class MainWindow(QMainWindow):
    def __init__(
        self,
        paths: AppPaths,
        store: AppStore,
        library: CharacterLibrary,
        analysis_service: AnalysisService,
    ) -> None:
        super().__init__()
        self.paths = paths
        self.store = store
        self.library = library
        self.analysis_service = analysis_service
        self.last_analysis: dict[str, Any] | None = None
        self.last_analysis_path: str | None = None
        self._advanced_open = False
        self.setWindowTitle("白银战术台 · Silver Tactics")
        self.setWindowIcon(T.make_app_icon())
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.resize(1464, 924)
        self.setMinimumSize(1240, 780)
        self._build()
        self._grip = QSizeGrip(self)
        self._grip.setFixedSize(18, 18)
        self._grip.setStyleSheet("background: transparent;")
        self.refresh_chrome()
        self.navigate("home")

    def _build(self) -> None:
        root_widget = QWidget()
        root_widget.setObjectName("AppRoot")
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.titlebar = TitleBar(self)
        root.addWidget(self.titlebar)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.sidebar = Sidebar(self)
        body.addWidget(self.sidebar)
        self.content = QFrame()
        self.content.setObjectName("ContentArea")
        cl = QVBoxLayout(self.content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        self.stack = QStackedWidget()
        self.stack.setStyleSheet("QStackedWidget { background: transparent; }")
        cl.addWidget(self.stack)
        body.addWidget(self.content, 1)
        root.addLayout(body, 1)

        self.oneclick_page = OneClickPage(self)
        self.dashboard_page = DashboardPage(self)
        self.analyze_page = AnalyzePage(self)
        self.characters_page = CharactersPage(self)
        self.planner_page = PlannerPage(self)
        self.combo_page = ComboPage(self)
        self.sources_page = SourcesPage(self)
        self.pages = {
            "home": self.oneclick_page,
            "dashboard": self.dashboard_page,
            "analyze": self.analyze_page,
            "characters": self.characters_page,
            "planner": self.planner_page,
            "combos": self.combo_page,
            "sources": self.sources_page,
        }
        self._page_index: dict[str, int] = {}
        for key, page in self.pages.items():
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.Shape.NoFrame)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setWidget(page)
            area.setStyleSheet("QScrollArea { background: transparent; border: none; } QScrollArea > QWidget > QWidget { background: transparent; }")
            self._page_index[key] = self.stack.addWidget(area)
        self._current_key = "dashboard"

    def navigate(self, key: str) -> None:
        if key not in self._page_index:
            return
        if key in ADVANCED_KEYS and not self._advanced_open:
            # Cross-links from the one-click home still work: opening an old
            # page automatically reveals the advanced navigation group.
            self._advanced_open = True
            self.sidebar.set_advanced(True)
        self._current_key = key
        self.stack.setCurrentIndex(self._page_index[key])
        self.sidebar.set_active(key)
        self.titlebar.set_page(dict((k, t) for k, _i, t, _tip in NAV_ITEMS).get(key, ""))
        if key == "home":
            self.oneclick_page.refresh_status()
        elif key == "dashboard":
            self.dashboard_page.refresh_window_state()
        elif key == "planner":
            self.planner_page.sync_from_store()
            self.planner_page.refresh_library()
            if self.planner_page.current_plan is None:
                QTimer.singleShot(40, self.planner_page.generate)
        elif key == "characters":
            # Do not wipe a current selection on every navigation; library
            # changes explicitly call reload().
            pass
        elif key == "combos":
            self.combo_page.refresh()

    def toggle_advanced(self) -> None:
        self._advanced_open = not self._advanced_open
        self.sidebar.set_advanced(self._advanced_open)
        if not self._advanced_open and self._current_key in ADVANCED_KEYS:
            self.navigate("home")

    def set_last_analysis(self, result: dict[str, Any], image_path: str | None) -> None:
        self.last_analysis = result
        self.last_analysis_path = image_path
        self.dashboard_page.set_analysis_preview(result, image_path)

    def refresh_chrome(self) -> None:
        self.sidebar.refresh_team()
        self.oneclick_page.refresh_status()
        self.dashboard_page.refresh_party()
        self.planner_page.refresh_library()

    def toggle_maximized(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "_grip"):
            self._grip.move(self.width() - self._grip.width() - 3, self.height() - self._grip.height() - 3)
            self._grip.raise_()

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.oneclick_page.shutdown()
        except Exception:
            pass
        try:
            self.dashboard_page.shutdown()
        except Exception:
            pass
        event.accept()
