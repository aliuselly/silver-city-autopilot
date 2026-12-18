"""Visual language for the Silver Tactics desktop app.

Dark ink surfaces, warm parchment text, an antique-gold accent, and small
line-drawn icons.  All drawing is local Qt painting; no web fonts or network
assets are used.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QApplication


# --------------------------------------------------------------------------- palette
BG = "#0A0E14"
BG_DEEP = "#070A0F"
TITLE_BG = "#0B1017"
SIDEBAR_BG = "#0C121A"
SURFACE = "#111923"
SURFACE_HI = "#16212E"
SURFACE_SOFT = "#0E151E"
BORDER = "#223042"
BORDER_SOFT = "#172331"
TEXT = "#F1ECE2"
TEXT_SOFT = "#C7C0B4"
MUTED = "#8B98A8"
MUTED_DIM = "#5F6C7C"
GOLD = "#E8C784"
GOLD_BRIGHT = "#F7DDA5"
GOLD_DIM = "#9B7E4D"
GOLD_DEEP = "#3A2E1B"
RED = "#F06E72"
RED_SOFT = "#4A2026"
YELLOW = "#F1C45C"
YELLOW_SOFT = "#473A1D"
BLUE = "#6BC7EA"
BLUE_SOFT = "#18313D"
GREEN = "#72D7A5"
GREEN_SOFT = "#143529"
PURPLE = "#B39BEA"
PURPLE_SOFT = "#2C2445"

FONT_SANS = "Microsoft YaHei UI"
FONT_SERIF = "Noto Serif SC"
FONT_SERIF_FALLBACK = "STZhongsong"


def font(size: int | float = 13, weight: int = 400, *, serif: bool = False, spacing: float = 0.0) -> QFont:
    family = FONT_SERIF if serif else FONT_SANS
    f = QFont(family, -1)
    try:
        f.setPointSizeF(float(size))
    except Exception:
        pass
    f.setWeight(QFont.Weight(int(weight)) if weight in range(100, 1000, 100) else QFont.Weight.Normal)
    if serif:
        # Noto Serif SC is installed as a variable family; fall back gracefully
        # if a target machine only has the traditional SimSun family.
        families = QFontDatabase.families()
        if family not in families:
            f.setFamily(FONT_SERIF_FALLBACK if FONT_SERIF_FALLBACK in families else "SimSun")
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return f


def color(hex_or_name: str, alpha: int | None = None) -> QColor:
    c = QColor(hex_or_name)
    if alpha is not None:
        c.setAlpha(alpha)
    return c


# --------------------------------------------------------------------------- app style
def app_qss() -> str:
    return f"""
    QWidget {{
        color: {TEXT};
        font-family: "{FONT_SANS}";
        font-size: 13px;
        background: transparent;
    }}
    QToolTip {{
        background: {SURFACE_HI};
        color: {TEXT};
        border: 1px solid {BORDER};
        padding: 6px 8px;
        border-radius: 6px;
    }}
    #AppRoot {{
        background: {BG};
        border: 1px solid #1E2B3A;
    }}
    #TitleBar {{
        background: {TITLE_BG};
        border-bottom: 1px solid {BORDER_SOFT};
    }}
    #Sidebar {{
        background: {SIDEBAR_BG};
        border-right: 1px solid {BORDER_SOFT};
    }}
    #ContentArea {{
        background: qradialgradient(cx:0.78, cy:0.08, radius:1.1, fx:0.78, fy:0.08,
            stop:0 #121C27, stop:0.38 #0D141D, stop:1 {BG});
    }}
    #PageTitle {{
        color: {TEXT};
        font-family: "{FONT_SERIF}";
        font-size: 32px;
        font-weight: 600;
    }}
    #PageSubtitle {{
        color: {MUTED};
        font-size: 13px;
    }}
    #Overline {{
        color: {GOLD_DIM};
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 2px;
    }}
    #SectionTitle {{
        color: {TEXT};
        font-family: "{FONT_SERIF}";
        font-size: 19px;
        font-weight: 600;
    }}
    #SectionCaption {{
        color: {MUTED};
        font-size: 12px;
    }}
    QFrame#Card {{
        background: {SURFACE};
        border: 1px solid {BORDER_SOFT};
        border-radius: 14px;
    }}
    QFrame#CardHi {{
        background: {SURFACE_HI};
        border: 1px solid {BORDER};
        border-radius: 14px;
    }}
    QFrame#CardSoft {{
        background: {SURFACE_SOFT};
        border: 1px solid {BORDER_SOFT};
        border-radius: 12px;
    }}
    QFrame#GoldCard {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #1E1A13, stop:0.55 #151820, stop:1 #10161F);
        border: 1px solid #4B3C22;
        border-radius: 14px;
    }}
    QLabel#Muted {{ color: {MUTED}; }}
    QLabel#Soft {{ color: {TEXT_SOFT}; }}
    QLabel#GoldText {{ color: {GOLD}; }}
    QLabel#RedText {{ color: {RED}; }}
    QLabel#GreenText {{ color: {GREEN}; }}
    QLabel#YellowText {{ color: {YELLOW}; }}
    QLabel#BlueText {{ color: {BLUE}; }}
    QLabel#BigNumber {{
        color: {TEXT};
        font-family: "{FONT_SERIF}";
        font-size: 30px;
        font-weight: 600;
    }}
    QLabel#Pill {{
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
        background: {SURFACE_HI};
        color: {TEXT_SOFT};
        border: 1px solid {BORDER};
    }}
    QLabel#Pill[tone="gold"] {{
        background: {GOLD_DEEP}; color: {GOLD_BRIGHT}; border: 1px solid #5B4828;
    }}
    QLabel#Pill[tone="green"] {{
        background: {GREEN_SOFT}; color: {GREEN}; border: 1px solid #235441;
    }}
    QLabel#Pill[tone="red"] {{
        background: {RED_SOFT}; color: #FFB3B6; border: 1px solid #643038;
    }}
    QLabel#Pill[tone="yellow"] {{
        background: {YELLOW_SOFT}; color: #FFE0A0; border: 1px solid #625024;
    }}
    QLabel#Pill[tone="blue"] {{
        background: {BLUE_SOFT}; color: {BLUE}; border: 1px solid #285265;
    }}
    QLabel#Pill[tone="purple"] {{
        background: {PURPLE_SOFT}; color: {PURPLE}; border: 1px solid #493C72;
    }}
    QPushButton {{
        background: {SURFACE_HI};
        color: {TEXT};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 9px 15px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background: #1C2939;
        border-color: #3B4F68;
    }}
    QPushButton:pressed {{ background: #0F1722; }}
    QPushButton:disabled {{
        color: {MUTED_DIM};
        background: #111923;
        border-color: {BORDER_SOFT};
    }}
    QPushButton#Primary {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E4BF7C, stop:1 #F2D79E);
        color: #15120D;
        border: 1px solid #F4DCA8;
        font-weight: 700;
    }}
    QPushButton#Primary:hover {{ background: #F7DDA5; }}
    QPushButton#Primary:pressed {{ background: #D9B36D; }}
    QPushButton#Primary:disabled {{
        background: #2A2A25; color: #77705F; border-color: #34352E;
    }}
    QPushButton#Ghost {{
        background: transparent;
        border: 1px solid {BORDER};
        color: {TEXT_SOFT};
    }}
    QPushButton#Ghost:hover {{ background: {SURFACE_HI}; border-color: #3B4F68; color: {TEXT}; }}
    QPushButton#Danger {{
        background: #321B1F;
        border: 1px solid #6B323A;
        color: #FFB9BC;
    }}
    QPushButton#Danger:hover {{ background: #452329; }}
    QPushButton#Link {{
        background: transparent; border: none; padding: 2px 0;
        color: {GOLD}; font-weight: 500;
    }}
    QPushButton#Link:hover {{ color: {GOLD_BRIGHT}; }}
    QPushButton#Nav {{
        background: transparent;
        border: none;
        border-radius: 9px;
        color: {MUTED};
        text-align: left;
        padding: 11px 14px;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton#Nav:hover {{ background: #131D29; color: {TEXT_SOFT}; }}
    QPushButton#Nav:checked {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2A2317, stop:1 #17202A);
        color: {GOLD_BRIGHT};
        border: 1px solid #4B3D24;
        font-weight: 600;
    }}
    QPushButton#WinButton {{
        background: transparent;
        border: none;
        border-radius: 6px;
        padding: 0;
        color: {MUTED};
        font-size: 14px;
    }}
    QPushButton#WinButton:hover {{ background: {SURFACE_HI}; color: {TEXT}; }}
    QPushButton#CloseButton {{
        background: transparent;
        border: none;
        border-radius: 6px;
        padding: 0;
        color: {MUTED};
        font-size: 14px;
    }}
    QPushButton#CloseButton:hover {{ background: #5A252C; color: #FFD8DA; }}
    QPushButton#Segment {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 7px 14px;
        color: {MUTED};
        font-weight: 500;
    }}
    QPushButton#Segment:hover {{ color: {TEXT}; }}
    QPushButton#Segment:checked {{
        background: {GOLD_DEEP};
        border: 1px solid #5B4828;
        color: {GOLD_BRIGHT};
        font-weight: 600;
    }}
    QPushButton#SlotChoice {{
        background: {SURFACE_SOFT};
        border: 1px solid {BORDER_SOFT};
        border-radius: 10px;
        padding: 8px 10px;
        text-align: left;
    }}
    QPushButton#SlotChoice:hover {{ border-color: {GOLD_DIM}; background: #141D28; }}
    QPushButton#SlotChoice:checked {{ border-color: {GOLD}; background: {GOLD_DEEP}; }}
    QLineEdit, QTextEdit, QPlainTextEdit {{
        background: #0D141D;
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 8px 10px;
        color: {TEXT};
        selection-background-color: #6D572F;
        selection-color: #FFF5DF;
    }}
    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {{ border-color: {GOLD_DIM}; }}
    QComboBox {{
        background: #0D141D;
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 8px 12px;
        color: {TEXT};
        min-height: 18px;
    }}
    QComboBox:hover {{ border-color: #3B4F68; }}
    QComboBox QAbstractItemView {{
        background: {SURFACE_HI};
        border: 1px solid {BORDER};
        selection-background-color: {GOLD_DEEP};
        selection-color: {GOLD_BRIGHT};
        color: {TEXT};
        outline: 0;
        padding: 4px;
    }}
    QCheckBox {{ spacing: 8px; color: {TEXT_SOFT}; }}
    QCheckBox::indicator {{
        width: 16px; height: 16px; border-radius: 4px;
        border: 1px solid #405269; background: #0D141D;
    }}
    QCheckBox::indicator:checked {{
        background: {GOLD}; border-color: {GOLD};
    }}
    QScrollArea {{ border: none; background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: #2A384A; border-radius: 4px; min-height: 28px; }}
    QScrollBar::handle:vertical:hover {{ background: #40556E; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
    QScrollBar::handle:horizontal {{ background: #2A384A; border-radius: 4px; min-width: 28px; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
    QSplitter::handle {{ background: {BORDER_SOFT}; width: 1px; }}
    QMenu {{
        background: {SURFACE_HI};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 6px;
        color: {TEXT};
    }}
    QMenu::item {{ padding: 7px 22px 7px 10px; border-radius: 5px; }}
    QMenu::item:selected {{ background: {GOLD_DEEP}; color: {GOLD_BRIGHT}; }}
    QDialog {{ background: {BG}; }}
    """


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.setFont(font(10))
    app.setStyleSheet(app_qss())


# --------------------------------------------------------------------------- line icons
def draw_icon(painter: QPainter, name: str, rect: QRectF, color_: QColor | str = TEXT, width: float = 1.7) -> None:
    """Draw a small consistent line icon inside ``rect``."""

    c = QColor(color_) if not isinstance(color_, QColor) else color_
    pen = QPen(c, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
    cx, cy = x + w / 2, y + h / 2
    if name == "dashboard":
        # compass / crosshair
        painter.drawEllipse(QPointF(cx, cy), w * 0.37, h * 0.37)
        painter.drawLine(QPointF(cx, y + h * 0.06), QPointF(cx, y + h * 0.25))
        painter.drawLine(QPointF(cx, y + h * 0.75), QPointF(cx, y + h * 0.94))
        painter.drawLine(QPointF(x + w * 0.06, cy), QPointF(x + w * 0.25, cy))
        painter.drawLine(QPointF(x + w * 0.75, cy), QPointF(x + w * 0.94, cy))
        painter.drawEllipse(QPointF(cx, cy), w * 0.08, h * 0.08)
    elif name == "image":
        painter.drawRoundedRect(QRectF(x + w * 0.10, y + h * 0.14, w * 0.80, h * 0.72), 3, 3)
        painter.drawEllipse(QPointF(x + w * 0.32, y + h * 0.35), w * 0.075, h * 0.075)
        path = QPainterPath()
        path.moveTo(x + w * 0.14, y + h * 0.76)
        path.lineTo(x + w * 0.40, y + h * 0.48)
        path.lineTo(x + w * 0.58, y + h * 0.67)
        path.lineTo(x + w * 0.70, y + h * 0.55)
        path.lineTo(x + w * 0.88, y + h * 0.76)
        painter.drawPath(path)
    elif name == "users":
        painter.drawEllipse(QPointF(cx, y + h * 0.34), w * 0.16, h * 0.16)
        path = QPainterPath()
        path.moveTo(x + w * 0.18, y + h * 0.86)
        path.cubicTo(x + w * 0.18, y + h * 0.55, x + w * 0.82, y + h * 0.55, x + w * 0.82, y + h * 0.86)
        painter.drawPath(path)
        painter.drawArc(QRectF(x + w * 0.56, y + h * 0.20, w * 0.30, h * 0.34), -70 * 16, 140 * 16)
    elif name == "plan":
        painter.drawEllipse(QPointF(x + w * 0.25, y + h * 0.28), w * 0.12, h * 0.12)
        painter.drawEllipse(QPointF(x + w * 0.75, y + h * 0.30), w * 0.12, h * 0.12)
        painter.drawEllipse(QPointF(x + w * 0.50, y + h * 0.77), w * 0.12, h * 0.12)
        painter.drawLine(QPointF(x + w * 0.35, y + h * 0.35), QPointF(x + w * 0.65, y + h * 0.35))
        painter.drawLine(QPointF(x + w * 0.30, y + h * 0.40), QPointF(x + w * 0.45, y + h * 0.67))
        painter.drawLine(QPointF(x + w * 0.70, y + h * 0.41), QPointF(x + w * 0.55, y + h * 0.67))
    elif name == "book":
        painter.drawRoundedRect(QRectF(x + w * 0.16, y + h * 0.14, w * 0.68, h * 0.74), 2, 2)
        painter.drawLine(QPointF(x + w * 0.32, y + h * 0.14), QPointF(x + w * 0.32, y + h * 0.88))
        painter.drawLine(QPointF(x + w * 0.43, y + h * 0.35), QPointF(x + w * 0.72, y + h * 0.35))
        painter.drawLine(QPointF(x + w * 0.43, y + h * 0.52), QPointF(x + w * 0.72, y + h * 0.52))
    elif name == "shield":
        path = QPainterPath()
        path.moveTo(cx, y + h * 0.08)
        path.lineTo(x + w * 0.86, y + h * 0.24)
        path.lineTo(x + w * 0.82, y + h * 0.60)
        path.cubicTo(x + w * 0.78, y + h * 0.80, cx + w * 0.10, y + h * 0.92, cx, y + h * 0.96)
        path.cubicTo(cx - w * 0.10, y + h * 0.92, x + w * 0.22, y + h * 0.80, x + w * 0.18, y + h * 0.60)
        path.lineTo(x + w * 0.14, y + h * 0.24)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QPointF(cx - w * 0.16, cy), QPointF(cx - w * 0.03, cy + h * 0.13))
        painter.drawLine(QPointF(cx - w * 0.03, cy + h * 0.13), QPointF(cx + w * 0.20, cy - h * 0.12))
    elif name == "spark":
        for angle in (0, 45, 90, 135):
            rad = math.radians(angle)
            dx, dy = math.cos(rad) * w * 0.42, math.sin(rad) * h * 0.42
            painter.drawLine(QPointF(cx - dx, cy - dy), QPointF(cx + dx, cy + dy))
        painter.setBrush(c)
        painter.drawEllipse(QPointF(cx, cy), w * 0.10, h * 0.10)
    elif name == "upload":
        painter.drawLine(QPointF(cx, y + h * 0.16), QPointF(cx, y + h * 0.63))
        painter.drawLine(QPointF(cx, y + h * 0.16), QPointF(cx - w * 0.20, y + h * 0.36))
        painter.drawLine(QPointF(cx, y + h * 0.16), QPointF(cx + w * 0.20, y + h * 0.36))
        path = QPainterPath()
        path.moveTo(x + w * 0.16, y + h * 0.66)
        path.lineTo(x + w * 0.16, y + h * 0.82)
        path.lineTo(x + w * 0.84, y + h * 0.82)
        path.lineTo(x + w * 0.84, y + h * 0.66)
        painter.drawPath(path)
    elif name == "play":
        poly = QPolygonF(
            [QPointF(x + w * 0.28, y + h * 0.14), QPointF(x + w * 0.84, cy), QPointF(x + w * 0.28, y + h * 0.86)]
        )
        painter.setBrush(c)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(poly)
    elif name == "stop":
        painter.setBrush(c)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(x + w * 0.22, y + h * 0.22, w * 0.56, h * 0.56), 2, 2)
    elif name == "refresh":
        painter.drawArc(QRectF(x + w * 0.14, y + h * 0.14, w * 0.72, h * 0.72), 50 * 16, 290 * 16)
        painter.drawLine(QPointF(x + w * 0.78, y + h * 0.14), QPointF(x + w * 0.84, y + h * 0.36))
        painter.drawLine(QPointF(x + w * 0.78, y + h * 0.14), QPointF(x + w * 0.58, y + h * 0.20))
    elif name == "check":
        painter.drawLine(QPointF(x + w * 0.16, cy), QPointF(x + w * 0.42, y + h * 0.74))
        painter.drawLine(QPointF(x + w * 0.42, y + h * 0.74), QPointF(x + w * 0.84, y + h * 0.25))
    elif name == "warning":
        path = QPainterPath()
        path.moveTo(cx, y + h * 0.10)
        path.lineTo(x + w * 0.92, y + h * 0.88)
        path.lineTo(x + w * 0.08, y + h * 0.88)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QPointF(cx, y + h * 0.36), QPointF(cx, y + h * 0.60))
        painter.drawPoint(QPointF(cx, y + h * 0.74))
    elif name == "crosshair":
        painter.drawEllipse(QPointF(cx, cy), w * 0.34, h * 0.34)
        painter.drawLine(QPointF(cx, y + h * 0.08), QPointF(cx, y + h * 0.32))
        painter.drawLine(QPointF(cx, y + h * 0.68), QPointF(cx, y + h * 0.92))
        painter.drawLine(QPointF(x + w * 0.08, cy), QPointF(x + w * 0.32, cy))
        painter.drawLine(QPointF(x + w * 0.68, cy), QPointF(x + w * 0.92, cy))
        painter.setBrush(c)
        painter.drawEllipse(QPointF(cx, cy), w * 0.055, h * 0.055)
    elif name == "close":
        painter.drawLine(QPointF(x + w * 0.22, y + h * 0.22), QPointF(x + w * 0.78, y + h * 0.78))
        painter.drawLine(QPointF(x + w * 0.78, y + h * 0.22), QPointF(x + w * 0.22, y + h * 0.78))
    elif name == "minimize":
        painter.drawLine(QPointF(x + w * 0.20, cy), QPointF(x + w * 0.80, cy))
    elif name == "maximize":
        painter.drawRoundedRect(QRectF(x + w * 0.22, y + h * 0.22, w * 0.56, h * 0.56), 2, 2)
    elif name == "chevron":
        painter.drawLine(QPointF(x + w * 0.34, y + h * 0.18), QPointF(x + w * 0.66, cy))
        painter.drawLine(QPointF(x + w * 0.66, cy), QPointF(x + w * 0.34, y + h * 0.82))
    elif name == "arrow":
        painter.drawLine(QPointF(x + w * 0.12, cy), QPointF(x + w * 0.86, cy))
        painter.drawLine(QPointF(x + w * 0.60, y + h * 0.22), QPointF(x + w * 0.86, cy))
        painter.drawLine(QPointF(x + w * 0.60, y + h * 0.78), QPointF(x + w * 0.86, cy))
    elif name == "clock":
        painter.drawEllipse(QPointF(cx, cy), w * 0.38, h * 0.38)
        painter.drawLine(QPointF(cx, cy), QPointF(cx, y + h * 0.24))
        painter.drawLine(QPointF(cx, cy), QPointF(x + w * 0.65, cy + h * 0.10))
    elif name == "lock":
        painter.drawRoundedRect(QRectF(x + w * 0.20, y + h * 0.44, w * 0.60, h * 0.42), 3, 3)
        painter.drawArc(QRectF(x + w * 0.30, y + h * 0.10, w * 0.40, h * 0.54), 0, 180 * 16)
        painter.drawPoint(QPointF(cx, y + h * 0.65))
    elif name == "trash":
        painter.drawRoundedRect(QRectF(x + w * 0.22, y + h * 0.28, w * 0.56, h * 0.58), 2, 2)
        painter.drawLine(QPointF(x + w * 0.14, y + h * 0.24), QPointF(x + w * 0.86, y + h * 0.24))
        painter.drawLine(QPointF(x + w * 0.38, y + h * 0.16), QPointF(x + w * 0.62, y + h * 0.16))
        painter.drawLine(QPointF(x + w * 0.42, y + h * 0.42), QPointF(x + w * 0.42, y + h * 0.72))
        painter.drawLine(QPointF(x + w * 0.58, y + h * 0.42), QPointF(x + w * 0.58, y + h * 0.72))
    elif name == "edit":
        path = QPainterPath()
        path.moveTo(x + w * 0.16, y + h * 0.82)
        path.lineTo(x + w * 0.24, y + h * 0.56)
        path.lineTo(x + w * 0.68, y + h * 0.12)
        path.lineTo(x + w * 0.88, y + h * 0.32)
        path.lineTo(x + w * 0.44, y + h * 0.76)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QPointF(x + w * 0.58, y + h * 0.22), QPointF(x + w * 0.78, y + h * 0.42))
    elif name == "eye":
        path = QPainterPath()
        path.moveTo(x + w * 0.08, cy)
        path.cubicTo(x + w * 0.32, y + h * 0.14, x + w * 0.68, y + h * 0.14, x + w * 0.92, cy)
        path.cubicTo(x + w * 0.68, y + h * 0.86, x + w * 0.32, y + h * 0.86, x + w * 0.08, cy)
        painter.drawPath(path)
        painter.drawEllipse(QPointF(cx, cy), w * 0.14, h * 0.14)
    elif name == "folder":
        path = QPainterPath()
        path.moveTo(x + w * 0.10, y + h * 0.24)
        path.lineTo(x + w * 0.40, y + h * 0.24)
        path.lineTo(x + w * 0.50, y + h * 0.36)
        path.lineTo(x + w * 0.90, y + h * 0.36)
        path.lineTo(x + w * 0.90, y + h * 0.84)
        path.lineTo(x + w * 0.10, y + h * 0.84)
        path.closeSubpath()
        painter.drawPath(path)
    else:
        # dot fallback
        painter.setBrush(c)
        painter.drawEllipse(QPointF(cx, cy), w * 0.12, h * 0.12)
    painter.restore()


def icon_pixmap(name: str, size: int = 20, color_: str = TEXT, width: float = 1.7, dpr: float = 2.0) -> QPixmap:
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    draw_icon(p, name, QRectF(0, 0, size, size), color_, width)
    p.end()
    return pm


def qicon(name: str, color_: str = TEXT, active_color: str | None = None, size: int = 20) -> QIcon:
    icon = QIcon()
    icon.addPixmap(icon_pixmap(name, size, color_), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(icon_pixmap(name, size, active_color or GOLD_BRIGHT), QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(icon_pixmap(name, size, active_color or GOLD_BRIGHT), QIcon.Mode.Active, QIcon.State.On)
    return icon


def draw_brand_mark(painter: QPainter, rect: QRectF) -> None:
    """Crescent + four-point tactical star inside a thin ring."""

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx, cy = rect.center().x(), rect.center().y()
    r = min(rect.width(), rect.height()) / 2
    ring = QPen(QColor("#6B5731"), 1.2)
    painter.setPen(ring)
    painter.setBrush(QColor("#111821"))
    painter.drawEllipse(QPointF(cx, cy), r * 0.94, r * 0.94)
    # crescent
    path = QPainterPath()
    path.addEllipse(QPointF(cx - r * 0.10, cy), r * 0.47, r * 0.47)
    cut = QPainterPath()
    cut.addEllipse(QPointF(cx + r * 0.14, cy - r * 0.06), r * 0.45, r * 0.45)
    path = path.subtracted(cut)
    painter.setPen(Qt.PenStyle.NoPen)
    grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
    grad.setColorAt(0.0, QColor("#F8E6BC"))
    grad.setColorAt(1.0, QColor("#C79D57"))
    painter.setBrush(QBrush(grad))
    painter.drawPath(path)
    # star
    star = QPainterPath()
    sx, sy = cx + r * 0.34, cy - r * 0.30
    for i in range(8):
        angle = math.radians(i * 45 - 90)
        radius = r * (0.26 if i % 2 == 0 else 0.07)
        pt = QPointF(sx + math.cos(angle) * radius, sy + math.sin(angle) * radius)
        if i == 0:
            star.moveTo(pt)
        else:
            star.lineTo(pt)
    star.closeSubpath()
    painter.setBrush(QColor("#F8E6BC"))
    painter.drawPath(star)
    painter.restore()


def brand_pixmap(size: int = 64, dpr: float = 2.0) -> QPixmap:
    pm = QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    draw_brand_mark(p, QRectF(0, 0, size, size))
    p.end()
    return pm


def make_app_icon() -> QIcon:
    icon = QIcon()
    for s in (24, 32, 48, 64, 128, 256):
        icon.addPixmap(brand_pixmap(s))
    return icon


def qcolor_alpha(hex_color: str, alpha: int) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def subtle_grid_pixmap(size: int = 400) -> QPixmap:
    """Decorative faint grid for empty hero panels."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setPen(QPen(QColor(255, 255, 255, 7), 1))
    step = 32
    for i in range(0, size, step):
        p.drawLine(i, 0, i, size)
        p.drawLine(0, i, size, i)
    p.end()
    return pm
