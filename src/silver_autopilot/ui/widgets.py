"""Reusable Qt widgets and small layout helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from . import theme as T


def repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


class Pill(QLabel):
    def __init__(self, text: str = "", tone: str = "muted", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("Pill")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.set_tone(tone)

    def set_tone(self, tone: str) -> None:
        self.setProperty("tone", tone)
        repolish(self)

    def set_pill(self, text: str, tone: str = "muted") -> None:
        self.setText(text)
        self.set_tone(tone)


class Card(QFrame):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        object_name: str = "Card",
        margins: tuple[int, int, int, int] = (22, 20, 22, 20),
        spacing: int = 12,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(spacing)

    def add(self, widget: QWidget, *args: Any, **kwargs: Any) -> QWidget:
        self.body.addWidget(widget, *args, **kwargs)
        return widget

    def add_layout(self, layout: Any) -> Any:
        self.body.addLayout(layout)
        return layout


class HLine(QFrame):
    def __init__(self, color: str = T.BORDER_SOFT, height: int = 1, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(height)
        self.setStyleSheet(f"background: {color}; border: none;")


class VLine(QFrame):
    def __init__(self, color: str = T.BORDER_SOFT, width: int = 1, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(width)
        self.setStyleSheet(f"background: {color}; border: none;")


class PageHeader(QWidget):
    """Consistent title block used by every page."""

    def __init__(
        self,
        overline: str,
        title: str,
        subtitle: str = "",
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.overline = QLabel(overline.upper())
        self.overline.setObjectName("Overline")
        self.title = QLabel(title)
        self.title.setObjectName("PageTitle")
        self.subtitle = QLabel(subtitle)
        self.subtitle.setObjectName("PageSubtitle")
        self.subtitle.setWordWrap(True)
        lay.addWidget(self.overline)
        lay.addWidget(self.title)
        if subtitle:
            lay.addWidget(self.subtitle)


class SectionTitle(QWidget):
    def __init__(
        self,
        title: str,
        caption: str = "",
        *,
        right_widget: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("SectionTitle")
        col.addWidget(self.title_label)
        self.caption_label = QLabel(caption)
        self.caption_label.setObjectName("SectionCaption")
        self.caption_label.setWordWrap(True)
        if caption:
            col.addWidget(self.caption_label)
        lay.addLayout(col, 1)
        if right_widget is not None:
            lay.addWidget(right_widget, 0, Qt.AlignmentFlag.AlignTop)
        self._right = right_widget


class PortraitBadge(QWidget):
    """Circular character portrait with slot badge and state ring."""

    def __init__(
        self,
        *,
        slot: int | None = None,
        size: int = 56,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._slot = slot
        self._size = size
        self._pixmap: QPixmap | None = None
        self._fallback_color = "#7C8CA0"
        self._initial = "?"
        self._active = False
        self._dimmed = False
        self._confidence: float | None = None
        self.setFixedSize(size + 10, size + 10)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_character(self, card: dict[str, Any] | None, *, active: bool = False, dimmed: bool = False, confidence: float | None = None) -> None:
        self._active = active
        self._dimmed = dimmed
        self._confidence = confidence
        if not card:
            self._pixmap = None
            self._fallback_color = "#344253"
            self._initial = "·"
        else:
            self._fallback_color = str(card.get("color", "#7C8CA0"))
            self._initial = str(card.get("name", "?"))[:1]
            self._pixmap = load_portrait(str(card.get("id", "")))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        s = self._size
        x = (self.width() - s) / 2
        y = (self.height() - s) / 2
        rect = QRectF(x, y, s, s)
        path = QPainterPath()
        path.addEllipse(rect)
        p.save()
        p.setClipPath(path)
        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                int(s * self._pixmap.devicePixelRatio() * 1.5),
                int(s * self._pixmap.devicePixelRatio() * 1.5),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            # draw centered crop
            sw = scaled.width() / scaled.devicePixelRatio()
            sh = scaled.height() / scaled.devicePixelRatio()
            p.drawPixmap(int(x - (sw - s) / 2), int(y - (sh - s) / 2), scaled)
        else:
            base = QColor(self._fallback_color)
            p.fillRect(rect, base.darker(185))
            p.setPen(QColor(255, 255, 255, 36))
            p.setFont(T.font(max(14, int(s * 0.34)), 600, serif=True))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._initial)
        if self._dimmed:
            p.fillRect(rect, QColor(8, 12, 18, 160))
        # subtle inner shading
        grad = QBrush(QColor(0, 0, 0, 40))
        p.fillRect(QRectF(x, y + s * 0.62, s, s * 0.4), grad)
        p.restore()
        # ring
        ring_color = QColor(T.GOLD_BRIGHT if self._active else (self._fallback_color if not self._dimmed else "#46505D"))
        p.setPen(QPen(ring_color, 2.0 if self._active else 1.3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(rect.adjusted(0.5, 0.5, -0.5, -0.5))
        if self._active:
            p.setPen(QPen(QColor(T.GOLD), 1.0))
            p.drawEllipse(rect.adjusted(-3, -3, 3, 3))
        # slot badge
        if self._slot is not None:
            bs = max(18, int(s * 0.31))
            badge = QRectF(x + 1, y + s - bs - 2, bs, bs)
            p.setPen(QPen(QColor("#77633F"), 1))
            p.setBrush(QColor("#11161C"))
            p.drawRoundedRect(badge, 4, 4)
            p.setPen(QColor(T.GOLD_BRIGHT))
            p.setFont(T.font(max(8, int(bs * 0.48)), 700))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(self._slot))
        p.end()


def load_portrait(character_id: str) -> QPixmap | None:
    if not character_id:
        return None
    from ..knowledge import asset_dir

    for ext in (".png", ".jpg", ".webp"):
        path = asset_dir("portraits", f"{character_id}{ext}")
        if path.is_file():
            pm = QPixmap(str(path))
            if not pm.isNull():
                return pm
    return None


class DropZone(QFrame):
    fileDropped = Signal(str)
    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(190)
        self.setObjectName("DropZone")
        self.setStyleSheet(
            f"""
            QFrame#DropZone {{
                background: #0D141D;
                border: 1px dashed #3A4A5F;
                border-radius: 14px;
            }}
            QFrame#DropZone[drag="true"] {{
                border: 1px dashed {T.GOLD};
                background: #141B20;
            }}
            """
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 24, 26, 24)
        lay.setSpacing(8)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon = QLabel()
        self.icon.setPixmap(T.icon_pixmap("upload", 34, T.GOLD, 1.5))
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title = QLabel("把截图拖到这里，或点击选择图片")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setStyleSheet(f"color: {T.TEXT}; font-size: 15px; font-weight: 600;")
        self.hint = QLabel("支持 PNG / JPG / WebP · 战斗实机、角色教程、操作提示截图都可以\n图片会复制到本程序的 data/uploads，不会改动原文件")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(f"color: {T.MUTED}; font-size: 12px;")
        lay.addWidget(self.icon)
        lay.addWidget(self.title)
        lay.addWidget(self.hint)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setProperty("drag", True)
            repolish(self)

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.setProperty("drag", False)
        repolish(self)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self.setProperty("drag", False)
        repolish(self)
        urls = event.mimeData().urls()
        for url in urls:
            if url.isLocalFile():
                self.fileDropped.emit(url.toLocalFile())
                break

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class AnalysisImageView(QWidget):
    """Aspect-fit image canvas with optional normalized detection overlays."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._overlays: list[dict[str, Any]] = []
        self._placeholder_title = "还没有选择图片"
        self._placeholder_hint = "上传一张战斗截图或角色教程，识别结果会显示在这里"
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, path: str | Path | None) -> None:
        self._overlays = []
        if path:
            pm = QPixmap(str(path))
            self._pixmap = pm if not pm.isNull() else None
        else:
            self._pixmap = None
        self.update()

    def set_overlays(self, overlays: Iterable[dict[str, Any]]) -> None:
        self._overlays = list(overlays)
        self.update()

    def set_placeholder(self, title: str, hint: str = "") -> None:
        self._placeholder_title = title
        if hint:
            self._placeholder_hint = hint
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        outer = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        bg_path = QPainterPath()
        bg_path.addRoundedRect(outer, 12, 12)
        p.fillPath(bg_path, QColor("#080C12"))
        p.setPen(QPen(QColor("#192433"), 1))
        p.drawPath(bg_path)
        if self._pixmap is None:
            # Decorative faint grid + crosshair
            p.save()
            p.setClipPath(bg_path)
            step = 34
            p.setPen(QPen(QColor(255, 255, 255, 5), 1))
            for x in range(0, self.width(), step):
                p.drawLine(x, 0, x, self.height())
            for y in range(0, self.height(), step):
                p.drawLine(0, y, self.width(), y)
            p.restore()
            cx, cy = self.width() / 2, self.height() / 2 - 18
            p.setPen(QPen(QColor(T.GOLD_DIM), 1.3))
            p.drawEllipse(QPointF(cx, cy), 28, 28)
            p.drawLine(int(cx - 40), int(cy), int(cx - 14), int(cy))
            p.drawLine(int(cx + 14), int(cy), int(cx + 40), int(cy))
            p.drawLine(int(cx), int(cy - 40), int(cx), int(cy - 14))
            p.drawLine(int(cx), int(cy + 14), int(cx), int(cy + 40))
            p.setFont(T.font(15, 600))
            p.setPen(QColor(T.TEXT_SOFT))
            p.drawText(QRectF(0, cy + 46, self.width(), 28), Qt.AlignmentFlag.AlignCenter, self._placeholder_title)
            p.setFont(T.font(11))
            p.setPen(QColor(T.MUTED))
            p.drawText(QRectF(30, cy + 76, self.width() - 60, 44), Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap, self._placeholder_hint)
            p.end()
            return

        # Fit image with padding
        pad = 12
        avail = QRectF(pad, pad, self.width() - 2 * pad, self.height() - 2 * pad)
        pm = self._pixmap
        iw, ih = pm.width(), pm.height()
        scale = min(avail.width() / max(1, iw), avail.height() / max(1, ih))
        dw, dh = iw * scale, ih * scale
        dx = avail.x() + (avail.width() - dw) / 2
        dy = avail.y() + (avail.height() - dh) / 2
        img_rect = QRectF(dx, dy, dw, dh)
        p.save()
        clip = QPainterPath()
        clip.addRoundedRect(img_rect, 6, 6)
        p.setClipPath(clip)
        p.drawPixmap(img_rect, pm, QRectF(0, 0, iw, ih))
        # overlays
        for item in self._overlays:
            box = item.get("box")
            if not box or len(box) != 4:
                continue
            bx, by, bw, bh = [float(v) for v in box]
            r = QRectF(dx + bx * dw, dy + by * dh, bw * dw, bh * dh)
            c = QColor(str(item.get("color", T.GOLD)))
            p.setPen(QPen(c, 2))
            p.setBrush(QColor(c.red(), c.green(), c.blue(), 20))
            p.drawRoundedRect(r, 5, 5)
        p.restore()
        # labels drawn after clip so they remain readable; avoid collisions
        # between nearby detections (e.g. four party portraits) by trying
        # above / below / right / left positions.
        placed: list[QRectF] = []
        for item in self._overlays:
            box = item.get("box")
            if not box or len(box) != 4:
                continue
            bx, by, bw, bh = [float(v) for v in box]
            r = QRectF(dx + bx * dw, dy + by * dh, bw * dw, bh * dh)
            label = str(item.get("label", ""))
            if not label:
                continue
            c = QColor(str(item.get("color", T.GOLD)))
            p.setFont(T.font(9, 600))
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(label) + 16
            th = 22
            lx = min(max(dx + 4, r.center().x() - tw / 2), dx + dw - tw - 4)
            candidates = [
                (lx, r.top() - th - 4),
                (lx, r.bottom() + 4),
                (r.right() + 4, r.center().y() - th / 2),
                (r.left() - tw - 4, r.center().y() - th / 2),
            ]
            chosen = None
            for cand_x, cand_y in candidates:
                cand_x = min(max(dx + 4, cand_x), dx + dw - tw - 4)
                cand_y = min(max(dy + 4, cand_y), dy + dh - th - 4)
                rect = QRectF(cand_x, cand_y, tw, th)
                if not any(rect.intersects(p.adjusted(-2, -2, 2, 2)) for p in placed):
                    chosen = rect
                    break
            if chosen is None:
                chosen = QRectF(candidates[0][0], max(dy + 4, candidates[0][1]), tw, th)
                # stack overlapping labels slightly downward
                for p in placed:
                    if chosen.intersects(p):
                        chosen.moveTop(min(dy + dh - th - 4, p.bottom() + 3))
            lr = chosen
            placed.append(lr)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(c.red() // 3, c.green() // 3, c.blue() // 3, 230))
            p.drawRoundedRect(lr, 5, 5)
            p.setPen(c.lighter(135))
            p.drawText(lr, Qt.AlignmentFlag.AlignCenter, label)
        # caption chip: resolution
        p.setFont(T.font(9))
        p.setPen(QColor(230, 230, 230, 160))
        cap = f"{iw} × {ih}"
        fm = p.fontMetrics()
        cw = fm.horizontalAdvance(cap) + 16
        cr = QRectF(dx + dw - cw - 8, dy + dh - 28, cw, 20)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(5, 8, 12, 180))
        p.drawRoundedRect(cr, 5, 5)
        p.setPen(QColor(230, 230, 230, 180))
        p.drawText(cr, Qt.AlignmentFlag.AlignCenter, cap)
        p.end()


class InfoBanner(QFrame):
    def __init__(
        self,
        text: str = "",
        *,
        tone: str = "gold",
        icon: str = "spark",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tone = tone
        self._icon = icon
        self.setObjectName("InfoBanner")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 11, 14, 11)
        lay.setSpacing(10)
        self.icon = QLabel()
        self.icon.setFixedSize(20, 20)
        lay.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.label, 1)
        self.set_tone(tone)

    def set_tone(self, tone: str) -> None:
        self._tone = tone
        colors = {
            "gold": (T.GOLD, "#1A1712", "#3C3220"),
            "green": (T.GREEN, "#0F1B17", "#234436"),
            "red": (T.RED, "#1C1114", "#4A262C"),
            "yellow": (T.YELLOW, "#1B1810", "#45391C"),
            "blue": ("#6BC7EA", "#0D171F", "#234052"),
            "muted": (T.MUTED, T.SURFACE_SOFT, T.BORDER),
        }
        fg, bg, border = colors.get(tone, colors["gold"])
        self.setStyleSheet(
            f"QFrame#InfoBanner {{ background: {bg}; border: 1px solid {border}; border-radius: 10px; }}"
            f"QFrame#InfoBanner QLabel {{ color: {fg}; font-size: 12px; background: transparent; }}"
        )
        self.icon.setPixmap(T.icon_pixmap(self._icon, 18, fg, 1.6))

    def set_text(self, text: str) -> None:
        self.label.setText(text)


class StatBlock(QWidget):
    def __init__(
        self,
        label: str,
        value: str,
        *,
        hint: str = "",
        value_color: str = T.TEXT,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.label = QLabel(label)
        self.label.setStyleSheet(f"color: {T.MUTED}; font-size: 11px;")
        self.value = QLabel(value)
        self.value.setStyleSheet(f"color: {value_color}; font-size: 18px; font-weight: 600;")
        lay.addWidget(self.label)
        lay.addWidget(self.value)
        self.hint = QLabel(hint)
        self.hint.setStyleSheet(f"color: {T.MUTED_DIM}; font-size: 11px;")
        self.hint.setWordWrap(True)
        self.hint.setVisible(bool(hint))
        lay.addWidget(self.hint)

    def set_value(self, value: str, color: str | None = None) -> None:
        self.value.setText(value)
        if color:
            self.value.setStyleSheet(f"color: {color}; font-size: 18px; font-weight: 600;")


def hspacer() -> QSpacerItem:
    return QSpacerItem(1, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)


def vspacer() -> QSpacerItem:
    return QSpacerItem(1, 1, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)


def scrollable(widget: QWidget) -> "QScrollArea":
    from PySide6.QtWidgets import QScrollArea

    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


class ClickableCard(QFrame):
    clicked = Signal()

    def __init__(self, parent: QWidget | None = None, *, object_name: str = "Card") -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class StepRow(QWidget):
    """Timeline-like row used on character cards."""

    def __init__(
        self,
        order: int,
        title: str,
        detail: str,
        *,
        input_hint: str = "",
        color: str = T.GOLD,
        tags: Iterable[str] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        self.num = QLabel(f"{order:02d}")
        self.num.setFixedSize(34, 34)
        self.num.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.num.setStyleSheet(
            f"background: #151E29; border: 1px solid {T.BORDER}; border-radius: 10px; color: {color}; font-weight: 700; font-size: 11px;"
        )
        lay.addWidget(self.num, 0, Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(8)
        t = QLabel(title)
        t.setStyleSheet(f"color: {T.TEXT}; font-size: 14px; font-weight: 600;")
        t.setWordWrap(True)
        head.addWidget(t, 1)
        if input_hint:
            chip = QLabel(input_hint)
            chip.setStyleSheet(
                f"background: {T.SURFACE_HI}; border: 1px solid {T.BORDER}; border-radius: 6px; color: {T.GOLD_BRIGHT}; padding: 2px 7px; font-size: 10px;"
            )
            chip.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
            head.addWidget(chip, 0, Qt.AlignmentFlag.AlignTop)
        col.addLayout(head)
        d = QLabel(detail)
        d.setWordWrap(True)
        d.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        d.setStyleSheet(f"color: {T.TEXT_SOFT}; font-size: 12px; line-height: 1.4;")
        col.addWidget(d)
        if tags:
            tag_row = QHBoxLayout()
            tag_row.setSpacing(6)
            for tag in tags:
                tl = QLabel(f"#{tag}")
                tl.setStyleSheet(f"color: {T.MUTED}; font-size: 10px;")
                tag_row.addWidget(tl)
            tag_row.addStretch(1)
            col.addLayout(tag_row)
        lay.addLayout(col, 1)
