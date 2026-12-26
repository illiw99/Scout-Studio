"""Native field editor and asynchronous work primitives."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, QPointF, QRectF, QRunnable, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QBoxLayout, QDialog, QFrame, QHBoxLayout, QLabel, QProgressBar, QScrollArea,
    QSlider, QStyle, QVBoxLayout, QWidget,
)
from .theme import active_colors


class Signals(QObject):
    done = Signal(object)
    error = Signal(str)
    progress = Signal(int)


class Task(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = Signals()

    def run(self):
        try:
            self.signals.done.emit(self.fn(self.signals.progress.emit))
        except (Exception, SystemExit) as exc:
            self.signals.error.emit(str(exc))


def available_size(window):
    """Qt reports logical pixels. Leave space for window-manager decorations."""
    return window.screen().availableGeometry().size() - QSize(32, 80)


class ContentDialog(QDialog):
    """Fit the form after wrapping at its actual width, including dynamic errors."""
    def __init__(self, parent, width):
        super().__init__(parent)
        self.preferred_width = width
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.panel = QWidget()
        self.body = QVBoxLayout(self.panel)
        self.body.setContentsMargins(20, 20, 20, 20)
        self.body.setSpacing(12)
        self.scroll.setWidget(self.panel)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.scroll)
        self.panel.installEventFilter(self)

    def fit_content(self):
        available = available_size(self)
        minimum = self.body.minimumSize()
        width = max(minimum.width(), min(self.preferred_width, available.width()))
        height = self.body.totalHeightForWidth(width)
        if height < 0:
            height = self.body.sizeHint().height()
        # Reserve scrollbar space before wrapping again, otherwise a vertical
        # scrollbar can force a second, unnecessary horizontal scrollbar.
        extent = self.scroll.verticalScrollBar().sizeHint().width()
        if height > available.height():
            width = max(minimum.width(), min(width, available.width() - extent))
            height = max(height, self.body.totalHeightForWidth(width))
        height = max(minimum.height(), height)
        self.panel.setFixedSize(width, height)
        if height > available.height():
            width += extent
        if width > available.width():
            height += self.scroll.horizontalScrollBar().sizeHint().height()
        self.setFixedSize(QSize(width, height).boundedTo(available))

    def showEvent(self, event):
        self.fit_content()
        super().showEvent(event)

    def eventFilter(self, watched, event):
        if watched is self.panel and event.type() == QEvent.Type.LayoutRequest and self.isVisible():
            self.fit_content()
        return False


class ProgressBar(QProgressBar):
    """A thin track never has room for text. Place status in a separate label."""
    def __init__(self, name):
        super().__init__()
        self.setAccessibleName(name)
        self.setTextVisible(False)
        self.setFixedHeight(8)


class MatchTitle(QLabel):
    """Keep the original title available for accessibility and the tooltip."""
    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, rect.width())
        painter.setPen(self.palette().windowText().color())
        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)


class TransportBar(QFrame):
    """Give the clock and seek slider their own row when both side panels are open."""
    def __init__(self, slider, clock):
        super().__init__()
        self.setObjectName('transportBar')
        self.rows = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.rows.setContentsMargins(5, 4, 5, 4)
        self.rows.setSpacing(8)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(2)
        self.rows.addLayout(self.buttons)
        seek = QHBoxLayout()
        seek.setSpacing(8)
        seek.addWidget(slider, 1)
        seek.addWidget(clock)
        self.rows.addLayout(seek, 1)
        self.clock = clock

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Allow enough room to scrub even at the full timestamp precision.
        seek_width = self.clock.sizeHint().width() + 120
        narrow = self.width() < self.buttons.minimumSize().width() + seek_width
        direction = QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight
        if self.rows.direction() != direction:
            self.rows.setDirection(direction)
            self.rows.setSpacing(4 if narrow else 8)


class SeekSlider(QSlider):
    """Click anywhere to seek; preserve Qt's pressed/moved/released contract."""
    def move_to(self, event):
        value = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(),
            round(event.position().x()), max(1, self.width()), self.invertedAppearance())
        self.setValue(value)
        self.sliderMoved.emit(value)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setFocus()
            self.setSliderDown(True)
            self.move_to(event)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self.move_to(event)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.isSliderDown() and event.button() == Qt.MouseButton.LeftButton:
            self.move_to(event)
            self.setSliderDown(False)
            event.accept()
        else:
            super().mouseReleaseEvent(event)


class FieldCanvas(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.points = []
        self.drag = -1
        self.setMinimumSize(380, 220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_frame(self, rgb, points):
        h, w, _ = rgb.shape
        self.image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.points = [list(p) for p in points]
        self.drag = -1
        self.update()

    def image_rect(self):
        if self.image.isNull():
            return QRectF()
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width()-size.width())/2, (self.height()-size.height())/2, size.width(), size.height())

    def position(self, p):
        rect = self.image_rect()
        return [(p.x()-rect.x())/rect.width(), (p.y()-rect.y())/rect.height()]

    def near(self, p):
        rect = self.image_rect()
        for i, (x, y) in enumerate(self.points):
            if (p.x()-rect.x()-x*rect.width())**2 + (p.y()-rect.y()-y*rect.height())**2 < 144:
                return i
        return -1

    def paintEvent(self, event):
        colors = active_colors()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(colors['video']))
        if self.image.isNull():
            painter.setPen(QColor(colors['muted']))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Select a video to draw its field')
            return
        rect = self.image_rect()
        painter.drawImage(rect, self.image)
        poly = QPolygonF([QPointF(rect.x()+x*rect.width(), rect.y()+y*rect.height()) for x, y in self.points])
        # Footage can be dark or bright regardless of the application theme.
        if len(poly) >= 2:
            painter.setPen(QPen(QColor('#10141d'), 4))
            painter.drawPolygon(poly)
        painter.setPen(QPen(QColor('#bac8ff'), 2))
        tint = QColor(colors['focus'])
        tint.setAlpha(38)
        painter.setBrush(tint)
        if len(poly) >= 3:
            painter.drawPolygon(poly)
        elif len(poly) > 1:
            painter.drawPolyline(poly)
        for i, p in enumerate(poly):
            painter.setBrush(QColor(colors['accent']))
            painter.setPen(QPen(QColor(colors['bg']), 2))
            painter.drawEllipse(p, 8, 8)
            painter.drawText(QRectF(p.x()-8, p.y()-9, 16, 18), Qt.AlignmentFlag.AlignCenter, str(i+1))

    def mousePressEvent(self, event):
        if self.image.isNull() or not self.image_rect().contains(event.position()):
            return
        self.setFocus()
        i = self.near(event.position())
        if event.button() == Qt.MouseButton.RightButton:
            if i >= 0:
                self.points.pop(i)
                self.changed.emit()
        elif event.button() == Qt.MouseButton.LeftButton:
            if i >= 0:
                self.drag = i
            else:
                self.points.append(self.position(event.position()))
                self.changed.emit()
        self.update()

    def mouseMoveEvent(self, event):
        if self.drag >= 0:
            self.points[self.drag] = [max(0, min(1, n)) for n in self.position(event.position())]
            self.changed.emit()
            self.update()

    def mouseReleaseEvent(self, event):
        self.drag = -1

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete, Qt.Key.Key_Z):
            self.undo()
        else:
            super().keyPressEvent(event)

    def undo(self):
        if self.points:
            self.points.pop()
            self.changed.emit()
            self.update()

    def clear(self):
        self.points = []
        self.changed.emit()
        self.update()
