"""Zaznaczanie narożników kart na własnych zdjęciach (F7-T7).

    python scripts/annotate_photos.py
    python scripts/annotate_photos.py --photo S05_U01
    python scripts/annotate_photos.py --photo S01_U01 --output powtorka.csv

Lewy przycisk zaznacza narożnik, prawy - narożnik zasłonięty (w przybliżeniu). Klikany jest
punkt przecięcia przedłużonych krawędzi karty. Zapis następuje po każdej karcie.
Przy kartach nachodzących widać linie pomocnicze, a zasłonięte narożniki są oznaczane
automatycznie na podstawie kolejności kart, więc wystarczy lewy przycisk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QImage, QKeySequence, QPainter, QPen, QPixmap,
                           QPolygonF, QShortcut)
from PySide6.QtWidgets import (QApplication, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QVBoxLayout, QWidget)

from cardvision.datasets.annotations import (CardAnnotation, card_pose, guide_lines, make_annotation,
                                             mark_hidden_corners, middle_corner, read_annotations, write_annotations)
from cardvision.datasets.own_index import OwnPhoto, load_own_photos
from cardvision.geometry.rectify import warp_card
from cardvision.io.image_source import read_image
from cardvision.labels import card_display

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA = REPO_ROOT / "data" / "metadata"
IMAGES = REPO_ROOT / "data" / "own" / "images"

GRAB_RADIUS = 10       # piksele ekranu
LOUPE_SIZE, LOUPE_ZOOM = 260, 2
HELP = ("Lewy: narożnik    Prawy: narożnik zasłonięty\n"
        "Przeciągnięcie: poprawka narożnika\n"
        "Kółko: powiększenie    Środkowy: przesuwanie\n"
        "Ctrl+Z: cofnij    Delete: usuń kartę\n"
        "R: obróć podgląd o 90°    F: całe zdjęcie\n"
        "L: linie pomocnicze\n"
        "PgDn / PgUp: następne / poprzednie zdjęcie")


def to_pixmap(image: np.ndarray) -> QPixmap:
    h, w = image.shape[:2]
    return QPixmap.fromImage(QImage(image.data, w, h, image.strides[0],
                                    QImage.Format.Format_BGR888))


class PhotoView(QGraphicsView):
    clicked = Signal(QPointF, bool)
    grabbed = Signal(QPointF, float)
    dragged = Signal(QPointF)
    released = Signal()
    hovered = Signal(QPointF)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.dragging = False
        self._pan = None

    def fit(self):
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        pos = self.mapToScene(event.position().toPoint())
        if event.button() == Qt.MouseButton.MiddleButton:
            self._pan = event.position()
        elif event.button() == Qt.MouseButton.LeftButton:
            self.grabbed.emit(pos, GRAB_RADIUS / self.transform().m11())
            if not self.dragging:
                self.clicked.emit(pos, False)
        elif event.button() == Qt.MouseButton.RightButton:
            self.clicked.emit(pos, True)

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            delta = event.position() - self._pan
            self._pan = event.position()
            for bar, d in ((self.horizontalScrollBar(), delta.x()),
                           (self.verticalScrollBar(), delta.y())):
                bar.setValue(int(bar.value() - d))
            return
        pos = self.mapToScene(event.position().toPoint())
        self.hovered.emit(pos)
        if self.dragging:
            self.dragged.emit(pos)

    def mouseReleaseEvent(self, event):
        self._pan = None
        if self.dragging:
            self.dragging = False
            self.released.emit()


class AnnotationWindow(QMainWindow):
    def __init__(self, photos: list[OwnPhoto], images_dir: Path, output: Path):
        super().__init__()
        self.photos, self.images_dir, self.output = photos, images_dir, output
        self.annotations = read_annotations(output)
        self.clicks: list[tuple[float, float, bool]] = []
        self.card: str | None = None
        self.drag_index: int | None = None
        self.overlay = []
        self.cursor_lines = []
        self.guides = False

        self.view = PhotoView()
        self.photo_list, self.card_list = QListWidget(), QListWidget()
        self.prompt, self.loupe, self.preview = QLabel(), QLabel(), QLabel()
        self.prompt.setStyleSheet("font-size: 26px; font-weight: bold")
        self.prompt.setWordWrap(True)
        self.loupe.setFixedSize(LOUPE_SIZE, LOUPE_SIZE)
        self.preview.setFixedHeight(230)
        side = QVBoxLayout()
        for widget in (self.prompt, self.card_list, self.loupe, self.preview, QLabel(HELP)):
            side.addWidget(widget)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(330)
        self.photo_list.setFixedWidth(150)
        root = QWidget()
        row = QHBoxLayout(root)
        for widget in (self.photo_list, self.view, panel):
            row.addWidget(widget)
        self.setCentralWidget(root)
        # klawisze mają działać niezależnie od tego, co było ostatnio kliknięte
        for widget in (self.photo_list, self.card_list, self.view):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        for photo in photos:
            self.photo_list.addItem(QListWidgetItem())
        for i in range(len(photos)):
            self.update_photo_item(i)
        self.photo_list.currentRowChanged.connect(self.open_photo)
        self.card_list.itemClicked.connect(
            lambda item: self.select_card(item.data(Qt.ItemDataRole.UserRole)))
        self.view.clicked.connect(self.add_click)
        self.view.grabbed.connect(self.grab)
        self.view.dragged.connect(self.drag)
        self.view.released.connect(self.drop)
        self.view.hovered.connect(self.hover)
        for key, action in (("Ctrl+Z", self.undo), ("Delete", self.delete_card),
                            ("R", self.rotate_card), ("F", self.view.fit),
                            ("L", self.toggle_guides),
                            ("PgDown", lambda: self.step(1)), ("PgUp", lambda: self.step(-1))):
            QShortcut(QKeySequence(key), self, activated=action)

    @property
    def photo(self) -> OwnPhoto:
        return self.photos[self.photo_list.currentRow()]

    @property
    def done(self) -> list[CardAnnotation]:
        return self.annotations.setdefault(self.photo.file, [])

    def find(self, card: str | None) -> int | None:
        return next((i for i, a in enumerate(self.done) if a.card == card), None)

    def update_photo_item(self, index: int):
        photo = self.photos[index]
        n = len(self.annotations.get(photo.file, ()))
        item = self.photo_list.item(index)
        item.setText(f"{Path(photo.file).stem}   {n}/{len(photo.cards)}")
        item.setForeground(QColor("green" if n == len(photo.cards) else "gray" if not n else "red"))

    def step(self, delta: int):
        self.photo_list.setCurrentRow(
            min(max(self.photo_list.currentRow() + delta, 0), len(self.photos) - 1))

    def open_photo(self, index: int):
        self.image = read_image(self.images_dir / self.photo.file)
        self.pixmap = to_pixmap(self.image)
        scene = self.view.scene()
        scene.clear()
        self.overlay, self.cursor_lines = [], []
        self.guides = self.photo.arrangement in ("overlap", "fan")
        scene.addPixmap(self.pixmap)
        self.view.setSceneRect(QRectF(self.pixmap.rect()))
        self.view.fit()
        self.next_card()

    def next_card(self):
        annotated = {a.card for a in self.done}
        self.select_card(next((c for c in self.photo.cards if c not in annotated), None))

    def select_card(self, card: str | None):
        self.card, self.clicks = card, []
        self.refresh()

    def refresh(self):
        total = sum(len(v) for v in self.annotations.values())
        order = {a.card: i for i, a in enumerate(self.done, start=1)}
        self.card_list.clear()
        for card in self.photo.cards:
            text = card_display(card) + (f"   zaznaczona ({order[card]})" if card in order else "")
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, card)
            self.card_list.addItem(item)
            if card == self.card:
                item.setSelected(True)
        if self.card is None:
            self.prompt.setText("Zdjęcie gotowe (PgDn)")
        elif self.card in order:
            self.prompt.setText(f"{card_display(self.card)}: poprawianie")
        else:
            self.prompt.setText(f"{card_display(self.card)}: narożnik {len(self.clicks) + 1} z 4")
        hint = "  |  od spodu do wierzchu" if self.photo.arrangement in ("overlap", "fan") else ""
        self.setWindowTitle(f"{self.photo.file}  |  karty: {total} z "
                            f"{sum(len(p.cards) for p in self.photos)}{hint}")
        self.update_photo_item(self.photo_list.currentRow())
        self.draw()

    def draw(self):
        scene = self.view.scene()
        for item in self.overlay:
            scene.removeItem(item)
        self.overlay = []
        for a in self.done:
            current = a.card == self.card
            pen = QPen(QColor("yellow" if current else "lime"), 2)
            pen.setCosmetic(True)
            self.overlay.append(scene.addPolygon(
                QPolygonF([QPointF(x, y) for x, y in a.corners]), pen))
            label = scene.addText(card_display(a.card))
            label.setDefaultTextColor(QColor("magenta"))
            label.setScale(self.image.shape[1] / 900)
            label.setPos(*a.points.mean(axis=0))
            self.overlay.append(label)
            if current:
                for i, (x, y) in enumerate(a.corners, start=1):
                    self.mark(x, y, i in a.approx)
        for line in self.click_lines():
            self.overlay.append(self.add_line(line, "deepskyblue", Qt.PenStyle.DashLine))
        for x, y, approx in self.clicks:
            self.mark(x, y, approx)
        self.show_cursor_lines(None)
        self.show_preview()

    def toggle_guides(self):
        self.guides = not self.guides
        self.draw()

    def full_line(self, point, direction) -> QLineF:
        """Odcinek prostej na tyle długi, że przechodzi przez całe zdjęcie."""
        reach = sum(self.photo.size)
        start, end = point - reach * direction, point + reach * direction
        return QLineF(*start, *end)

    def click_lines(self) -> list[QLineF]:
        if not self.guides:
            return []
        return [self.full_line(*line) for line in guide_lines([c[:2] for c in self.clicks])]

    def lines_to_cursor(self, pos: QPointF) -> list[QLineF]:
        """Proste od kursora do narożników, z którymi szukany narożnik ma wspólną krawędź."""
        if not self.guides:
            return []
        points = [np.array(c[:2]) for c in self.clicks]
        if len(points) == 3:
            del points[middle_corner(points)]
        cursor = np.array([pos.x(), pos.y()])
        return [self.full_line(p, (cursor - p) / np.linalg.norm(cursor - p))
                for p in points if np.linalg.norm(cursor - p) > 1]

    def add_line(self, line: QLineF, color: str, style: Qt.PenStyle):
        pen = QPen(QColor(color), 1, style)
        pen.setCosmetic(True)
        return self.view.scene().addLine(line, pen)

    def show_cursor_lines(self, pos: QPointF | None):
        for item in self.cursor_lines:
            self.view.scene().removeItem(item)
        lines = [] if pos is None else self.lines_to_cursor(pos)
        self.cursor_lines = [self.add_line(x, "orange", Qt.PenStyle.SolidLine) for x in lines]

    def mark(self, x: float, y: float, approx: bool):
        pen = QPen(QColor("orange" if approx else "cyan"), 1)
        dot = self.view.scene().addEllipse(-6, -6, 12, 12, pen, QBrush(Qt.BrushStyle.NoBrush))
        dot.setFlag(dot.GraphicsItemFlag.ItemIgnoresTransformations)
        dot.setPos(x, y)
        self.overlay.append(dot)

    def show_preview(self):
        # po czwartym kliknięciu wybrana jest już następna karta, więc podgląd pokazuje ostatnią
        index = self.find(self.card)
        if index is None and self.done and not self.clicks:
            index = len(self.done) - 1
        if index is None:
            self.preview.clear()
            return
        a = self.done[index]
        crop = warp_card(self.image, a.points, (160, 224))[0]
        cv2.putText(crop, a.card, (55, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 255), 3)
        self.preview.setPixmap(to_pixmap(crop.copy()))

    def hover(self, pos: QPointF):
        self.show_cursor_lines(pos)
        self.show_loupe(pos)

    def show_loupe(self, pos: QPointF):
        r = LOUPE_SIZE // (2 * LOUPE_ZOOM)
        crop = QPixmap(2 * r, 2 * r)
        crop.fill(Qt.GlobalColor.black)
        painter = QPainter(crop)
        painter.drawPixmap(r - int(pos.x()), r - int(pos.y()), self.pixmap)
        painter.end()
        crop = crop.scaled(LOUPE_SIZE, LOUPE_SIZE)
        painter = QPainter(crop)
        corner = QPointF(int(pos.x()) - r, int(pos.y()) - r)
        for color, lines in (("deepskyblue", self.click_lines()),
                             ("orange", self.lines_to_cursor(pos))):
            painter.setPen(QColor(color))
            for line in lines:
                painter.drawLine(QLineF((line.p1() - corner) * LOUPE_ZOOM,
                                        (line.p2() - corner) * LOUPE_ZOOM))
        painter.setPen(QColor("cyan"))
        c = LOUPE_SIZE // 2
        painter.drawLine(c, 0, c, LOUPE_SIZE)
        painter.drawLine(0, c, LOUPE_SIZE, c)
        painter.end()
        self.loupe.setPixmap(crop)

    def build(self, card: str, clicks) -> CardAnnotation:
        p = self.photo
        return make_annotation(card, [c[:2] for c in clicks], [c[2] for c in clicks],
                               p.size, p.focal, p.card_size)

    def save(self):
        if self.photo.arrangement in ("overlap", "fan"):
            self.done[:] = mark_hidden_corners(self.done)
        write_annotations({k: v for k, v in self.annotations.items() if v}, self.output)

    def add_click(self, pos: QPointF, approx: bool):
        if self.card is None or self.find(self.card) is not None:
            return
        self.clicks.append((pos.x(), pos.y(), approx))
        if len(self.clicks) < 4:
            self.refresh()
            return
        try:
            annotation = self.build(self.card, self.clicks)
        except ValueError as error:
            self.clicks = []
            self.refresh()
            self.prompt.setText(f"{error}. Zaznacz kartę jeszcze raz.")
            return
        self.done.append(annotation)
        self.save()
        self.next_card()
        p = self.photo
        error = card_pose(annotation.points, p.size, p.focal, p.card_size).error
        if error > 0.03 and not annotation.approx:
            self.prompt.setText(f"{self.prompt.text()}\nSprawdź {card_display(annotation.card)}: "
                                "kształt nie pasuje do karty")

    def grab(self, pos: QPointF, radius: float):
        index = self.find(self.card)
        points = self.done[index].corners if index is not None else [c[:2] for c in self.clicks]
        if not points:
            return
        distance = np.linalg.norm(np.array(points) - (pos.x(), pos.y()), axis=1)
        if distance.min() <= radius:
            self.drag_index = int(distance.argmin())
            self.view.dragging = True

    def drag(self, pos: QPointF):
        i, index = self.drag_index, self.find(self.card)
        if index is None:
            self.clicks[i] = (pos.x(), pos.y(), self.clicks[i][2])
        else:
            a = self.done[index]
            corners = list(a.corners)
            corners[i] = (round(pos.x(), 1), round(pos.y(), 1))
            self.done[index] = CardAnnotation(a.card, tuple(corners), a.approx)
        self.draw()

    def drop(self):
        if self.find(self.card) is not None:
            self.save()
            self.draw()

    def undo(self):
        if self.clicks:
            self.clicks.pop()
            self.refresh()
        elif self.done:
            card = self.done.pop().card
            self.save()
            self.select_card(card)

    def delete_card(self):
        index = self.find(self.card)
        if index is not None:
            del self.done[index]
            self.save()
        self.select_card(self.card)

    def rotate_card(self):
        index = self.find(self.card)
        if index is None:
            index = len(self.done) - 1
        if index >= 0:
            self.done[index] = self.done[index].rotated()
            self.save()
            self.draw()


def main() -> int:
    parser = argparse.ArgumentParser(description="Zaznaczanie narożników kart")
    parser.add_argument("--photo", help="zdjęcie, od którego zacząć, np. S05_U01")
    parser.add_argument("--output", type=Path, default=METADATA / "annotations.csv")
    args = parser.parse_args()
    photos = load_own_photos(METADATA)
    names = [Path(p.file).stem for p in photos]
    if args.photo and args.photo not in names:
        parser.error(f"nieznane zdjęcie {args.photo}")

    app = QApplication(sys.argv[:1])
    window = AnnotationWindow(photos, IMAGES, args.output)
    window.showMaximized()
    app.processEvents()
    done = window.annotations
    start = (names.index(args.photo) if args.photo else
             next((i for i, p in enumerate(photos) if len(done.get(p.file, ())) < len(p.cards)), 0))
    window.photo_list.setCurrentRow(start)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
