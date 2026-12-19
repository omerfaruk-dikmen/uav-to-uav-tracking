"""Uçak görüntüsüne kutuları ve alt bilgi bandını çizer.

İki görünüm aynı tespit/takip sonucunu kullanır ve JSON'u etkilemez; yalnız çizilen kutular değişir:
- sade:  sarı vuruş alanı + kırmızı nihai hedef
- debug: sarı + yeşil YOLO kutuları + mavi tracker kutusu + kırmızı nihai hedef

Debug'daki mavi kutu tracker'ın kendi çıktısıdır, YOLO eşleşse bile YOLO kutusuyla değiştirilmez;
böylece tracker'ın YOLO'ya göre kayması görünür. Tahmin karesinde son kutu kesikli çizilir.
"""

from dataclasses import dataclass, field

import cv2

from .geometry import Rect
from .tracking import trackers


MODES = ("sade", "debug")
# OpenCV renkleri BGR sırasındadır.
HIT_AREA_COLOR = (0, 255, 255)     # sarı
YOLO_COLOR = (65, 255, 65)         # yeşil
TRACKER_COLOR = (255, 128, 0)      # mavi
TARGET_COLOR = (0, 0, 255)         # kırmızı
THICKNESS = 2
TRACKER_THICKNESS = 5
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Scene:
    """Gönderilen görüntünün piksel uzayındaki çizim bilgileri."""

    hit_area: Rect
    detections: list[tuple[Rect, float]] = field(default_factory=list)
    tracker_box: Rect | None = None  # VisualTracker çıktısı; eşleşmeli karede YOLO kutusu.
    tracker_predicted: bool = False
    tracker_raw_box: Rect | None = None  # Tracker'ın kendi kutusu; debug'da mavi.
    target: Rect | None = None
    target_label: str = ""
    lines: list[str] = field(default_factory=list)


def draw_label(image, text, x, y, color):
    cv2.putText(image, text, (x, max(14, y - 6)), FONT, 0.45, color, 1, cv2.LINE_AA)


HUD_LINE_PX = 15


def draw_hud(image, lines):
    """Alt bantta durum satırları.

    Bant, vuruş alanının alt kenar boşluğuna (%10) sığacak kadar kısa tutulur; sarı alanın
    alt sınırını örtmez. 540 px yükseklikte boşluk 54 px, iki satırlık bant 36 px.
    """
    if not lines:
        return
    band = 6 + HUD_LINE_PX * len(lines)
    top = image.shape[0] - band
    cv2.rectangle(image, (0, top), (image.shape[1], image.shape[0]), (25, 25, 25), -1)
    for index, line in enumerate(lines):
        # Hershey fontunda Türkçe karakter yok; metinler ASCII.
        cv2.putText(image, line, (8, top + 14 + HUD_LINE_PX * index), FONT, 0.45,
                    (255, 255, 255) if index == 0 else (0, 200, 255), 1, cv2.LINE_AA)


def draw_top_line(image, text):
    """Üst kenarda tek satır (Aşama 4 SITL durumu); 26 px, %10'luk üst boşluğa sığar."""
    cv2.rectangle(image, (0, 0), (image.shape[1], 26), (25, 25, 25), -1)
    cv2.putText(image, text, (8, 18), FONT, 0.45, (120, 255, 120), 1, cv2.LINE_AA)


# YOLO onaylı karede yeşil ve kırmızı kutular aynı koordinattadır. Debug'da üst üste binip tek
# kutu gibi görünmesinler diye kırmızı 3 px dışa doğru çizilir. Mavi tracker kutusu kaydırılmaz:
# gerçek koordinatında çizilir ki yeşilden farkı tracker'ın kaymasını göstersin; çakışınca yeşilin
# altında kalın kenar olarak görünür. Yalnız çizimdir;
# JSON koordinatları değişmez. Sade modda kırmızı tam kutu üstündedir.
DEBUG_TARGET_OFFSET = 3


def inflate(rect: Rect, pixels: int, width: int, height: int) -> Rect:
    x, y, w, h = rect
    left, top = max(0, x - pixels), max(0, y - pixels)
    right, bottom = min(width, x + w + pixels), min(height, y + h + pixels)
    return left, top, right - left, bottom - top


def draw_scene(image, scene: Scene, mode: str = "sade"):
    if mode not in MODES:
        raise ValueError(f"Görünüm şunlardan biri olmalı: {', '.join(MODES)}")
    height, width = image.shape[:2]
    debug = mode == "debug"
    if debug:
        # Mavi önce ve kalın çizilir, yeşil üstüne: tracker YOLO ile çakışınca ikisi de görünür.
        if scene.tracker_predicted and scene.tracker_box is not None:
            # Tahmin: tracker düştü, son kutu kesikli (ince; kalın çizgide kesikler kapanıyor).
            trackers.draw_box(image, scene.tracker_box, TRACKER_COLOR, THICKNESS, dashed=True)
        elif scene.tracker_raw_box is not None:
            trackers.draw_box(image, scene.tracker_raw_box, TRACKER_COLOR, TRACKER_THICKNESS)
        for rect, confidence in scene.detections:
            trackers.draw_box(image, rect, YOLO_COLOR, THICKNESS)
            draw_label(image, f"{confidence:.2f}", rect[0], rect[1], YOLO_COLOR)
    trackers.draw_box(image, scene.hit_area, HIT_AREA_COLOR, THICKNESS)
    if scene.target is not None:
        target = inflate(scene.target, DEBUG_TARGET_OFFSET, width, height) if debug else scene.target
        trackers.draw_box(image, target, TARGET_COLOR, THICKNESS)
        if scene.target_label:
            x, y, _, h = target
            draw_label(image, scene.target_label, x, y + h + 20, TARGET_COLOR)
    draw_hud(image, scene.lines)
    return image
