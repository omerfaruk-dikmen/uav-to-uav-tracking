"""Kutu ve vuruş alanı hesapları; uçak ve yer yazılımı ortak kullanır.

Kutular OpenCV düzenindedir: (x, y, w, h), x/y sol üst köşe, orijin görüntünün sol üstü.
Mesajlarda ise ödevdeki gibi kutu merkezi (x, y) ve boyut (w, h) taşınır.
Bu modül tracker veya YOLO yüklemez; yer yazılımı da hafifçe içe aktarabilir.
"""

Rect = tuple[int, int, int, int]

# Vuruş alanı yatayda %25, dikeyde %10 kenar boşluğu bırakır.
HIT_MARGIN_X = 0.25
HIT_MARGIN_Y = 0.10
# Hedef, yatay veya dikey eksenin en az birinde görüntünün %5'ini kaplamalı.
MIN_TARGET_RATIO = 0.05


def rect_from_xyxy(x1: float, y1: float, x2: float, y2: float) -> Rect | None:
    """YOLO köşe koordinatlarını tam sayı xywh kutusuna çevirir; boş kutuda None."""
    left, top, right, bottom = int(x1), int(y1), int(x2), int(y2)
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def center_box(rect: Rect) -> dict:
    """xywh kutusunu ödevdeki merkez + boyut alanlarına çevirir."""
    x, y, w, h = rect
    return {"x": x + w // 2, "y": y + h // 2, "w": w, "h": h}


def rect_from_center(x: int, y: int, w: int, h: int) -> Rect:
    """Mesajdaki merkez + boyut alanlarından xywh kutusu üretir."""
    return x - w // 2, y - h // 2, w, h


def scale_rect(rect: Rect, scale_x: float, scale_y: float, width: int, height: int) -> Rect | None:
    """Kutuyu yeni görüntü boyutuna ölçekler ve görüntü içine kırpar."""
    x, y, w, h = rect
    left = max(0, min(width - 1, round(x * scale_x)))
    top = max(0, min(height - 1, round(y * scale_y)))
    right = max(left + 1, min(width, round((x + w) * scale_x)))
    bottom = max(top + 1, min(height, round((y + h) * scale_y)))
    return left, top, right - left, bottom - top


def hit_area(width: int, height: int, margin_x: float = HIT_MARGIN_X,
             margin_y: float = HIT_MARGIN_Y) -> Rect:
    """Görüntü boyutundan sabit hedef vuruş alanını hesaplar."""
    left, top = round(width * margin_x), round(height * margin_y)
    right, bottom = round(width * (1 - margin_x)), round(height * (1 - margin_y))
    return left, top, right - left, bottom - top


def frame_ratio(rect: Rect, width: int, height: int) -> tuple[float, float]:
    """Kutunun görüntü genişliğine ve yüksekliğine oranı."""
    return rect[2] / width, rect[3] / height


def contains_point(rect: Rect, x: float, y: float) -> bool:
    left, top, w, h = rect
    return left <= x <= left + w and top <= y <= top + h
