"""YOLO ve tracker çıktısından güvenilir nihai hedef kutusunu seçer.

Kural (gerekçeler ASAMA3_UCAK_YAZILIMI.md içinde):
- Tracker kutusu bir YOLO kutusuyla IoU >= 0.5 örtüşüyorsa hedef YOLO onaylıdır.
- YOLO onayı yoksa tracker kutusu, son onaydan sonra kaynak zamanında en fazla
  `confirm_ms` boyunca kabul edilir. Daha uzun onaysız takip arka plana yapışabilir.
- Tahmin (coast/Kalman) kutusu güvenilir sayılmaz; hedef yok gönderilir. Bu kısa
  boşlukları yer yazılımı 200 ms toleransıyla karşılar.
- Tracker kapalıysa güveni en az 0.40 olan en güvenli YOLO kutusu seçilir.
"""

from dataclasses import dataclass
import re

from .geometry import Rect, rect_from_xyxy
from .tracking import trackers


MATCH_IOU = 0.50
# VisualTracker.SEED_CONFIDENCE ile aynı: yeni takip başlatan güven.
SEED_CONFIDENCE = trackers.VisualTracker.SEED_CONFIDENCE
TRACK_ID = re.compile(r"\bID (\d+)\b")


@dataclass(frozen=True)
class Selection:
    rect: Rect
    source: str  # "yolo" veya "tracker"
    confidence: float | None
    track_id: int | None = None


def yolo_rects(rows) -> list[tuple[Rect, float]]:
    """Ham [x1, y1, x2, y2, güven, sınıf] satırlarından geçerli xywh kutuları."""
    return [(rect, float(row[4])) for row in rows if (rect := rect_from_xyxy(*row[:4])) is not None]


class TargetSelector:
    def __init__(self, confirm_ms: int = 1000):
        self.confirm_ms = confirm_ms
        self.last_confirmed_ms: int | None = None

    def select(self, overlay, rows, time_ms: int) -> Selection | None:
        candidates = yolo_rects(rows)
        if overlay is None:
            seeds = [item for item in candidates if item[1] >= SEED_CONFIDENCE]
            if not seeds:
                return None
            rect, confidence = max(seeds, key=lambda item: item[1])
            return Selection(rect, "yolo", confidence)

        if overlay.box is None or overlay.predicted or overlay.state == "LOST":
            return None
        match = max(candidates, key=lambda item: trackers.iou(item[0], overlay.box), default=None)
        found = TRACK_ID.search(overlay.detail)
        track_id = int(found.group(1)) if found else None
        if match is not None and trackers.iou(match[0], overlay.box) >= MATCH_IOU:
            self.last_confirmed_ms = time_ms
            return Selection(tuple(overlay.box), "yolo", match[1], track_id)
        if (self.last_confirmed_ms is not None
                and time_ms - self.last_confirmed_ms <= self.confirm_ms):
            return Selection(tuple(overlay.box), "tracker", None, track_id)
        return None
