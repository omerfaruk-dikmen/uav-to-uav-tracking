"""Durumlu tracker'lar ve karşılaştırma videolarının görsel katmanı."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np


METHODS = {
    "kcf": "KCF",
    "csrt": "CSRT",
    "lucas_kanade": "Lucas-Kanade",
    "bytetrack": "ByteTrack",
}
YOLO_COLOR = (65, 255, 65)
TRACKER_COLOR = (0, 160, 255)
# ByteTrack'in yeni iz eşiği; VisualTracker.SEED_CONFIDENCE ile aynı. KCF/CSRT/LK eşikleri
# VisualTracker içindedir.
NEW_TRACK_CONFIDENCE = 0.40
# ByteTrack'in ikinci eşleştirme aşamasının alt sınırı. Gönderici ByteTrack seçiliyken YOLO'yu
# bu eşikle çalıştırır; ekran, JSON ve hedef seçimi yine ayardaki güven eşiğini kullanır.
TRACK_LOW_CONFIDENCE = 0.10
Rect = tuple[int, int, int, int]


@dataclass(frozen=True)
class Overlay:
    state: str
    detail: str
    box: Rect | None = None
    predicted: bool = False
    # Tracker'ın kendi kutusu (YOLO'dan bağımsız). `box` eşleşmeli karede YOLO kutusudur; bu alan
    # debug çizimi ve kayıt içindir, hedef seçimi `box` kullanır. Tracker o karede düştüyse None.
    tracker_box: Rect | None = None


def clipped_rect(box: Sequence[float], frame: np.ndarray) -> Rect | None:
    """xyxy kutusunu, görüntüye kırpılmış OpenCV xywh kutusuna çevir."""
    x1, y1, x2, y2 = box
    if not all(map(math.isfinite, box)) or x2 <= x1 or y2 <= y1:
        return None
    height, width = frame.shape[:2]
    left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
    right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


class LucasKanade:
    """Kutu içindeki köşeleri izler, medyan öteleme ile kutuyu taşır.

    LK tek başına kaldığında (YOLO hedefi kaçırınca) kutusu yere hedef olarak gidebilir; bu
    yüzden kaymak yerine düşmesi istenir: ileri-geri hatası büyük noktalar atılır, güvenilir
    nokta azalınca takip başarısız sayılır ve VisualTracker tahmin moduna geçer.
    """

    # İleri izlenip geri izlenen noktanın başladığı yere en fazla uzaklığı (Median Flow).
    FB_MAX_PX = 2.0
    # Güvenilir nokta bu sayının altına inerse düş. Daha yüksek değer küçük hedefte LK'yi hiç
    # başlatmıyordu (yt1: hedef kapsaması %76 → %70); asıl düşme kararını ileri-geri kontrolü verir.
    MIN_POINTS = 3
    # Köşeler kutunun her kenarından bu oran kadar içeriden aranır; kenardaki arka plan girmesin.
    INNER_MARGIN = 0.10
    # İç bölge bundan küçükse bütün kutu kullanılır.
    MIN_INNER_PX = 8

    def init(self, frame, box):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, w, h = box
        dx, dy = round(w * self.INNER_MARGIN), round(h * self.INNER_MARGIN)
        if min(w - 2 * dx, h - 2 * dy) >= self.MIN_INNER_PX:
            x, y, w, h = x + dx, y + dy, w - 2 * dx, h - 2 * dy
        self.points = cv2.goodFeaturesToTrack(
            self.gray[y:y + h, x:x + w], maxCorners=100, qualityLevel=0.01, minDistance=3,
        )
        if self.points is None or len(self.points) < self.MIN_POINTS:
            return False
        self.points += (x, y)
        self.box = np.array(box, dtype=np.float32)
        return True

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points, status, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None)
        if points is None or status is None:
            return False, None
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, points, None)
        if back is None or back_status is None:
            return False, None
        height, width = gray.shape
        x, y = points.reshape(-1, 2).T
        error = np.linalg.norm((back - self.points).reshape(-1, 2), axis=1)
        # Noktaların yarısından fazlası güvenilmezse kalanlar da rastlantısal olabilir: düş.
        if np.median(error) > self.FB_MAX_PX:
            return False, None
        valid = (status.ravel().astype(bool) & back_status.ravel().astype(bool)
                 & (x >= 0) & (x < width) & (y >= 0) & (y < height) & (error <= self.FB_MAX_PX))
        if np.count_nonzero(valid) < self.MIN_POINTS:
            return False, None
        self.box[:2] += np.median(points[valid] - self.points[valid], axis=0).ravel()
        self.gray, self.points = gray, points[valid]
        return True, self.box


def iou(a: Rect, b: Rect) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / (aw * ah + bw * bh - overlap)


def center_distance(a: Rect, b: Rect) -> float:
    return math.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2)


def size_ratio(a: Rect, b: Rect) -> float:
    """Alan oranı; 1 aynı boyut, 2 iki kat büyük veya küçük."""
    first, second = a[2] * a[3], b[2] * b[3]
    return max(first, second) / max(1, min(first, second))


class VisualTracker:
    """KCF/CSRT/LK'yi YOLO ile düzelten tek hedef takipçisi.

    Kare başına sıra: tracker güncellenir ve mantık kontrolünden geçer. Son konuma yakın
    YOLO kutusu aranır. Eşleşme varsa tracker gerekirse YOLO kutusuyla yeniden başlatılır.
    Eşleşme yoksa tracker sınırlı süre kendi başına, o da düşerse son kutu sınırlı süre
    tahmin olarak taşınır.
    """

    # Hedef yokken yeni hedef başlatmak için gereken YOLO güveni.
    SEED_CONFIDENCE = 0.40
    # Yeni hedef, aynı bölgede bu kadar ardışık karede SEED_CONFIDENCE üstü tespitle başlar.
    SEED_CONFIRM_FRAMES = 3
    # Eşleşme kapısı: merkez uzaklığı <= max(MIN, SCALE * kutu kenarı) + GROWTH * kayıp kare.
    GATE_MIN_PX = 80
    GATE_SCALE = 2.0
    GATE_GROWTH_PX = 8
    # Aynı hedef sayılmak için en fazla alan oranı.
    MAX_SIZE_RATIO = 2.5
    # Tracker kutusu YOLO kutusundan bu kadar uzaksa veya bu kadar kare geçtiyse yeniden başlat.
    REINIT_IOU = 0.60
    REINIT_INTERVAL = 30
    # Tracker çıktısının tek karede kabul edilebilir en fazla alan değişimi.
    MAX_STEP_SIZE_RATIO = 1.6
    # Tracker çalışırken YOLO onayı olmadan en fazla kare; aşılırsa arka plana yapışmış sayılır.
    CONFIRM_TIMEOUT = 90
    # Tracker da düştüğünde son kutunun tahmin olarak taşınacağı en fazla kare.
    COAST_FRAMES = 60

    def __init__(self, factory):
        self.factory = factory
        self.started = False
        self._reset()

    def _reset(self):
        self.tracker = None
        self.box: Rect | None = None
        self.unconfirmed = 0
        self.missing = 0
        self.since_init = 0
        self.seed_box: Rect | None = None
        self.seed_hits = 0

    def _init(self, frame, rect) -> bool:
        tracker = self.factory()
        try:
            ok = tracker.init(frame, rect) is not False
        except cv2.error:
            ok = False
        self.tracker = tracker if ok else None
        self.since_init = 0
        return ok

    def _update(self, frame) -> Rect | None:
        """Tracker kutusunu döndürür; başarısız veya mantıksız sıçramada None."""
        if self.tracker is None:
            return None
        try:
            ok, box = self.tracker.update(frame)
        except cv2.error:
            ok = False
        if not ok:
            return None
        x, y, w, h = box
        rect = clipped_rect((x, y, x + w, y + h), frame)
        if rect is None or (self.box is not None and (
                size_ratio(rect, self.box) > self.MAX_STEP_SIZE_RATIO
                or center_distance(rect, self.box) > self._gate(self.box))):
            return None
        return rect

    def _gate(self, reference: Rect) -> float:
        side = max(reference[2], reference[3])
        return max(self.GATE_MIN_PX, self.GATE_SCALE * side) + self.GATE_GROWTH_PX * self.missing

    def _match(self, candidates, reference: Rect):
        """Referansa kapı içinde en yakın ve boyutu uyumlu YOLO kutusu."""
        gate = self._gate(reference)
        best = None
        for rect, _ in candidates:
            distance = center_distance(rect, reference)
            if distance <= gate and size_ratio(rect, reference) <= self.MAX_SIZE_RATIO:
                if best is None or distance < best[0]:
                    best = distance, rect
        return None if best is None else best[1]

    def step(self, frame, detections):
        candidates = [
            (rect, detection[4]) for detection in detections
            if (rect := clipped_rect(detection[:4], frame)) is not None
        ]

        if self.box is None:
            seeds = [item for item in candidates if item[1] >= self.SEED_CONFIDENCE]
            if not seeds:
                self.seed_box, self.seed_hits = None, 0
                return Overlay("LOST", "WAITING FOR YOLO")
            # Tek karelik yanlış tespite kilitlenmemek için aynı bölgede ardışık tespit iste.
            near = self._match(seeds, self.seed_box) if self.seed_box is not None else None
            if near is not None:
                self.seed_box, self.seed_hits = near, self.seed_hits + 1
            else:
                self.seed_box, self.seed_hits = max(seeds, key=lambda item: item[1])[0], 1
            if self.seed_hits < self.SEED_CONFIRM_FRAMES:
                return Overlay("LOST", f"TEYIT {self.seed_hits}/{self.SEED_CONFIRM_FRAMES}")
            rect = self.seed_box
            self.seed_box, self.seed_hits = None, 0
            self.box = rect
            state = "REDETECTED" if self.started else "TRACKING"
            self.started = True
            if not self._init(frame, rect):
                return Overlay(state, "YOLO SEED | TRACKER INIT FAILED", rect)
            return Overlay(state, "YOLO SEED", rect, tracker_box=rect)

        tracked = self._update(frame)
        self.since_init += 1
        match = self._match(candidates, tracked or self.box)

        if match is not None:
            was_missing = self.missing > 0
            self.unconfirmed = self.missing = 0
            state = "REDETECTED" if was_missing else "TRACKING"
            if (tracked is None or iou(tracked, match) < self.REINIT_IOU
                    or self.since_init >= self.REINIT_INTERVAL):
                self.box = match
                detail = "YOLO DUZELTME" if self._init(frame, match) else "YOLO | TRACKER INIT FAILED"
                # tracker_box: düzeltmeden önceki tracker çıktısı (kaymanın ne kadar olduğu görünsün).
                return Overlay(state, detail, match, tracker_box=tracked)
            # Tracker YOLO ile uyumlu: tracker sürsün, ama çerçeve için daha sıkı YOLO kutusunu kullan.
            self.box = match
            return Overlay(state, "TRACKER + YOLO", match, tracker_box=tracked)

        if tracked is not None:
            self.unconfirmed += 1
            if self.unconfirmed > self.CONFIRM_TIMEOUT:
                self._reset()
                return Overlay("LOST", "ONAY YOK: TAKIP BIRAKILDI")
            self.box = tracked
            return Overlay("TRACKING", f"TRACKER | ONAY YOK {self.unconfirmed}", tracked, tracker_box=tracked)

        # Tracker düştü veya mantıksız sıçradı: son kutuyu tahmin olarak tut, YOLO'yu bekle.
        self.tracker = None
        self.missing += 1
        if self.missing > self.COAST_FRAMES:
            self._reset()
            return Overlay("LOST", "WAITING FOR YOLO")
        return Overlay("LOST", f"TAHMIN {self.missing}/{self.COAST_FRAMES}", self.box, predicted=True)


class ByteTrack:
    """Ultralytics ByteTrack izlerinden tek hedef seçen ve ona bağlı kalan sarmalayıcı.

    ByteTrack birçok iz tutar; burada biri hedef seçilir. Kurallar VisualTracker ile aynıdır:
    - Yeni hedef, aynı iz SEED_CONFIRM_FRAMES ardışık karede en az SEED_CONFIDENCE güvenle
      görününce seçilir. Görüntünün herhangi bir yerindeki en güvenli ize hemen atlanmaz.
    - Hedefin izi kaybolursa son gerçek kutuya kapı ve boyut kuralıyla yakın başka bir iz
      hedefi devralır. Kamera hareketinde Kalman tahmini kayar ve ByteTrack aynı uçağa yeni
      numara verebilir. Hedefle aynı karede görülmüş izler başka cisimdir, devralamaz.
    - Hedef COAST_FRAMES kare bulunamazsa bırakılır ve yeni hedef teyitle aranır.

    Ayrıntıdaki "ID n" kararlı hedef numarasıdır ve yere iz_id olarak gider; yalnız yeni
    hedef seçilince artar. "BT n" ByteTrack'in o an izlenen iç iz numarasıdır.
    """

    def __init__(self):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace, YAML
        from ultralytics.utils.checks import check_yaml

        settings = YAML.load(check_yaml("bytetrack.yaml"))
        settings["new_track_thresh"] = NEW_TRACK_CONFIDENCE
        settings["track_low_thresh"] = TRACK_LOW_CONFIDENCE
        # Bu güvenin altındaki tespitler ikinci aşamada eşleşir; ayrıntıda ZAYIF YOLO yazar.
        self.weak_below = settings["track_high_thresh"]
        self.tracker = BYTETracker(IterableSimpleNamespace(**settings))
        self.next_target = 1
        self.started = False
        self._reset()

    def _reset(self):
        self.target: int | None = None  # Kararlı hedef numarası.
        self.track_id: int | None = None  # İzlenen ByteTrack iz numarası.
        self.box: Rect | None = None  # Son YOLO eşleşmeli kutu; kapının merkezi.
        self.missing = 0
        self.others: set[int] = set()
        self.seed_id: int | None = None
        self.seed_hits = 0

    def step(self, frame, detections):
        from ultralytics.engine.results import Boxes

        boxes = Boxes(np.asarray(detections, dtype=np.float32).reshape(-1, 6), frame.shape[:2])
        # Satır: x1, y1, x2, y2, iz no, güven, sınıf, tespit sırası. Yalnız bu karede eşleşen izler.
        tracks = [
            (int(row[4]), float(row[5]), rect) for row in self.tracker.update(boxes, frame)
            if (rect := self._measured_rect(row, detections, frame)) is not None
        ]
        overlay = self._seed(tracks) if self.target is None else self._follow(frame, tracks)
        # ByteTrack'in YOLO'dan bağımsız görsel tracker'ı yok; debug'da kendi kutusu gösterilir.
        return replace(overlay, tracker_box=overlay.box)

    @staticmethod
    def _measured_rect(row, detections, frame) -> Rect | None:
        """Eşleşen YOLO kutusu. Kalman kutusu hızlı hedefte geride kalır; sıra geçersizse o kullanılır."""
        index = int(row[7])
        if 0 <= index < len(detections):
            rect = clipped_rect(detections[index][:4], frame)
            if rect is not None:
                return rect
        return clipped_rect(row[:4], frame)

    def _seed(self, tracks):
        seeds = [item for item in tracks if item[1] >= VisualTracker.SEED_CONFIDENCE]
        seed = next((item for item in seeds if item[0] == self.seed_id), None)
        if seed is not None:
            self.seed_hits += 1
        elif seeds:
            seed = max(seeds, key=lambda item: item[1])
            self.seed_id, self.seed_hits = seed[0], 1
        else:
            self.seed_id, self.seed_hits = None, 0
            return Overlay("LOST", "WAITING FOR YOLO MATCH")
        if self.seed_hits < VisualTracker.SEED_CONFIRM_FRAMES:
            return Overlay("LOST", f"TEYIT {self.seed_hits}/{VisualTracker.SEED_CONFIRM_FRAMES}")

        track_id, _, rect = seed
        self._reset()
        self.target, self.next_target = self.next_target, self.next_target + 1
        self.track_id, self.box = track_id, rect
        self.others = {item[0] for item in tracks if item[0] != track_id}
        state = "REDETECTED" if self.started else "TRACKING"
        self.started = True
        return Overlay(state, f"ID {self.target} | BT {track_id} | YOLO SEED", rect)

    def _gate(self) -> float:
        side = max(self.box[2], self.box[3])
        return (max(VisualTracker.GATE_MIN_PX, VisualTracker.GATE_SCALE * side)
                + VisualTracker.GATE_GROWTH_PX * self.missing)

    def _handover(self, tracks):
        """Son kutuya kapı içinde en yakın, boyutu uyumlu ve hedefle birlikte görülmemiş iz."""
        gate = self._gate()
        best = None
        for item in tracks:
            if item[0] in self.others:
                continue
            distance = center_distance(item[2], self.box)
            if distance <= gate and size_ratio(item[2], self.box) <= VisualTracker.MAX_SIZE_RATIO:
                if best is None or distance < best[0]:
                    best = distance, item
        return None if best is None else best[1]

    def _follow(self, frame, tracks):
        own = next((item for item in tracks if item[0] == self.track_id), None)
        detail = "YOLO MATCH"
        if own is None and (own := self._handover(tracks)) is not None:
            detail = "DEVRALMA"
        if own is not None:
            track_id, score, rect = own
            if detail == "YOLO MATCH" and score < self.weak_below:
                detail = "ZAYIF YOLO"
            state = "REDETECTED" if self.missing else "TRACKING"
            self.track_id, self.box, self.missing = track_id, rect, 0
            self.others.update(item[0] for item in tracks if item[0] != track_id)
            return Overlay(state, f"ID {self.target} | BT {track_id} | {detail}", rect)

        self.missing += 1
        if self.missing > VisualTracker.COAST_FRAMES:
            self._reset()
            return Overlay("LOST", "WAITING FOR YOLO MATCH")
        prefix = f"ID {self.target} | BT {self.track_id}"
        lost = self._lost_track()
        if lost is None:
            # ByteTrack izi sildi; son kutu tahmin olarak tutulur, hedef o bölgede aranır.
            return Overlay("LOST", f"{prefix} | TAHMIN {self.missing}/{VisualTracker.COAST_FRAMES}",
                           self.box, predicted=True)
        rect = clipped_rect(lost.xyxy, frame)
        detail = "KALMAN PREDICTION" if rect else "PREDICTION OUTSIDE FRAME"
        return Overlay("LOST", f"{prefix} | {detail}", rect, predicted=True)

    def _lost_track(self):
        """İzlenen izin ByteTrack'te hâlâ tutulan kayıp hâli; silindiyse None."""
        from ultralytics.trackers.basetrack import TrackState

        # update() kayıp izlerin Kalman durumunu ilerletir, ancak onları sonuç tablosuna eklemez.
        return next(
            (track for track in self.tracker.lost_stracks if track.track_id == self.track_id
             and track.state == TrackState.Lost
             and self.tracker.frame_id - track.end_frame <= self.tracker.max_frames_lost),
            None,
        )


def tracker_factory(method):
    if method == "bytetrack":
        return ByteTrack()
    if method == "lucas_kanade":
        return VisualTracker(LucasKanade)
    factory = getattr(cv2, f"Tracker{method.upper()}_create", None)
    if factory is None:
        raise RuntimeError("CSRT ve KCF için karşılaştırma kurulumundaki OpenCV contrib gerekli.")
    return VisualTracker(factory)


def draw_box(frame, rect, color, thickness, dashed=False):
    x, y, w, h = rect
    right, bottom = x + w - 1, y + h - 1
    if not dashed:
        cv2.rectangle(frame, (x, y), (right, bottom), color, thickness)
        return
    for col in range(x, right + 1, 15):
        end = min(col + 7, right)
        for row in (y, bottom):
            cv2.line(frame, (col, row), (end, row), color, thickness)
    for row in range(y, bottom + 1, 15):
        end = min(row + 7, bottom)
        for col in (x, right):
            cv2.line(frame, (col, row), (col, end), color, thickness)


def annotate(frame, detections, overlay, method, index):
    image = frame.copy()
    rects = [rect for detection in detections if (rect := clipped_rect(detection[:4], frame)) is not None]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.50, min(0.95, frame.shape[1] / 1400))
    text = f"{METHODS[method]} | FRAME {index:05d} | {overlay.state} | {overlay.detail}"
    (width, height), baseline = cv2.getTextSize(text, font, scale, 2)
    if width > frame.shape[1] - 22:
        scale *= (frame.shape[1] - 22) / width
        (width, height), baseline = cv2.getTextSize(text, font, scale, 2)
    strip = height + baseline + 17
    occupied = rects + ([overlay.box] if overlay.box else [])
    hud_y = frame.shape[0] - strip if any(x < width + 20 and y < strip for x, y, _, _ in occupied) else 0
    cv2.rectangle(image, (0, hud_y), (width + 20, hud_y + strip - 1), (25, 25, 25), -1)
    cv2.putText(image, text, (10, hud_y + height + 8), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    if overlay.box is not None:
        draw_box(image, overlay.box, TRACKER_COLOR, 5, dashed=overlay.predicted)
    for rect in rects:
        draw_box(image, rect, YOLO_COLOR, 2)
    return image
