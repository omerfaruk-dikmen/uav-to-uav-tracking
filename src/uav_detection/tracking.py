"""Canlı göndericiye karşılaştırma betiğindeki tracker'ları bağlar.

Tracker mantığı `scripts/comparison_trackers.py` içinde kalır. Video üreten karşılaştırma
ile canlı test aynı kodu kullansın diye o dosya burada değiştirilmeden yüklenir.
"""

import csv
import importlib.util
from pathlib import Path
import re
import sys
import time

import cv2


TRACKER_FILE = Path(__file__).resolve().parents[2] / "scripts" / "comparison_trackers.py"
NO_TRACKER = "none"


def _load_trackers():
    name = "comparison_trackers"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TRACKER_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Tracker dosyası yüklenemedi: {TRACKER_FILE}")
    module = importlib.util.module_from_spec(spec)
    # dataclass, modülü sys.modules üzerinden bulur; çalıştırmadan önce kaydet.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


trackers = _load_trackers()
CHOICES = {NO_TRACKER: "Tracker yok (yalnız YOLO)", **trackers.METHODS}


def unavailable_reason(method: str) -> str | None:
    """Seçilen tracker bu ortamda kurulamıyorsa nedenini döndürür."""
    if method in ("kcf", "csrt") and not hasattr(cv2, f"Tracker{method.upper()}_create"):
        return "OpenCV contrib gerekli (README > Temiz kurulum, adım 3)"
    if method == "bytetrack":
        try:
            import lap  # noqa: F401  Ultralytics ByteTrack eşleştirmesi için.
        except ImportError:
            return "lap paketi gerekli (README > Temiz kurulum, adım 2)"
    return None


def detection_confidence(method: str, confidence: float) -> float:
    """YOLO'nun bu tracker için çalışacağı güven eşiği.

    ByteTrack, kaçırılan karelerde izi düşük güvenli tespitlerle sürdürür (ikinci eşleştirme
    aşaması). Bu tespitler yalnız ona verilir; diğer her şey `confidence` ile süzülür.
    """
    return min(confidence, trackers.TRACK_LOW_CONFIDENCE) if method == "bytetrack" else confidence


def create(method: str):
    """Seçilen tracker'ın yeni ve durumsuz bir örneğini döndürür; 'none' için None."""
    if method not in CHOICES:
        raise ValueError(f"Bilinmeyen tracker: {method!r}. Seçenekler: {', '.join(CHOICES)}")
    if method == NO_TRACKER:
        return None
    reason = unavailable_reason(method)
    if reason:
        raise RuntimeError(f"{CHOICES[method]} kullanılamıyor: {reason}")
    return trackers.tracker_factory(method)


EVENT_DIRECTORY = Path(__file__).resolve().parents[2] / "outputs" / "tracking-events"
EVENT_FIELDS = ("saat", "video", "tracker", "gecis", "kare", "video_sn", "durum", "ayrinti",
                "x", "y", "w", "h", "tahmin")


class EventLog:
    """Tracker durum değişimlerini kare numarası ve video zamanıyla CSV'ye yazar.

    Sayaçlı ayrıntılar (ör. TAHMIN 5/60) aynı olay sayılır; yalnız değişimin ilk karesi yazılır.
    """

    def __init__(self, video: Path, method: str, directory: Path = EVENT_DIRECTORY):
        directory.mkdir(parents=True, exist_ok=True)
        self.video, self.method = Path(video).name, method
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.path = directory / f"{Path(video).stem}_{method}_{stamp}.csv"
        # utf-8-sig: Excel Türkçe karakterleri doğru açsın.
        self.handle = self.path.open("w", encoding="utf-8-sig", newline="")
        self.writer = csv.writer(self.handle)
        self.writer.writerow(EVENT_FIELDS)
        self.last = None
        self.count = 0

    def log(self, pass_index: int, frame_index: int, seconds: float, overlay):
        kind = (pass_index, overlay.state, re.sub(r"\d+(/\d+)?", "n", overlay.detail))
        if kind == self.last:
            return
        self.last = kind
        x, y, w, h = overlay.box if overlay.box is not None else ("", "", "", "")
        self.writer.writerow((
            time.strftime("%H:%M:%S"), self.video, self.method, pass_index, frame_index,
            f"{seconds:.2f}", overlay.state, overlay.detail, x, y, w, h, int(overlay.predicted),
        ))
        self.handle.flush()
        self.count += 1

    def close(self):
        self.handle.close()


def draw(image, overlay):
    """Tracker kutusunu karşılaştırma videolarıyla aynı renk ve çizgiyle çizer."""
    if overlay is not None and overlay.box is not None:
        trackers.draw_box(image, overlay.box, trackers.TRACKER_COLOR, 3, dashed=overlay.predicted)


def choose_tracker(default: str = NO_TRACKER) -> str | None:
    """Terminalden tracker seçtirir; çıkış isteğinde None döndürür."""
    methods = list(CHOICES)
    print("\nTracker seç")
    for index, method in enumerate(methods, 1):
        reason = unavailable_reason(method)
        note = f"  (kullanılamaz: {reason})" if reason else ""
        default_label = "  [varsayılan]" if method == default else ""
        print(f"{index:2}. {CHOICES[method]:<26}{default_label}{note}")
    while True:
        try:
            entry = input(f"Numara seç | Enter: {CHOICES[default]} | Q: çık > ").strip()
        except EOFError:
            return None
        if not entry:
            return default
        if entry.casefold() == "q":
            return None
        try:
            index = int(entry)
        except ValueError:
            index = 0
        if not 1 <= index <= len(methods):
            print(f"1 ile {len(methods)} arasında bir numara gir.")
            continue
        method = methods[index - 1]
        reason = unavailable_reason(method)
        if reason:
            print(f"{CHOICES[method]} kullanılamıyor: {reason}")
            continue
        return method
