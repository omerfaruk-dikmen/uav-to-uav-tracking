"""Yer yazılımı: uçaktan gelen kare mesajlarından kilitlenme kararı verir.

Kurallar (ayrıntı ve gerekçe: ASAMA3_YER_KILITLENME.md):
- Geçerli kare: hedef var, hedef merkezi vuruş alanında, max(w/W, h/H) >= %5.
- Kilit ilk geçerli karede başlar, 4000 ms sonra geçerli bir karede tamamlanır.
- Kilit boyunca eksik/hatalı karelerin toplam süresi 200 ms'yi aşarsa kilit kopar.
- Süreler kaynak zamanıyla (`zaman_ms`) ölçülür; işleme hızından bağımsızdır.
- İz numarası değişirse kopar; video başa sararsa iptal; mesajlar kesilirse kopar.
- Tamamlanan kilitten sonra yeni kilit için hedefin önce 200 ms'den uzun kaybolması gerekir.
- Kısa kopan denemeler (< min_kayit_ms) kaydedilmez; tamamlananların hepsi kaydedilir.

Bu modül ağ ve pencere kodundan bağımsızdır; sentetik mesajlarla test edilir.
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path
import time

from .geometry import contains_point, hit_area


IDLE, LOCKING, COOLDOWN = "BOSTA", "KILITLENIYOR", "BEKLEME"
COMPLETED, BROKEN, CANCELLED = "TAMAMLANDI", "KOPTU", "IPTAL"
LOG_DIRECTORY = Path(__file__).resolve().parents[2] / "outputs" / "kilitlenme"
LOG_FIELDS = ("no", "gecis", "baslangic_ms", "bitis_ms", "sure_ms", "sonuc", "neden", "eksik_ms",
              "kare", "gecerli_kare", "yolo_kare", "tracker_kare", "sorunlar", "iz_id", "saat")


def frame_problem(message: dict, hit: dict) -> str | None:
    """Kare kilit için geçerliyse None, değilse nedeni."""
    target = message["hedef"]
    if target is None:
        return "hedef_yok"
    width, height = message["goruntu"]["w"], message["goruntu"]["h"]
    if not contains_point(hit_area(width, height, hit["yatay"], hit["dikey"]), target["x"], target["y"]):
        return "alan_disi"
    if max(target["w"] / width, target["h"] / height) < hit["min_boyut"]:
        return "kucuk"
    return None


@dataclass
class Attempt:
    gecis: int
    start_ms: int
    started_at: str
    last_valid_ms: int
    track_id: int | None = None
    number: int | None = None  # Kaydedilecek uzunluğa ulaşınca verilir.
    missing_ms: int = 0
    frames: int = 0
    valid_frames: int = 0
    sources: dict = field(default_factory=lambda: {"yolo": 0, "tracker": 0})
    # Geçersiz karelerin nedenleri (hedef_yok, alan_disi, kucuk) ve ağda kaybolan kareler (ag).
    problems: dict = field(default_factory=dict)

    @property
    def duration_ms(self) -> int:
        return self.last_valid_ms - self.start_ms


@dataclass(frozen=True)
class LockEvent:
    kind: str  # BASLADI, TAMAMLANDI, KOPTU, IPTAL
    attempt: Attempt
    reason: str = ""


class LockLog:
    """Kilit denemelerini CSV'ye yazar (utf-8-sig: Excel Türkçe karakterleri doğru açar)."""

    def __init__(self, directory: Path = LOG_DIRECTORY):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"kilitlenme_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        self.handle = self.path.open("w", encoding="utf-8-sig", newline="")
        self.writer = csv.writer(self.handle)
        self.writer.writerow(LOG_FIELDS)
        self.count = 0

    def write(self, event: LockEvent):
        attempt = event.attempt
        self.writer.writerow((
            attempt.number, attempt.gecis, attempt.start_ms, attempt.last_valid_ms,
            attempt.duration_ms, event.kind, event.reason, attempt.missing_ms, attempt.frames,
            attempt.valid_frames, attempt.sources["yolo"], attempt.sources["tracker"],
            " ".join(f"{name}:{count}" for name, count in sorted(attempt.problems.items())),
            "" if attempt.track_id is None else attempt.track_id, attempt.started_at,
        ))
        self.handle.flush()
        self.count += 1

    def close(self):
        self.handle.close()


class LockJudge:
    def __init__(self, hit: dict, lock: dict, log: LockLog | None = None):
        self.hit = hit
        self.duration_ms = lock["sure_ms"]
        self.tolerance_ms = lock["tolerans_ms"]
        self.timeout_s = lock["baglanti_zaman_asimi_ms"] / 1000
        self.min_record_ms = lock["min_kayit_ms"]
        self.log = log
        self.state = IDLE
        self.attempt: Attempt | None = None
        self.previous: dict | None = None
        self.nominal_dt: int | None = None
        self.cooldown_missing = 0
        self.last_received: float | None = None
        self.numbered = 0
        self.completed = 0
        self.last_result = ""

    # --- olay üretimi -------------------------------------------------------------------
    def _start(self, message: dict) -> list[LockEvent]:
        target = message["hedef"]
        self.attempt = Attempt(message["gecis"], message["zaman_ms"], time.strftime("%H:%M:%S"),
                               message["zaman_ms"], target["iz_id"], frames=1, valid_frames=1)
        self.attempt.sources[target["kaynak"]] += 1
        self.state = LOCKING
        return self._maybe_number()

    def _maybe_number(self) -> list[LockEvent]:
        """Deneme kaydedilecek uzunluğa ulaşınca numara alır ve 'başladı' olayı üretir."""
        attempt = self.attempt
        if attempt.number is None and attempt.duration_ms >= self.min_record_ms:
            self.numbered += 1
            attempt.number = self.numbered
            return [LockEvent("BASLADI", attempt)]
        return []

    def _finish(self, kind: str, reason: str = "") -> list[LockEvent]:
        attempt, self.attempt = self.attempt, None
        self.state = COOLDOWN if kind == COMPLETED else IDLE
        self.cooldown_missing = 0
        if kind == COMPLETED:
            self.completed += 1
        if attempt.number is None:
            return []  # Kısa deneme: kaydedilmez.
        event = LockEvent(kind, attempt, reason)
        self.last_result = f"#{attempt.number} {kind}" + (f" ({reason})" if reason else "")
        if self.log is not None:
            self.log.write(event)
        return [event]

    # --- ana giriş ------------------------------------------------------------------------
    def update(self, message: dict, now: float | None = None) -> list[LockEvent]:
        """Sıradaki kare mesajını işler; oluşan kilit olaylarını döndürür."""
        self.last_received = time.monotonic() if now is None else now
        events: list[LockEvent] = []
        previous = self.previous
        if previous is not None and (message["gecis"] != previous["gecis"]
                                     or message["kare_no"] <= previous["kare_no"]):
            # Video başa sardı veya gönderici yeniden başladı: zaman sıfırlandı.
            if self.state == LOCKING:
                events += self._finish(CANCELLED, "video_basa_sardi")
            self.state, previous, self.nominal_dt = IDLE, None, None
        self.previous = message

        problem = frame_problem(message, self.hit)
        missing = 0
        if previous is not None:
            dt = message["zaman_ms"] - previous["zaman_ms"]
            skipped = message["kare_no"] - previous["kare_no"] > 1
            if not skipped and dt > 0:
                self.nominal_dt = dt if self.nominal_dt is None else min(self.nominal_dt, dt)
            if problem is not None:
                missing = dt  # Geçersiz kare, önceki kareden bu yana geçen süreyi kaplar.
            elif skipped and self.nominal_dt is not None:
                missing = max(0, dt - self.nominal_dt)  # Ağda kaybolan kareler.

        if self.state == COOLDOWN:
            self.cooldown_missing = self.cooldown_missing + missing if (problem or missing) else 0
            if self.cooldown_missing <= self.tolerance_ms:
                return events
            self.state = IDLE  # Hedef kayboldu; yeni kilit başlayabilir.

        if self.state == IDLE:
            if problem is None:
                events += self._start(message)
            return events

        attempt = self.attempt
        target = message["hedef"]
        if (problem is None and target["iz_id"] is not None and attempt.track_id is not None
                and target["iz_id"] != attempt.track_id):
            events += self._finish(BROKEN, "hedef_degisti")
            return events + self._start(message)
        attempt.frames += 1
        attempt.missing_ms += missing
        if problem is not None or missing:
            name = problem or "ag"
            attempt.problems[name] = attempt.problems.get(name, 0) + 1
        if attempt.missing_ms > self.tolerance_ms:
            events += self._finish(BROKEN, "eksik_sure_asimi")
            return events + (self._start(message) if problem is None else [])
        if problem is not None:
            return events
        attempt.valid_frames += 1
        attempt.sources[target["kaynak"]] += 1
        attempt.last_valid_ms = message["zaman_ms"]
        if attempt.track_id is None:
            attempt.track_id = target["iz_id"]
        events += self._maybe_number()
        if attempt.duration_ms >= self.duration_ms:
            events += self._finish(COMPLETED)
        return events

    def check_timeout(self, now: float | None = None) -> list[LockEvent]:
        """Mesajlar kesildiyse açık kilidi koparır; ağ döngüsünden düzenli çağrılır."""
        now = time.monotonic() if now is None else now
        if self.last_received is None or now - self.last_received <= self.timeout_s:
            return []
        events = self._finish(BROKEN, "baglanti") if self.state == LOCKING else []
        self.state, self.previous, self.last_received = IDLE, None, None
        return events

    def status(self) -> str:
        """Pencerede gösterilecek tek satırlık durum (ASCII)."""
        if self.state == LOCKING:
            text = (f"KILIT: KILITLENIYOR {self.attempt.duration_ms / 1000:.1f}/"
                    f"{self.duration_ms / 1000:.1f} s | eksik {self.attempt.missing_ms}/"
                    f"{self.tolerance_ms} ms")
        elif self.state == COOLDOWN:
            text = "KILIT: TAMAMLANDI (hedef kaybolana kadar bekleniyor)"
        else:
            text = "KILIT: YOK"
        last = f" | son: {self.last_result}" if self.last_result else ""
        return f"{text} | tamamlanan {self.completed}{last}"
