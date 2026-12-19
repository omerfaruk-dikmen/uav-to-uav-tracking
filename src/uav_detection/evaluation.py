"""Kayıtlı canlı testlerden (`--kaydet`) tracker karşılaştırma ölçütleri.

Komut satırı: scripts/kayit_karsilastir.py. Tanımlar (rapora da yazılır):

- İşleme FPS: 1000 / ortalama `isleme_ms` (kare okuma → YOLO → tracker → çizim). Gönderim ve
  göndericinin FPS sınırı (--fps) için bekleme hariçtir; sınır bu değeri düşürmez.
- Kesintisiz takip: nihai hedefin (`hedef`) gönderildiği kare dizisi. Hedefsiz boşluk kilit
  toleransını (`[kilit] tolerans_ms`, 200 ms) aşınca, hedef sıçrayınca veya iz numarası
  değişince biter. Süre = son kare - ilk kare + bir kare süresi (video zamanı).
- Kilit: kayıtlı kare mesajları yer istasyonunun aynı hakemine (`LockJudge`) sırayla verilir.
- Yanlış kilitlenme adayı (yer gerçeği yok; kayıtlı videoda elle doğrulanır):
  sicrama      ardışık hedef kutuları örtüşmüyor ve merkezler eşleşme kapısından uzak
  iz_degisti   ByteTrack hedef numarası değişti
  kisa_hedef   < 500 ms süren, öncesi/sonrası hedefsiz segment (olası YOLO yanlış pozitifi)
  onaysiz_kayma / takip_birakildi  YOLO onaysız tracker dizisi uzakta düzeltildi / bırakıldı;
               yalnız nihai hedefe yansıdıysa aday sayılır, yansımadıysa "tracker kayması"dır.
- Yanlış kilit: içinde doğrulanmış (yanlis_mi = E) aday olan kilit denemesi. Doğrulanmamış
  adaylı denemeler "şüpheli kilit" olarak ayrıca sayılır.
"""

from dataclasses import dataclass, field
import math
import statistics

from .geometry import rect_from_center
from .lock import LockJudge
from .tracking import trackers


VISUAL = trackers.VisualTracker
SHORT_TARGET_MS = 500
UNCONFIRMED = "TRACKER | ONAY YOK"
DROPPED = "ONAY YOK: TAKIP BIRAKILDI"
CORRECTED = "YOLO DUZELTME"
TARGET_KINDS = ("sicrama", "iz_degisti", "kisa_hedef", "onaysiz_kayma", "takip_birakildi")


@dataclass
class Segment:
    start_ms: int
    last_ms: int
    frames: int = 1
    end: str = ""  # bosluk, sicrama, iz_degisti, video_sonu


@dataclass
class Candidate:
    kind: str
    time_ms: int
    frame: int
    note: str
    end_ms: int | None = None
    affects_target: bool = True
    lock_no: int | None = None
    lock_result: str = ""
    verdict: str = ""  # E: yanlış kilitlenme, H: doğru hedef, boş: bakılmadı


@dataclass
class LockAttempt:
    number: int
    start_ms: int
    last_ms: int
    result: str
    reason: str


@dataclass
class RunResult:
    name: str
    tracker: str
    video: str
    pass_no: int
    complete: bool
    target_fps: float
    frames: int
    target_frames: int
    nominal_ms: float
    segments: list[Segment]
    candidates: list[Candidate]
    locks: list[LockAttempt]
    timing: dict = field(default_factory=dict)
    # Zaman çizelgesi için: (zaman_ms, hedef kaynağı "yolo"/"tracker" veya None).
    target_track: list = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return self.target_frames / self.frames if self.frames else 0.0

    def durations_s(self) -> list[float]:
        return [(item.last_ms - item.start_ms + self.nominal_ms) / 1000 for item in self.segments]

    @property
    def breaks(self) -> int:
        return sum(item.end != "video_sonu" for item in self.segments)

    def target_candidates(self) -> list[Candidate]:
        return [item for item in self.candidates if item.affects_target]

    def lock_counts(self) -> dict:
        counts = {"baslayan": len(self.locks), "TAMAMLANDI": 0, "KOPTU": 0, "IPTAL": 0, "BITMEDI": 0}
        for lock in self.locks:
            counts[lock.result] += 1
        return counts

    def false_locks(self) -> tuple[int, int]:
        """(doğrulanmış yanlış kilit, doğrulanmamış adaylı şüpheli kilit) sayıları."""
        verified, suspicious = set(), set()
        for item in self.target_candidates():
            if item.lock_no is None:
                continue
            if item.verdict == "E":
                verified.add(item.lock_no)
            elif item.verdict == "":
                suspicious.add(item.lock_no)
        return len(verified), len(suspicious - verified)


def target_rect(frame: dict):
    target = frame["hedef"]
    return None if target is None else rect_from_center(target["x"], target["y"], target["w"], target["h"])


def choose_pass(summary: dict, rows: list[dict]) -> tuple[dict, list[dict]]:
    """Tamamlanan son geçiş; yoksa en uzun yarım geçiş."""
    passes = summary.get("gecisler", [])
    complete = [item for item in passes if item.get("tamam")]
    chosen = complete[-1] if complete else max(passes, key=lambda item: item.get("kare", 0), default=None)
    if chosen is None:
        raise ValueError("Kayıtta geçiş yok.")
    frames = [row for row in rows if row.get("tip") == "kare" and row.get("gecis") == chosen["gecis"]]
    if not frames:
        raise ValueError(f"{chosen['gecis']}. geçişte kare yok.")
    return chosen, frames


def nominal_step_ms(frames: list[dict], fps: float) -> float:
    steps = [b["zaman_ms"] - a["zaman_ms"] for a, b in zip(frames, frames[1:])
             if b["kare_no"] - a["kare_no"] == 1 and b["zaman_ms"] > a["zaman_ms"]]
    return float(min(steps)) if steps else 1000 / fps


def gate(rect, scale: float, missing: int) -> float:
    """VisualTracker eşleşme kapısı, önizleme pikseline ölçeklenmiş."""
    side = max(rect[2], rect[3])
    return max(VISUAL.GATE_MIN_PX * scale, VISUAL.GATE_SCALE * side) + VISUAL.GATE_GROWTH_PX * scale * missing


def segments_and_switches(frames, tolerance_ms: int, step_ms: float, scale: float):
    """Kesintisiz hedef segmentleri ile sıçrama/iz değişimi adayları."""
    segments: list[Segment] = []
    candidates: list[Candidate] = []
    current: Segment | None = None
    previous_rect = previous_id = None
    for frame in frames:
        rect = target_rect(frame)
        if rect is None:
            continue
        now, track_id = frame["zaman_ms"], frame["hedef"]["iz_id"]
        if current is not None:
            elapsed = now - current.last_ms
            missing = max(0, round(elapsed / step_ms) - 1)
            end = ""
            if elapsed - step_ms > tolerance_ms:
                end = "bosluk"
            elif (trackers.iou(previous_rect, rect) == 0
                  and trackers.center_distance(previous_rect, rect) > gate(previous_rect, scale, missing)):
                end = "sicrama"
                candidates.append(Candidate(end, now, frame["kaynak_kare"], (
                    f"merkez {trackers.center_distance(previous_rect, rect):.0f} px kaydı")))
            elif track_id is not None and previous_id is not None and track_id != previous_id:
                end = "iz_degisti"
                candidates.append(Candidate(end, now, frame["kaynak_kare"], f"ID {previous_id} → {track_id}"))
            if end:
                current.end = end
                segments.append(current)
                current = None
        if current is None:
            current = Segment(now, now)
        else:
            current.last_ms, current.frames = now, current.frames + 1
        previous_rect, previous_id = rect, track_id
    if current is not None:
        current.end = "bosluk" if frames[-1]["zaman_ms"] - current.last_ms > tolerance_ms else "video_sonu"
        segments.append(current)

    for index, segment in enumerate(segments):
        started_by_switch = index > 0 and segments[index - 1].end in ("sicrama", "iz_degisti")
        if (segment.last_ms - segment.start_ms + step_ms < SHORT_TARGET_MS and not started_by_switch
                and segment.end in ("bosluk", "video_sonu")):
            frame = next(item for item in frames if item["zaman_ms"] == segment.start_ms)
            candidates.append(Candidate("kisa_hedef", segment.start_ms, frame["kaynak_kare"],
                                        f"{segment.frames} kare", end_ms=segment.last_ms))
    return segments, candidates


def drift_candidates(frames) -> list[Candidate]:
    """YOLO onaysız tracker dizileri uzakta düzeltildi veya bırakıldıysa."""
    candidates = []
    run = []
    for frame in frames:
        detail = frame.get("ayrinti") or ""
        if detail.startswith(UNCONFIRMED) and frame.get("tracker_kutu"):
            run.append(frame)
            continue
        if run:
            kind = note = None
            if detail == DROPPED:
                kind, note = "takip_birakildi", f"{len(run)} kare onaysız, sonra bırakıldı"
            elif (detail.startswith(CORRECTED) and frame.get("tracker_kutu")
                  and trackers.iou(run[-1]["tracker_kutu"], frame["tracker_kutu"]) == 0):
                distance = trackers.center_distance(run[-1]["tracker_kutu"], frame["tracker_kutu"])
                kind, note = "onaysiz_kayma", f"{len(run)} kare onaysız, YOLO {distance:.0f} px ötede"
            if kind:
                affected = any(item["hedef"] is not None and item["hedef"]["kaynak"] == "tracker"
                               for item in run)
                candidates.append(Candidate(kind, run[0]["zaman_ms"], run[0]["kaynak_kare"], note,
                                            end_ms=frame["zaman_ms"], affects_target=affected))
            run = []
    return candidates


def replay_locks(frames, hit: dict, lock: dict) -> list[LockAttempt]:
    """Yer istasyonunun kilit hakemini kayıtlı mesajlarla yeniden çalıştırır."""
    judge = LockJudge(hit, lock)
    attempts = []
    for frame in frames:
        for event in judge.update(frame, now=0):
            if event.kind != "BASLADI":
                item = event.attempt
                attempts.append(LockAttempt(item.number, item.start_ms, item.last_valid_ms,
                                            event.kind, event.reason))
    if judge.attempt is not None and judge.attempt.number is not None:
        item = judge.attempt
        attempts.append(LockAttempt(item.number, item.start_ms, item.last_valid_ms, "BITMEDI", ""))
    return attempts


def attach_locks(candidates, locks, tolerance_ms: int):
    for item in candidates:
        for lock in locks:
            if lock.start_ms <= item.time_ms <= lock.last_ms + tolerance_ms:
                item.lock_no, item.lock_result = lock.number, lock.result
                break


def percentile(values, fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def timing(frames) -> dict:
    work = [item["isleme_ms"] for item in frames]
    predict = [item["predict_ms"] for item in frames]
    track = [item["track_ms"] for item in frames if item.get("track_ms") is not None]
    wall = [item["duvar_ms"] for item in frames]
    result = {
        "isleme_fps": 1000 / statistics.fmean(work) if work else None,
        "isleme_ms_p95": percentile(work, 0.95),
        "predict_ms_medyan": statistics.median(predict) if predict else None,
        "predict_ms_p95": percentile(predict, 0.95),
        "track_ms_medyan": statistics.median(track) if track else None,
        "track_ms_p95": percentile(track, 0.95),
        "gonderim_fps": (len(wall) - 1) * 1000 / (wall[-1] - wall[0]) if len(wall) > 1 and wall[-1] > wall[0] else None,
        "kayit_bekleme_ms_ort": statistics.fmean(item.get("kayit_bekleme_ms", 0) for item in frames),
    }
    return result


def evaluate(name: str, summary: dict, rows: list[dict], verdicts: dict | None = None) -> RunResult:
    """Bir kayıt klasörünün ölçütleri. `verdicts`: (tur, zaman_ms) → E/H elle doğrulama."""
    chosen, frames = choose_pass(summary, rows)
    tolerance = summary["kilit"]["tolerans_ms"]
    step = nominal_step_ms(frames, chosen["hedef_fps"])
    size, source_size = chosen.get("boyut"), chosen.get("kaynak_boyut")
    scale = size[0] / source_size[0] if size and source_size else 1.0
    segments, candidates = segments_and_switches(frames, tolerance, step, scale)
    candidates += drift_candidates(frames)
    candidates.sort(key=lambda item: (item.time_ms, item.kind))
    locks = replay_locks(frames, summary["vurus_alani"], summary["kilit"])
    attach_locks(candidates, locks, tolerance)
    for item in candidates:
        item.verdict = (verdicts or {}).get((item.kind, item.time_ms), "")
    return RunResult(
        name=name, tracker=summary["tracker"], video=summary["video"], pass_no=chosen["gecis"],
        complete=bool(chosen.get("tamam")), target_fps=chosen["hedef_fps"], frames=len(frames),
        target_frames=sum(item["hedef"] is not None for item in frames), nominal_ms=step,
        segments=segments, candidates=candidates, locks=locks, timing=timing(frames),
        target_track=[(item["zaman_ms"], item["hedef"]["kaynak"] if item["hedef"] else None)
                      for item in frames],
    )
