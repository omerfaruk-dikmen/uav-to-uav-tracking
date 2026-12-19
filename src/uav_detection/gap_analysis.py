"""Tüm videolarda tracker karşılaştırması: YOLO boşluğu kapatma, kopma, kesintisiz takip, işleme.

Komut satırı: scripts/tracker_analiz.py. Girdi: `--compare` oturum klasörleri (`<video>_<fps>fps_<tarih>/`),
her birinde aynı karelerin none (yalnız YOLO) ve tracker koşuları. Aynı oturumdaki koşularda
`kaynak_kare` ve `tespitler` kare kare aynıdır; `none` koşusu "yalnız model" referansıdır.

Tanımlar (rapora da yazılır):
- YOLO boşluğu: `none` koşusunda iki hedefli kare arasındaki hedefsiz kare dizisi. Kilit toleransı
  (200 ms) burada filtre olarak uygulanmaz; 1 karelik boşluk da sayılır. Video sonunda biten boşluk
  ("son boşluk") YOLO geri dönmediği için doğrulanamaz; oranlara girmez, ayrıca sayılır.
- Köprü: boşluk karelerinden tracker koşusunda hedef gönderilenler. Kaynak "tracker" (tracker kutusu)
  veya "yolo" (tracker'ın kapısıyla kabul edilen, none'ın seçmediği YOLO tespiti).
- Doğrulama: köprünün son kutusu ile YOLO'nun boşluk sonunda döndüğü kutu arasındaki merkez
  mesafesi eşleşme kapısı (`evaluation.gate`, kayıp kare başına büyür) içindeyse "dogrulandi",
  değilse "kayma". Köprü yoksa "yok".
- Tam köprü: tracker koşusunda boşluktan önceki kare, boşluğun tüm kareleri ve dönüş karesi
  hedefli; ardışık kutular arasında sıçrama veya iz değişimi yok.
- Kopma ve kesintisiz takip: `evaluation` tanımı (200 ms kilit toleransı), çünkü sistemdeki kopma
  bu tanımla oluşur. Kesintisiz takip = süre ağırlıklı ortalama dizi uzunluğu Σd²/Σd.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import statistics

from . import evaluation
from .recording import SUMMARY_FILE, read_recording
from .report import runs_in
from .tracking import trackers


NO_TRACKER = "none"
BUCKETS = ((200, "≤0,2 s"), (1000, "0,2–1 s"), (2000, "1–2 s"), (None, ">2 s"))


@dataclass
class Gap:
    start: int        # boşluğun ilk karesinin indeksi
    end: int          # YOLO'nun döndüğü karenin indeksi (son boşlukta len(frames))
    step_ms: float
    final: bool = False

    @property
    def frames(self) -> int:
        return self.end - self.start

    @property
    def ms(self) -> float:
        return self.frames * self.step_ms

    @property
    def bucket(self) -> str:
        return next(label for limit, label in BUCKETS if limit is None or self.ms <= limit)


@dataclass
class Bridge:
    tracker_frames: int = 0
    yolo_frames: int = 0
    full: bool = False
    check: str = "yok"          # dogrulandi, kayma, yok, son_bosluk
    distance_px: float | None = None

    @property
    def frames(self) -> int:
        return self.tracker_frames + self.yolo_frames


@dataclass
class Run:
    tracker: str
    frames: list[dict]
    result: evaluation.RunResult


@dataclass
class Session:
    folder: Path
    video: str
    fps: float
    step_ms: float
    scale: float
    runs: dict[str, Run] = field(default_factory=dict)

    @property
    def baseline(self) -> list[dict]:
        return self.runs[NO_TRACKER].frames

    @property
    def yolo_coverage(self) -> float:
        frames = self.baseline
        return sum(item["hedef"] is not None for item in frames) / len(frames) if frames else 0.0


# --- okuma ----------------------------------------------------------------------------------
def is_session(path: Path) -> bool:
    return path.is_dir() and any(path.glob(f"*/{SUMMARY_FILE}"))


def load_session(folder: Path) -> Session:
    """Oturumdaki her tracker'ın en yeni koşusu; kare hizası doğrulanır."""
    folder = Path(folder)
    session = None
    for run_folder in runs_in(folder):
        summary, rows = read_recording(run_folder)
        chosen, frames = evaluation.choose_pass(summary, rows)
        result = evaluation.evaluate(run_folder.name, summary, rows)
        if session is None:
            size, source = chosen.get("boyut"), chosen.get("kaynak_boyut")
            session = Session(folder, Path(summary["video"]).stem, chosen["hedef_fps"], result.nominal_ms,
                              size[0] / source[0] if size and source else 1.0)
        session.runs[summary["tracker"]] = Run(summary["tracker"], frames, result)
    if session is None or NO_TRACKER not in session.runs:
        raise ValueError(f"{folder}: 'none' (yalnız YOLO) koşusu yok.")
    reference = [item["kaynak_kare"] for item in session.baseline]
    for name, run in session.runs.items():
        if [item["kaynak_kare"] for item in run.frames] != reference:
            raise ValueError(f"{folder}: {name} koşusunun kareleri none ile hizalı değil.")
    return session


def find_sessions(root: Path) -> list[Path]:
    """Kökteki oturumlar; aynı video+FPS için birden çok oturum varsa en yenisi."""
    newest = {}
    for path in sorted(Path(root).iterdir()):
        if not is_session(path):
            continue
        summary_path = next(path.glob(f"*/{SUMMARY_FILE}"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        passes = summary.get("gecisler") or [{}]
        key = (Path(summary["video"]).stem, passes[-1].get("hedef_fps"))
        if key not in newest or summary["baslangic"] > newest[key][0]:
            newest[key] = (summary["baslangic"], path)
    return [path for _, path in sorted(newest.values(), key=lambda item: str(item[1]))]


# --- boşluk ve köprü ------------------------------------------------------------------------
def find_gaps(frames: list[dict], step_ms: float) -> list[Gap]:
    """İlk hedeften sonra gelen hedefsiz diziler; video sonuna kadar sürüyorsa `final`."""
    gaps, start, seen = [], None, False
    for index, frame in enumerate(frames):
        if frame["hedef"] is None:
            if seen and start is None:
                start = index
            continue
        if start is not None:
            gaps.append(Gap(start, index, step_ms))
            start = None
        seen = True
    if start is not None:
        gaps.append(Gap(start, len(frames), step_ms, final=True))
    return gaps


def _jump(previous: dict, current: dict, scale: float) -> bool:
    """`evaluation.segments_and_switches` ile aynı sıçrama / iz değişimi ölçütü (toleranssız)."""
    a, b = evaluation.target_rect(previous), evaluation.target_rect(current)
    if trackers.iou(a, b) == 0 and trackers.center_distance(a, b) > evaluation.gate(a, scale, 0):
        return True
    old, new = previous["hedef"]["iz_id"], current["hedef"]["iz_id"]
    return old is not None and new is not None and old != new


def bridge(gap: Gap, baseline: list[dict], frames: list[dict], scale: float) -> Bridge:
    result = Bridge()
    last = None
    for index in range(gap.start, gap.end):
        target = frames[index]["hedef"]
        if target is None:
            continue
        last = index
        if target["kaynak"] == "tracker":
            result.tracker_frames += 1
        else:
            result.yolo_frames += 1
    if gap.final:
        result.check = "son_bosluk"
        return result
    span = frames[gap.start - 1:gap.end + 1]
    result.full = (all(item["hedef"] is not None for item in span)
                   and not any(_jump(a, b, scale) for a, b in zip(span, span[1:])))
    if last is not None:
        bridged = evaluation.target_rect(frames[last])
        returned = evaluation.target_rect(baseline[gap.end])
        result.distance_px = trackers.center_distance(bridged, returned)
        missing = gap.end - last - 1
        result.check = "dogrulandi" if result.distance_px <= evaluation.gate(bridged, scale, missing) else "kayma"
    return result


# --- satırlar -------------------------------------------------------------------------------
GAP_FIELDS = ("video", "fps", "tracker", "bosluk_no", "baslangic_sn", "kare", "sure_ms", "kova",
              "son_bosluk", "kopru_kare", "kopru_tracker", "kopru_yolo", "kopru_ms", "tam_kopru",
              "dogrulama", "mesafe_px")


def gap_rows(session: Session) -> list[dict]:
    rows = []
    gaps = find_gaps(session.baseline, session.step_ms)
    for name, run in session.runs.items():
        if name == NO_TRACKER:
            continue
        for number, gap in enumerate(gaps, 1):
            item = bridge(gap, session.baseline, run.frames, session.scale)
            rows.append({
                "video": session.video, "fps": session.fps, "tracker": name, "bosluk_no": number,
                "baslangic_sn": round(session.baseline[gap.start]["zaman_ms"] / 1000, 2),
                "kare": gap.frames, "sure_ms": round(gap.ms), "kova": gap.bucket, "son_bosluk": gap.final,
                "kopru_kare": item.frames, "kopru_tracker": item.tracker_frames, "kopru_yolo": item.yolo_frames,
                "kopru_ms": round(item.frames * gap.step_ms), "tam_kopru": item.full, "dogrulama": item.check,
                "mesafe_px": None if item.distance_px is None else round(item.distance_px, 1),
            })
    return rows


def run_rows(session: Session) -> list[dict]:
    """Koşu başına kopma, dizi süreleri ve zamanlama (havuzlamak için ham değerler)."""
    rows = []
    for name, run in session.runs.items():
        result = run.result
        rows.append({
            "video": session.video, "fps": session.fps, "tracker": name, "kare": result.frames,
            "sure_dk": result.frames * result.nominal_ms / 60000, "kopma": result.breaks,
            "diziler_s": result.durations_s(), "hedef_orani": result.coverage,
            "yolo_orani": session.yolo_coverage,
            "isleme_ms": [item["isleme_ms"] for item in run.frames],
            "track_ms": [item["track_ms"] for item in run.frames if item.get("track_ms") is not None],
        })
    return rows


# --- havuz ----------------------------------------------------------------------------------
def gap_totals(rows: list[dict]) -> dict:
    """Boşluk satırlarından oranlar (son boşluklar hariç)."""
    inner = [item for item in rows if not item["son_bosluk"]]
    total = sum(item["sure_ms"] for item in inner)
    bridged = [item for item in inner if item["kopru_kare"]]
    verified = sum(item["kopru_ms"] for item in inner if item["dogrulama"] == "dogrulandi")
    drift = sum(item["dogrulama"] == "kayma" for item in inner)

    def ratio(value, whole):
        return value / whole if whole else None

    return {
        "bosluk": len(inner), "bosluk_s": total / 1000,
        "dogrulanmis_kapatma": ratio(verified, total),
        "ham_kapatma": ratio(sum(item["kopru_ms"] for item in inner), total),
        "tracker_kapatma": ratio(sum(item["kopru_tracker"] / item["kare"] * item["sure_ms"] for item in inner), total),
        "tam_kopru": ratio(sum(item["tam_kopru"] for item in inner), len(inner)),
        "kayma": ratio(drift, len(bridged)),
        "kopru_bosluk": len(bridged), "kayma_sayisi": drift,
        "son_bosluk": sum(item["son_bosluk"] for item in rows),
    }


def weighted_mean(durations: list[float]) -> float | None:
    total = sum(durations)
    return sum(item * item for item in durations) / total if total else None


def run_totals(rows: list[dict]) -> dict:
    durations = [value for item in rows for value in item["diziler_s"]]
    work = [value for item in rows for value in item["isleme_ms"]]
    track = [value for item in rows for value in item["track_ms"]]
    minutes = sum(item["sure_dk"] for item in rows)
    return {
        "kopma": sum(item["kopma"] for item in rows), "dakika": minutes,
        "kopma_dk": sum(item["kopma"] for item in rows) / minutes if minutes else None,
        "kesintisiz_s": weighted_mean(durations), "en_uzun_s": max(durations, default=None),
        "isleme_fps": 1000 / statistics.fmean(work) if work else None,
        "isleme_ms_p95": evaluation.percentile(work, 0.95),
        "track_ms_medyan": statistics.median(track) if track else None,
        "track_ms_p95": evaluation.percentile(track, 0.95),
    }


def pool(gaps: list[dict], runs: list[dict]) -> dict:
    """(fps, tracker) → havuz ölçütleri. Kopma azalması ve kesintisiz oranı none'a göre."""
    result = {}
    keys = sorted({(item["fps"], item["tracker"]) for item in runs})
    for fps, name in keys:
        own_runs = [item for item in runs if item["fps"] == fps and item["tracker"] == name]
        metrics = run_totals(own_runs)
        if name != NO_TRACKER:
            metrics.update(gap_totals([item for item in gaps if item["fps"] == fps and item["tracker"] == name]))
        result[fps, name] = metrics
    for (fps, name), metrics in result.items():
        base = result.get((fps, NO_TRACKER))
        if base is None:
            continue
        metrics["kopma_azalmasi"] = 1 - metrics["kopma"] / base["kopma"] if base["kopma"] else None
        metrics["kesintisiz_orani"] = (metrics["kesintisiz_s"] / base["kesintisiz_s"]
                                       if metrics["kesintisiz_s"] and base["kesintisiz_s"] else None)
    return result


def by_bucket(gaps: list[dict]) -> dict:
    """(fps, tracker, kova) → doğrulanmış ve ham kapatma, boşluk sayısı."""
    groups = defaultdict(list)
    for item in gaps:
        groups[item["fps"], item["tracker"], item["kova"]].append(item)
    return {key: gap_totals(rows) for key, rows in groups.items()}


def by_video(gaps: list[dict], runs: list[dict]) -> dict:
    """(fps, video, tracker) → video içi ölçütler."""
    result = {}
    for fps, video in sorted({(item["fps"], item["video"]) for item in runs}):
        pooled = pool([item for item in gaps if item["fps"] == fps and item["video"] == video],
                      [item for item in runs if item["fps"] == fps and item["video"] == video])
        for (_, name), metrics in pooled.items():
            result[fps, video, name] = metrics
    return result


def ranking(pooled: dict, fps: float, metric: str, higher: bool = True) -> list[str]:
    items = [(name, metrics.get(metric)) for (rate, name), metrics in pooled.items()
             if rate == fps and name != NO_TRACKER and metrics.get(metric) is not None]
    return [name for name, _ in sorted(items, key=lambda item: item[1], reverse=higher)]


def leave_one_out(gaps: list[dict], runs: list[dict], metric: str = "dogrulanmis_kapatma") -> list[dict]:
    """Her video sırayla çıkarılınca ana metrikteki sıralama."""
    rows = []
    for fps in sorted({item["fps"] for item in runs}):
        for video in sorted({item["video"] for item in runs if item["fps"] == fps}):
            pooled = pool([item for item in gaps if item["video"] != video],
                          [item for item in runs if item["video"] != video])
            rows.append({"fps": fps, "cikarilan": video, "siralama": ranking(pooled, fps, metric)})
    return rows


def hard_videos(runs: list[dict], threshold: float) -> set[tuple[float, str]]:
    """Yalnız YOLO hedef oranı eşiğin altındaki (fps, video) oturumları."""
    return {(item["fps"], item["video"]) for item in runs
            if item["tracker"] == NO_TRACKER and item["hedef_orani"] < threshold}
