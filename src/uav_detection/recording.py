"""Canlı test kaydı (`--kaydet`): gönderilen görüntüyü MP4'e, her kareyi JSONL'ye yazar.

Bir çalıştırma `outputs/kayitlar/<video>_<fps>fps_<tarih-saat>/<tracker>_<saat>/` klasörü bırakır
(her çalıştırmanın oturum klasörü ayrıdır; raporlar da oraya yazılır):

    gecis1.mp4     yer istasyonuna giden çizilmiş görüntü, kare hızı = işlenen FPS
    kareler.jsonl  her kare bir satır: gönderilen kare mesajı + tracker durumu ve süreler
    ozet.json      video, tracker, model, kodlayıcı, geçişler, kilit ve vuruş alanı ayarları

Video kodlama ayrı FFmpeg sürecinde, kareler arka plan iş parçacığıyla aktarılır; ana döngü
yalnız kareyi kuyruğa koyar. Kuyruk dolarsa kare atılmaz, beklenir; böylece video ile JSONL
satırları birebir eşleşir. Bekleme süresi `kayit_bekleme_ms` alanına yazılır.
Karşılaştırma tablosu: scripts/kayit_karsilastir.py.
"""

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import queue
import subprocess
import threading
import time

import numpy as np


LOG = logging.getLogger("uav_detection.recording")
RECORD_DIRECTORY = Path(__file__).resolve().parents[2] / "outputs" / "kayitlar"
FRAMES_FILE = "kareler.jsonl"
SUMMARY_FILE = "ozet.json"
RECORD_SCHEMA = 1
# Arşiv kalitesi (karşılaştırma videoları): yavaş ama yüksek kalite.
ARCHIVE_CODEC = ("-c:v", "libx264", "-preset", "veryfast", "-threads", "4", "-crf", "18")
# Canlı kayıt: önce ekran kartının ayrı kodlama birimi (CPU ve YOLO'yu yormaz), yoksa en hızlı x264.
LIVE_CODECS = (
    ("h264_nvenc", ("-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23")),
    ("libx264", ("-c:v", "libx264", "-preset", "ultrafast", "-threads", "2", "-crf", "23")),
)
QUEUE_FRAMES = 8


@contextmanager
def encoder(path, width, height, fps=30, *, exact_fps=False, codec=ARCHIVE_CODEC):
    """BGR karelerini FFmpeg'e boru ile verip H.264 MP4 yazar; yield edilen akışa bayt yazılır."""
    # OpenCV kareleri BGR verir. H.264 için boyutlar gerekirse bir piksel doldurulur.
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *codec,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    if exact_fps:
        command += [
            "-enc_time_base", str(1 / fps), "-fps_mode", "passthrough",
            "-video_track_timescale", str(fps.numerator),
        ]
    command.append(str(path))
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
            process.stdin.close()
            if process.wait(timeout=60):
                raise RuntimeError(f"FFmpeg kodlayamadı: {Path(path).name}")
        finally:
            if process.poll() is None:
                process.kill()


def available_codec(candidates=LIVE_CODECS) -> tuple[str, tuple[str, ...]]:
    """Bu makinede açılabilen ilk H.264 kodlayıcısı; kısa bir deneme kodlamasıyla sınanır."""
    for name, arguments in candidates:
        try:
            result = subprocess.run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=size=256x144:rate=15:duration=0.2",
                *arguments, "-pix_fmt", "yuv420p", "-f", "null", "-",
            ], capture_output=True, timeout=30)
        except FileNotFoundError as exc:
            raise RuntimeError("--kaydet için ffmpeg PATH'te olmalı.") from exc
        except subprocess.TimeoutExpired:
            continue
        if result.returncode == 0:
            return name, arguments
    raise RuntimeError("FFmpeg hiçbir H.264 kodlayıcısını açamadı: "
                       + ", ".join(name for name, _ in candidates))


class _VideoWriter:
    """Kareleri arka plan iş parçacığında FFmpeg'e aktarır."""

    def __init__(self, path: Path, width: int, height: int, fps: float, codec):
        self.path, self.size = path, (width, height)
        self.queue: queue.Queue = queue.Queue(QUEUE_FRAMES)
        self.error: Exception | None = None
        self.frames = 0
        self.thread = threading.Thread(target=self._run, args=(fps, codec), daemon=True,
                                       name=f"kayit-{path.stem}")
        self.thread.start()

    def _run(self, fps, codec):
        finished = False
        try:
            with encoder(self.path, *self.size, f"{fps:.6g}", codec=codec) as stream:
                while (image := self.queue.get()) is not None:
                    stream.write(np.ascontiguousarray(image).data)
                    self.frames += 1
                finished = True
        except Exception as exc:  # İş parçacığı sınırı: hata ana döngüye bildirilir.
            self.error = exc
        if not finished:
            # Ana döngü put() içinde takılmasın: kapanış işaretine kadar kuyruğu boşalt.
            while self.queue.get() is not None:
                pass

    def put(self, image) -> float:
        """Kareyi kuyruğa koyar; kuyruk doluysa bekler. Bekleme süresini ms döndürür."""
        if (image.shape[1], image.shape[0]) != self.size:
            raise ValueError(f"Kayıt karesinin boyutu değişti: {image.shape[1]}x{image.shape[0]}")
        start = time.perf_counter()
        self.queue.put(image)
        return (time.perf_counter() - start) * 1000

    def close(self):
        self.queue.put(None)
        self.thread.join()


def _plain(value):
    """numpy sayılarını JSON'a yazılabilir Python sayılarına çevirir."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"JSON'a yazılamaz: {type(value).__name__}")


def new_session(video: Path, directory: Path = RECORD_DIRECTORY, fps: float | None = None) -> Path:
    """Yeni oturum klasörü yolu: `<video>_<fps>fps_<tarih-saat>` (FPS bilinmiyorsa yazılmaz);
    aynı saniyede varsa sonek eklenir."""
    rate = "" if fps is None else f"{fps:.4g}fps_"
    base = Path(directory) / f"{Path(video).stem}_{rate}{time.strftime('%Y%m%d-%H%M%S')}"
    path, suffix = base, 2
    while path.exists():
        path, suffix = base.with_name(f"{base.name}-{suffix}"), suffix + 1
    return path


class Recorder:
    """Bir gönderici çalıştırmasının kaydı; geçişler (başa sarma/yeniden bağlantı) ayrı MP4'tür."""

    def __init__(self, video: Path, method: str, info: dict, directory: Path = RECORD_DIRECTORY,
                 codecs=LIVE_CODECS, session: Path | None = None):
        self.codec, self.codec_args = available_codec(codecs)
        # Her çalıştırma kendi oturum klasörünü açar; --compare tek oturumu beş tracker'a paylaştırır.
        session = Path(session) if session is not None else new_session(video, directory)
        self.folder = session / f"{method}_{time.strftime('%H%M%S')}"
        self.folder.mkdir(parents=True)
        self.clock0 = time.perf_counter()
        self.summary = {
            "surum": RECORD_SCHEMA, "video": str(video), "tracker": method, "kodlayici": self.codec,
            "baslangic": time.strftime("%Y-%m-%dT%H:%M:%S"), "bitis": None, **info, "gecisler": [],
        }
        self.lines = (self.folder / FRAMES_FILE).open("w", encoding="utf-8", buffering=1)
        self.video: _VideoWriter | None = None
        self.current: dict | None = None
        self._save_summary()

    def _line(self, item: dict):
        self.lines.write(json.dumps(item, ensure_ascii=False, separators=(",", ":"),
                                    default=_plain) + "\n")

    def _save_summary(self):
        staged = self.folder / f".{SUMMARY_FILE}"
        staged.write_text(json.dumps(self.summary, ensure_ascii=False, indent=2, default=_plain),
                          encoding="utf-8")
        staged.replace(self.folder / SUMMARY_FILE)

    def elapsed_ms(self, moment: float) -> float:
        """perf_counter anını kaydın başından bu yana geçen duvar saati ms'sine çevirir."""
        return round((moment - self.clock0) * 1000, 1)

    def start_pass(self, pass_no: int, fps: float, source_fps: float):
        """Yeni geçiş: açık geçiş varsa yarım kalmış sayılır."""
        self.end_pass(complete=False)
        self.current = {"gecis": pass_no, "video": f"gecis{pass_no}.mp4", "hedef_fps": fps,
                        "kaynak_fps": source_fps, "kare": 0, "tamam": False}
        self.summary["gecisler"].append(self.current)
        self._line({"tip": "gecis_basi", "gecis": pass_no, "hedef_fps": fps})

    def write(self, image, record: dict, *, source_size: tuple[int, int]) -> float:
        """Çizilmiş kareyi ve satırını yazar; kuyrukta bekleme süresini ms döndürür."""
        info = self.current
        if info is None:
            raise RuntimeError("start_pass çağrılmadan kayıt yazılamaz.")
        if self.video is None:
            height, width = image.shape[:2]
            info["boyut"], info["kaynak_boyut"] = [width, height], list(source_size)
            self.video = _VideoWriter(self.folder / info["video"], width, height, info["hedef_fps"],
                                      self.codec_args)
        wait_ms = 0.0
        if self.video.error is None:
            wait_ms = self.video.put(image)
        elif "video_hata" not in info:
            info["video_hata"] = str(self.video.error)
            LOG.error("Kayıt videosu yazılamıyor (%s); yalnız JSONL sürüyor.", self.video.error)
        self._line({**record, "kayit_bekleme_ms": round(wait_ms, 2)})
        info["kare"] += 1
        return wait_ms

    def end_pass(self, complete: bool):
        info, self.current = self.current, None
        if info is None:
            return
        if self.video is not None:
            self.video.close()
            info["video_kare"] = self.video.frames
            if self.video.error is not None:
                info["video_hata"] = str(self.video.error)
            self.video = None
        info["tamam"] = complete
        self._line({"tip": "gecis_sonu", "gecis": info["gecis"], "tamam": complete,
                    "kare": info["kare"]})
        self._save_summary()

    def close(self):
        self.end_pass(complete=False)
        self.summary["bitis"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._save_summary()
        self.lines.close()


def read_recording(folder: Path) -> tuple[dict, list[dict]]:
    """Kayıt klasöründen özet ve JSONL satırlarını okur (yarım son satır atlanır)."""
    folder = Path(folder)
    summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))
    rows = []
    with (folder / FRAMES_FILE).open(encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except ValueError:
                break  # Kesilen çalıştırmanın yarım son satırı.
    return summary, rows
