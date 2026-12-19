"""Ham UAV2UAV ve AirVuz videolarında dört takipçiyi karşılaştırır."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from comparison_trackers import (
    METHODS, NEW_TRACK_CONFIDENCE, TRACK_LOW_CONFIDENCE, annotate, tracker_factory,
)
from export_uav2uav import DESTINATION, ROOT, encoder
from uav_detection.config import DEFAULT_CONFIG, load_config
from uav_detection.detector import Detector
from uav_detection.source import FrameSource


OUTPUT = ROOT / "outputs" / "comparisons"
INDIVIDUAL = OUTPUT / "individual"
CACHE = OUTPUT / ".cache"
AIRVUZ_OUTPUT = OUTPUT / "airvuz"
PANEL_WIDTH, PANEL_HEIGHT = 960, 540
# 2: Önbellek TRACK_LOW_CONFIDENCE ile alınır; zayıf tespitler yalnız ByteTrack'e verilir.
DETECTION_SCHEMA = 2
# 2: VisualTracker YOLO ile düzeltme, kapı, tahmin ve onay süresi ekledi.
# 3: Eşleşmede YOLO kutusu gösterilir, yeni hedef 3 kare teyitle başlar.
# 4: ByteTrack teyitle başlar, kayıpta kapı içinde yeni izi devralır.
# 5: ByteTrack zayıf tespit alır, YOLO kutusunu gösterir, yeni iz eşiği 0.40.
# 6: Lucas–Kanade ileri-geri hata kontrolüyle düşer, köşeleri iç bölgeden alır; eski videolar geçersiz.
VIDEO_SCHEMA = 6


@dataclass(frozen=True)
class VideoSpec:
    width: int
    height: int
    fps: Fraction
    frames: int


def probe(path, *, decode=False):
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,nb_read_frames,codec_name",
        "-of", "json",
    ]
    if decode:
        command += ["-threads", "2", "-count_frames"]
    result = subprocess.run([*command, str(path)], capture_output=True, text=True, encoding="utf-8")
    if result.returncode or result.stderr:
        raise RuntimeError(f"{path.name}: ffprobe hatası: {result.stderr.strip()}")
    streams = json.loads(result.stdout)["streams"]
    if not streams:
        raise ValueError(f"{path.name}: video akışı bulunamadı.")
    stream = streams[0]
    frames = stream.get("nb_read_frames" if decode else "nb_frames")
    if frames in (None, "N/A") and not decode:
        return probe(path, decode=True)
    fps = Fraction(stream["avg_frame_rate"])
    if fps <= 0 or frames in (None, "N/A") or int(frames) <= 0:
        raise ValueError(f"{path.name}: kaynak FPS veya kare sayısı okunamadı.")
    return VideoSpec(stream["width"], stream["height"], fps, int(frames)), stream["codec_name"]


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def write_json(path, payload):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        staged.replace(path)


def frames(path, spec):
    with FrameSource(path) as source:
        count = 0
        for count, frame in enumerate(source, 1):
            if count > spec.frames or frame.shape != (spec.height, spec.width, 3):
                raise ValueError(f"{path.name}: beklenmeyen kare {count} / {frame.shape}.")
            yield count, frame
        if count != spec.frames:
            raise ValueError(f"{path.name}: beklenen {spec.frames}, okunan {count} kare.")


def detector_key(config):
    return {
        "schema": DETECTION_SCHEMA,
        "model_sha256": digest(config["model"]),
        "settings": {key: config[key] for key in ("class_id", "confidence", "image_size", "device")},
        "track_low_confidence": TRACK_LOW_CONFIDENCE,
        "ultralytics": version("ultralytics"),
        "opencv": cv2.__version__,
    }


def load_detections(path, spec, key):
    cached = read_json(path)
    if not isinstance(cached, dict) or cached.get("key") != key:
        return None
    rows = cached.get("frames")
    if not isinstance(rows, list) or len(rows) != spec.frames:
        return None
    if any(not isinstance(row, dict) or row.get("frame") != index or not isinstance(row.get("boxes"), list)
           for index, row in enumerate(rows, 1)):
        return None
    return [row["boxes"] for row in rows]


def detect_frame(detector, frame):
    """Zayıf tespitler dahil YOLO satırları; yöntemlere for_method ile süzülerek verilir."""
    result = detector.model.predict(
        frame, classes=[detector.class_id], conf=min(detector.confidence, TRACK_LOW_CONFIDENCE),
        imgsz=detector.image_size, device=detector.device, verbose=False, save=False,
    )[0]
    return result.boxes.data.cpu().tolist()


def save_detections(path, key, boxes):
    write_json(path, {
        "key": key, "frames": [{"frame": index, "boxes": rows} for index, rows in enumerate(boxes, 1)],
    })


def prepare_detections(sources, config):
    model_key = detector_key(config)
    detector = None
    try:
        for source, spec, source_hash in sources:
            key = {**model_key, "source_sha256": source_hash}
            cache_path = CACHE / f"{source.stem}_detections.json"
            boxes = load_detections(cache_path, spec, key)
            if boxes is None:
                if detector is None:
                    detector = Detector(**config)
                    print(f"YOLO: {detector.model_name} | cihaz={detector.device}", flush=True)
                boxes = []
                for index, frame in frames(source, spec):
                    boxes.append(detect_frame(detector, frame))
                    if index % 500 == 0:
                        print(f"{source.stem} YOLO: {index}/{spec.frames}", flush=True)
                save_detections(cache_path, key, boxes)
                print(f"{source.stem}: {len(boxes)} YOLO sonucu önbelleğe yazıldı.", flush=True)
            else:
                print(f"{source.stem}: YOLO önbelleği kullanılıyor.", flush=True)
    finally:
        if detector is not None:
            import torch

            del detector
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
    return model_key


def file_stamp(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def export_if_needed(path, spec, inputs, render, *, cache_dir=CACHE):
    manifest = cache_dir / f"{path.stem}_video.json"
    key = {"schema": VIDEO_SCHEMA, "inputs": inputs}
    if path.is_file():
        stamp = file_stamp(path)
        if read_json(manifest) == {"key": key, "file": stamp}:
            print(f"{path.name}: doğrulanmış çıktı kullanılıyor.", flush=True)
            return stamp

    with TemporaryDirectory(prefix=f"{path.stem}-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        render(staged)
        actual, codec = probe(staged, decode=True)
        if actual != spec or codec != "h264":
            raise RuntimeError(f"{path.name}: beklenen H.264 {spec}, okunan {codec} {actual}.")
        stamp = file_stamp(staged)
        staged.replace(path)
        write_json(manifest, {"key": key, "file": stamp})
    print(f"{path.name}: {spec.frames} kare, {spec.width}x{spec.height}, {spec.fps} FPS", flush=True)
    return stamp


def for_method(boxes, method, confidence):
    """Canlı göndericiyle aynı: zayıf tespitler yalnız ByteTrack'e, çizim ayar eşiğiyle."""
    shown = [row for row in boxes if row[4] >= confidence]
    return (boxes if method == "bytetrack" else shown), shown


def render_panel(path, source, spec, detections, method, confidence):
    tracker = tracker_factory(method)
    with encoder(path, spec.width, spec.height, spec.fps) as stream:
        for index, frame in frames(source, spec):
            given, shown = for_method(detections[index - 1], method, confidence)
            overlay = tracker.step(frame, given)
            stream.write(annotate(frame, shown, overlay, method, index).tobytes())
            if index % 500 == 0:
                print(f"{path.stem}: {index}/{spec.frames}", flush=True)


def render_grid(path, panels, fps):
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for panel in panels:
        command += ["-threads", "1", "-i", str(panel)]
    normalize = ";".join(f"[{i}:v]setpts=PTS-STARTPTS[p{i}]" for i in range(4))
    stack = f"{normalize};[p0][p1][p2][p3]xstack=inputs=4:grid=2x2[v]"
    subprocess.run([
        *command, "-filter_complex_threads", "2", "-filter_complex", stack, "-map", "[v]",
        "-an", "-r", str(fps), "-c:v", "libx264", "-threads", "4", "-preset", "veryfast",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ], check=True)


def export_comparison(source, spec, source_hash, model_key):
    cache_path = CACHE / f"{source.stem}_detections.json"
    detections = load_detections(cache_path, spec, {**model_key, "source_sha256": source_hash})
    if detections is None:
        raise RuntimeError(f"{source.name}: doğrulanmış YOLO önbelleği bulunamadı.")
    detection_hash = digest(cache_path)
    panels, stamps = [], []
    for method in METHODS:
        panel = INDIVIDUAL / f"{source.stem}_{method}.mp4"
        stamps.append(export_if_needed(
            panel, spec, {
                "detections_sha256": detection_hash, "method": method,
                "new_track_confidence": NEW_TRACK_CONFIDENCE,
            },
            lambda staged: render_panel(staged, source, spec, detections, method,
                                        model_key["settings"]["confidence"]),
        ))
        panels.append(panel)
    grid_spec = VideoSpec(spec.width * 2, spec.height * 2, spec.fps, spec.frames)
    export_if_needed(
        OUTPUT / source.name, grid_spec, {"panels": stamps},
        lambda staged: render_grid(staged, panels, spec.fps),
    )


def render_airvuz(path, source, spec, get_detections, confidence):
    trackers = [tracker_factory(method) for method in METHODS]
    grid = np.zeros((PANEL_HEIGHT * 2, PANEL_WIDTH * 2, 3), dtype=np.uint8)
    scale = min(PANEL_WIDTH / spec.width, PANEL_HEIGHT / spec.height)
    width, height = max(1, round(spec.width * scale)), max(1, round(spec.height * scale))
    margin_x, margin_y = (PANEL_WIDTH - width) // 2, (PANEL_HEIGHT - height) // 2
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

    with encoder(path, grid.shape[1], grid.shape[0], spec.fps, exact_fps=True) as stream:
        for index, frame in frames(source, spec):
            boxes = get_detections(index, frame)
            for position, (method, tracker) in enumerate(zip(METHODS, trackers)):
                y = (position // 2) * PANEL_HEIGHT + margin_y
                x = (position % 2) * PANEL_WIDTH + margin_x
                given, shown = for_method(boxes, method, confidence)
                annotated = annotate(frame, shown, tracker.step(frame, given), method, index)
                grid[y:y + height, x:x + width] = cv2.resize(
                    annotated, (width, height), interpolation=interpolation,
                )
            stream.write(grid.tobytes())
            if index % 500 == 0:
                print(f"{source.stem}: {index}/{spec.frames} kare işlendi", flush=True)


def export_airvuz(sources, config):
    cache_dir = AIRVUZ_OUTPUT / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_key = detector_key(config)
    confidence = config["confidence"]
    detector = None

    def render(path, source, spec, key):
        nonlocal detector
        cache_path = cache_dir / f"{source.stem}_detections.json"
        cached = load_detections(cache_path, spec, key)
        if cached is not None:
            print(f"{source.stem}: YOLO önbelleği kullanılıyor.", flush=True)
            render_airvuz(path, source, spec, lambda index, frame: cached[index - 1], confidence)
            return

        if detector is None:
            detector = Detector(**config)
            print(f"YOLO: {detector.model_name} | cihaz={detector.device}", flush=True)
        detections = []

        def predict(index, frame):
            boxes = detect_frame(detector, frame)
            detections.append(boxes)
            return boxes

        render_airvuz(path, source, spec, predict, confidence)
        save_detections(cache_path, key, detections)

    for source, spec, source_hash in sources:
        key = {**model_key, "source_sha256": source_hash}
        grid_spec = VideoSpec(PANEL_WIDTH * 2, PANEL_HEIGHT * 2, spec.fps, spec.frames)
        export_if_needed(
            AIRVUZ_OUTPUT / source.name, grid_spec, {
                "detections": key, "methods": list(METHODS), "panel": [PANEL_WIDTH, PANEL_HEIGHT],
                "new_track_confidence": NEW_TRACK_CONFIDENCE, "fps": str(spec.fps),
            },
            lambda staged: render(staged, source, spec, key), cache_dir=cache_dir,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("uav2uav", "airvuz"), default="uav2uav")
    parser.add_argument("--video", action="append", metavar="AD", help="Kaynak adı; birden çok kez verilebilir.")
    args = parser.parse_args()
    airvuz = args.dataset == "airvuz"
    source_dir = (ROOT / "videolar" / "AirVuz" if airvuz else DESTINATION) / "ham"
    sources = sorted(path for path in source_dir.glob("*")
                     if path.is_file() and path.suffix.lower() == ".mp4")
    if not sources:
        parser.error(f"Ham video klasöründe MP4 bulunamadı: {source_dir}")
    if args.video:
        names = {Path(name).stem.casefold() for name in args.video}
        unknown = names - {path.stem.casefold() for path in sources}
        if unknown:
            parser.error(f"Bilinmeyen video: {', '.join(sorted(unknown))}")
        sources = [path for path in sources if path.stem.casefold() in names]
    try:
        cv2.setNumThreads(2)
        for method in ("kcf", "csrt"):
            tracker_factory(method)
        specs = []
        for source in sources:
            spec, _ = probe(source)
            if not airvuz and (spec.width % 2 or spec.height % 2):
                raise ValueError(f"{source.name}: H.264 yuv420p için çift panel boyutları gerekli.")
            specs.append((source, spec, digest(source)))
        print(f"{len(specs)} kaynak, {sum(spec.frames for _, spec, _ in specs)} kare", flush=True)
        config = load_config(DEFAULT_CONFIG)["detector"]
        if airvuz:
            export_airvuz(specs, config)
        else:
            for folder in (INDIVIDUAL, CACHE):
                folder.mkdir(parents=True, exist_ok=True)
            model_key = prepare_detections(specs, config)
            for source, spec, source_hash in specs:
                export_comparison(source, spec, source_hash, model_key)
        print(f"Tamamlandı: {AIRVUZ_OUTPUT if airvuz else OUTPUT}", flush=True)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, cv2.error) as exc:
        parser.exit(1, f"Karşılaştırma durdu: {exc}\n")


if __name__ == "__main__":
    main()
