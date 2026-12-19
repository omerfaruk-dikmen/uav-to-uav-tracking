"""Seçili UAV2UAV dizilerini ham ve tespitli H.264 MP4 olarak hazırlar."""

from pathlib import Path
from tempfile import TemporaryDirectory

from uav_detection.config import load_config
from uav_detection.detector import Detector
# encoder, compare_trackers.py tarafından da buradan içe aktarılır.
from uav_detection.recording import encoder
from uav_detection.source import FrameSource


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "videolar" / "UAV2UAV"
SEQUENCES = ("S002", "S004", "S006", "S008", "S009", "S013", "S014", "S017", "S021", "S022", "S023", "S036", "S040")
FPS = 30


def verify(path, count, fps=FPS):
    with FrameSource(path) as video:
        actual = sum(1 for _ in video)
        if actual != count or abs(video.fps - fps) > 0.01:
            raise RuntimeError(f"{path.name}: beklenen {count} kare / {fps} FPS, okunan {actual} / {video.fps}")


def export_pair(source_path, name, detector):
    raw_path = DESTINATION / "ham" / f"{name}.mp4"
    detected_path = DESTINATION / "tespitli" / "yolo26s" / f"{name}_yolo26s.mp4"
    with FrameSource(source_path) as source:
        expected = len(source.files)
        if raw_path.exists() and detected_path.exists():
            verify(raw_path, expected)
            verify(detected_path, expected)
            print(f"{name}: mevcut iki video doğrulandı ({expected} kare)", flush=True)
            return
        frames = iter(source)
        first = next(frames)
        height, width = first.shape[:2]
        with TemporaryDirectory(prefix=f"{name}-", dir=DESTINATION) as temporary:
            raw_temp = Path(temporary) / raw_path.name
            detected_temp = Path(temporary) / detected_path.name
            from itertools import chain
            with encoder(raw_temp, width, height) as raw, encoder(detected_temp, width, height) as detected:
                for index, frame in enumerate(chain((first,), frames), start=1):
                    if frame.shape != first.shape:
                        raise ValueError(f"{name}: {index}. karenin boyutu farklı.")
                    annotated, _, _ = detector.detect(frame)
                    raw.write(frame.tobytes())
                    detected.write(annotated.tobytes())
                    if index % 100 == 0:
                        print(f"{name}: {index}/{expected} kare", flush=True)
            verify(raw_temp, expected)
            verify(detected_temp, expected)
            raw_temp.replace(raw_path)
            detected_temp.replace(detected_path)
            print(f"{name}: ham ve tespitli doğrulandı ({expected} kare, {FPS} FPS)", flush=True)


def main():
    config = load_config(ROOT / "config" / "default.toml")
    dataset = ROOT.parent / "computer-vision" / "dataset" / "img-UAV-2-UAV"
    for folder in ("ham", "tespitli/yolo26s"):
        (DESTINATION / folder).mkdir(parents=True, exist_ok=True)
    detector = Detector(**config["detector"])
    print(f"YOLO cihazı: {detector.device}", flush=True)
    for name in SEQUENCES:
        export_pair(dataset / name, name, detector)


if __name__ == "__main__":
    main()
