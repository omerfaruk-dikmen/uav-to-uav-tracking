"""MP4 veya sıralı JPG görüntülerini, kaynak dosyalara yazmadan okur."""

from pathlib import Path
import math
import re

import cv2
import numpy as np


def _natural_key(path: Path) -> list:
    # 1.jpg, 2.jpg, 10.jpg sırası; sıfırla doldurulmuş adları da destekler.
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


class FrameSource:
    """Bir kaynak geçişi boyunca video tutamacının sahibidir; with ile kapanır."""

    def __init__(self, path: str | Path, fallback_fps: float = 30):
        self.path = Path(path).resolve()
        self.fps = fallback_fps
        self.capture = None
        self.files = []
        if not math.isfinite(fallback_fps) or fallback_fps <= 0:
            raise ValueError("Kaynak FPS değeri pozitif ve sonlu olmalı.")
        if self.path.is_dir():
            self.files = sorted(
                (p for p in self.path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}),
                key=_natural_key,
            )
            if not self.files:
                raise ValueError(f"Klasörde JPG bulunamadı: {self.path}")
        elif self.path.is_file() and self.path.suffix.lower() == ".mp4":
            self.capture = cv2.VideoCapture(str(self.path))
            if not self.capture.isOpened():
                self.close()
                raise ValueError(f"Video açılamadı: {self.path}")
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            if math.isfinite(fps) and fps > 0:
                self.fps = fps
        else:
            raise FileNotFoundError(f"JPG klasörü veya MP4 bulunamadı: {self.path}")

    def __iter__(self):
        return self.sampled_frames(self.fps)

    def sampled_frames(self, target_fps: float):
        """Kaynak zamanında eşit aralıklara en yakın kareleri seçer."""
        stride = self.fps / min(self.fps, target_fps)
        index = 0
        next_index = 0
        if self.capture is not None:
            frame_index = 0
            while self.capture.grab():
                if frame_index == next_index:
                    ok, frame = self.capture.retrieve()
                    if not ok:
                        break
                    yield frame
                    index += 1
                    next_index = round(index * stride)
                frame_index += 1
            if index == 0:
                raise ValueError(f"Videoda okunabilir kare yok: {self.path}")
        else:
            while next_index < len(self.files):
                path = self.files[next_index]
                # imread yerine fromfile + imdecode Windows Türkçe yollarını destekler.
                frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"JPG okunamadı: {path}")
                yield frame
                index += 1
                next_index = round(index * stride)

    def close(self):
        if self.capture is not None:
            self.capture.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
