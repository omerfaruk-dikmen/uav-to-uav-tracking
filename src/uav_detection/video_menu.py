"""Ham MP4 arşivinden gönderici kaynağı seçer."""

import math
from pathlib import Path

import cv2

from .config import DEFAULT_CONFIG
from .source import _natural_key


VIDEO_ROOT = DEFAULT_CONFIG.parents[1] / "videolar"
VIDEO_DIRECTORY = VIDEO_ROOT / "AirVuz" / "ham"
UAV2UAV_DIRECTORY = VIDEO_ROOT / "UAV2UAV" / "canli-test"


def video_metadata(path: Path) -> tuple[float, float] | None:
    # Yalnız üst bilgiyi okuyoruz. Menü için videoyu kare kare çözmeye gerek yok.
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        return capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()


def choose_video(default: Path, directory: Path | None = None) -> Path | None:
    """Kullanıcının seçtiği kaynağı, çıkış isteğinde ise None döndürür."""
    directories = (VIDEO_DIRECTORY, UAV2UAV_DIRECTORY) if directory is None else (directory,)
    choices = []
    for folder in directories:
        if not folder.is_dir():
            continue
        paths = sorted(
            (path for path in folder.iterdir()
             if path.is_file() and path.suffix.lower() == ".mp4"),
            key=_natural_key,
        )
        print(f"\n{folder.parent.name} — Video seç")
        for path in paths:
            try:
                metadata = video_metadata(path)
            except cv2.error:
                metadata = None
            if metadata is None:
                print(f"    {path.name} açılamadı, atlandı.")
                continue
            count, fps = metadata
            fps_known = math.isfinite(fps) and fps > 0
            duration = "—"
            if fps_known and math.isfinite(count) and count > 0:
                minutes, seconds = divmod(round(count / fps), 60)
                duration = f"{minutes:02}:{seconds:02}"
            fps_label = f"{fps:.3g} FPS" if fps_known else "— FPS"
            choices.append(path)
            default_label = "  [varsayılan]" if path.resolve() == default else ""
            print(f"{len(choices):2}. {path.name:<24} {duration:>5}   {fps_label}{default_label}")

    if not choices:
        print(f"Seçilebilir MP4 bulunamadı. Varsayılan kaynak: {default.name}")
        return default

    while True:
        try:
            entry = input(f"Numara seç | Enter: {default.stem} | Q: çık > ").strip()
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
        if 1 <= index <= len(choices):
            return choices[index - 1]
        print(f"1 ile {len(choices)} arasında bir numara gir.")
