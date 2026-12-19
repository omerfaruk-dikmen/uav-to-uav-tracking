"""İsteğe bağlı gerçek YOLO testi: üç gönderici oturumu, tek alıcı süreci.

S040 MP4 ve JPG hız karşılaştırması ve S006 MP4 yeniden bağlantı testi.
Model eğitmez/veriye yazmaz.
"""

import os
from pathlib import Path
import re
import socket
from tempfile import NamedTemporaryFile
import subprocess
import sys
import time

from uav_detection.config import DEFAULT_CONFIG, load_config
from uav_detection.source import FrameSource


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs" / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    config = load_config()
    # Bu kontrol UAV2UAV dizileriyle yazıldı; varsayılan AirVuz kaynağından bağımsız tutulur.
    first_source = root / "videolar" / "UAV2UAV" / "ham" / "S040.mp4"
    second_source = first_source.with_name("S006.mp4")
    jpg_source = root.parent / "computer-vision" / "dataset" / "img-UAV-2-UAV" / "S040"
    with FrameSource(first_source) as source:
        first_count = sum(1 for _ in source) + 1
    with FrameSource(second_source) as source:
        second_count = sum(1 for _ in source)
    runs = (
        ("S040-MP4", first_count, ["--source", str(first_source), "--max-frames", str(first_count)]),
        ("S006-MP4", second_count, ["--source", str(second_source), "--no-loop"]),
        ("S040-JPG", first_count, ["--source", str(jpg_source), "--max-frames", str(first_count)]),
    )
    expected = sum(count for _, count, _ in runs)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONUTF8="1")
    # Demo portunu ve terminali paylaşmadan gerçek TCP aktarımını test et.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    with NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".toml",
                            dir=DEFAULT_CONFIG.parent, delete=False) as temporary:
        config_path = Path(temporary.name)
        config_text = DEFAULT_CONFIG.read_text(encoding="utf-8")
        temporary.write(re.sub(r"(?m)^port = .*", f"port = {port}", config_text))
    receiver = None
    try:
        with (output / "receiver.log").open("w", encoding="utf-8") as log:
            receiver = subprocess.Popen(
                [sys.executable, "-m", "uav_detection.ground_station", "--config", str(config_path), "--headless", "--max-frames", str(expected)],
                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 30
            while "Dinleniyor" not in (output / "receiver.log").read_text(encoding="utf-8"):
                if receiver.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Alıcı zamanında başlayamadı; receiver.log dosyasına bakın.")
                time.sleep(0.1)
            for name, _, arguments in runs:
                result = subprocess.run(
                    [sys.executable, "-m", "uav_detection.sender", "--config", str(config_path), *arguments], cwd=root, env=env,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", timeout=240,
                )
                (output / f"{name}.log").write_text(result.stdout, encoding="utf-8")
                if result.returncode:
                    raise RuntimeError(f"{name} göndericisi başarısız:\n{result.stdout}")
                print(f"{name}: " + "\n".join(
                    line for line in result.stdout.splitlines()
                    if "Toplam gönderilen" in line or "işleme/aktarım" in line), flush=True)
            if receiver.wait(timeout=15) != 0:
                raise RuntimeError("Alıcı başarısız oldu.")
        text = (output / "receiver.log").read_text(encoding="utf-8")
        if f"toplam alınan={expected}" not in text or "Alınan ilk JSON kare mesajı" not in text:
            raise AssertionError(f"Kare/JSON tespit kontrolü başarısız:\n{text}")
        totals = []
        for name, count, _ in runs:
            text = (output / f"{name}.log").read_text(encoding="utf-8")
            if f"Toplam gönderilen={count} " not in text:
                raise AssertionError(f"{name} gönderim sayısı beklenenle eşleşmedi.")
            if name.startswith("S040") and "Kaynak başa sarılıyor" not in text:
                raise AssertionError("S040 başa sarma davranışı doğrulanamadı.")
            totals.extend(re.findall(r"oturum ortalaması=([\d.]+)", text))
        print(f"OK: {len(runs)} oturumdan {expected} gerçek YOLO karesi ve JSON tespiti alındı. FPS: {totals}")
        print(f"Loglar: {output}")
    finally:
        if receiver is not None and receiver.poll() is None:
            receiver.terminate()
            receiver.wait(timeout=10)
        config_path.unlink()


if __name__ == "__main__":
    main()
