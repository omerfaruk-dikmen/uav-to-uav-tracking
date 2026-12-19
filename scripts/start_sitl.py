"""Aşama 4: ArduPlane SITL'i (uçuş kontrol kartı yerine) başlatır. Ayrı terminalde açık kalır.

    python scripts/start_sitl.py            # [sitl] ayarlarıyla
    python scripts/start_sitl.py --wipe     # parametreleri sıfırla (eeprom.bin silinir)

Portlar:
    5760 SERIAL0  boş bırakılır; bu bağlantı kapanınca SITL kendini kapatıyor.
    5762 SERIAL1  Mission Planner (TCP, 127.0.0.1, 5762)
    5763 SERIAL2  uçak yazılımı: python -m uav_detection.sender --sitl
`--serial0 tcp:0` ile SITL kimsenin bağlanmasını beklemeden başlar; bağlanma sırası önemsizdir.
"""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_detection.config import DEFAULT_CONFIG, load_config  # noqa: E402


def command(sitl: dict, wipe: bool = False) -> list[str]:
    exe = Path(sitl["exe"])
    if not exe.is_file():
        raise SystemExit(
            f"{exe} bulunamadı. Mission Planner → SIMULATION sekmesinden bir kez 'Plane' seçip "
            "indirin (sonra o simülasyonu kapatın) veya config'de [sitl] exe yolunu verin.")
    defaults = exe.parent / "models" / f"{sitl['model']}.parm"
    args = [str(exe), "--model", sitl["model"], "--home", sitl["home"], "-I0", "--serial0", "tcp:0"]
    if defaults.is_file():
        args += ["--defaults", str(defaults)]
    if wipe:
        args.append("--wipe")
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--wipe", action="store_true", help="Kayıtlı parametreleri sil, varsayılanla başla.")
    args = parser.parse_args()
    sitl = load_config(args.config)["sitl"]
    workdir = Path(sitl["calisma_klasoru"])
    workdir.mkdir(parents=True, exist_ok=True)
    cmd = command(sitl, args.wipe)
    print("SITL başlatılıyor:", subprocess.list2cmdline(cmd))
    print(f"Çalışma klasörü: {workdir}")
    print("Mission Planner: TCP → 127.0.0.1 → 5762 | Uçak yazılımı: python -m uav_detection.sender --sitl")
    print("Durdurmak için Ctrl+C.")
    process = subprocess.Popen(cmd, cwd=workdir)
    try:
        raise SystemExit(process.wait())
    except KeyboardInterrupt:
        process.terminate()
        process.wait(5)
        print("SITL durduruldu.")


if __name__ == "__main__":
    main()
