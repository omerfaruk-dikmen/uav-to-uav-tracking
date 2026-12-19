"""`--kaydet` / `--compare` kayıtlarından tracker karşılaştırma raporu üretir.

Örnek:
    python scripts/kayit_karsilastir.py --video daglar
    python scripts/kayit_karsilastir.py outputs/kayitlar/daglar_15fps_20261108-150659
    python scripts/kayit_karsilastir.py <oturum1>/csrt_150710 <oturum2>/kcf_160102 ...

Her çalıştırma ayrı bir `outputs/kayitlar/<video>_<fps>fps_<tarih-saat>/` oturum klasörü açar. `--video` en
yeni oturumu, oturum klasörü yolu o oturumu kullanır; rapor o oturum klasörüne yazılır. Farklı
oturumlardan kayıt klasörleri verilirse yeni bir `<video>_birlesik_<tarih-saat>/` klasörü açılır
(sunum_tablo.png, sunum_zaman.png, sunum_denge.png, sunum_tablo.md, karsilastirma_<video>.md/.csv,
adaylar_<video>.csv). Aday listesinde `yanlis_mi` sütununa E/H yazıp betiği yeniden çalıştırınca
doğrulanmış yanlış kilitlenme sayısı tablolara girer. Ayrıntı: src/uav_detection/report.py, evaluation.py.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uav_detection.recording import RECORD_DIRECTORY  # noqa: E402
from uav_detection.report import build_report, find_runs, runs_in  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kayitlar", nargs="*", type=Path, help="Oturum veya kayıt klasörleri.")
    parser.add_argument("--video", help="Bu videonun en yeni oturumundaki kayıtları kullan (ör. daglar).")
    parser.add_argument("--kok", type=Path, default=RECORD_DIRECTORY, help="Kayıt kök klasörü.")
    args = parser.parse_args()
    folders = [run for path in args.kayitlar for run in runs_in(path)]
    if args.video:
        folders += find_runs(args.kok, args.video)
    if not folders:
        parser.error("Kayıt bulunamadı; klasör ver veya --video ile video adı yaz.")
    try:
        build_report(folders)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Rapor üretilemedi: {exc}\n")


if __name__ == "__main__":
    main()
