"""Gerçek ArduPlane SITL ile Aşama 4 duman testi (elle çalıştırılır, birim testlerine dahil değil).

Önce: python scripts/start_sitl.py
Sonra: python tests/smoke_sitl.py [--saniye 30]

1. Bağlanır, gerekirse kalkar; GUIDED ve güvenli irtifayı doğrular.
2. Sürekli "SOL / ASAGI, şiddet 1" verir: yatış sola dönmeli, irtifa min değerin altına inmemeli.
3. "SAG / YUKARI" verir: yatış sağa dönmeli, burun kalkmalı.
4. "HEDEF YOK" verir: önce düz uçuş, sonra DO_REPOSITION ile nokta etrafında dönme.
"""

import argparse
import logging
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_detection.command import Command, Loiter  # noqa: E402
from uav_detection.config import load_config  # noqa: E402
from uav_detection.flight import MODE_GUIDED, FlightLink  # noqa: E402


DOWN_LEFT = {"tip": "yonlendirme", "yatay": "SOL", "dikey": "ASAGI", "siddet": 1.0, "ex": -1.0, "ey": -1.0}
UP_RIGHT = {"tip": "yonlendirme", "yatay": "SAG", "dikey": "YUKARI", "siddet": 0.7, "ex": 0.7, "ey": 0.7}
NO_TARGET = {"tip": "yonlendirme", "hedef": "YOK"}


def hold(link, guidance, seconds):
    """`seconds` boyunca yönlendirmeyi verir; gözlenen durumları döndürür."""
    samples = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        link.set_guidance(guidance)
        time.sleep(0.1)
        samples.append((link.snapshot(), link.last_action))
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saniye", type=float, default=30, help="Sürekli ASAGI süresi.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    flight = load_config()["ucus"]
    failures = []
    with FlightLink(flight) as link:
        link.connect()
        link.prepare()
        state = link.snapshot()
        if state.mode != MODE_GUIDED or state.alt_m < 0.9 * flight["guvenli_irtifa_m"]:
            failures.append(f"hazır değil: {state.mode_name} {state.alt_m:.0f} m")
        link.start()

        down = hold(link, DOWN_LEFT, args.saniye)
        lowest = min(s.alt_m for s, _ in down)
        late_roll = [s.roll_deg for s, _ in down[len(down) // 2:]]
        guards = sorted({a.guard for _, a in down if isinstance(a, Command) and a.guard})
        print(f"[ASAGI/SOL] en düşük irtifa {lowest:.1f} m (sınır {flight['min_irtifa_m']}) | "
              f"ortalama yatış {sum(late_roll) / len(late_roll):.1f}° | korumalar {guards}")
        if lowest < flight["min_irtifa_m"]:
            failures.append(f"irtifa sınırın altına indi: {lowest:.1f} m")
        if not max(late_roll) < -10:
            failures.append("sola yatış görülmedi")

        up = hold(link, UP_RIGHT, 10)
        late = up[len(up) // 2:]
        roll = sum(s.roll_deg for s, _ in late) / len(late)
        nav_roll = sum((s.nav_roll or 0) for s, _ in late) / len(late)
        print(f"[YUKARI/SAG] yatış {roll:.1f}° (nav_roll {nav_roll:.1f}°) | "
              f"irtifa {up[0][0].alt_m:.0f} → {up[-1][0].alt_m:.0f} m")
        if roll < 10:
            failures.append("sağa yatış görülmedi")

        lost = hold(link, NO_TARGET, 8)
        kinds = [type(a).__name__ if a is not None else "None" for _, a in lost]
        level = [s.roll_deg for s, a in lost if isinstance(a, Command) and a.reason == "DUZ"]
        print(f"[HEDEF YOK] eylemler: {' → '.join(dict.fromkeys(kinds))} | "
              f"düz uçuşun sonunda yatış {level[-1] if level else float('nan'):.1f}°")
        if "Loiter" not in kinds:
            failures.append("Loiter (DO_REPOSITION) görülmedi")
        print(f"Komut kaydı: {link.log_path}")
    if failures:
        print("BAŞARISIZ: " + "; ".join(failures))
        raise SystemExit(1)
    print("TAMAM")


if __name__ == "__main__":
    main()
