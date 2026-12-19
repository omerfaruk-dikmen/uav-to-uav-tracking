"""İki sürecin aynı ayarları ve dosya yolu kurallarını kullanmasını sağlar."""

from pathlib import Path
import tomllib


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.toml"
MISSION_PLANNER_SITL = Path.home() / "Documents" / "Mission Planner" / "sitl" / "ArduPlane.exe"
FLIGHT_DEFAULTS = {
    "baglanti": "tcp:127.0.0.1:5763", "guvenli_irtifa_m": 100, "min_irtifa_m": 60,
    "irtifa_tamponu_m": 15, "max_irtifa_m": 160, "max_yatis_deg": 30,
    "max_yunuslama_yukari_deg": 12, "max_yunuslama_asagi_deg": 8,
    "yatis_hizi_deg_s": 45, "yunuslama_hizi_deg_s": 20, "komut_hz": 10, "duz_ucus_s": 2.0,
    "inis_yaklasma_m": 600, "inis_yaklasma_irtifa_m": 30, "inis_yon_deg": 353,
    "inis_zaman_asimi_s": 300,
}
SITL_DEFAULTS = {"exe": "", "model": "plane", "home": "-35.363261,149.165230,584,353",
                 "calisma_klasoru": "../outputs/sitl"}


def _flight_config(config: dict, path: Path):
    """[ucus] ve [sitl] (Aşama 4) ayarlarını varsayılanlarla tamamlar ve doğrular."""
    flight = config.setdefault("ucus", {})
    for key, default in FLIGHT_DEFAULTS.items():
        value = flight.setdefault(key, default)
        if key == "baglanti":
            if not isinstance(value, str) or not value:
                raise ValueError("ucus.baglanti bir MAVLink adresi olmalı (ör. tcp:127.0.0.1:5763).")
        elif type(value) not in (int, float) or value < 0:
            raise ValueError(f"ucus.{key} sıfır veya pozitif bir sayı olmalı.")
    if not 0 < flight["min_irtifa_m"] < flight["guvenli_irtifa_m"] < flight["max_irtifa_m"]:
        raise ValueError("ucus: 0 < min_irtifa_m < guvenli_irtifa_m < max_irtifa_m olmalı.")
    if flight["min_irtifa_m"] + flight["irtifa_tamponu_m"] > flight["guvenli_irtifa_m"]:
        raise ValueError("ucus: min_irtifa_m + irtifa_tamponu_m, guvenli_irtifa_m'yi geçmemeli.")
    for key, limit in (("max_yatis_deg", 60), ("max_yunuslama_yukari_deg", 20),
                       ("max_yunuslama_asagi_deg", 15)):
        if not 0 < flight[key] <= limit:
            raise ValueError(f"ucus.{key} 0 ile {limit} derece arasında olmalı.")
    if not 1 <= flight["komut_hz"] <= 50:
        raise ValueError("ucus.komut_hz 1 ile 50 arasında olmalı.")
    if flight["yatis_hizi_deg_s"] <= 0 or flight["yunuslama_hizi_deg_s"] <= 0:
        raise ValueError("ucus: komut değişim hızları pozitif olmalı.")
    if flight["inis_yaklasma_m"] <= 0 or flight["inis_zaman_asimi_s"] <= 0:
        raise ValueError("ucus: inis_yaklasma_m ve inis_zaman_asimi_s pozitif olmalı.")
    if not 0 < flight["inis_yaklasma_irtifa_m"] < flight["guvenli_irtifa_m"]:
        raise ValueError("ucus: 0 < inis_yaklasma_irtifa_m < guvenli_irtifa_m olmalı.")
    if not 0 <= flight["inis_yon_deg"] < 360:
        raise ValueError("ucus.inis_yon_deg 0 ile 360 arasında olmalı.")
    sitl = config.setdefault("sitl", {})
    for key, default in SITL_DEFAULTS.items():
        if not isinstance(sitl.setdefault(key, default), str):
            raise ValueError(f"sitl.{key} metin olmalı.")
    sitl["exe"] = (path.parent / sitl["exe"]).resolve() if sitl["exe"] else MISSION_PLANNER_SITL
    sitl["calisma_klasoru"] = (path.parent / sitl["calisma_klasoru"]).resolve()
# Ağır tracker modülünü yer istasyonuna yüklememek için adlar burada da tutulur.
TRACKER_METHODS = ("none", "kcf", "csrt", "lucas_kanade", "bytetrack")
VIEW_MODES = ("sade", "debug")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """TOML ayarlarını okur; göreli kaynak/model yollarını TOML'a göre çözer."""
    path = Path(path).resolve()
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    for section, key in (("source", "path"), ("detector", "model")):
        candidate = Path(config[section][key])
        config[section][key] = (path.parent / candidate).resolve()
    if config["source"]["fps"] <= 0:
        raise ValueError("Kaynak FPS değeri pozitif olmalı.")
    if not isinstance(config["source"]["loop"], bool):
        raise ValueError("source.loop true veya false olmalı.")
    # Eski TOML dosyalarında [tracker] yok; bu durumda yalnız YOLO çalışır.
    method = config.setdefault("tracker", {}).setdefault("method", "none")
    if method not in TRACKER_METHODS:
        raise ValueError(f"tracker.method şunlardan biri olmalı: {', '.join(TRACKER_METHODS)}")
    aircraft = config.setdefault("ucak", {})
    aircraft.setdefault("gorunum", "sade")
    aircraft.setdefault("tracker_onay_ms", 1000)
    if aircraft["gorunum"] not in VIEW_MODES:
        raise ValueError(f"ucak.gorunum şunlardan biri olmalı: {', '.join(VIEW_MODES)}")
    if type(aircraft["tracker_onay_ms"]) is not int or aircraft["tracker_onay_ms"] < 0:
        raise ValueError("ucak.tracker_onay_ms sıfır veya pozitif bir tam sayı olmalı.")
    hit = config.setdefault("vurus_alani", {})
    for key, default in (("yatay", 0.25), ("dikey", 0.10), ("min_boyut", 0.05)):
        value = hit.setdefault(key, default)
        if type(value) not in (int, float) or not 0 <= value < 0.5:
            raise ValueError(f"vurus_alani.{key} 0 ile 0.5 arasında bir oran olmalı.")
    lock = config.setdefault("kilit", {})
    for key, default in (("sure_ms", 4000), ("tolerans_ms", 200),
                         ("baglanti_zaman_asimi_ms", 1000), ("min_kayit_ms", 500)):
        value = lock.setdefault(key, default)
        if type(value) is not int or value < 0:
            raise ValueError(f"kilit.{key} sıfır veya pozitif bir tam sayı olmalı (ms).")
    if lock["sure_ms"] <= 0 or lock["baglanti_zaman_asimi_ms"] <= 0:
        raise ValueError("kilit.sure_ms ve kilit.baglanti_zaman_asimi_ms pozitif olmalı.")
    steering = config.setdefault("yonlendirme", {})
    for key, default in (("olu_bolge", 0.05), ("cikis_esigi", 0.08), ("hiz_hz", 10)):
        value = steering.setdefault(key, default)
        if type(value) not in (int, float):
            raise ValueError(f"yonlendirme.{key} sayı olmalı.")
    if not 0 <= steering["olu_bolge"] <= steering["cikis_esigi"] < 1:
        raise ValueError("yonlendirme: 0 <= olu_bolge <= cikis_esigi < 1 olmalı.")
    if not 0 < steering["hiz_hz"] <= 60:
        raise ValueError("yonlendirme.hiz_hz 0 ile 60 arasında olmalı.")
    _flight_config(config, path)
    detector, network = config["detector"], config["network"]
    if not 0 <= detector["confidence"] <= 1 or detector["image_size"] <= 0:
        raise ValueError("Güven eşiği 0–1 arasında, görüntü boyutu pozitif olmalı.")
    if not 1 <= network["port"] <= 65535:
        raise ValueError("TCP portu 1–65535 arasında olmalı.")
    # network.fps_port eski sürümlerden kalabilir; FPS artık göndericide seçildiği için yok sayılır.
    if "komut_port" in network:
        command_port = network["komut_port"]
        if type(command_port) is not int or not 1 <= command_port <= 65535 or command_port == network["port"]:
            raise ValueError("network.komut_port, görüntü portundan farklı bir TCP portu olmalı.")
    if not 1 <= network["jpeg_quality"] <= 100:
        raise ValueError("JPEG kalitesi 1–100 arasında olmalı.")
    if not 0 < network["max_frame_bytes"] <= 16 * 1024 * 1024:
        raise ValueError("Kare boyutu sınırı 1 bayt–16 MiB arasında olmalı.")
    if network["retry_seconds"] <= 0 or network["timeout_seconds"] <= 0:
        raise ValueError("Ağ bekleme süreleri pozitif olmalı.")
    return config
