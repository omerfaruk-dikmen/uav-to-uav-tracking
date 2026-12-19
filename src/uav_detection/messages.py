"""Uçak ile yer arasındaki JSON mesajlarının biçimi ve doğrulaması.

Uçak → yer, her işlenen kare için bir "kare" mesajı:

    {"tip": "kare", "kare_no": 412, "gecis": 1, "zaman_ms": 13733,
     "goruntu": {"w": 960, "h": 540},
     "hedef": {"tip": "hedef", "x": 512, "y": 300, "w": 80, "h": 40,
               "guven": 0.87, "kaynak": "yolo", "iz_id": null},
     "tespitler": [{"tip": "tespit", "x": 512, "y": 300, "w": 80, "h": 40, "guven": 0.87}],
     "takip": {"yontem": "csrt", "durum": "TRACKING"}}

`zaman_ms` karenin kaynak (video) zamanıdır, duvar saati değildir. İşleme gerçek
zamandan yavaş olsa da süreler sahnedeki süreyi ölçer. Ayrıntı: ASAMA3_UCAK_YAZILIMI.md.

Yer → uçak, ödevdeki yönlendirme mesajı (10 Hz); hedef yoksa ikinci biçim:

    {"tip": "yonlendirme", "yatay": "SAG", "dikey": "YUKARI", "siddet": 0.4,
     "ex": 0.36, "ey": 0.18}
    {"tip": "yonlendirme", "hedef": "YOK"}

`ex`, `ey` (Aşama 4, isteğe bağlı): eksen başına sapma, görüntünün yarısına oran (-1…+1);
ex sağa, ey yukarı pozitif. Uçak bunlarla yatış ve yunuslama komutunun büyüklüğünü hesaplar.
"""

import json
import math

from .geometry import Rect, center_box


TARGET_SOURCES = ("yolo", "tracker")
HORIZONTAL = ("SAG", "SOL", "ORTA")
VERTICAL = ("YUKARI", "ASAGI", "ORTA")
MAX_GUIDANCE_BYTES = 1024


def detection(rect: Rect, confidence: float) -> dict:
    """Ödevdeki tespit mesajı; güven 3 haneye yuvarlanır."""
    return {"tip": "tespit", **center_box(rect), "guven": round(float(confidence), 3)}


def target(rect: Rect, source: str, confidence: float | None, track_id: int | None) -> dict:
    """Uçağın seçtiği güvenilir nihai hedef."""
    if source not in TARGET_SOURCES:
        raise ValueError(f"Bilinmeyen hedef kaynağı: {source!r}")
    return {
        "tip": "hedef", **center_box(rect),
        "guven": None if confidence is None else round(float(confidence), 3),
        "kaynak": source, "iz_id": track_id,
    }


def frame_message(frame_no: int, pass_no: int, time_ms: int, width: int, height: int,
                  final_target: dict | None, detections: list[dict],
                  method: str, state: str) -> dict:
    return {
        "tip": "kare", "kare_no": frame_no, "gecis": pass_no, "zaman_ms": time_ms,
        "goruntu": {"w": width, "h": height},
        "hedef": final_target, "tespitler": detections,
        "takip": {"yontem": method, "durum": state},
    }


def _int_at_least(value, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _box_fields(item: dict) -> bool:
    return (_int_at_least(item.get("x"), 0) and _int_at_least(item.get("y"), 0)
            and _int_at_least(item.get("w"), 1) and _int_at_least(item.get("h"), 1))


def _ratio(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _signed_ratio(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and -1 <= value <= 1


def valid_detection(item) -> bool:
    return isinstance(item, dict) and item.get("tip") == "tespit" and _box_fields(item) \
        and _ratio(item.get("guven"))


def valid_target(item) -> bool:
    if item is None:
        return True
    return (isinstance(item, dict) and item.get("tip") == "hedef" and _box_fields(item)
            and item.get("kaynak") in TARGET_SOURCES
            and (item.get("guven") is None or _ratio(item.get("guven")))
            and (item.get("iz_id") is None or _int_at_least(item.get("iz_id"), 0)))


def valid_frame_message(message) -> bool:
    if not isinstance(message, dict) or message.get("tip") != "kare":
        return False
    size, tracking = message.get("goruntu"), message.get("takip")
    detections = message.get("tespitler")
    return (_int_at_least(message.get("kare_no"), 0) and _int_at_least(message.get("gecis"), 1)
            and _int_at_least(message.get("zaman_ms"), 0)
            and isinstance(size, dict) and _int_at_least(size.get("w"), 1)
            and _int_at_least(size.get("h"), 1)
            and "hedef" in message and valid_target(message["hedef"])
            and isinstance(detections, list) and all(map(valid_detection, detections))
            and isinstance(tracking, dict) and isinstance(tracking.get("yontem"), str)
            and isinstance(tracking.get("durum"), str))


def parse_guidance(data: bytes) -> dict | None:
    """Yer yazılımından gelen yönlendirme mesajını çözer; geçersizse None."""
    if not 0 < len(data) <= MAX_GUIDANCE_BYTES:
        return None
    try:
        message = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    if isinstance(message, dict) and message.get("tip") == "yonlendirme"             and message.get("hedef") == "YOK":
        return message
    if (not isinstance(message, dict) or message.get("tip") != "yonlendirme"
            or message.get("yatay") not in HORIZONTAL or message.get("dikey") not in VERTICAL
            or not _ratio(message.get("siddet"))):
        return None
    # Aşama 4 alanları isteğe bağlı; eski biçimli mesaj da geçerli kalır.
    if any(key in message and not _signed_ratio(message[key]) for key in ("ex", "ey")):
        return None
    return message
