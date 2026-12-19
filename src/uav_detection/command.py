"""Aşama 4: yer yönlendirmesini yatış/yunuslama komutuna çevirir. Saf mantık, MAVLink yok.

    roll  = yön(yatay) × |ex| × max_yatis        SAG → sağ kanat aşağı (+)
    pitch = yön(dikey) × |ey| × max_yunuslama    YUKARI → burun yukarı (+)

Yön ve ölü bölge kararı yerin `yatay`/`dikey` alanından gelir (ORTA → o eksende 0),
büyüklük `ex`/`ey`'den. Eski biçimli mesajda (ex/ey yok) büyüklük `siddet` olur.

Sırayla uygulanan sınırlar:
    1. açı sınırı        yatış ±max_yatis, yunuslama +yukari / −asagi
    2. değişim hızı      °/s; histerezis basamaklarında komut sıçramaz
    3. irtifa koruması   min+tampon altında burun aşağı yok; min altında kurtarma
                         (burun +10°, yatış ±10°, min+tampon'a çıkana kadar);
                         max üstünde burun yukarı yok. Güvenlik olduğu için hız sınırını
                         beklemeden uygulanır.

Hedef yok (HEDEF YOK veya yerden taze mesaj yok):
    ilk duz_ucus_s → roll 0, pitch 0 (düz uçuş), sonra bir kez Loiter() → nokta etrafında dönme.
Telemetri eski veya mod GUIDED değilse hiçbir şey gönderilmez (None): ArduPlane zorlanmış
açı komutunu 3 sn sonra bırakıp kendi GUIDED dönüşüne geçer.
"""

from dataclasses import dataclass
import math


TELEMETRY_STALE_S = 1.0
RECOVERY_PITCH_DEG = 10.0
RECOVERY_ROLL_DEG = 10.0
MAX_STEP_S = 0.5  # Uzun bir boşluktan sonra hız sınırı tek adımda büyük sıçrama yapmasın.


@dataclass(frozen=True)
class Telemetry:
    """Uçuş kontrol kartından gelen son durum. `time` alındığı an (monotonic sn)."""
    time: float
    alt_m: float
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    guided: bool = True


@dataclass(frozen=True)
class Command:
    """SET_ATTITUDE_TARGET olarak gönderilecek açı komutu."""
    roll_deg: float
    pitch_deg: float
    reason: str  # HEDEF, DUZ
    guard: str = ""  # Etkin irtifa koruması: TAMPON, KURTARMA, TAVAN


@dataclass(frozen=True)
class Loiter:
    """Tutum komutunu bırak, o anki konumda güvenli irtifada nokta etrafında dön."""
    reason: str = "HEDEF YOK"


def euler_to_quaternion(roll_deg: float, pitch_deg: float, yaw_deg: float = 0.0) -> list[float]:
    """MAVLink sırası [w, x, y, z]; ZYX (yaw-pitch-roll) dönüşü."""
    r, p, y = (math.radians(value) / 2 for value in (roll_deg, pitch_deg, yaw_deg))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def _axis(guidance: dict, direction_key: str, error_key: str, positive: str) -> float:
    direction = guidance[direction_key]
    if direction == "ORTA":
        return 0.0
    magnitude = abs(guidance[error_key]) if error_key in guidance else guidance["siddet"]
    return magnitude if direction == positive else -magnitude


def has_target(guidance: dict | None) -> bool:
    return guidance is not None and guidance.get("hedef") != "YOK" and "yatay" in guidance


def _step(current: float, desired: float, rate: float, dt: float) -> float:
    limit = rate * dt
    return current + max(-limit, min(limit, desired - current))


class AttitudeCommander:
    def __init__(self, flight: dict):
        self.cfg = flight
        self.last: tuple[float, float] | None = None  # Son gönderilen (roll, pitch)
        self.last_time: float | None = None
        self.lost_since: float | None = None
        # Kalkıştan sonra uçak zaten GUIDED'da bir nokta etrafında dönüyor.
        self.loitering = True
        self.recovering = False

    def desired(self, guidance: dict) -> tuple[float, float]:
        """Sınırlanmış hedef açılar (hız sınırı ve irtifa koruması öncesi)."""
        cfg = self.cfg
        x = _axis(guidance, "yatay", "ex", "SAG")
        y = _axis(guidance, "dikey", "ey", "YUKARI")
        roll = max(-1.0, min(1.0, x)) * cfg["max_yatis_deg"]
        pitch = max(-1.0, min(1.0, y)) * (cfg["max_yunuslama_yukari_deg"] if y > 0
                                          else cfg["max_yunuslama_asagi_deg"])
        return roll, pitch

    def _guard(self, roll: float, pitch: float, alt: float) -> tuple[float, float, str]:
        cfg = self.cfg
        floor = cfg["min_irtifa_m"]
        buffer_top = floor + cfg["irtifa_tamponu_m"]
        # Histerezis: kurtarma min altında başlar, min + tampona çıkınca biter.
        if alt < floor:
            self.recovering = True
        elif alt >= buffer_top:
            self.recovering = False
        if self.recovering:
            return (max(-RECOVERY_ROLL_DEG, min(RECOVERY_ROLL_DEG, roll)),
                    max(pitch, RECOVERY_PITCH_DEG), "KURTARMA")
        if alt < buffer_top and pitch < 0:
            return roll, 0.0, "TAMPON"
        if alt > cfg["max_irtifa_m"] and pitch > 0:
            return roll, 0.0, "TAVAN"
        return roll, pitch, ""

    def _release(self):
        """Komut gönderimi durdu; sonraki komut uçağın gerçek açısından başlar."""
        self.last = self.last_time = None

    def update(self, guidance: dict | None, telemetry: Telemetry | None,
               now: float) -> Command | Loiter | None:
        if telemetry is None or now - telemetry.time > TELEMETRY_STALE_S or not telemetry.guided:
            self._release()
            return None
        if has_target(guidance):
            self.lost_since = None
            self.loitering = False
            roll, pitch = self.desired(guidance)
            reason = "HEDEF"
        else:
            if self.loitering:
                return None
            if self.lost_since is None:
                self.lost_since = now
            if now - self.lost_since >= self.cfg["duz_ucus_s"]:
                self.loitering = True
                self._release()
                return Loiter()
            roll, pitch, reason = 0.0, 0.0, "DUZ"
        start_roll, start_pitch = self.last or (telemetry.roll_deg, telemetry.pitch_deg)
        dt = MAX_STEP_S if self.last_time is None else min(MAX_STEP_S, max(0.0, now - self.last_time))
        roll = _step(start_roll, roll, self.cfg["yatis_hizi_deg_s"], dt)
        pitch = _step(start_pitch, pitch, self.cfg["yunuslama_hizi_deg_s"], dt)
        roll, pitch, guard = self._guard(roll, pitch, telemetry.alt_m)
        self.last, self.last_time = (roll, pitch), now
        return Command(round(roll, 2), round(pitch, 2), reason, guard)
