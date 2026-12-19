"""Yer yazılımı: hedefin görüntü merkezine uzaklığından yönlendirme mesajı üretir.

    ex = (x - W/2) / (W/2)     -1 sol kenar … +1 sağ kenar
    ey = (H/2 - y) / (H/2)     +1 üst kenar … -1 alt kenar (görüntüde y aşağı artar)
    yön    : |e| ölü bölgedeyse ORTA, değilse işaretine göre SAG/SOL, YUKARI/ASAGI
    siddet : merkezler arası piksel uzaklığı / yarım köşegen (merkezde 0, köşede 1)
    ex, ey : eksen başına sapma (Aşama 4: yatış ve yunuslama komutlarının büyüklüğü)

Histerezis: ORTA'dan çıkmak için |e| > çıkış eşiği, ORTA'ya dönmek için |e| < ölü bölge.
Sınırda duran hedefte yön titremez. Hedef yoksa {"tip": "yonlendirme", "hedef": "YOK"}.
Gönderim duvar saatiyle `hiz_hz` (varsayılan 10 Hz) ile sınırlanır; ayrıntı ASAMA3_YER_YONLENDIRME.md.
"""

import math
import time


NO_TARGET = {"tip": "yonlendirme", "hedef": "YOK"}
AXES = {"yatay": ("SAG", "SOL"), "dikey": ("YUKARI", "ASAGI")}


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, value))


class GuidanceMaker:
    def __init__(self, deadband: float = 0.05, release: float = 0.08, rate_hz: float = 10,
                 clock=time.monotonic):
        self.deadband, self.release = deadband, release
        self.period = 1 / rate_hz
        self.clock = clock
        self.direction = {"yatay": 0, "dikey": 0}  # +1 SAG/YUKARI, -1 SOL/ASAGI, 0 ORTA
        self.last_sent: float | None = None

    def _axis(self, axis: str, error: float) -> str:
        current = self.direction[axis]
        if current == 0:
            current = 1 if error > self.release else -1 if error < -self.release else 0
        elif current * error < self.deadband:
            # Ölü bölgeye döndü; karşı tarafa çıkış eşiğini de geçtiyse yön değiştir.
            current = -current if current * error < -self.release else 0
        self.direction[axis] = current
        positive, negative = AXES[axis]
        return positive if current > 0 else negative if current < 0 else "ORTA"

    def make(self, message: dict) -> dict:
        """Bir kare mesajından yönlendirme mesajı üretir; histerezis durumunu günceller."""
        target = message["hedef"]
        if target is None:
            self.direction = {"yatay": 0, "dikey": 0}
            return dict(NO_TARGET)
        half_w, half_h = message["goruntu"]["w"] / 2, message["goruntu"]["h"] / 2
        dx, dy = target["x"] - half_w, target["y"] - half_h
        ex, ey = _clamp(dx / half_w), _clamp(-dy / half_h)
        return {
            "tip": "yonlendirme",
            "yatay": self._axis("yatay", ex),
            "dikey": self._axis("dikey", ey),
            "siddet": round(min(1.0, math.hypot(dx, dy) / math.hypot(half_w, half_h)), 2),
            # Aşama 4: eksen başına sapma. Tek "siddet" yatış ve yunuslamaya ayrılamaz.
            "ex": round(ex, 3), "ey": round(ey, 3),
        }

    def update(self, message: dict) -> dict | None:
        """Her karede çağrılır; gönderim zamanı geldiyse mesajı, gelmediyse None döndürür."""
        guidance = self.make(message)
        now = self.clock()
        if self.last_sent is not None and now - self.last_sent < self.period:
            return None
        # Sabit 100 ms takvimi: kareler 100 ms'nin hemen altında gelse de ortalama 10 Hz kalır.
        # Uzun bir boşluktan sonra birikmiş gönderim yapılmaz, takvim şimdiden yeniden başlar.
        late = self.last_sent is None or now - self.last_sent >= 2 * self.period
        self.last_sent = now if late else self.last_sent + self.period
        return guidance
