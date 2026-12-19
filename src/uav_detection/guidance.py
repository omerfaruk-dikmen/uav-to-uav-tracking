"""Yer yazılımının gönderdiği yönlendirme mesajlarını bloklamadan alır."""

import time

import zmq

from .messages import parse_guidance


DEFAULT_GUIDANCE_PORT_OFFSET = 2
# Bu süreden eski yönlendirme ekranda "YONLENDIRME YOK" olarak görünür.
STALE_MS = 500


def guidance_address(net: dict) -> str:
    port = net.get("komut_port", net["port"] + DEFAULT_GUIDANCE_PORT_OFFSET)
    return f"tcp://{net['host']}:{port}"


class GuidanceLink:
    """Yer PUSH bind eder, uçak PULL ile bağlanır.

    Yer 10 Hz gönderir; uçağın bir karesi 100 ms'den uzun sürebilir. Bu yüzden her karede
    bekleyen tüm mesajlar okunur ve terminale yazılabilir. Kuyruk küçük tutulur (RCVHWM):
    uçak uzun süre takılırsa eski komutlar birikmez, fazlası düşer. Ekranda daima en yenisi
    kullanılır. Yer yazılımı çalışmıyorsa bağlantı arka planda bekler, uçak döngüsü etkilenmez.
    """

    def __init__(self, context: zmq.Context, net: dict, clock=time.monotonic):
        self.clock = clock
        self.socket = context.socket(zmq.PULL)
        self.socket.rcvhwm = 10
        self.socket.linger = 0
        self.socket.connect(guidance_address(net))
        self.message: dict | None = None
        self.received_at: float | None = None
        self.rejected = 0

    def poll_all(self) -> list[dict]:
        """Bekleyen tüm geçerli yönlendirme mesajlarını geliş sırasıyla döndürür."""
        fresh = []
        while True:
            try:
                data = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                return fresh
            message = parse_guidance(data)
            if message is None:
                self.rejected += 1
                continue
            self.message, self.received_at = message, self.clock()
            fresh.append(message)

    def poll(self) -> dict | None:
        """Bekleyen mesajları okur; yeni geçerli yönlendirme geldiyse en yenisini döndürür."""
        fresh = self.poll_all()
        return fresh[-1] if fresh else None

    def age_ms(self) -> float | None:
        if self.received_at is None:
            return None
        return (self.clock() - self.received_at) * 1000

    def current(self) -> dict | None:
        """Taze yönlendirme; hiç gelmediyse veya eskiyse None."""
        age = self.age_ms()
        return self.message if age is not None and age <= STALE_MS else None

    def close(self):
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def describe(message: dict | None) -> str:
    if message is None:
        return "YONLENDIRME YOK"
    if message.get("hedef") == "YOK":
        return "HEDEF YOK"
    return f"YONLENDIRME {message['yatay']} / {message['dikey']} siddet {message['siddet']:.2f}"
