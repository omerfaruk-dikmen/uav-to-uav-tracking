"""Göndericinin işleme FPS seçimi (60 / 30 / 15).

Seçim göndericide yapılır (`--fps` veya terminal menüsü): hangi kaynak karelerinin YOLO,
tracker ve JPEG'den geçeceğine gönderici karar verir. Yer istasyonu FPS bilmez; kilit ve
süreler kare mesajındaki video zamanıyla (`zaman_ms`) hesaplanır.
"""

FPS_CHOICES = (60, 30, 15)
DEFAULT_FPS = FPS_CHOICES[0]


def processing_fps(source_fps: float, limit: int) -> float:
    """İşlenecek FPS: kaynak daha yavaşsa kendi FPS'inde kalır."""
    return min(source_fps, limit)


def choose_fps(default: int = DEFAULT_FPS) -> int | None:
    """Terminalden FPS seçtirir; çıkış isteğinde None döndürür."""
    options = " / ".join(map(str, FPS_CHOICES))
    while True:
        try:
            choice = input(f"\nİşleme FPS'i seç ({options}) | Enter: {default} | Q: çık > ").strip()
        except EOFError:
            return None
        if not choice:
            return default
        if choice.casefold() == "q":
            return None
        for fps in FPS_CHOICES:
            if choice == str(fps):
                return fps
        print(f"{options} değerlerinden birini gir.")
