"""Yer istasyonu: uçaktan gelen kareyi gösterir, kilitlenme kararını verir, yönlendirme gönderir."""

import argparse
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import zmq

from .config import DEFAULT_CONFIG, load_config
from .guidance import describe, guidance_address
from .lock import LockJudge, LockLog
from .steering import GuidanceMaker
from .transport import MAX_MESSAGE_BYTES, ProtocolError, receive_frame


LOG = logging.getLogger("uav_detection.ground_station")
WINDOW = "UAV Detection - Yer Kontrol Istasyonu (Q: cikis)"


@dataclass
class LatestFrame:
    """Sınırsız kuyruk yerine yalnız son kareyi ve bağlantı durumunu saklar."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    frame: object = None
    message: dict | None = None
    received: int = 0
    lock_status: str = ""
    guidance_status: str = ""
    last_received: float = 0
    error: Exception | None = None


def report(events):
    for event in events:
        attempt = event.attempt
        if event.kind == "BASLADI":
            LOG.info("Kilitlenme #%d başladı | t=%.2f s", attempt.number, attempt.start_ms / 1000)
        elif event.kind == "TAMAMLANDI":
            # Başarılı kilit akışta kaybolmasın: boş satırlar ve yıldızlı çerçeve.
            text = (f"KILITLENME #{attempt.number} BASARILI  |  {attempt.start_ms / 1000:.2f} - "
                    f"{attempt.last_valid_ms / 1000:.2f} s  |  sure {attempt.duration_ms / 1000:.2f} s  |  "
                    f"eksik {attempt.missing_ms} ms")
            stars, blank = "*" * (len(text) + 8), "*" + " " * (len(text) + 6) + "*"
            LOG.info("\n\n%s\n%s\n*   %s   *\n%s\n%s\n", stars, blank, text, blank, stars)
        else:
            problems = " ".join(f"{name}:{count}" for name, count in sorted(attempt.problems.items()))
            LOG.info("Kilitlenme #%d %s%s | %.2f-%.2f s | süre %.2f s | eksik %d ms%s",
                     attempt.number, event.kind, f" ({event.reason})" if event.reason else "",
                     attempt.start_ms / 1000, attempt.last_valid_ms / 1000,
                     attempt.duration_ms / 1000, attempt.missing_ms,
                     f" | sorunlar {problems}" if problems else "")


def receive_loop(net: dict, latest: LatestFrame, stop: threading.Event,
                 judge: LockJudge | None = None, maker: GuidanceMaker | None = None):
    """Soket yalnız bu iş parçacığında açılır ve finally/with ile kapanır.

    Kilit kararı da burada verilir: ZeroMQ mesaj sırasını korur, her kare sırayla değerlendirilir.
    Yönlendirme, `maker` verilmişse aynı karelerden üretilir ve PUSH ile uçağa gönderilir.
    """
    try:
        with (zmq.Context() as context, context.socket(zmq.PULL) as receiver,
              context.socket(zmq.PUSH) as steering):
            receiver.rcvhwm = 2
            receiver.maxmsgsize = max(net["max_frame_bytes"], MAX_MESSAGE_BYTES)
            receiver.bind(f"tcp://{net['host']}:{net['port']}")
            if maker is not None:
                # Uçak bağlı değilse mesaj beklemeden düşer; yerin döngüsü yavaşlamaz.
                steering.sndhwm = 1
                steering.linger = 0
                steering.bind(guidance_address(net))
                LOG.info("Yönlendirme gönderimi: %s (ZeroMQ PUSH, en fazla %.0f Hz)",
                         guidance_address(net), 1 / maker.period)
            last_direction = None
            LOG.info("Dinleniyor: tcp://%s:%d (ZeroMQ PULL)", net["host"], net["port"])
            poller = zmq.Poller()
            poller.register(receiver, zmq.POLLIN)
            message_logged = False
            while not stop.is_set():
                events = dict(poller.poll(250))
                if judge is not None:
                    report(judge.check_timeout())
                if receiver not in events:
                    continue
                try:
                    frame, message = receive_frame(receiver, net["max_frame_bytes"])
                except ProtocolError as exc:
                    LOG.warning("Geçersiz ZeroMQ mesajı atlandı: %s", exc)
                    continue
                if judge is not None:
                    report(judge.update(message))
                guidance_text = ""
                if maker is not None:
                    guidance = maker.update(message)
                    if guidance is not None:
                        try:
                            steering.send(json.dumps(guidance, ensure_ascii=False).encode("utf-8"),
                                          zmq.NOBLOCK)
                        except zmq.Again:
                            pass
                        direction = describe(guidance).rsplit(" siddet", 1)[0]
                        if direction != last_direction:
                            LOG.info("Yönlendirme: %s", describe(guidance))
                            last_direction = direction
                        guidance_text = describe(guidance)
                with latest.lock:
                    latest.frame = frame
                    latest.message = message
                    latest.lock_status = judge.status() if judge is not None else ""
                    if guidance_text:
                        latest.guidance_status = guidance_text
                    latest.received += 1
                    latest.last_received = time.monotonic()
                if not message_logged:
                    LOG.info("Alınan ilk JSON kare mesajı: %s", json.dumps(message, ensure_ascii=False))
                    message_logged = True
    except Exception as exc:
        with latest.lock:
            latest.error = exc
        LOG.error("Alıcı durdu: %s", exc)
        stop.set()


def run(config: dict, headless: bool = False, max_frames: int = 0):
    latest, stop = LatestFrame(), threading.Event()
    log = LockLog()
    LOG.info("Kilitlenme kaydı: %s", log.path)
    judge = LockJudge(config["vurus_alani"], config["kilit"], log)
    steering = config["yonlendirme"]
    maker = GuidanceMaker(steering["olu_bolge"], steering["cikis_esigi"], steering["hiz_hz"])
    thread = threading.Thread(target=receive_loop,
                              args=(config["network"], latest, stop, judge, maker),
                              name="zmq-receiver")
    thread.start()
    try:
        if not headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1100, 700)
        last_reported = -1
        last_view = None
        while not stop.is_set():
            with latest.lock:
                frame = latest.frame
                received = latest.received
                message = latest.message
                last_received = latest.last_received
                lock_status = latest.lock_status
                guidance_status = latest.guidance_status
            if received and received // 30 != last_reported:
                LOG.info("Alınan kare=%d", received)
                last_reported = received // 30
            if max_frames and received >= max_frames:
                break
            if not headless:
                status = "Goruntu bekleniyor" if frame is None else "Goruntu aliniyor"
                if frame is not None and time.monotonic() - last_received > 2:
                    status = "Yeni kare bekleniyor (goruntu eski)"
                view_key = (received, status, lock_status)
                if view_key != last_view:
                    # Ağ iş parçacığının paylaştığı kareye yazma. Durum şeridi görüntünün altına
                    # eklenir; uçağın çizdiği kutuların ve alt bandın üstüne binmez.
                    image = frame if frame is not None else np.zeros((600, 1000, 3), np.uint8)
                    view = cv2.copyMakeBorder(image, 0, 40, 0, 0, cv2.BORDER_CONSTANT,
                                              value=(25, 25, 25))
                    cv2.putText(view, lock_status or "KILIT: YOK", (10, view.shape[0] - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                                (0, 0, 255) if "KILITLENIYOR" in lock_status else (255, 255, 255), 1)
                    detection_count = len(message["tespitler"]) if message else 0
                    target = "VAR" if message and message["hedef"] else "YOK"
                    guidance_part = f" | gonderilen: {guidance_status}" if guidance_status else ""
                    cv2.putText(view, f"{status} | alinan: {received} | tespit: {detection_count} | "
                                      f"hedef: {target}{guidance_part}",
                                (10, view.shape[0] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 1)
                    cv2.imshow(WINDOW, view)
                    last_view = view_key
                if cv2.waitKey(5) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            else:
                stop.wait(0.015)
    finally:
        stop.set()
        # Kısa poll zaman aşımı kapanışta ağ iş parçacığını serbest bırakır.
        thread.join()
        if not headless:
            cv2.destroyAllWindows()
        log.close()
        LOG.info("Yer istasyonu kapandı | toplam alınan=%d | tamamlanan kilit=%d | kayıt: %d satır, %s",
                 latest.received, judge.completed, log.count, log.path)
    if latest.error is not None:
        raise RuntimeError(f"Yer istasyonu ağ hatası: {latest.error}") from latest.error
    return latest.received


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--headless", action="store_true", help="Tanılama: pencere açmadan al.")
    parser.add_argument("--max-frames", type=int, default=0, help="Tanılama: N kare alınca çık.")
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("--max-frames negatif olamaz.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = load_config(args.config)
        run(config, args.headless, args.max_frames)
    except KeyboardInterrupt:
        LOG.info("Yer istasyonu durduruldu.")
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        LOG.error("Yer istasyonu çalışamadı: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
