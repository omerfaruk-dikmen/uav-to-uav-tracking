"""Uçak yazılımı: YOLO + tracker ile nihai hedefi seçer, kutulu JPEG ve kare JSON'u gönderir.

Kare döngüsü: predict → tracker.step (tam kare) → nihai hedef seçimi → görüntüyü küçült ve
kutuları ölçekle → kutuları çiz → kare mesajı → ZeroMQ. Yerden gelen yönlendirme
her karede bloklamadan okunur, terminale ve alt banda yazılır.

`--sitl` (Aşama 4): menülerden önce ArduPlane SITL'e bağlanır, uçağı güvenli irtifada GUIDED
moda getirir; yönlendirmeler arka planda MAVLink komutuna çevrilir (flight.py, command.py).

Menüyle açılınca video tek kez oynar, bitince (ya da terminalde q) video menüsü geri gelir;
menüde Q programı kapatır. `--sitl` ile Q önce uçağı ev noktasına indirir (flight.land).

`--kaydet`: video tek kez oynatılır; gönderilen görüntü MP4'e, her kare JSONL'ye yazılır
(recording.py). Tracker karşılaştırması: scripts/kayit_karsilastir.py.
"""

import argparse
import json
from contextlib import contextmanager
import sys
import logging
from pathlib import Path
import time

import cv2
import zmq

try:
    import msvcrt
except ImportError:  # Windows dışı: video sırasında q okunmaz, Ctrl+C kullanılır.
    msvcrt = None

from .config import DEFAULT_CONFIG, VIEW_MODES, load_config
from . import geometry, messages, tracking
from .detector import Detector
from .fps_control import DEFAULT_FPS, FPS_CHOICES, choose_fps, processing_fps
from .guidance import STALE_MS, GuidanceLink, describe, guidance_address
from .overlay import Scene, draw_scene, draw_top_line
from .recording import Recorder, new_session
from .source import FrameSource
from .target import TargetSelector, yolo_rects
from .video_menu import choose_video
from .transport import send_frame


LOG = logging.getLogger("uav_detection.sender")
DEFAULT_PREVIEW_WIDTH = 960
# Yönlendirme mesajlarının terminale yazılma sıklığı (yer 10 Hz gönderir).
GUIDANCE_PRINT_HZ = 2


@contextmanager
def connect(context: zmq.Context, net: dict):
    timeout_ms = max(1, round(net["timeout_seconds"] * 1000))
    with context.socket(zmq.PUSH) as sock:
        sock.immediate = 1
        sock.sndhwm = 2
        sock.sndtimeo = timeout_ms
        sock.linger = timeout_ms
        sock.connect(f"tcp://{net['host']}:{net['port']}")
        if not sock.poll(timeout_ms, zmq.POLLOUT):
            raise ConnectionError("ZeroMQ bağlantısı zamanında kurulamadı.")
        try:
            yield sock
        except zmq.Again as exc:
            sock.linger = 0
            raise ConnectionError("ZeroMQ gönderimi zaman aşımına uğradı.") from exc


def source_time_ms(source_frame: int, source_fps: float) -> int:
    """Karenin kaynak (video) zamanı, ms.

    İşleme gerçek zamandan yavaş olsa da değişmez: 4 sn ve 200 ms kuralları sahnedeki
    süreyi ölçer, bilgisayarın hızını değil. Gerçek kamerada yerini yakalama zamanı alır.
    """
    return round(source_frame * 1000 / source_fps)


def resize_frame(frame, max_width):
    """Gönderilecek görüntüyü üretir; ölçek oranlarıyla birlikte döndürür.

    Kutular küçültülmüş görüntüye çizilir; böylece çizgi kalınlığı korunur ve JSON
    koordinatları gönderilen görüntünün pikselleriyle aynı uzayda kalır.
    """
    height, width = frame.shape[:2]
    if max_width == 0 or width <= max_width:
        return frame.copy(), 1.0, 1.0
    preview_height = max(1, round(height * max_width / width))
    preview = cv2.resize(frame, (max_width, preview_height), interpolation=cv2.INTER_AREA)
    return preview, max_width / width, preview_height / height


def build_frame(frame, rows, overlay, selection, *, max_width, frame_no, pass_no, time_ms,
                method, state, hit_config):
    """Bir karenin gönderilecek görüntüsünü, çizim sahnesini ve JSON mesajını üretir.

    Mesaj görünüm modundan bağımsızdır; sade ve debug aynı JSON'u gönderir.
    """
    preview, scale_x, scale_y = resize_frame(frame, max_width)
    height, width = preview.shape[:2]

    def scale(rect):
        return geometry.scale_rect(rect, scale_x, scale_y, width, height)

    detections = [(scale(rect), confidence) for rect, confidence in yolo_rects(rows)]
    final = None
    target_rect = None
    if selection is not None:
        target_rect = scale(selection.rect)
        final = messages.target(target_rect, selection.source, selection.confidence,
                                selection.track_id)
    message = messages.frame_message(
        frame_no, pass_no, time_ms, width, height, final,
        [messages.detection(rect, confidence) for rect, confidence in detections], method, state,
    )
    scene = Scene(
        hit_area=geometry.hit_area(width, height, hit_config["yatay"], hit_config["dikey"]),
        detections=detections,
        tracker_box=scale(overlay.box) if overlay is not None and overlay.box is not None else None,
        tracker_predicted=overlay is not None and overlay.predicted,
        tracker_raw_box=(scale(overlay.tracker_box)
                         if overlay is not None and overlay.tracker_box is not None else None),
        target=target_rect,
    )
    if final is not None:
        confidence = "" if final["guven"] is None else f" {final['guven']:.2f}"
        scene.target_label = f"HEDEF {final['kaynak']}{confidence}"
    return preview, scene, message


def target_summary(message, min_ratio):
    final = message["hedef"]
    if final is None:
        return "Hedef: YOK"
    size = message["goruntu"]
    width_ratio, height_ratio = final["w"] / size["w"], final["h"] / size["h"]
    note = "" if max(width_ratio, height_ratio) >= min_ratio else f" (<%{min_ratio * 100:.0f})"
    return (f"Hedef: {final['kaynak']} %{width_ratio * 100:.1f}x%{height_ratio * 100:.1f}{note}")


def q_pressed() -> bool:
    """Terminalde bloklamadan q/Q okur (Windows). Diğer tuşlar yutulur."""
    if msvcrt is None:
        return False
    pressed = False
    while msvcrt.kbhit():
        pressed |= msvcrt.getwch() in ("q", "Q")
    return pressed


def drain_keys():
    """Video sırasında basılan tuşlar menü girişine sızmasın."""
    q_pressed()


def run(config: dict, max_frames: int = 0, tracker_method: str = tracking.NO_TRACKER,
        *, fps: int = DEFAULT_FPS, preview_width: int = DEFAULT_PREVIEW_WIDTH,
        view: str | None = None, flight=None,
        record: bool = False, detector: Detector | None = None, session: Path | None = None,
        should_stop=None):
    """`flight` (Aşama 4): hazır FlightLink; her karede taze yönlendirme ona verilir.

    `record`: her geçiş `outputs/kayitlar/...` altına MP4 + kare başına JSONL olarak yazılır;
    kaynak bitince kayıt klasörü döndürülür. `detector`: hazır model (`--compare` bir kez yükler).
    `session`: kaydın yazılacağı oturum klasörü; verilmezse yeni `<video>_<fps>fps_<tarih-saat>` açılır.
    `fps`: işleme FPS sınırı (60/30/15); kaynak daha yavaşsa kendi FPS'inde kalır.
    `should_stop`: her karede çağrılır; True dönerse video kesilir ve `run` döner (menüde q).
    """
    source_config, net = config["source"], config["network"]
    aircraft, hit_config = config["ucak"], config["vurus_alani"]
    view = view or aircraft["gorunum"]
    # Kaynak, tracker ve modeli bağlantıdan önce doğrula; hatalı ayarda sonsuz retry yapma.
    with FrameSource(source_config["path"], source_config["fps"]):
        pass
    tracking.create(tracker_method)
    detector = detector or Detector(**config["detector"])
    track_confidence = tracking.detection_confidence(tracker_method, detector.confidence)
    LOG.info("Model hazır | model=%s | sınıf=%s (%s) | device=%s | tracker=%s | görünüm=%s | kaynak=%s",
             detector.model_name, detector.class_id, detector.label, detector.device,
             tracking.CHOICES[tracker_method], view, source_config["path"])
    # İlk karedeki model ısınmasını gösterilen sürekli çalışma FPS'sinden ayır.
    with FrameSource(source_config["path"], source_config["fps"]) as source:
        detector.detect(next(iter(source)))
    sent = 0
    frame_no = 0
    started = None
    previous_fps = 0.0
    passes = 0
    events = None
    if tracker_method != tracking.NO_TRACKER:
        events = tracking.EventLog(source_config["path"], tracker_method)
        LOG.info("Tracker olay kaydı: %s", events.path)
    recorder = record_folder = None
    if record:
        if session is None:
            session = new_session(source_config["path"], fps=planned_fps(config, fps))
        recorder = Recorder(source_config["path"], tracker_method, {
            "model": detector.model_name, "cihaz": str(detector.device), "gorunum": view,
            "onizleme_genislik": preview_width, "tracker_onay_ms": aircraft["tracker_onay_ms"],
            "vurus_alani": hit_config, "kilit": config["kilit"],
        }, session=session)
        record_folder = recorder.folder
        LOG.info("Kayıt: %s | kodlayıcı=%s", recorder.folder, recorder.codec)
    context = zmq.Context()
    guidance = GuidanceLink(context, net)
    LOG.info("Yönlendirme dinleniyor: %s (ZeroMQ PULL)", guidance_address(net))
    guidance_silent = False
    last_guidance_print = float("-inf")
    try:
        while True:
            try:
                LOG.info("Yer istasyonuna bağlanılıyor: %s:%s", net["host"], net["port"])
                with connect(context, net) as sock:
                    LOG.info("Bağlantı kuruldu. | işleme FPS sınırı=%d", fps)
                    previous_fps = 0.0
                    while True:
                        with FrameSource(source_config["path"], source_config["fps"]) as source:
                            target_fps = processing_fps(source.fps, fps)
                            frames = source.sampled_frames(target_fps)
                            # sampled_frames'in seçtiği kaynak karesi: round(örnek * adım).
                            stride = source.fps / min(source.fps, target_fps)
                            sample = -1
                            passes += 1
                            # Her geçişte, başa sarmada ve yeniden bağlantıda durumsuz başla.
                            tracker = tracking.create(tracker_method)
                            selector = TargetSelector(aircraft["tracker_onay_ms"])
                            track_state = "KAPALI"
                            if recorder is not None:
                                recorder.start_pass(passes, target_fps, source.fps)
                            while True:
                                if should_stop is not None and should_stop():
                                    LOG.info("Video kesildi (q).")
                                    return record_folder
                                tick = time.perf_counter()
                                try:
                                    frame = next(frames)
                                except StopIteration:
                                    break
                                if started is None:
                                    started = tick
                                sample += 1
                                source_frame = round(sample * stride)
                                time_ms = source_time_ms(source_frame, source.fps)
                                raw, inference_ms = detector.predict(frame, track_confidence)
                                # Zayıf tespitler yalnız tracker'a; ekran, JSON ve hedef seçimi ayar eşiğiyle.
                                rows = [row for row in raw if row[4] >= detector.confidence]
                                status = (f"YOLO: {len(rows)} | FPS {previous_fps:.1f}/{target_fps:.0f} | "
                                          f"predict {inference_ms:.1f} ms")
                                overlay = None
                                track_ms = None
                                if tracker is not None:
                                    track_start = time.perf_counter()
                                    overlay = tracker.step(frame, raw)
                                    track_ms = (time.perf_counter() - track_start) * 1000
                                    track_state = overlay.state
                                    events.log(passes, source_frame + 1, source_frame / source.fps, overlay)
                                    status = (f"{tracking.CHOICES[tracker_method]} {overlay.state} "
                                              f"{overlay.detail} | {status} | track {track_ms:.1f} ms")
                                selection = selector.select(overlay, rows, time_ms)
                                preview, scene, message = build_frame(
                                    frame, rows, overlay, selection, max_width=preview_width,
                                    frame_no=frame_no, pass_no=passes, time_ms=time_ms,
                                    method=tracker_method, state=track_state, hit_config=hit_config,
                                )
                                # Yer 10 Hz gönderir; terminale okunabilir olsun diye en fazla
                                # PRINT_HZ (2 Hz) ile o anki en yeni mesaj yazılır.
                                if guidance.poll_all():
                                    guidance_silent = False
                                    now = time.monotonic()
                                    if now - last_guidance_print >= 1 / GUIDANCE_PRINT_HZ:
                                        last_guidance_print = now
                                        latest_guidance = guidance.message
                                        if latest_guidance.get("hedef") == "YOK":
                                            LOG.info("Yönlendirme: HEDEF YOK")
                                        else:
                                            LOG.info("Yönlendirme: %s",
                                                     json.dumps(latest_guidance, ensure_ascii=False))
                                current = guidance.current()
                                if flight is not None:
                                    flight.set_guidance(current)
                                guidance_text = describe(current)
                                if current is None and guidance.received_at is not None and not guidance_silent:
                                    LOG.info("Yönlendirme: mesaj gelmiyor (%d ms)", STALE_MS)
                                    guidance_silent = True
                                # İki satır: vuruş alanının %10'luk alt boşluğuna sığar.
                                scene.lines = [status, f"{target_summary(message, hit_config['min_boyut'])} | "
                                                       f"t={time_ms / 1000:.2f} s | {guidance_text}"]
                                draw_scene(preview, scene, view)
                                if flight is not None:
                                    draw_top_line(preview, flight.status_text())
                                # Kare okuma → çizim; gönderim, kayıt ve FPS beklemesi hariç.
                                work_ms = (time.perf_counter() - tick) * 1000
                                send_frame(sock, preview, message, net["jpeg_quality"],
                                           net["max_frame_bytes"])
                                if recorder is not None:
                                    recorder.write(preview, {
                                        **message, "kaynak_kare": source_frame,
                                        "durum": overlay.state if overlay else None,
                                        "ayrinti": overlay.detail if overlay else None,
                                        "tracker_kutu": scene.tracker_box,
                                        "tracker_ham_kutu": scene.tracker_raw_box,
                                        "tahmin": bool(overlay and overlay.predicted),
                                        "predict_ms": round(inference_ms, 2),
                                        "track_ms": None if track_ms is None else round(track_ms, 2),
                                        "isleme_ms": round(work_ms, 2),
                                        "duvar_ms": recorder.elapsed_ms(tick),
                                    }, source_size=(frame.shape[1], frame.shape[0]))
                                sent += 1
                                frame_no += 1
                                # Geride kalındığında telafi için ek kare gönderme.
                                time.sleep(max(0, 1 / target_fps - (time.perf_counter() - tick)))
                                period = time.perf_counter() - tick
                                current_fps = 1 / period
                                previous_fps = current_fps if previous_fps == 0 else (
                                    0.9 * previous_fps + 0.1 * current_fps)
                                if sent == 1 or sent % 30 == 0:
                                    LOG.info("Gönderilen=%d | tespit=%d | hedef=%s | tracker=%s | "
                                             "işleme/aktarım FPS=%.1f | predict=%.1f ms", sent, len(rows),
                                             message["hedef"]["kaynak"] if message["hedef"] else "yok",
                                             track_state, previous_fps, inference_ms)
                                if max_frames and sent >= max_frames:
                                    return record_folder
                            if recorder is not None:
                                recorder.end_pass(complete=True)
                        if not source_config["loop"]:
                            LOG.info("Kaynak tamamlandı.")
                            return record_folder
                        LOG.info("Kaynak başa sarılıyor.")
            except ConnectionError as exc:
                LOG.warning("Bağlantı kesildi/kurulamadı: %s; %.1f sn sonra tekrar.",
                            exc, net["retry_seconds"])
                time.sleep(net["retry_seconds"])
    finally:
        guidance.close()
        context.term()
        if events is not None:
            events.close()
            LOG.info("Tracker olay kaydı: %d olay | %s", events.count, events.path)
        if recorder is not None:
            recorder.close()
            LOG.info("Kayıt: %s", recorder.folder)
        if started is not None:
            LOG.info("Toplam gönderilen=%d | oturum ortalaması=%.2f FPS (beklemeler dahil)",
                     sent, sent / max(time.perf_counter() - started, 0.001))


def planned_fps(config: dict, fps: int) -> float:
    """Kaydın işleneceği FPS (oturum klasörü adı için): kaynak FPS'i ile seçimin küçüğü."""
    with FrameSource(config["source"]["path"], config["source"]["fps"]) as source:
        return processing_fps(source.fps, fps)


def compare(config: dict, max_frames: int = 0, *, fps: int = DEFAULT_FPS, preview_width: int = DEFAULT_PREVIEW_WIDTH,
            view: str | None = None, flight=None):
    """Tüm seçenekleri aynı videoda sırayla kaydeder, sonra sunum raporunu üretir.

    Model bir kez yüklenir. Kurulu olmayan tracker atlanır; biri hata verirse diğerleri sürer.
    Ctrl+C o ana kadar tamamlanan kayıtlarla raporu üretir.
    """
    detector = Detector(**config["detector"])
    # Bu karşılaştırmanın tüm kayıtları ve raporu tek, saat damgalı oturum klasörüne.
    # Tek FPS seçimi: beş tracker da aynı kareleri işler.
    session = new_session(config["source"]["path"], fps=planned_fps(config, fps))
    LOG.info("Karşılaştırma oturumu: %s", session)
    methods = list(tracking.CHOICES)
    folders, skipped = [], []
    for index, method in enumerate(methods, 1):
        reason = tracking.unavailable_reason(method)
        if reason:
            LOG.warning("Karşılaştırma: %s atlandı (%s).", tracking.CHOICES[method], reason)
            skipped.append(method)
            continue
        LOG.info("=== Karşılaştırma %d/%d: %s ===", index, len(methods), tracking.CHOICES[method])
        try:
            folders.append(run(config, max_frames, method, fps=fps, preview_width=preview_width, view=view,
                               flight=flight, record=True, detector=detector, session=session))
        except KeyboardInterrupt:
            LOG.info("Karşılaştırma kesildi; tamamlanan %d kayıtla rapor üretiliyor.", len(folders))
            break
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            LOG.error("Karşılaştırma: %s başarısız: %s", tracking.CHOICES[method], exc)
            skipped.append(method)
    if skipped:
        LOG.warning("Rapora girmeyenler: %s", ", ".join(tracking.CHOICES[item] for item in skipped))
    if not folders:
        LOG.error("Karşılaştırma için tamamlanan kayıt yok; rapor üretilmedi.")
        return None
    from .report import build_report  # matplotlib yalnız burada yüklenir.
    paths = build_report(folders, session)
    for name in ("sunum_tablo", "sunum_zaman", "sunum_denge", "ayrinti_md", "adaylar"):
        LOG.info("Rapor: %s", paths[name])
    return paths


def select_fps(requested: int | None, menus: bool) -> int | None:
    """`--fps` verildiyse o; değilse menü (açılamıyorsa varsayılan). Çıkışta None."""
    if requested is not None:
        return requested
    return choose_fps() if menus else DEFAULT_FPS


def play_from_menu(config: dict, args, tracker_method: str, fps: int, flight):
    """Video menüsü döngüsü: her seçim bir kez oynar, bitince menü geri gelir.

    Menüde Q ile döner (--sitl'de ardından iniş). Model bir kez yüklenir.
    """
    detector = Detector(**config["detector"])
    config["source"]["loop"] = False
    while True:
        drain_keys()
        selected = choose_video(config["source"]["path"])
        if selected is None:
            return
        config["source"]["path"] = selected
        try:
            run(config, args.max_frames, tracker_method, fps=fps, preview_width=args.preview_width,
                view=args.gorunum, flight=flight, record=args.kaydet, detector=detector,
                should_stop=q_pressed)
        finally:
            if flight is not None:
                # Menüde beklerken komut yok: uçak güvenli irtifada nokta etrafında döner.
                flight.set_guidance(None)
        print("\nVideo bitti. (Video sırasında q: videoyu kes, menüde Q: çık"
              f"{' ve in' if flight is not None else ''})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", type=Path, help="TOML yerine kaynak; göreli yol terminale göredir.")
    parser.add_argument("--no-menu", action="store_true", help="Videoyu TOML ayarından doğrudan aç.")
    parser.add_argument("--no-loop", action="store_true")
    parser.add_argument("--tracker", choices=tuple(tracking.CHOICES),
                        help="Menü sormadan tracker seç; 'none' yalnız YOLO.")
    parser.add_argument("--gorunum", choices=VIEW_MODES,
                        help="sade: sarı alan + kırmızı hedef; debug: ek olarak YOLO ve tracker kutuları.")
    parser.add_argument("--sitl", action="store_true",
                        help="Aşama 4: önce ArduPlane SITL'e bağlan, kalk, GUIDED'da bekle; "
                             "yönlendirmeleri MAVLink komutuna çevir ([ucus] ayarları).")
    parser.add_argument("--kaydet", action="store_true",
                        help="Videoyu bir kez oynat; gönderilen görüntüyü MP4'e, her kareyi JSONL'ye "
                             "yaz (outputs/kayitlar). Karşılaştırma: scripts/kayit_karsilastir.py.")
    parser.add_argument("--fps", type=int, choices=FPS_CHOICES,
                        help=f"İşleme FPS sınırı; menü sormadan seç (varsayılan {DEFAULT_FPS}). "
                             "Kaynak daha yavaşsa kendi FPS'inde kalır.")
    parser.add_argument("--compare", action="store_true",
                        help="Beş seçeneği (yalnız YOLO, KCF, CSRT, Lucas-Kanade, ByteTrack) aynı videoda "
                             "sırayla --kaydet ile çalıştır; sonunda sunum tablosu ve grafikleri üret.")
    parser.add_argument("--max-frames", type=int, default=0, help="Tanılama: N kare sonra çık; 0 sınırsız.")
    parser.add_argument("--preview-width", type=int, default=DEFAULT_PREVIEW_WIDTH,
                        help="Gönderilen görüntünün azami genişliği (varsayılan 960); 0 kaynak boyutu.")
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("--max-frames negatif olamaz.")
    if args.preview_width < 0:
        parser.error("--preview-width negatif olamaz.")
    if args.compare and args.tracker:
        parser.error("--compare tüm tracker'ları çalıştırır; --tracker ile birlikte verilemez.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    flight = None
    land = False
    try:
        config_path = args.config or (
            DEFAULT_CONFIG
        )
        config = load_config(config_path)
        if args.sitl:
            # Video başlamadan önce uçak güvenli irtifada ve GUIDED modda olmalı.
            from .flight import FlightLink
            flight = FlightLink(config["ucus"])
            flight.connect()
            flight.prepare()
            flight.start()
        interactive = not args.no_menu and sys.stdin.isatty()
        menus = args.config is None and interactive
        # Video menüsü döngüsü: --source/--compare dışında menü açılabiliyorsa.
        manual_playback = interactive and not (
            args.sitl or args.no_loop or args.kaydet or args.max_frames
        )
        video_loop = (menus or manual_playback) and not args.source and not args.compare
        # Bu akışta menülerdeki Q çıkıştır; --sitl'de önce iniş. Ctrl+C ve hatalar inişsiz.
        land = video_loop
        if args.source:
            config["source"]["path"] = args.source.resolve()
        elif menus and args.compare:
            selected = choose_video(config["source"]["path"])
            if selected is None:
                return
            config["source"]["path"] = selected
        if args.compare:
            fps = select_fps(args.fps, menus)
            if fps is None:
                return
            config["source"]["loop"] = False
            compare(config, args.max_frames, fps=fps, preview_width=args.preview_width, view=args.gorunum,
                    flight=flight)
            return
        tracker_method = args.tracker or config["tracker"]["method"]
        if args.tracker is None and menus:
            tracker_method = tracking.choose_tracker(tracker_method)
            if tracker_method is None:
                return
        fps = select_fps(args.fps, menus)
        if fps is None:
            return
        if video_loop:
            play_from_menu(config, args, tracker_method, fps, flight)
            return
        if args.no_loop or args.kaydet:
            # Kayıtta tek geçiş = tek ölçüm.
            config["source"]["loop"] = False
        run(config, args.max_frames, tracker_method, fps=fps, preview_width=args.preview_width,
            view=args.gorunum, flight=flight, record=args.kaydet)
    except KeyboardInterrupt:
        land = False
        LOG.info("Gönderici durduruldu.")
    except (OSError, ValueError, RuntimeError, cv2.error, zmq.ZMQError) as exc:
        land = False
        LOG.error("Gönderici başlatılamadı/devam edemedi: %s", exc)
        raise SystemExit(1) from exc
    finally:
        if flight is not None:
            if land:
                try:
                    flight.land()
                except KeyboardInterrupt:
                    LOG.warning("İniş beklemesi kesildi; uçak otopilotta inmeye devam ediyor.")
                except RuntimeError as exc:
                    LOG.error("İniş başarısız: %s", exc)
            flight.close()


if __name__ == "__main__":
    main()
