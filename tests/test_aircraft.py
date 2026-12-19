"""Aşama 3 uçak yazılımı: geometri, nihai hedef seçimi, kare mesajı, çizim ve yönlendirme alımı."""

import json
import socket
import unittest

import numpy as np
import zmq

from uav_detection import geometry, messages
from uav_detection.guidance import GuidanceLink, describe
from uav_detection.overlay import HIT_AREA_COLOR, TARGET_COLOR, TRACKER_COLOR, YOLO_COLOR, draw_scene
from uav_detection.sender import build_frame, source_time_ms
from uav_detection.target import Selection, TargetSelector
from uav_detection.tracking import trackers


HIT = {"yatay": 0.25, "dikey": 0.10, "min_boyut": 0.05}


def row(x1, y1, x2, y2, confidence):
    return [x1, y1, x2, y2, confidence, 0]


def overlay(box, state="TRACKING", detail="TRACKER + YOLO", predicted=False, raw=None):
    return trackers.Overlay(state, detail, box, predicted, tracker_box=raw or box)


class ShiftingTracker:
    """Her güncellemede kutuyu sağa 4 px kaydıran sahte görsel tracker."""

    def init(self, frame, box):
        self.box = tuple(box)
        return True

    def update(self, frame):
        x, y, w, h = self.box
        self.box = (x + 4, y, w, h)
        return True, self.box


class VisualTrackerBoxTests(unittest.TestCase):
    def test_matched_frame_keeps_tracker_own_box(self):
        tracker = trackers.VisualTracker(ShiftingTracker)
        frame = np.zeros((540, 960, 3), np.uint8)
        yolo = [[100, 100, 180, 140, 0.9, 0]]
        for _ in range(trackers.VisualTracker.SEED_CONFIRM_FRAMES):
            seeded = tracker.step(frame, yolo)
        self.assertEqual(seeded.detail, "YOLO SEED")
        self.assertEqual(seeded.tracker_box, (100, 100, 80, 40))
        matched = tracker.step(frame, yolo)
        self.assertEqual(matched.detail, "TRACKER + YOLO")
        self.assertEqual(matched.box, (100, 100, 80, 40))          # hedef: YOLO kutusu
        self.assertEqual(matched.tracker_box, (104, 100, 80, 40))  # mavi: tracker'ın kendisi
        alone = tracker.step(frame, [])
        self.assertEqual(alone.box, alone.tracker_box)


class GeometryTests(unittest.TestCase):
    def test_hit_area_matches_rulebook_margins(self):
        self.assertEqual(geometry.hit_area(960, 540), (240, 54, 480, 432))
        self.assertEqual(geometry.hit_area(1920, 1080), (480, 108, 960, 864))

    def test_center_box_and_scaling(self):
        rect = geometry.rect_from_xyxy(1200, 840, 1360, 920)
        self.assertEqual(rect, (1200, 840, 160, 80))
        self.assertEqual(geometry.center_box(rect), {"x": 1280, "y": 880, "w": 160, "h": 80})
        self.assertEqual(geometry.scale_rect(rect, 0.5, 0.5, 960, 540), (600, 420, 80, 40))
        self.assertIsNone(geometry.rect_from_xyxy(10, 10, 10, 20))
        # Kenara taşan kutu görüntü içine kırpılır.
        self.assertEqual(geometry.scale_rect((1910, 1070, 40, 40), 0.5, 0.5, 960, 540),
                         (955, 535, 5, 5))

    def test_frame_ratio(self):
        self.assertEqual(geometry.frame_ratio((0, 0, 48, 27), 960, 540), (0.05, 0.05))


class TargetSelectionTests(unittest.TestCase):
    def test_yolo_confirmed_tracker_box(self):
        selector = TargetSelector(1000)
        rows = [row(100, 100, 180, 140, 0.87), row(500, 300, 520, 310, 0.95)]
        selected = selector.select(overlay((100, 100, 80, 40)), rows, 0)
        self.assertEqual(selected, Selection((100, 100, 80, 40), "yolo", 0.87))

    def test_tracker_only_accepted_for_limited_source_time(self):
        selector = TargetSelector(1000)
        selector.select(overlay((100, 100, 80, 40)), [row(100, 100, 180, 140, 0.9)], 0)
        alone = overlay((104, 100, 80, 40), detail="TRACKER | ONAY YOK 1")
        self.assertEqual(selector.select(alone, [], 1000),
                         Selection((104, 100, 80, 40), "tracker", None))
        self.assertIsNone(selector.select(alone, [], 1001))

    def test_tracker_without_any_confirmation_is_not_trusted(self):
        self.assertIsNone(TargetSelector(1000).select(overlay((100, 100, 80, 40)), [], 0))

    def test_prediction_and_lost_are_not_targets(self):
        selector = TargetSelector(1000)
        selector.select(overlay((100, 100, 80, 40)), [row(100, 100, 180, 140, 0.9)], 0)
        coast = overlay((100, 100, 80, 40), "LOST", "TAHMIN 1/60", predicted=True)
        self.assertIsNone(selector.select(coast, [row(100, 100, 180, 140, 0.9)], 33))
        self.assertIsNone(selector.select(overlay(None, "LOST", "WAITING FOR YOLO"), [], 66))

    def test_bytetrack_id_is_kept(self):
        selected = TargetSelector().select(overlay((100, 100, 80, 40), detail="ID 7 | YOLO MATCH"),
                                           [row(102, 101, 181, 141, 0.7)], 0)
        self.assertEqual(selected.track_id, 7)
        self.assertEqual(selected.source, "yolo")

    def test_without_tracker_highest_confident_seed(self):
        selector = TargetSelector()
        rows = [row(0, 0, 10, 10, 0.35), row(50, 50, 70, 60, 0.6), row(80, 80, 90, 90, 0.45)]
        self.assertEqual(selector.select(None, rows, 0), Selection((50, 50, 20, 10), "yolo", 0.6))
        self.assertIsNone(selector.select(None, [row(0, 0, 10, 10, 0.39)], 0))


class MessageTests(unittest.TestCase):
    def build(self, selection=None, tracker_box=None, raw=None):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        rows = [row(1200, 840, 1360, 920, 0.8712)]
        state = overlay(tracker_box, raw=raw) if tracker_box else None
        return build_frame(frame, rows, state, selection, max_width=960, frame_no=5, pass_no=1,
                           time_ms=167, method="csrt", state="TRACKING", hit_config=HIT)

    def test_message_uses_sent_image_pixels(self):
        selection = Selection((1200, 840, 160, 80), "yolo", 0.8712)
        preview, scene, message = self.build(selection, (1200, 840, 160, 80))
        self.assertEqual(preview.shape, (540, 960, 3))
        self.assertTrue(messages.valid_frame_message(message))
        self.assertEqual(message["goruntu"], {"w": 960, "h": 540})
        self.assertEqual(message["tespitler"],
                         [{"tip": "tespit", "x": 640, "y": 440, "w": 80, "h": 40, "guven": 0.871}])
        self.assertEqual(message["hedef"], {"tip": "hedef", "x": 640, "y": 440, "w": 80, "h": 40,
                                            "guven": 0.871, "kaynak": "yolo", "iz_id": None})
        self.assertEqual(scene.hit_area, (240, 54, 480, 432))
        json.dumps(message, allow_nan=False)

    def test_no_target_is_null_and_still_valid(self):
        _, _, message = self.build()
        self.assertIsNone(message["hedef"])
        self.assertTrue(messages.valid_frame_message(message))

    def test_view_modes_change_only_boxes(self):
        selection = Selection((200, 200, 160, 80), "yolo", 0.9)
        images = {}
        for mode in ("sade", "debug"):
            preview, scene, message = self.build(selection, (1000, 600, 200, 100))
            images[mode] = draw_scene(preview, scene, mode)
            self.assertEqual(message, self.build(selection, (1000, 600, 200, 100))[2])
        sade, debug = images["sade"], images["debug"]
        # Sarı vuruş alanı ve kırmızı hedef iki modda da var; debug'da kırmızı 3 px dışarıda.
        for image in (sade, debug):
            self.assertEqual(tuple(image[54, 300]), HIT_AREA_COLOR)
        self.assertEqual(tuple(sade[100, 100]), TARGET_COLOR)
        self.assertEqual(tuple(debug[97, 97]), TARGET_COLOR)
        # Yeşil YOLO (600,420) ve mavi tracker (500,300; gerçek koordinatında) yalnız debug'da.
        self.assertEqual(tuple(debug[430, 600]), YOLO_COLOR)
        self.assertEqual(tuple(debug[320, 500]), TRACKER_COLOR)
        self.assertNotEqual(tuple(sade[430, 600]), YOLO_COLOR)
        self.assertNotEqual(tuple(sade[320, 500]), TRACKER_COLOR)

    def test_debug_shows_all_boxes_when_they_coincide(self):
        # YOLO onaylı karede üç kutu aynı koordinatta; debug'da üçü de görünmeli.
        selection = Selection((1200, 840, 160, 80), "yolo", 0.9)
        preview, scene, _ = self.build(selection, (1200, 840, 160, 80))
        image = draw_scene(preview, scene, "debug")
        self.assertEqual(tuple(image[440, 600]), YOLO_COLOR)
        self.assertEqual(tuple(image[440, 597]), TARGET_COLOR)
        self.assertEqual(tuple(image[440, 602]), TRACKER_COLOR)

    def test_debug_blue_is_tracker_own_box_not_yolo(self):
        # Eşleşmeli karede overlay.box YOLO kutusu; mavi tracker'ın kendi (kaymış) kutusunda,
        # kırmızı hedef YOLO kutusunda kalır.
        selection = Selection((1200, 840, 160, 80), "yolo", 0.9)
        preview, scene, message = self.build(selection, (1200, 840, 160, 80), raw=(1000, 600, 160, 80))
        self.assertEqual(scene.tracker_box, (600, 420, 80, 40))
        self.assertEqual(scene.tracker_raw_box, (500, 300, 80, 40))
        image = draw_scene(preview, scene, "debug")
        self.assertEqual(tuple(image[320, 500]), TRACKER_COLOR)
        self.assertEqual(tuple(image[440, 597]), TARGET_COLOR)
        self.assertEqual(message["hedef"]["x"], 640)

    def test_prediction_draws_last_box_dashed(self):
        preview, scene, _ = self.build(None, None)
        scene.tracker_box, scene.tracker_predicted = (500, 300, 80, 40), True
        image = draw_scene(preview, scene, "debug")
        self.assertEqual(tuple(image[300, 501]), TRACKER_COLOR)
        self.assertNotEqual(tuple(image[300, 512]), TRACKER_COLOR)  # kesik aralığı

    def test_source_time_independent_of_processing_rate(self):
        # 60 FPS video, 30 FPS örnekleme: her işlenen kare 2 kaynak karesi ilerler.
        self.assertEqual([source_time_ms(2 * index, 60) for index in range(4)], [0, 33, 67, 100])
        # 15 FPS örnekleme: 4 kaynak karesi; 200 ms tolerans ~3 işlenen kareye denk gelir.
        self.assertEqual([source_time_ms(4 * index, 60) for index in range(4)], [0, 67, 133, 200])

    def test_guidance_parsing(self):
        valid = {"tip": "yonlendirme", "yatay": "SAG", "dikey": "YUKARI", "siddet": 0.4}
        self.assertEqual(messages.parse_guidance(json.dumps(valid).encode()), valid)
        for broken in ({**valid, "yatay": "sag"}, {**valid, "siddet": 1.5}, {**valid, "siddet": True},
                       {**valid, "tip": "tespit"}, [valid]):
            self.assertIsNone(messages.parse_guidance(json.dumps(broken).encode()))
        self.assertIsNone(messages.parse_guidance(b"\xff"))
        self.assertIsNone(messages.parse_guidance(b""))


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class GuidanceLinkTests(unittest.TestCase):
    def test_receives_latest_and_marks_stale(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        net = {"host": "127.0.0.1", "port": 1, "komut_port": port}
        clock = FakeClock()
        with zmq.Context() as context, context.socket(zmq.PUSH) as ground:
            ground.linger = 0
            ground.bind(f"tcp://127.0.0.1:{port}")
            with GuidanceLink(context, net, clock) as link:
                self.assertIsNone(link.poll())
                self.assertEqual(describe(link.current()), "YONLENDIRME YOK")
                ground.send(b"bozuk")
                ground.send(json.dumps({"tip": "yonlendirme", "yatay": "SOL", "dikey": "ORTA",
                                        "siddet": 0.25}).encode())
                message = None
                for _ in range(200):
                    message = link.poll() or message
                    if message:
                        break
                    zmq.select([link.socket], [], [], 0.01)
                self.assertEqual(message["yatay"], "SOL")
                self.assertIn("SOL / ORTA", describe(link.current()))
                clock.now = 0.6
                self.assertIsNone(link.current())


if __name__ == "__main__":
    unittest.main()
