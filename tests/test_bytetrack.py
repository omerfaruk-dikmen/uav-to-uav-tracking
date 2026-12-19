"""ByteTrack sarmalayıcısı: teyitli başlangıç, kayıpta kapılı devralma ve kararlı hedef numarası.

Gerçek Ultralytics BYTETracker ile çalışır; `lap` paketi gerekir (proje .venv ortamında kurulu).
"""

import unittest

import numpy as np

from uav_detection.target import TRACK_ID
from uav_detection.tracking import detection_confidence, trackers, unavailable_reason


FRAME = np.zeros((540, 960, 3), np.uint8)


def box(x, y, w=80, h=40, confidence=0.9):
    return [x, y, x + w, y + h, confidence, 0]


@unittest.skipIf(unavailable_reason("bytetrack"), "lap paketi yok")
class ByteTrackTests(unittest.TestCase):
    def setUp(self):
        self.tracker = trackers.ByteTrack()

    def run_frames(self, *frames):
        return [self.tracker.step(FRAME, detections) for detections in frames]

    def lock(self, x=100, y=100):
        overlays = self.run_frames(*[[box(x, y)]] * trackers.VisualTracker.SEED_CONFIRM_FRAMES)
        self.assertEqual(overlays[-1].state, "TRACKING")
        return overlays

    def test_new_target_needs_confirmation(self):
        first, second, third = self.lock()
        self.assertEqual((first.state, first.detail), ("LOST", "TEYIT 1/3"))
        self.assertEqual((second.state, second.detail), ("LOST", "TEYIT 2/3"))
        self.assertTrue(third.detail.startswith("ID 1 | BT "))
        self.assertTrue(third.detail.endswith("YOLO SEED"))
        self.assertEqual(TRACK_ID.search(third.detail).group(1), "1")

    def test_low_confidence_does_not_seed(self):
        overlays = self.run_frames(*[[box(100, 100, confidence=0.30)]] * 5)
        self.assertTrue(all(item.state == "LOST" and item.box is None for item in overlays))

    def test_jump_hands_over_to_new_track_with_same_target_id(self):
        seed = self.lock()[-1]
        old_track = self.tracker.track_id
        # Kamera dönüşü: kutu 120 px kayar, IoU sıfır olur ve ByteTrack yeni iz açar.
        overlays = self.run_frames([box(220, 100)], [box(222, 100)], [box(224, 100)])
        self.assertTrue(overlays[0].predicted)
        handed = next(item for item in overlays if "DEVRALMA" in item.detail)
        self.assertEqual(handed.state, "REDETECTED")
        self.assertNotEqual(self.tracker.track_id, old_track)
        self.assertEqual(TRACK_ID.search(handed.detail).group(1), TRACK_ID.search(seed.detail).group(1))
        self.assertEqual(overlays[-1].state, "TRACKING")

    def test_track_seen_with_target_cannot_take_over(self):
        self.run_frames(*[[box(100, 100), box(300, 100, confidence=0.6)]] * 4)
        self.assertEqual(self.tracker.target, 1)
        # Hedef kaybolur; kapı içindeki diğer uçak hedefle aynı karelerde görüldüğü için devralamaz.
        overlays = self.run_frames(*[[box(300, 100, confidence=0.6)]] * 5)
        self.assertTrue(all(item.state == "LOST" and item.predicted for item in overlays))

    def test_far_track_is_not_taken_and_new_target_gets_new_id(self):
        self.lock()
        far = [[box(800, 400)]]
        overlays = self.run_frames(*far * (trackers.VisualTracker.COAST_FRAMES))
        self.assertTrue(all(item.state == "LOST" for item in overlays))
        self.assertIn("TAHMIN", overlays[-1].detail)
        # Tahmin süresi dolunca hedef bırakılır, uzaktaki uçak teyitle yeni numara alır.
        overlays = self.run_frames(*far * (1 + trackers.VisualTracker.SEED_CONFIRM_FRAMES))
        self.assertEqual(overlays[0].detail, "WAITING FOR YOLO MATCH")
        self.assertEqual(overlays[-1].state, "REDETECTED")
        self.assertEqual(TRACK_ID.search(overlays[-1].detail).group(1), "2")

    def test_seed_threshold_matches_visual_tracker(self):
        overlays = self.run_frames(*[[box(100, 100, confidence=0.45)]] * 3)
        self.assertEqual(overlays[-1].state, "TRACKING")

    def test_matched_box_is_yolo_box_not_kalman(self):
        self.lock()
        # Hızlanan hedef: Kalman kutusu geride kalır, döndürülen kutu tespitin kendisi olmalı.
        for x in (110, 125, 145, 170):
            overlay = self.tracker.step(FRAME, [box(x, 100)])
            self.assertEqual(overlay.box, (x, 100, 80, 40))
            self.assertIn("YOLO MATCH", overlay.detail)

    def test_weak_detection_keeps_track(self):
        self.lock()
        overlay = self.tracker.step(FRAME, [box(102, 100, confidence=0.12)])
        self.assertEqual(overlay.state, "TRACKING")
        self.assertIn("ZAYIF YOLO", overlay.detail)
        self.assertFalse(overlay.predicted)

    def test_without_weak_detection_track_is_lost(self):
        self.lock()
        overlay = self.tracker.step(FRAME, [])
        self.assertEqual(overlay.state, "LOST")
        self.assertTrue(overlay.predicted)


class DetectionConfidenceTests(unittest.TestCase):
    def test_only_bytetrack_gets_weak_detections(self):
        self.assertEqual(detection_confidence("bytetrack", 0.15), trackers.TRACK_LOW_CONFIDENCE)
        self.assertEqual(detection_confidence("bytetrack", 0.05), 0.05)
        for method in ("none", "kcf", "csrt", "lucas_kanade"):
            self.assertEqual(detection_confidence(method, 0.15), 0.15)


if __name__ == "__main__":
    unittest.main()
