"""Yer yazılımı kilitlenme kararı: sentetik kare mesajlarıyla kural testleri."""

import csv
from pathlib import Path
import tempfile
import unittest

from uav_detection import messages
from uav_detection.lock import COMPLETED, BROKEN, CANCELLED, LockJudge, LockLog, frame_problem


HIT = {"yatay": 0.25, "dikey": 0.10, "min_boyut": 0.05}
LOCK = {"sure_ms": 4000, "tolerans_ms": 200, "baglanti_zaman_asimi_ms": 1000, "min_kayit_ms": 500}
GOOD = (480, 270, 60, 30)  # Merkezde, genişliğin %6.25'i.


def message(index, fps=30, box=GOOD, pass_no=1, track_id=None, frame_no=None, source="yolo"):
    target = None
    if box is not None:
        x, y, w, h = box
        target = {"tip": "hedef", "x": x, "y": y, "w": w, "h": h,
                  "guven": 0.8 if source == "yolo" else None, "kaynak": source, "iz_id": track_id}
    result = messages.frame_message(index if frame_no is None else frame_no, pass_no,
                                    round(index * 1000 / fps), 960, 540, target, [], "csrt", "TRACKING")
    assert messages.valid_frame_message(result)
    return result


class Feeder:
    """Mesajları sırayla verir, olayları toplar."""

    def __init__(self, log=None):
        self.judge = LockJudge(HIT, LOCK, log)
        self.events = []

    def feed(self, *items):
        for item in items:
            self.events += self.judge.update(item, now=0)
        return self

    def kinds(self):
        return [(event.kind, event.reason) for event in self.events]


def frames(indices, **options):
    return [message(index, **options) for index in indices]


class FrameRuleTests(unittest.TestCase):
    def test_frame_validity_reasons(self):
        self.assertIsNone(frame_problem(message(0), HIT))
        self.assertEqual(frame_problem(message(0, box=None), HIT), "hedef_yok")
        # Merkez alanın dışında: x < 240.
        self.assertEqual(frame_problem(message(0, box=(200, 270, 60, 30)), HIT), "alan_disi")
        self.assertEqual(frame_problem(message(0, box=(480, 40, 60, 30)), HIT), "alan_disi")
        # Sınırın üstündeki merkez geçerli.
        self.assertIsNone(frame_problem(message(0, box=(240, 54, 60, 30)), HIT))
        # Yalnız yatay eksende %5 yeterli (48 px); ikisi de altındaysa küçük.
        self.assertIsNone(frame_problem(message(0, box=(480, 270, 48, 5)), HIT))
        self.assertIsNone(frame_problem(message(0, box=(480, 270, 5, 27)), HIT))
        self.assertEqual(frame_problem(message(0, box=(480, 270, 47, 26)), HIT), "kucuk")


class LockRuleTests(unittest.TestCase):
    def test_completes_exactly_at_four_seconds(self):
        feeder = Feeder().feed(*frames(range(0, 120)))
        self.assertEqual(feeder.kinds(), [("BASLADI", "")])
        feeder.feed(message(120))
        self.assertEqual(feeder.kinds()[-1], (COMPLETED, ""))
        attempt = feeder.events[-1].attempt
        self.assertEqual((attempt.start_ms, attempt.last_valid_ms, attempt.duration_ms), (0, 4000, 4000))
        self.assertEqual((attempt.frames, attempt.valid_frames, attempt.missing_ms), (121, 121, 0))

    def test_tolerance_is_200_ms_independent_of_fps(self):
        # 30 FPS: 6 kare (200 ms) tolere edilir, 7 kare (233 ms) koparır.
        # 15 FPS: 3 / 4 kare. 60 FPS: 12 / 13 kare.
        for fps, allowed in ((30, 6), (15, 3), (60, 12)):
            for lost, broken in ((allowed, False), (allowed + 1, True)):
                with self.subTest(fps=fps, lost=lost):
                    start = fps  # 1. saniyede kayıp başlar.
                    feeder = Feeder().feed(*frames(range(0, start + 1), fps=fps))
                    feeder.feed(*frames(range(start + 1, start + 1 + lost), fps=fps, box=None))
                    feeder.feed(*frames(range(start + 1 + lost, 5 * fps), fps=fps))
                    kinds = feeder.kinds()
                    if broken:
                        self.assertEqual(kinds[1], (BROKEN, "eksik_sure_asimi"))
                        self.assertEqual(feeder.events[1].attempt.last_valid_ms, 1000)
                    else:
                        self.assertEqual(kinds, [("BASLADI", ""), (COMPLETED, "")])
                        self.assertEqual(feeder.events[-1].attempt.missing_ms, 200)
                        self.assertEqual(feeder.events[-1].attempt.problems, {"hedef_yok": lost})

    def test_missing_time_is_cumulative(self):
        feeder = Feeder().feed(*frames(range(0, 31)))
        feeder.feed(*frames(range(31, 35), box=None))          # 4 kare: 133 ms
        feeder.feed(*frames(range(35, 50)))
        feeder.feed(*frames(range(50, 53), box=(100, 270, 60, 30)))  # 3 kare alan dışı: 100 ms
        self.assertEqual(feeder.kinds()[-1], (BROKEN, "eksik_sure_asimi"))

    def test_lock_needs_valid_start_and_end(self):
        feeder = Feeder().feed(*frames(range(0, 10), box=(100, 270, 60, 30)))
        self.assertEqual(feeder.kinds(), [])
        self.assertEqual(feeder.judge.state, "BOSTA")
        # Bitiş karesi (4000 ms) geçersiz: tamamlanma bir sonraki geçerli kareye kalır.
        feeder = Feeder().feed(*frames(range(0, 120)), message(120, box=None))
        self.assertEqual(feeder.kinds(), [("BASLADI", "")])
        feeder.feed(message(121))
        self.assertEqual(feeder.kinds()[-1], (COMPLETED, ""))
        self.assertEqual(feeder.events[-1].attempt.last_valid_ms, 4033)

    def test_network_gap_uses_same_budget(self):
        # kare_no 30'dan 37'ye atlıyor: arada 6 kare (200 ms) kayıp.
        ok = Feeder().feed(*frames(range(0, 31)))
        ok.feed(*[message(index) for index in range(37, 125)])
        self.assertEqual(ok.kinds()[-1], (COMPLETED, ""))
        self.assertEqual(ok.events[-1].attempt.missing_ms, 200)
        broken = Feeder().feed(*frames(range(0, 31)), message(38))
        self.assertEqual(broken.kinds()[-1], (BROKEN, "eksik_sure_asimi"))

    def test_track_change_breaks_and_restarts(self):
        feeder = Feeder().feed(*frames(range(0, 40), track_id=3), message(40, track_id=9))
        self.assertEqual(feeder.kinds()[1], (BROKEN, "hedef_degisti"))
        self.assertEqual(feeder.judge.attempt.track_id, 9)
        self.assertEqual(feeder.judge.attempt.start_ms, 1333)

    def test_replay_cancels_open_lock(self):
        feeder = Feeder().feed(*frames(range(0, 40)), message(0, pass_no=2, frame_no=40))
        self.assertEqual(feeder.kinds()[1], (CANCELLED, "video_basa_sardi"))
        self.assertEqual(feeder.judge.attempt.start_ms, 0)

    def test_connection_timeout_breaks(self):
        judge = LockJudge(HIT, LOCK)
        for item in frames(range(0, 40)):
            judge.update(item, now=10.0)
        self.assertEqual(judge.check_timeout(now=10.9), [])
        events = judge.check_timeout(now=11.1)
        self.assertEqual([(event.kind, event.reason) for event in events], [(BROKEN, "baglanti")])
        self.assertEqual(judge.state, "BOSTA")

    def test_no_second_lock_until_target_is_lost(self):
        feeder = Feeder().feed(*frames(range(0, 300)))  # 10 sn kesintisiz
        self.assertEqual([kind for kind, _ in feeder.kinds()].count(COMPLETED), 1)
        self.assertEqual(feeder.judge.state, "BEKLEME")
        # 6 kare (200 ms) kayıp yetmez; 7 kare kayıptan sonra yeni kilit başlar.
        feeder.feed(*frames(range(300, 306), box=None), message(306))
        self.assertEqual(feeder.judge.state, "BEKLEME")
        feeder.feed(*frames(range(307, 314), box=None), message(314))
        self.assertEqual(feeder.judge.state, "KILITLENIYOR")

    def test_short_attempts_are_not_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            log = LockLog(Path(directory))
            feeder = Feeder(log)
            feeder.feed(*frames(range(0, 10)), *frames(range(10, 20), box=None))  # 0.3 sn deneme
            self.assertEqual(feeder.kinds(), [])
            feeder.feed(*frames(range(20, 140), track_id=4, source="tracker"))
            feeder.feed(*frames(range(140, 141), track_id=4))
            log.close()
            with log.path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["no"], row["sonuc"], row["baslangic_ms"], row["bitis_ms"], row["sure_ms"]),
                         ("1", COMPLETED, "667", "4667", "4000"))
        self.assertEqual((row["tracker_kare"], row["yolo_kare"], row["iz_id"]), ("120", "1", "4"))

    def test_status_text(self):
        judge = Feeder().feed(*frames(range(0, 31))).judge
        self.assertIn("KILITLENIYOR 1.0/4.0 s", judge.status())


if __name__ == "__main__":
    unittest.main()
