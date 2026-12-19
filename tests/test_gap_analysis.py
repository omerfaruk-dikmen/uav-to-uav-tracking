"""YOLO boşluğu kapatma analizi: sentetik karelerle testler."""

import unittest

from uav_detection import gap_analysis as ga

from test_recording import GOOD, OTHER, frame


STEP = 1000 / 30


def targets(pattern, box=GOOD):
    """'Y' YOLO hedefi, 'T' tracker hedefi, '.' hedef yok."""
    sources = {"Y": "yolo", "T": "tracker"}
    return [frame(index, None if char == "." else box, source=sources.get(char, "yolo"))
            for index, char in enumerate(pattern)]


def bridge(base_pattern, run_frames):
    baseline = targets(base_pattern)
    gaps = ga.find_gaps(baseline, STEP)
    return gaps, [ga.bridge(gap, baseline, run_frames, 1.0) for gap in gaps]


class GapTests(unittest.TestCase):
    def test_single_frame_gap_counts(self):
        gaps = ga.find_gaps(targets("..YYY.YYY"), STEP)
        self.assertEqual([(item.start, item.end) for item in gaps], [(5, 6)])
        self.assertEqual(gaps[0].bucket, "≤0,2 s")
        self.assertFalse(gaps[0].final)

    def test_gap_at_video_end_is_final(self):
        gaps = ga.find_gaps(targets("YYY..YY..."), STEP)
        self.assertEqual([item.final for item in gaps], [False, True])

    def test_full_verified_bridge(self):
        gaps, bridges = bridge("YYY....YYY", targets("YYYTTTTYYY"))
        item = bridges[0]
        self.assertEqual((item.tracker_frames, item.yolo_frames), (4, 0))
        self.assertTrue(item.full)
        self.assertEqual(item.check, "dogrulandi")

    def test_partial_bridge_is_not_full(self):
        _, bridges = bridge("YYY....YYY", targets("YYYTT..YYY"))
        self.assertEqual(bridges[0].frames, 2)
        self.assertFalse(bridges[0].full)
        self.assertEqual(bridges[0].check, "dogrulandi")

    def test_bridge_far_from_returning_yolo_is_drift(self):
        run = targets("YYY....YYY")
        run[3:7] = [frame(index, OTHER, source="tracker") for index in range(3, 7)]
        _, bridges = bridge("YYY....YYY", run)
        self.assertEqual(bridges[0].check, "kayma")
        self.assertFalse(bridges[0].full)

    def test_no_bridge(self):
        _, bridges = bridge("YYY....YYY", targets("YYY....YYY"))
        self.assertEqual((bridges[0].frames, bridges[0].check), (0, "yok"))

    def test_final_gap_not_in_ratios(self):
        rows = [
            {"son_bosluk": False, "sure_ms": 100, "kare": 3, "kopru_kare": 3, "kopru_tracker": 3, "kopru_ms": 100,
             "tam_kopru": True, "dogrulama": "dogrulandi"},
            {"son_bosluk": True, "sure_ms": 900, "kare": 27, "kopru_kare": 27, "kopru_tracker": 27, "kopru_ms": 900,
             "tam_kopru": False, "dogrulama": "son_bosluk"},
        ]
        totals = ga.gap_totals(rows)
        self.assertEqual((totals["bosluk"], totals["son_bosluk"]), (1, 1))
        self.assertAlmostEqual(totals["dogrulanmis_kapatma"], 1.0)

    def test_weighted_mean_favors_long_segments(self):
        self.assertAlmostEqual(ga.weighted_mean([1.0, 9.0]), 8.2)


if __name__ == "__main__":
    unittest.main()
