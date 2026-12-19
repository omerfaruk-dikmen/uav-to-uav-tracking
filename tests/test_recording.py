"""--kaydet kaydı ve kayıtlardan tracker karşılaştırma ölçütleri: sentetik karelerle testler."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
import unittest.mock

import cv2
import numpy as np

from uav_detection import evaluation, messages, report
from uav_detection.recording import LIVE_CODECS, Recorder, new_session, read_recording


HIT = {"yatay": 0.25, "dikey": 0.10, "min_boyut": 0.05}
LOCK = {"sure_ms": 4000, "tolerans_ms": 200, "baglanti_zaman_asimi_ms": 1000, "min_kayit_ms": 500}
GOOD = (480, 270, 60, 30)   # Merkez + boyut; vuruş alanında, genişliğin %6.25'i.
OTHER = (650, 270, 60, 30)  # Vuruş alanında ama GOOD ile örtüşmüyor, kapıdan uzak.


def frame(index, box=GOOD, *, fps=30, source="yolo", track_id=None, detail="TRACKER + YOLO",
          tracker_box=None, work_ms=20.0):
    target = None
    if box is not None:
        x, y, w, h = box
        target = {"tip": "hedef", "x": x, "y": y, "w": w, "h": h,
                  "guven": 0.8 if source == "yolo" else None, "kaynak": source, "iz_id": track_id}
    message = messages.frame_message(index, 1, round(index * 1000 / fps), 960, 540, target, [],
                                     "csrt", "TRACKING")
    assert messages.valid_frame_message(message)
    return {**message, "kaynak_kare": index, "durum": "TRACKING", "ayrinti": detail,
            "tracker_kutu": tracker_box, "tahmin": False, "predict_ms": 15.0, "track_ms": 3.0,
            "isleme_ms": work_ms, "duvar_ms": index * 1000 / fps, "kayit_bekleme_ms": 0.0}


def summary(count, fps=30):
    return {"tracker": "csrt", "video": "sahte.mp4", "kilit": LOCK, "vurus_alani": HIT,
            "gecisler": [{"gecis": 1, "hedef_fps": fps, "kaynak_fps": fps, "kare": count, "tamam": True,
                          "boyut": [960, 540], "kaynak_boyut": [960, 540]}]}


def evaluate(frames, verdicts=None):
    return evaluation.evaluate("kayit", summary(len(frames)), frames, verdicts)


class SegmentTests(unittest.TestCase):
    def test_short_gap_keeps_tracking_uninterrupted(self):
        # 100 ms hedefsiz boşluk toleransın (200 ms) altında: tek segment.
        frames = [frame(i, None if 60 <= i < 63 else GOOD) for i in range(90)]
        result = evaluate(frames)
        self.assertEqual(len(result.segments), 1)
        self.assertEqual(result.breaks, 0)
        self.assertAlmostEqual(result.durations_s()[0], 3.0, places=2)

    def test_long_gap_breaks_tracking(self):
        frames = [frame(i, None if 60 <= i < 70 else GOOD) for i in range(120)]
        result = evaluate(frames)
        self.assertEqual([item.end for item in result.segments], ["bosluk", "video_sonu"])
        self.assertEqual(result.breaks, 1)
        self.assertAlmostEqual(result.coverage, 110 / 120)

    def test_jump_to_other_object_is_candidate(self):
        frames = [frame(i, GOOD if i < 30 else OTHER) for i in range(60)]
        result = evaluate(frames)
        self.assertEqual([item.kind for item in result.candidates], ["sicrama"])
        self.assertEqual(result.candidates[0].time_ms, 1000)
        self.assertEqual(result.breaks, 1)

    def test_track_id_change_is_candidate(self):
        frames = [frame(i, track_id=1 if i < 30 else 2) for i in range(60)]
        self.assertEqual([item.kind for item in evaluate(frames).candidates], ["iz_degisti"])

    def test_isolated_short_target_is_candidate(self):
        frames = [frame(i, GOOD if 30 <= i < 35 else None) for i in range(90)]
        candidates = evaluate(frames).candidates
        self.assertEqual([item.kind for item in candidates], ["kisa_hedef"])
        self.assertEqual(candidates[0].time_ms, 1000)


class DriftTests(unittest.TestCase):
    def test_unconfirmed_tracker_corrected_far_away(self):
        box = [460, 260, 40, 20]
        frames = [frame(i, tracker_box=box) for i in range(10)]
        frames += [frame(i, (480, 270, 40, 20), source="tracker", tracker_box=box,
                         detail=f"TRACKER | ONAY YOK {i - 9}") for i in range(10, 20)]
        frames.append(frame(20, OTHER, detail="YOLO DUZELTME", tracker_box=[620, 255, 60, 30]))
        drift = [item for item in evaluate(frames).candidates if item.kind == "onaysiz_kayma"]
        self.assertEqual(len(drift), 1)
        self.assertTrue(drift[0].affects_target)
        self.assertEqual(drift[0].frame, 10)

    def test_unconfirmed_run_not_reaching_target_is_only_drift(self):
        box = [460, 260, 40, 20]
        frames = [frame(i, None, detail=f"TRACKER | ONAY YOK {i + 1}", tracker_box=box) for i in range(5)]
        frames.append(frame(5, None, detail="ONAY YOK: TAKIP BIRAKILDI"))
        result = evaluate(frames)
        self.assertEqual([item.kind for item in result.candidates], ["takip_birakildi"])
        self.assertEqual(result.target_candidates(), [])

    def test_confirmed_correction_nearby_is_not_drift(self):
        box = [455, 260, 50, 20]
        frames = [frame(i, detail=f"TRACKER | ONAY YOK {i + 1}", tracker_box=box) for i in range(5)]
        frames.append(frame(5, detail="YOLO DUZELTME", tracker_box=[450, 255, 60, 30]))
        kinds = {item.kind for item in evaluate(frames).candidates}
        self.assertFalse(kinds & {"onaysiz_kayma", "takip_birakildi"})


class LockTests(unittest.TestCase):
    def test_lock_replay_and_false_lock_verdict(self):
        # 5 sn hedef: 4. saniyede kilit tamamlanır; 2. saniyede hedef başka nesneye geçer.
        frames = [frame(i, GOOD if i < 60 else OTHER) for i in range(150)]
        result = evaluate(frames)
        self.assertEqual(result.lock_counts()["TAMAMLANDI"], 1)
        jump = result.candidates[0]
        self.assertEqual((jump.kind, jump.lock_no, jump.lock_result), ("sicrama", 1, "TAMAMLANDI"))
        self.assertEqual(result.false_locks(), (0, 1))
        verified = evaluate(frames, {("sicrama", jump.time_ms): "E"})
        self.assertEqual(verified.false_locks(), (1, 0))
        rejected = evaluate(frames, {("sicrama", jump.time_ms): "H"})
        self.assertEqual(rejected.false_locks(), (0, 0))

    def test_timing_uses_work_time_not_send_rate(self):
        frames = [frame(i, work_ms=25.0, fps=15) for i in range(30)]
        result = evaluation.evaluate("kayit", summary(30, fps=15), frames)
        self.assertAlmostEqual(result.timing["isleme_fps"], 40.0)
        self.assertAlmostEqual(result.timing["gonderim_fps"], 15.0)
        self.assertEqual(result.timing["track_ms_medyan"], 3.0)

    def test_incomplete_pass_used_when_no_complete_pass(self):
        info = summary(10)
        info["gecisler"][0]["tamam"] = False
        result = evaluation.evaluate("kayit", info, [frame(i) for i in range(10)])
        self.assertFalse(result.complete)
        self.assertEqual(result.frames, 10)


def write_run(folder: Path, tracker: str, frames: list[dict], fps=30):
    """Recorder olmadan (ffmpeg gerekmez) analiz edilebilir bir kayıt klasörü yazar."""
    folder.mkdir(parents=True)
    info = {**summary(len(frames), fps), "tracker": tracker, "baslangic": "2026-11-08T10:00:00"}
    (folder / "ozet.json").write_text(json.dumps(info), encoding="utf-8")
    (folder / "kareler.jsonl").write_text("".join(json.dumps(item) + "\n" for item in frames),
                                          encoding="utf-8")


class ReportTests(unittest.TestCase):
    def test_slide_rows_mark_best_and_unverified_false_locks(self):
        steady = evaluate([frame(i) for i in range(150)])
        jumpy = evaluate([frame(i, GOOD if i < 60 else OTHER, work_ms=10.0) for i in range(150)])
        rows, best = report.slide_rows([steady, jumpy])
        self.assertEqual(rows[0][5], "0")
        self.assertTrue(rows[1][5].startswith("?"))   # Bakılmamış aday sıfır görünmemeli.
        self.assertIn(2, best[0])                      # En uzun takip: kesintisiz olan.
        self.assertIn(6, best[1])                      # İşleme FPS: daha hızlı olan.
        self.assertNotIn(1, best[0] | best[1])         # Kapsama eşit: vurgu yok.
        self.assertNotIn(5, best[0] | best[1])         # Doğrulanmamışken yanlış kilit karşılaştırılmaz.

    def test_build_report_writes_tables_and_charts(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "sahte_20261108"
            write_run(session / "none_100000", "none", [frame(i) for i in range(60)])
            write_run(session / "csrt_100100", "csrt",
                      [frame(i, None if 20 <= i < 30 else GOOD) for i in range(60)])
            self.assertEqual(sorted(path.name for path in report.find_runs(Path(directory), "sahte")),
                             ["csrt_100100", "none_100000"])
            paths = report.build_report(report.find_runs(Path(directory), "sahte"), quiet=True)
            for path in paths.values():
                self.assertEqual(path.parent, session)
                self.assertGreater(path.stat().st_size, 0, path.name)
            slide = paths["sunum_md"].read_text(encoding="utf-8")
            self.assertLess(slide.index("Yalnız YOLO"), slide.index("CSRT"))

    def test_sessions_stay_separate(self):
        """Aynı video iki kez işlenince her oturumun raporu kendi klasöründe kalır."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "sahte_20261108-100000", root / "sahte_20261108-110000"
            write_run(first / "none_100000", "none", [frame(i) for i in range(60)])
            write_run(first / "csrt_100100", "csrt", [frame(i) for i in range(60)])
            write_run(second / "csrt_110000", "csrt", [frame(i) for i in range(30)])
            # En yeni oturum yalnız kendi kaydını verir; eski oturumdan tracker karışmaz.
            self.assertEqual([path.name for path in report.find_runs(root, "sahte")], ["csrt_110000"])
            self.assertEqual(len(report.runs_in(first)), 2)
            old = report.build_report(report.runs_in(first), quiet=True)
            new = report.build_report(report.runs_in(second), quiet=True)
            self.assertEqual(old["sunum_tablo"].parent, first)
            self.assertEqual(new["sunum_tablo"].parent, second)
            self.assertTrue(old["sunum_tablo"].is_file())
            # Farklı oturumlardan birleştirme hiçbir oturumun raporunu ezmez; kare farkı uyarılır.
            with unittest.mock.patch.object(report, "RECORD_DIRECTORY", root):
                merged = report.build_report([first / "none_100000", second / "csrt_110000"], quiet=True)
            self.assertTrue(merged["sunum_md"].parent.name.startswith("sahte_birlesik_"))
            self.assertIn("kare sayısı farklı", merged["sunum_md"].read_text(encoding="utf-8"))

    def test_new_session_never_reuses_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            first = new_session(Path("sahte.mp4"), Path(directory))
            first.mkdir()
            second = new_session(Path("sahte.mp4"), Path(directory))
            self.assertNotEqual(first, second)
            self.assertTrue(second.name.startswith("sahte_"))
            self.assertTrue(new_session(Path("sahte.mp4"), Path(directory), fps=15).name
                            .startswith("sahte_15fps_"))
            self.assertIn("_29.97fps_", new_session(Path("sahte.mp4"), Path(directory), fps=29.97002997).name)

    def test_newest_session_by_time_not_fps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_run(root / "sahte_60fps_20261108-090000" / "csrt_090000", "csrt", [frame(i) for i in range(10)])
            write_run(root / "sahte_15fps_20261108-100000" / "kcf_100000", "kcf", [frame(i) for i in range(10)])
            write_run(root / "sahte_20261107" / "none_100000", "none", [frame(i) for i in range(10)])
            self.assertEqual([path.name for path in report.find_runs(root, "sahte")], ["kcf_100000"])


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg gerekli")
class RecorderTests(unittest.TestCase):
    def test_writes_video_jsonl_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = Recorder(Path("sahte.mp4"), "csrt", {"kilit": LOCK, "vurus_alani": HIT},
                                directory=Path(directory), codecs=LIVE_CODECS[1:])
            recorder.start_pass(1, 15, 30)
            for index in range(6):
                image = np.full((48, 64, 3), index * 40, dtype=np.uint8)
                record = frame(index)
                record["tracker_kutu"] = (np.int64(1), 2, 3, 4)  # numpy sayısı da yazılabilmeli
                recorder.write(image, record, source_size=(128, 96))
            recorder.end_pass(complete=True)
            recorder.close()

            info, rows = read_recording(recorder.folder)
            self.assertEqual(info["tracker"], "csrt")
            self.assertEqual(info["kodlayici"], "libx264")
            passes = info["gecisler"]
            self.assertEqual(len(passes), 1)
            self.assertTrue(passes[0]["tamam"])
            self.assertEqual((passes[0]["kare"], passes[0]["video_kare"]), (6, 6))
            self.assertEqual(passes[0]["kaynak_boyut"], [128, 96])
            self.assertEqual([row["tip"] for row in rows], ["gecis_basi", *["kare"] * 6, "gecis_sonu"])
            self.assertEqual(rows[1]["tracker_kutu"], [1, 2, 3, 4])

            capture = cv2.VideoCapture(str(recorder.folder / "gecis1.mp4"))
            count = 0
            while capture.grab():
                count += 1
            capture.release()
            self.assertEqual(count, 6)

    def test_open_pass_closed_as_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = Recorder(Path("sahte.mp4"), "kcf", {}, directory=Path(directory),
                                codecs=LIVE_CODECS[1:])
            recorder.start_pass(1, 30, 30)
            recorder.write(np.zeros((48, 64, 3), np.uint8), frame(0), source_size=(64, 48))
            recorder.start_pass(2, 30, 30)  # Yeniden bağlantı: önceki geçiş yarım.
            recorder.close()
            info, rows = read_recording(recorder.folder)
            self.assertEqual([item["tamam"] for item in info["gecisler"]], [False, False])
            self.assertEqual(info["gecisler"][1]["kare"], 0)
            # Yarım son satır okumayı bozmamalı.
            with (recorder.folder / "kareler.jsonl").open("a", encoding="utf-8") as handle:
                handle.write('{"tip": "ka')
            self.assertEqual(len(read_recording(recorder.folder)[1]), len(rows))


if __name__ == "__main__":
    unittest.main()
