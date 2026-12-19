"""Yer → uçak yönlendirme: yön, şiddet, histerezis, 10 Hz sınırı ve uçakta alım."""

import json
import math
import socket
import threading
import time
import unittest

import numpy as np
import zmq

from uav_detection import messages
from uav_detection.ground_station import LatestFrame, receive_loop
from uav_detection.guidance import GuidanceLink, describe
from uav_detection.lock import LockJudge
from uav_detection.sender import connect
from uav_detection.steering import GuidanceMaker
from uav_detection.transport import send_frame


W, H = 960, 540


def message(x=None, y=None, frame_no=0):
    target = None
    if x is not None:
        target = {"tip": "hedef", "x": x, "y": y, "w": 60, "h": 30, "guven": 0.8,
                  "kaynak": "yolo", "iz_id": None}
    return messages.frame_message(frame_no, 1, frame_no * 33, W, H, target, [], "csrt", "TRACKING")


def at(ex, ey):
    """Normalleştirilmiş sapmadan (ex sağa +, ey yukarı +) piksel konumu."""
    return round(W / 2 + ex * W / 2), round(H / 2 - ey * H / 2)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class DirectionTests(unittest.TestCase):
    def test_center_is_orta_with_zero_strength(self):
        self.assertEqual(GuidanceMaker().make(message(480, 270)),
                         {"tip": "yonlendirme", "yatay": "ORTA", "dikey": "ORTA", "siddet": 0.0,
                          "ex": 0.0, "ey": 0.0})

    def test_axis_errors_are_signed_ratios(self):
        # Sağ üst: ex +, ey + (görüntü y'si aşağı artar). Çapraz hedefte eksenler ayrı.
        result = GuidanceMaker().make(message(720, 135))
        self.assertEqual((result["ex"], result["ey"]), (0.5, 0.5))
        result = GuidanceMaker().make(message(0, 539))
        self.assertEqual((result["ex"], result["ey"]), (-1.0, round(-269 / 270, 3)))

    def test_parser_validates_optional_axis_fields(self):
        base = {"tip": "yonlendirme", "yatay": "SAG", "dikey": "ORTA", "siddet": 0.4}
        self.assertEqual(messages.parse_guidance(json.dumps(base).encode()), base)
        for bad in (1.5, -1.01, "0.3", None, True):
            with self.subTest(bad=bad):
                item = {**base, "ex": 0.2, "ey": bad}
                self.assertIsNone(messages.parse_guidance(json.dumps(item).encode()))

    def test_quadrants_and_image_y_axis(self):
        for (x, y), expected in (((800, 100), ("SAG", "YUKARI")), ((100, 100), ("SOL", "YUKARI")),
                                 ((800, 500), ("SAG", "ASAGI")), ((100, 500), ("SOL", "ASAGI")),
                                 ((800, 270), ("SAG", "ORTA")), ((480, 50), ("ORTA", "YUKARI"))):
            with self.subTest(x=x, y=y):
                result = GuidanceMaker().make(message(x, y))
                self.assertEqual((result["yatay"], result["dikey"]), expected)

    def test_strength_is_distance_to_center(self):
        half_diagonal = math.hypot(W / 2, H / 2)
        self.assertEqual(GuidanceMaker().make(message(0, 0))["siddet"], 1.0)
        self.assertEqual(GuidanceMaker().make(message(959, 539))["siddet"], 1.0)
        self.assertEqual(GuidanceMaker().make(message(700, 270))["siddet"], round(220 / half_diagonal, 2))
        self.assertEqual(GuidanceMaker().make(message(700, 270))["siddet"], 0.4)
        # Çapraz: iki eksenin bileşik uzaklığı.
        self.assertEqual(GuidanceMaker().make(message(600, 360))["siddet"], round(150 / half_diagonal, 2))

    def test_hysteresis(self):
        maker = GuidanceMaker(0.05, 0.08)
        sequence = [(0.06, "ORTA"), (0.09, "SAG"), (0.06, "SAG"), (0.04, "ORTA"), (-0.06, "ORTA"),
                    (-0.09, "SOL"), (-0.06, "SOL"), (0.09, "SAG")]
        for ex, expected in sequence:
            with self.subTest(ex=ex):
                self.assertEqual(maker.make(message(*at(ex, 0)))["yatay"], expected)

    def test_no_target_message_and_reset(self):
        maker = GuidanceMaker()
        maker.make(message(*at(0.2, 0.2)))
        self.assertEqual(maker.make(message()), {"tip": "yonlendirme", "hedef": "YOK"})
        # Histerezis sıfırlandı: 0.06 artık ORTA.
        self.assertEqual(maker.make(message(*at(0.06, 0)))["yatay"], "ORTA")

    def test_output_is_accepted_by_aircraft_parser(self):
        maker = GuidanceMaker()
        for item in (message(800, 100), message(480, 270), message()):
            guidance = maker.make(item)
            self.assertEqual(messages.parse_guidance(json.dumps(guidance).encode()), guidance)
        self.assertEqual(describe({"tip": "yonlendirme", "hedef": "YOK"}), "HEDEF YOK")


class RateTests(unittest.TestCase):
    def test_ten_hz_from_thirty_fps(self):
        clock = FakeClock()
        maker = GuidanceMaker(rate_hz=10, clock=clock)
        sent = []
        for index in range(30):  # 1 sn, 30 FPS
            clock.now = index / 30
            sent.append(maker.update(message(800, 100) if index < 15 else message(), ) is not None)
        self.assertEqual(sum(sent), 10)

    def test_frames_slightly_under_period_still_average_ten_hz(self):
        # Kareler 95 ms arayla gelirse "son gönderimden 100 ms" kuralı ~5 Hz'e düşerdi.
        clock = FakeClock()
        maker = GuidanceMaker(rate_hz=10, clock=clock)
        count = 0
        for index in range(106):  # ~10 sn
            clock.now = index * 0.095
            count += maker.update(message(800, 100)) is not None
        self.assertGreaterEqual(count, 95)


class EndToEndTests(unittest.TestCase):
    def test_ground_sends_guidance_aircraft_receives(self):
        ports = []
        for _ in range(2):
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                ports.append(probe.getsockname()[1])
        net = {"host": "127.0.0.1", "port": ports[0], "komut_port": ports[1],
               "max_frame_bytes": 16 * 1024 * 1024, "timeout_seconds": 2.0}
        latest, stop = LatestFrame(), threading.Event()
        judge = LockJudge({"yatay": 0.25, "dikey": 0.10, "min_boyut": 0.05},
                          {"sure_ms": 4000, "tolerans_ms": 200, "baglanti_zaman_asimi_ms": 1000,
                           "min_kayit_ms": 500})
        thread = threading.Thread(target=receive_loop,
                                  args=(net, latest, stop, judge, GuidanceMaker(rate_hz=60)))
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(3)))
        with zmq.Context() as context, GuidanceLink(context, net) as link, connect(context, net) as client:
            frame = np.zeros((H, W, 3), np.uint8)
            received = []
            for index, item in enumerate((message(800, 100, 0), message(frame_no=1))):
                send_frame(client, frame, item)
                deadline = time.monotonic() + 3
                while len(received) <= index and time.monotonic() < deadline:
                    received += link.poll_all()
                    time.sleep(0.02)
                time.sleep(0.05)  # 60 Hz sınırı: sonraki kare gönderime uygun olsun.
        self.assertEqual(received[0]["yatay"], "SAG")
        self.assertEqual(received[0]["dikey"], "YUKARI")
        self.assertEqual(received[1], {"tip": "yonlendirme", "hedef": "YOK"})
        with latest.lock:
            self.assertEqual(latest.guidance_status, "HEDEF YOK")


if __name__ == "__main__":
    unittest.main()
