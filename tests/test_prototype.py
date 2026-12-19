"""Ağ sınırları, kaynak okuma ve alıcının yeniden bağlantı davranışı."""

from copy import deepcopy
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np
import zmq

from uav_detection.config import load_config
from uav_detection.fps_control import DEFAULT_FPS, choose_fps, processing_fps
from uav_detection.ground_station import LatestFrame, receive_loop
from uav_detection import messages
from uav_detection.sender import connect
from uav_detection.source import FrameSource
from uav_detection.transport import MAX_MESSAGE_BYTES, ProtocolError, receive_frame, send_frame


DETECTION = {"tip": "tespit", "x": 12, "y": 9, "w": 8, "h": 6, "guven": 0.87}


def frame_message(frame, detections, final=None, frame_no=0):
    height, width = frame.shape[:2]
    return messages.frame_message(frame_no, 1, frame_no * 33, width, height, final, detections,
                                  "none", "KAPALI")


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Beklenen durum zamanında oluşmadı.")


class TransportTests(unittest.TestCase):
    def setUp(self):
        context = self.enterContext(zmq.Context())
        self.receiver = self.enterContext(context.socket(zmq.PULL))
        self.receiver.rcvtimeo = 1000
        self.receiver.bind("inproc://frames")
        self.sender = self.enterContext(context.socket(zmq.PUSH))
        self.sender.sndtimeo = 1000
        self.sender.linger = 0
        self.sender.connect("inproc://frames")

    def test_multipart_roundtrip_with_and_without_detections(self):
        for shade, detections in ((170, [DETECTION, {**DETECTION, "x": 20}]), (50, [])):
            original = np.full((24, 32, 3), shade, np.uint8)
            message = frame_message(original, detections)
            send_frame(self.sender, original, message)
            frame, received = receive_frame(self.receiver)
            np.testing.assert_allclose(frame, original, atol=2)
            self.assertEqual(received, message)
            self.assertEqual(received["tespitler"], detections)

    def test_invalid_parts_rejected(self):
        for parts in ([b"[]"], [b"", b"jpeg"], [b"{}", b""], [b"{}", b"oops"],
                      [b"{", b"jpeg"], [b"[]", b"jpeg"], [b"\xff", b"jpeg"],
                      [b" " * (MAX_MESSAGE_BYTES + 1), b"jpeg"]):
            with self.subTest(lengths=list(map(len, parts))), self.assertRaises(ProtocolError):
                self.sender.send_multipart(parts)
                receive_frame(self.receiver)

    def test_invalid_message_not_sent(self):
        frame = np.zeros((24, 32, 3), np.uint8)
        for broken in ({**frame_message(frame, []), "kare_no": -1},
                       {**frame_message(frame, []), "tespitler": [{**DETECTION, "guven": 2}]}):
            with self.subTest(broken=broken), self.assertRaises(ProtocolError):
                send_frame(self.sender, frame, broken)

    def test_frame_size_must_match_message(self):
        frame = np.zeros((24, 32, 3), np.uint8)
        message = frame_message(np.zeros((48, 64, 3), np.uint8), [])
        send_frame(self.sender, frame, message)
        with self.assertRaises(ProtocolError):
            receive_frame(self.receiver)

    def test_jpeg_limits(self):
        frame = np.zeros((24, 32, 3), np.uint8)
        with self.assertRaises(ProtocolError):
            send_frame(self.sender, frame, frame_message(frame, []), max_bytes=1)
        send_frame(self.sender, frame, frame_message(frame, []))
        with self.assertRaises(ProtocolError):
            receive_frame(self.receiver, max_bytes=1)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="uav-detection-ışık-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_jpg(self, name, value):
        ok, encoded = cv2.imencode(".jpg", np.full((32, 48, 3), value, np.uint8))
        self.assertTrue(ok)
        encoded.tofile(self.root / name)

    def test_unicode_jpg_natural_order(self):
        for name, value in (("10.jpg", 100), ("2.JPG", 20), ("1.jpeg", 10)):
            self.write_jpg(name, value)
        with FrameSource(self.root, 25) as source:
            self.assertEqual([round(float(f.mean())) for f in source], [10, 20, 100])
            self.assertEqual(source.fps, 25)

    def test_unicode_mp4_and_fps(self):
        path = self.root / "uçuş-şğü.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (48, 32))
        self.assertTrue(writer.isOpened())
        try:
            for value in (0, 80, 160):
                writer.write(np.full((32, 48, 3), value, np.uint8))
        finally:
            writer.release()
        with FrameSource(path) as source:
            self.assertEqual(len(list(source)), 3)
            self.assertAlmostEqual(source.fps, 12)
        self.assertFalse(source.capture.isOpened())

    def test_fps_sampling_restarts_with_source(self):
        for index in range(12):
            self.write_jpg(f"{index}.jpg", index * 10)
        for source_fps, target, stride in ((60, 60, 1), (60, 30, 2), (60, 15, 4), (30, 60, 1),
                                           (59.94, 30, 2)):
            with self.subTest(source_fps=source_fps, target=target):
                expected = list(range(0, 120, 10 * stride))
                for _ in range(2):
                    with FrameSource(self.root, source_fps) as source:
                        values = [round(float(frame.mean())) for frame in source.sampled_frames(target)]
                    self.assertEqual(values, expected)

    def test_missing_empty_and_corrupt_sources(self):
        with self.assertRaises(FileNotFoundError):
            FrameSource(self.root / "yok.mp4")
        with self.assertRaises(ValueError):
            FrameSource(self.root)
        (self.root / "broken.jpg").write_bytes(b"not an image")
        with FrameSource(self.root) as source, self.assertRaises(ValueError):
            list(source)

    def test_missing_model_reports_path(self):
        from uav_detection.detector import Detector
        with self.assertRaisesRegex(FileNotFoundError, "Model dosyası"):
            Detector(self.root / "yok.pt", 0.15, 960, "auto")


class FpsChoiceTests(unittest.TestCase):
    """FPS göndericide seçilir; yer istasyonuna sorulmaz."""

    def test_processing_fps_never_exceeds_source(self):
        self.assertEqual(processing_fps(59.94, 15), 15)
        self.assertEqual(processing_fps(25.0, 30), 25.0)

    def test_menu_default_choice_retry_and_quit(self):
        with mock.patch("builtins.input", side_effect=[""]):
            self.assertEqual(choose_fps(), DEFAULT_FPS)
        with mock.patch("builtins.input", side_effect=["45", "15"]), mock.patch("builtins.print"):
            self.assertEqual(choose_fps(), 15)
        with mock.patch("builtins.input", side_effect=["q"]):
            self.assertIsNone(choose_fps())
        with mock.patch("builtins.input", side_effect=EOFError):
            self.assertIsNone(choose_fps())

    def test_sender_flag_skips_menu(self):
        from uav_detection.sender import select_fps
        with mock.patch("builtins.input", side_effect=AssertionError("menü açılmamalı")):
            self.assertEqual(select_fps(30, menus=True), 30)
            self.assertEqual(select_fps(None, menus=False), DEFAULT_FPS)


class ReceiverTests(unittest.TestCase):
    def reserve_network(self):
        net = deepcopy(load_config()["network"])
        with socket.socket() as frames:
            frames.bind(("127.0.0.1", 0))
            net.update(port=frames.getsockname()[1])
        return net

    def test_new_sender_bad_message_and_idle_shutdown(self):
        net = self.reserve_network()
        latest, stop = LatestFrame(), threading.Event()
        thread = threading.Thread(target=receive_loop, args=(net, latest, stop))
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(3)))

        with zmq.Context() as context:
            for count, detections in enumerate(([DETECTION], []), start=1):
                with connect(context, net) as client:
                    client.send_multipart([b"gecersiz"])
                    frame = np.zeros((20, 30, 3), np.uint8)
                    message = frame_message(frame, detections, frame_no=count)
                    send_frame(client, frame, message)
                    wait_until(lambda: latest.received == count)
                    with latest.lock:
                        self.assertEqual(latest.message, message)
        stop.set()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(latest.error)

    def test_legacy_receiver_still_receives_frames(self):
        net = self.reserve_network()
        with zmq.Context() as context, context.socket(zmq.PULL) as receiver:
            receiver.rcvtimeo = 1000
            receiver.bind(f"tcp://127.0.0.1:{net['port']}")
            with connect(context, net) as sender:
                original = np.zeros((20, 30, 3), np.uint8)
                send_frame(sender, original, frame_message(original, []))
                frame, message = receive_frame(receiver)
                self.assertEqual(frame.shape, (20, 30, 3))
                self.assertEqual(message["tespitler"], [])

    def test_occupied_port_reports_error(self):
        net = deepcopy(load_config()["network"])
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            net["port"] = occupied.getsockname()[1]
            latest, stop = LatestFrame(), threading.Event()
            receive_loop(net, latest, stop)
            self.assertTrue(stop.is_set())
            self.assertIsInstance(latest.error, zmq.ZMQError)


class ConfigTests(unittest.TestCase):
    def test_default_paths_resolve_from_config(self):
        config = load_config()
        self.assertTrue(config["source"]["path"].is_file())
        self.assertTrue(config["detector"]["model"].is_file())
        self.assertEqual(config["source"]["path"].name, "hizli.mp4")


if __name__ == "__main__":
    unittest.main()
