"""Aşama 4: yönlendirme → yatış/yunuslama komutu, sınırlar, irtifa koruması, hedef kaybı."""

import math
import unittest

from uav_detection.command import (AttitudeCommander, Command, Loiter, Telemetry, euler_to_quaternion,
                            has_target)
from uav_detection.config import FLIGHT_DEFAULTS


NO_TARGET = {"tip": "yonlendirme", "hedef": "YOK"}


def guidance(yatay, dikey, ex=None, ey=None, siddet=0.5):
    item = {"tip": "yonlendirme", "yatay": yatay, "dikey": dikey, "siddet": siddet}
    if ex is not None:
        item.update(ex=ex, ey=ey)
    return item


def telemetry(now, alt=100.0, roll=0.0, pitch=0.0, guided=True):
    return Telemetry(now, alt, roll, pitch, guided)


def settle(commander, item, alt=100.0, seconds=3.0, start=0.0, hz=10):
    """Hız sınırına takılmadan son değere ulaşmak için birkaç saniye komut üretir."""
    result = None
    for index in range(round(seconds * hz)):
        now = start + index / hz
        result = commander.update(item, telemetry(now, alt), now)
    return result


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.commander = AttitudeCommander(dict(FLIGHT_DEFAULTS))

    def test_signs_follow_directions(self):
        cases = ((guidance("SAG", "YUKARI", 0.5, 0.5), (15.0, 6.0)),
                 (guidance("SOL", "ASAGI", -0.5, -0.5), (-15.0, -4.0)),
                 (guidance("SAG", "ORTA", 1.0, 0.03), (30.0, 0.0)),
                 (guidance("ORTA", "YUKARI", 0.04, 1.0), (0.0, 12.0)))
        for item, expected in cases:
            with self.subTest(item=item):
                self.assertEqual(self.commander.desired(item), expected)

    def test_orta_zeroes_axis_even_with_error(self):
        self.assertEqual(self.commander.desired(guidance("ORTA", "ORTA", 0.07, -0.07)), (0.0, 0.0))

    def test_old_message_uses_strength(self):
        roll, pitch = self.commander.desired(guidance("SOL", "YUKARI", siddet=0.4))
        self.assertAlmostEqual(roll, -12.0)
        self.assertAlmostEqual(pitch, 4.8)

    def test_limits(self):
        self.assertEqual(self.commander.desired(guidance("SAG", "ASAGI", 1.0, -1.0)), (30.0, -8.0))

    def test_rate_limit_ramps_then_reaches(self):
        item = guidance("SAG", "YUKARI", 1.0, 1.0)
        first = self.commander.update(item, telemetry(0.0), 0.0)
        second = self.commander.update(item, telemetry(0.1), 0.1)
        # İlk adım uçağın gerçek açısından (0) başlar; 0,5 sn × 45°/s = 22,5°.
        self.assertEqual((first.roll_deg, first.pitch_deg), (22.5, 10.0))
        self.assertEqual((second.roll_deg, second.pitch_deg), (27.0, 12.0))
        self.assertEqual(settle(self.commander, item, start=0.2).roll_deg, 30.0)

    def test_quaternion_round_trip(self):
        for roll, pitch in ((0, 0), (30, 0), (-20, 10), (15, -8)):
            w, x, y, z = euler_to_quaternion(roll, pitch)
            self.assertAlmostEqual(w * w + x * x + y * y + z * z, 1.0)
            self.assertAlmostEqual(math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))), roll)
            self.assertAlmostEqual(math.degrees(math.asin(2 * (w * y - z * x))), pitch)


class AltitudeGuardTests(unittest.TestCase):
    def setUp(self):
        self.commander = AttitudeCommander(dict(FLIGHT_DEFAULTS))
        self.down = guidance("SOL", "ASAGI", -1.0, -1.0)

    def test_normal_altitude_allows_nose_down(self):
        result = settle(self.commander, self.down, alt=100)
        self.assertEqual((result.pitch_deg, result.guard), (-8.0, ""))

    def test_buffer_forbids_nose_down(self):
        result = settle(self.commander, self.down, alt=70)  # 60 < 70 < 75
        self.assertEqual((result.roll_deg, result.pitch_deg, result.guard), (-30.0, 0.0, "TAMPON"))

    def test_below_minimum_recovers_until_buffer_top(self):
        result = settle(self.commander, self.down, alt=55)
        self.assertEqual((result.roll_deg, result.pitch_deg, result.guard), (-10.0, 10.0, "KURTARMA"))
        # Histerezis: 65 m'de kurtarma sürer, 75 m'de biter.
        self.assertEqual(self.commander.update(self.down, telemetry(10, 65), 10).guard, "KURTARMA")
        self.assertEqual(self.commander.update(self.down, telemetry(10.1, 76), 10.1).guard, "")

    def test_ceiling_forbids_nose_up(self):
        result = settle(self.commander, guidance("SAG", "YUKARI", 0.5, 1.0), alt=170)
        self.assertEqual((result.pitch_deg, result.guard), (0.0, "TAVAN"))

    def test_stale_telemetry_or_mode_change_sends_nothing(self):
        item = guidance("SAG", "YUKARI", 0.5, 0.5)
        self.assertIsNone(self.commander.update(item, None, 0.0))
        self.assertIsNone(self.commander.update(item, telemetry(0.0), 1.5))
        self.assertIsNone(self.commander.update(item, telemetry(2.0, guided=False), 2.0))


class LostTargetTests(unittest.TestCase):
    def test_start_is_loitering_without_commands(self):
        commander = AttitudeCommander(dict(FLIGHT_DEFAULTS))
        self.assertIsNone(commander.update(NO_TARGET, telemetry(0), 0))
        self.assertIsNone(commander.update(None, telemetry(0.1), 0.1))

    def test_level_flight_then_single_loiter_then_resume(self):
        commander = AttitudeCommander(dict(FLIGHT_DEFAULTS))
        item = guidance("SAG", "YUKARI", 0.5, 0.5)
        settle(commander, item, seconds=1)
        results = [commander.update(NO_TARGET, telemetry(1 + i / 10), 1 + i / 10) for i in range(30)]
        level = [r for r in results if isinstance(r, Command)]
        self.assertTrue(all(r.reason == "DUZ" for r in level))
        self.assertEqual((level[-1].roll_deg, level[-1].pitch_deg), (0.0, 0.0))
        self.assertEqual(len(level), 20)  # duz_ucus_s = 2 sn, 10 Hz
        self.assertIsInstance(results[20], Loiter)
        self.assertTrue(all(r is None for r in results[21:]))
        # Yerden mesaj kesilmesi (None) de hedef yok sayılır; hedef dönünce komut yeniden başlar.
        self.assertIsNone(commander.update(None, telemetry(4.1), 4.1))
        resumed = commander.update(item, telemetry(4.2, roll=-25.0), 4.2)
        self.assertEqual(resumed.reason, "HEDEF")
        self.assertEqual(resumed.roll_deg, -2.5)  # dönüşteki gerçek açıdan (−25°) başlar

    def test_has_target(self):
        self.assertFalse(has_target(None))
        self.assertFalse(has_target(NO_TARGET))
        self.assertTrue(has_target(guidance("ORTA", "ORTA")))


if __name__ == "__main__":
    unittest.main()
