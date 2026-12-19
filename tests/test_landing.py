"""Menüde Q → iniş görevi: yaklaşma noktaları pistin gerisinde, ev noktasına NAV_LAND."""

import math
import unittest
from unittest import mock

from uav_detection import sender
from uav_detection.config import FLIGHT_DEFAULTS
from uav_detection.flight import M, landing_mission, offset


def distance_bearing(lat1, lon1, lat2, lon2):
    north = (lat2 - lat1) * 111_320
    east = (lon2 - lon1) * 111_320 * math.cos(math.radians(lat1))
    return math.hypot(north, east), math.degrees(math.atan2(east, north)) % 360


class LandingMissionTest(unittest.TestCase):
    HOME = (-35.363261, 149.165230)

    def test_offset_round_trip(self):
        lat, lon = offset(*self.HOME, 90, 1000)
        distance, bearing = distance_bearing(*self.HOME, lat, lon)
        self.assertAlmostEqual(distance, 1000, delta=0.5)
        self.assertAlmostEqual(bearing, 90, delta=0.1)

    def test_approach_behind_runway_then_land_at_home(self):
        cfg = dict(FLIGHT_DEFAULTS)
        items = landing_mission(*self.HOME, 353, cfg)
        self.assertEqual([item[0] for item in items],
                         [M.MAV_CMD_NAV_WAYPOINT, M.MAV_CMD_NAV_WAYPOINT, M.MAV_CMD_NAV_WAYPOINT,
                          M.MAV_CMD_NAV_LAND])
        self.assertEqual(items[3][1:], (*self.HOME, 0.0))
        for item, factor in ((items[1], 2), (items[2], 1)):
            distance, bearing = distance_bearing(*self.HOME, item[1], item[2])
            self.assertAlmostEqual(distance, factor * cfg["inis_yaklasma_m"], delta=1)
            self.assertAlmostEqual(bearing, 173, delta=0.1)  # pist yönünün tersi
            self.assertEqual(item[3], factor * cfg["inis_yaklasma_irtifa_m"])


class QKeyTest(unittest.TestCase):
    def test_q_detected_and_other_keys_swallowed(self):
        keys = ["a", "Q"]
        fake = mock.Mock(kbhit=lambda: bool(keys), getwch=lambda: keys.pop(0))
        with mock.patch.object(sender, "msvcrt", fake):
            self.assertTrue(sender.q_pressed())
            self.assertFalse(sender.q_pressed())

    def test_without_msvcrt(self):
        with mock.patch.object(sender, "msvcrt", None):
            self.assertFalse(sender.q_pressed())


if __name__ == "__main__":
    unittest.main()
