"""Lucas–Kanade: kutu taşıma, ileri-geri hatasıyla düşme ve iç bölgeden köşe seçimi."""

import unittest

import numpy as np

from uav_detection.tracking import trackers


HEIGHT, WIDTH = 540, 960
BOX = (300, 200, 100, 60)


def textured(seed=0, shift=(0, 0), box=BOX):
    """Gri zemin üzerinde kutu kadar gürültü dokusu; shift kadar kaydırılmış."""
    frame = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
    x, y, w, h = box
    patch = np.random.default_rng(seed).integers(0, 256, (h, w, 1), dtype=np.uint8)
    frame[y + shift[1]:y + shift[1] + h, x + shift[0]:x + shift[0] + w] = patch
    return frame


class LucasKanadeTests(unittest.TestCase):
    def setUp(self):
        self.tracker = trackers.LucasKanade()

    def test_box_follows_shifted_texture(self):
        self.assertTrue(self.tracker.init(textured(), BOX))
        ok, box = self.tracker.update(textured(shift=(5, 3)))
        self.assertTrue(ok)
        np.testing.assert_allclose(box[:2], (305, 203), atol=0.5)
        np.testing.assert_allclose(box[2:], BOX[2:])

    def test_unrelated_frame_fails_instead_of_drifting(self):
        self.assertTrue(self.tracker.init(textured(seed=0), BOX))
        ok, box = self.tracker.update(textured(seed=1))
        self.assertFalse(ok)
        self.assertIsNone(box)

    def test_flat_target_fails(self):
        self.assertTrue(self.tracker.init(textured(), BOX))
        ok, _ = self.tracker.update(np.full((HEIGHT, WIDTH, 3), 128, np.uint8))
        self.assertFalse(ok)

    def test_corners_come_from_inner_region(self):
        self.assertTrue(self.tracker.init(textured(), BOX))
        x, y, w, h = BOX
        dx, dy = w * trackers.LucasKanade.INNER_MARGIN, h * trackers.LucasKanade.INNER_MARGIN
        points = self.tracker.points.reshape(-1, 2)
        self.assertTrue(np.all(points[:, 0] >= x + dx - 1) and np.all(points[:, 0] <= x + w - dx))
        self.assertTrue(np.all(points[:, 1] >= y + dy - 1) and np.all(points[:, 1] <= y + h - dy))

    def test_small_box_still_initialises(self):
        small = (400, 300, 20, 20)
        self.assertTrue(self.tracker.init(textured(box=small), small))
        ok, box = self.tracker.update(textured(box=small, shift=(2, 1)))
        self.assertTrue(ok)
        np.testing.assert_allclose(box[:2], (402, 301), atol=0.5)


if __name__ == "__main__":
    unittest.main()
