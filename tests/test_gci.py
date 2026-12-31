"""python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gci"))
from gci import gci


class TestGCI(unittest.TestCase):
    def test_nasa_example(self):
        """NASA Glenn, Examining Spatial (Grid) Convergence: inlet pressure recovery on three grids."""
        r = gci(0.97050, 0.96854, 0.96178, 2)
        self.assertAlmostEqual(r.order, 1.786170, places=5)
        self.assertAlmostEqual(r.extrapolated, 0.97130, places=5)
        self.assertAlmostEqual(100 * r.gci_fine, 0.103083, places=5)
        self.assertAlmostEqual(100 * r.gci_medium, 0.356249, places=4)

    def test_known_second_order(self):
        r = gci(*(3 + 0.5 * h ** 2 for h in (1, 2, 4)), 2)
        self.assertAlmostEqual(r.order, 2)
        self.assertAlmostEqual(r.extrapolated, 3)

    def test_unequal_ratios(self):
        r = gci(*(3 + 0.5 * h ** 2 for h in (1, 1.5, 2.4)), 1.5, 1.6)
        self.assertAlmostEqual(r.order, 2, places=6)
        self.assertAlmostEqual(r.extrapolated, 3, places=6)

    def test_oscillation_is_flagged(self):
        self.assertTrue(gci(1.00, 1.02, 0.97, 2).oscillating)

    def test_bad_input(self):
        for args in ((1, 1, 2, 2), (1, 2, 3, 1), (1, 2, 3, 2)):
            with self.assertRaises(ValueError):
                gci(*args)


if __name__ == "__main__":
    unittest.main()
