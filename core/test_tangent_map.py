"""Regression checks for the return map's initial section domain.

usage: python -m unittest discover -s core -p "test_*.py"
"""

import unittest

import numpy as np

import bcr5
import n_shells as N
from tangent_map import TwoShellMap, _section_admissible


class SectionDomainTests(unittest.TestCase):
    def setUp(self):
        self.map = TwoShellMap(m=bcr5.M)

    def assert_squared_potentials_allow(self, x):
        R, mid = x
        for i, (lo, hi) in enumerate(((self.map.Min, mid), (mid, self.map.Mt))):
            shell = N.Shell(str(i), self.map.m[i], self.map.w[i])
            self.assertLess(N.potential(R, lo, hi, shell), 0.0)

    def assert_forbidden(self, x):
        info = self.map.info(x)
        self.assertEqual(info["status"], 1)
        self.assertEqual(info["time"], 0.0)
        self.assertEqual(info["crossings"], 0)
        with self.assertRaisesRegex(RuntimeError, "forbidden start"):
            self.map(x, tangent=True)

    def test_negative_exterior_lapse_is_rejected_before_crossing(self):
        x = [0.057, 0.023]
        self.assert_squared_potentials_allow(x)
        self.assertGreater(N.f(x[0], x[1]), 0.0)
        self.assertLess(N.f(x[0], self.map.Mt), 0.0)
        self.assert_forbidden(x)

    def test_squared_potentials_do_not_admit_wrong_junction_branches(self):
        for mid in (-0.018, 0.048):
            with self.subTest(mid=mid):
                x = [0.8, mid]
                self.assert_squared_potentials_allow(x)
                self.assertTrue(all(N.f(x[0], mass) > 0 for mass in (0.0, mid, 0.03)))
                self.assert_forbidden(x)

    def test_invalid_coordinates_are_rejected_without_evolution(self):
        for x in ([0.0, 0.015], [-0.8, 0.015], [np.nan, 0.015],
                  [np.inf, 0.015], [0.8, np.nan], [0.8, np.inf]):
            with self.subTest(x=x):
                self.assert_forbidden(x)

    def test_turning_point_is_excluded_from_head_on_chart(self):
        m, w = np.array([0.5, 0.05]), np.zeros(2)
        x = np.array([1.0, 0.875])
        self.assertEqual(N.potential(1.0, 0.5, 0.875, N.Shell("A", 0.5, 0.0)), 0.0)
        self.assertFalse(_section_admissible(x, m, w, 0.5, 0.95))

    def test_unequal_shells_and_nonzero_inner_mass_are_supported(self):
        self.assertTrue(_section_admissible(
            np.array([0.8, 0.018]), np.array([0.007, 0.009]),
            np.array([0.2, 0.1]), 0.001, 0.03,
        ))

    def test_valid_control_returns_with_finite_tangent(self):
        x, derivative = self.map([0.8, 0.018], tangent=True)
        self.assertTrue(np.all(np.isfinite(derivative)))
        self.assertTrue(_section_admissible(x, self.map.m, self.map.w, self.map.Min, self.map.Mt))
        self.assertEqual(self.map.info([0.8, 0.018])["status"], 0)


if __name__ == "__main__":
    unittest.main()
