"""Regression checks for incomplete near-edge validation samples.

usage: python -m unittest discover -s core -p "test_*.py"
"""

import unittest

from bcr_validation import mass_sample


class MassSampleTests(unittest.TestCase):
    def test_complete_sample_preserves_values(self):
        sample = mass_sample([1e-7, 2e-7], [
            dict(status="horizon_approach", M_BH=0.031, crossings=4),
            dict(status="horizon_approach", M_BH=0.032, crossings=8),
        ])
        self.assertEqual(sample, dict(eps=[1e-7, 2e-7], M_BH=[0.031, 0.032], crossings=[4, 8]))

    def test_middle_time_limit_and_error_do_not_shift_counts(self):
        timeout = dict(delta=0.05589, status="time_limit", crossings=9, t_end=1000.0)
        error = dict(delta=0.05588, status="error integration failed")
        sample = mass_sample([1e-7, 2e-7, 3e-7, 4e-7], [
            dict(status="horizon_approach", M_BH=0.031, crossings=4),
            timeout,
            error,
            dict(status="horizon_approach", M_BH=0.034, crossings=26),
        ])
        self.assertEqual(list(zip(sample["eps"], sample["M_BH"], sample["crossings"])),
                         [(1e-7, 0.031, 4), (4e-7, 0.034, 26)])
        self.assertEqual(sample["omitted_runs"], [dict(eps=2e-7, **timeout), dict(eps=3e-7, **error)])

    def test_all_incomplete_runs_are_retained_separately(self):
        sample = mass_sample([1e-7], [dict(delta=0.05589, status="error integration failed")])
        self.assertEqual(sample, dict(eps=[], M_BH=[], crossings=[], omitted_runs=[
            dict(eps=1e-7, delta=0.05589, status="error integration failed"),
        ]))


if __name__ == "__main__":
    unittest.main()
