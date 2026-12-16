"""Parameters of BCR's Fig. 5 example (BCR-5), shared by every BCR-5 script.

Two identical shells with w = 0.2, region masses 0, 0.015, 0.03 (inside, between, outside), both starting at R = 1.
The shell mass is the value in BCR's original code and data, the type (ii) formula m = 0.9*20^(-2w)*0.03
= 0.0081461380543...; BCR's paper prints m = 0.00815. No side effects on import (bcr_crossings.py uses the reference
solver and does not import common.py)."""

W = 0.2
M = 0.9 * 20 ** (-2 * W) * 0.03
MASSES = [0.0, 0.015, 0.03]
