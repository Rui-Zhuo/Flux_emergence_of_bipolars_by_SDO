"""Analytic checks of coordinate derivatives and the mixed Poisson projection."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils_field_analyse import calc_field_divergence, calc_field_gradient
from plot_divergence_cleaning import divergence

spec = importlib.util.spec_from_file_location(
    "mixed_solver", ROOT / "poisson-master" / "solve_divergence_mixed_bc.py")
solver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solver)


class SignedCoordinateTests(unittest.TestCase):
    def test_linear_fields(self):
        for dz in (0.7, -0.7):
            x, y, z = np.meshgrid(np.arange(9)*0.4, np.arange(8)*0.6,
                                  np.arange(7)*dz, indexing="ij")
            b = (2*x, 3*y, 4*z)
            actual = calc_field_divergence(*b, x, y, z)
            np.testing.assert_allclose(actual[1:, 1:, 1:], 9, atol=1e-12)
            np.testing.assert_allclose(divergence(b, (0.4, 0.6, dz)), 9, atol=1e-12)
            gradient = calc_field_gradient(2*x+3*y+4*z, x, y, z)
            for axis, expected in zip(gradient, (2, 3, 4)):
                np.testing.assert_allclose(axis[:-1, :-1, :-1], expected, atol=1e-12)
            zero = calc_field_divergence(x, y, -2*z, x, y, z)
            np.testing.assert_allclose(zero[1:, 1:, 1:], 0, atol=1e-12)

    def test_projection_and_boundaries(self):
        for dz in (0.7, -0.7):
            x, y, z = np.meshgrid(np.arange(9)*0.4, np.arange(8)*0.6,
                                  np.arange(7)*dz, indexing="ij")
            b = (x*x, y*y, z*z)
            rhs = solver.backward_divergence(*b, 0.4, 0.6, dz)
            psi = solver.solve_mixed_poisson(rhs, 0.4, 0.6, dz)
            grad = solver.forward_gradient(psi, 0.4, 0.6, dz)
            clean = tuple(c-g for c, g in zip(b, grad))
            residual = solver.backward_divergence(*clean, 0.4, 0.6, dz)
            np.testing.assert_allclose(residual[1:-1,1:-1,1:-1], 0, atol=1e-10)
            np.testing.assert_allclose(clean[2][:-1,:-1,0], b[2][:-1,:-1,0], atol=1e-12)
            for face in (psi[0], psi[-1], psi[:,0], psi[:,-1], psi[:,:,-1]):
                np.testing.assert_array_equal(face, 0)


if __name__ == "__main__":
    unittest.main()
