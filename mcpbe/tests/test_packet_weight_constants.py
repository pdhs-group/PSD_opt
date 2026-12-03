"""Packet weights are explicit route inputs and retain their physical limits."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wmcpbe.config import (ExplicitPopulation, RunConfig, NumericsConfig, RunRecipe,
    AgglomerationConfig, BreakageConfig, AnalyticalBreakageRate, AnalyticalFragments)
from wmcpbe.routes import create_solver


def recipe(process="breakage", weights=(.25, 2.), *, rate=1., agg_weight=1., break_weight=1.):
    return RunRecipe(
        ExplicitPopulation(np.ones((1, len(weights))), np.array(weights), 1.),
        RunConfig(np.array([0., .05, .1]), 42, 100, strict_checks=True),
        NumericsConfig(agg_weight, break_weight, False, False, False), 1.,
        agglomeration=AgglomerationConfig(3, rate, np.ones(1), 1, .31, 1.06)
            if process in ("agglomeration", "mix") else None,
        breakage=BreakageConfig(AnalyticalBreakageRate(1, rate, 1., rate, 1.),
                               AnalyticalFragments(2, 2., 1., 64))
            if process in ("breakage", "mix") else None,
    )


class TestPacketWeightConstants(unittest.TestCase):
    def test_breakage_delta_uses_direct_constant(self):
        s = create_solver(recipe())
        np.testing.assert_array_equal(s.breakage_cache.packet[:2], (.25, 1.))

    def test_agglomeration_delta_and_packet_are_weight_limited(self):
        s = create_solver(recipe("agglomeration"))
        np.testing.assert_array_equal(s.aggregation_cache.packet[:2], (.25, 1.))
        self.assertEqual(s._compute_agg_dW(0, 1), .25)

    def test_constant_kernel_matches_pair_sum_exactly(self):
        from wmcpbe.kernels.sampling import nb_rebuild_ragg_weighted_pair_delta
        for beta, weights, cap in ((.125, [1., 2., 3., 8.], 1.),
                                   (1.5, [1., 2**43, 3.], 1.),
                                   (.3, [2.5, 3., 8.], 1.), (.125, [1., 2., 3.], 2.),
                                   (1., [2**52, 1., 2.], 1.)):
            weights = np.resize(weights, 128)
            solver = create_solver(recipe("agglomeration", weights, rate=beta, agg_weight=cap))
            w = solver.state.W[:len(weights)]
            radii = solver.state.X[:len(weights)] * .5
            expected = nb_rebuild_ragg_weighted_pair_delta(3, beta, solver.G, radii, w, np.minimum(w, cap))
            np.testing.assert_array_equal(solver.aggregation_cache.rates[:len(w)], expected)

    def test_invalid_packet_constants_fail_at_configuration(self):
        with self.assertRaisesRegex(ValueError, "break_packet_weight"):
            recipe(break_weight=0.)
        with self.assertRaisesRegex(ValueError, "agg_packet_weight"):
            recipe(agg_weight=float("inf"))

    def test_removed_packet_controls_are_unknown_configuration(self):
        with self.assertRaises(TypeError):
            NumericsConfig(1., 1., False, False, False, break_dW_max=1.)


if __name__ == "__main__":
    unittest.main()
