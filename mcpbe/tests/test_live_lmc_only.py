"""Tests for the active live-LMC-only fragmentation interface."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
import sys
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
for source_path in (
    PROJECT_ROOT / "pbe-core" / "src",
    PROJECT_ROOT / "lmc" / "src",
    PROJECT_ROOT / "breakage-rate-model" / "src",
    PROJECT_ROOT / "mcpbe" / "src",
):
    source_text = str(source_path)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)

from wmcpbe.config import AggregateParameters, LiveLMCFragments
from lmc.grid import GridFactory
from lmc_mod.smoke import model_for
from lmc_mod import analyze
from wmcpbe.models import lmc as lmc_adapter  # noqa: E402
from wmcpbe.models.lmc import LMCLiveAdapter, LMCLiveUnbreakable
from wmcpbe.models.breakage import LiveLMCFragmentModel, AnalyticalFragmentModel
from test_packet_weight_constants import recipe, create_solver  # noqa: E402


def _minimal_live_adapter():
    cfg = LiveLMCFragments("unused-mixed-pool", "unused-pure-pool", False)
    agg = AggregateParameters(np.array([.5, .8, 1.]), 2, 8., 1.8, .1, .5, 1.,
                              0., .1, True, False, False, 1.)
    return LMCLiveAdapter(cfg, agg, True)


class TestLiveLMCOnly(unittest.TestCase):
    def test_module_exposes_only_live_adapter(self) -> None:
        self.assertTrue(hasattr(lmc_adapter, "LMCLiveAdapter"))
        self.assertTrue(hasattr(lmc_adapter, "LMCLiveUnbreakable"))
        for removed_name in (
            "LMCBaseAdapter",
            "LMCTableAdapter",
            "LMCRankAdapter",
            "LMCCopulaAdapter",
            "LMCFlowAdapter",
        ):
            self.assertFalse(hasattr(lmc_adapter, removed_name), removed_name)

    def test_removed_offline_configuration_is_not_an_api_option(self):
        from wmcpbe.config import LiveLMCFragments
        with self.assertRaises(TypeError):
            LiveLMCFragments("mixed", "pure", False, use_lmc_pre_model=False)

    def test_small_live_parent_is_unbreakable_without_uniform_fallback(self) -> None:
        adapter = _minimal_live_adapter()
        with self.assertRaises(LMCLiveUnbreakable):
            adapter.sample_one_shot(np.array([1.0]), np.random.default_rng(3))

        model = LiveLMCFragmentModel(adapter)
        status, fragments = model.sample(np.array([1.0]), np.random.default_rng(42))
        self.assertEqual(status, "disable")
        self.assertEqual(fragments, [])

        solver = create_solver(recipe(weights=(1.0,)))
        solver.fragment_model = model
        solver._do_one_break()
        self.assertEqual(float(solver.breakage_cache.rates[0]), 0.0)
        self.assertEqual(float(solver.breakage_cache.packet[0]), 0.0)
        self.assertEqual(solver._last_break_dW, 0.0)

    def test_same_grid_and_seed_as_direct_fracture_model(self):
        adapter = _minimal_live_adapter()
        mixed_grid = np.tile([1, 1, 2, 2], (4, 1))
        pure_grid = np.full((4, 4), 2)
        for parent in (np.array([10., 14.]), np.array([24., 0.]),
                       np.array([0., 24.]), np.array([24.])):
            mixed = np.all(parent > 0) and parent.size == 2
            material = mixed_grid if mixed else pure_grid
            pool = adapter.mixed_pool if mixed else adapter.pure_pool
            hb, vb, _ = GridFactory._build_bonds_from_M(material)
            pool.sample_grid = Mock(return_value=(material, hb, vb))
            rng = np.random.default_rng(21)
            children, cost = adapter.sample_one_shot(parent, rng)
            stream = np.random.default_rng(21)
            local = np.random.default_rng(stream.integers(0, 2**31 - 1))
            self.assertEqual(stream.bit_generator.state, rng.bit_generator.state)
            args = pool.sample_grid.call_args.args
            self.assertEqual(args[:4], (1.8, .1 if mixed else .5, 24., 10./24 if mixed else 0.))
            physical_grid = material if mixed or parent[0] == 0 else np.ones_like(material)
            model = model_for(physical_grid, strength=(.5, .8, 1.))
            record, = model.run([local.integers(0, 2**31 - 1)], parallel=False)
            report = analyze(model, record, strict_checks=True)
            self.assertEqual(cost, report["cost_retained"])
            self.assertGreater(len(children), 1)
            expected = np.zeros((len(children), len(parent)))
            for col, name in enumerate(("fragment_phase_A", "fragment_phase_B")[:len(parent)]):
                if parent[col]:
                    counts = np.asarray(report[name])
                    expected[:, col] = counts / counts.sum() * parent[col]
            np.testing.assert_array_equal(children, expected)
            np.testing.assert_allclose(expected.sum(axis=0), parent, rtol=1e-15)

    def test_load_without_split_keeps_parent_eligible(self):
        adapter = _minimal_live_adapter()
        adapter.fragments = replace(adapter.fragments, load_amplitudes=(0.,))
        grid = np.full((2, 2), 2)
        hb, vb, _ = GridFactory._build_bonds_from_M(grid)
        adapter.pure_pool.sample_grid = Mock(return_value=(grid, hb, vb))
        r = recipe(weights=(1.,))
        r = replace(r, initial=replace(r.initial, component_volumes=np.array([[4.]])))
        solver = create_solver(r)
        solver.fragment_model = LiveLMCFragmentModel(adapter)
        before = solver.breakage_cache.sampler.total()
        self.assertGreater(before, 0.)
        for _ in range(2):
            self.assertFalse(solver._do_one_break())
            self.assertEqual(solver.state.a_tot, 1)
            self.assertEqual(solver.breakage_cache.sampler.total(), before)
            self.assertEqual(solver._last_break_dW, 0.)
        self.assertEqual(adapter.pure_pool.sample_grid.call_count, 2)
        clock = replace(r.run, output_times=np.array([0., 3.]), max_events=8)
        solver = create_solver(replace(r, run=clock))
        solver.fragment_model = LiveLMCFragmentModel(adapter)
        solver.solve()
        self.assertTrue(solver.completed)
        self.assertEqual(solver.state.a_tot, 1)
        self.assertEqual(solver.real_break_events, 0.)
        self.assertEqual(solver.sim_break_events, 0.)
        self.assertGreater(adapter.pure_pool.sample_grid.call_count, 2)
        rng = np.random.default_rng(3)
        adapter.sample_one_shot([4.], rng, seed=42)
        self.assertEqual(rng.bit_generator.state, np.random.default_rng(3).bit_generator.state)

    def test_invalid_pool_grid_raises(self):
        adapter = _minimal_live_adapter()
        grid = np.full((2, 2), 2)
        hb, vb, _ = GridFactory._build_bonds_from_M(grid)
        adapter.mixed_pool.sample_grid = Mock(return_value=(grid, hb, vb))
        with self.assertRaisesRegex(ValueError, "missing a parent phase"):
            adapter.sample_one_shot([3., 1.], np.random.default_rng(2))
        hb[0, 0] = -1
        adapter.pure_pool.sample_grid = Mock(return_value=(grid, hb, vb))
        with self.assertRaisesRegex(ValueError, "intact"):
            adapter.sample_one_shot([4.], np.random.default_rng(2))

    def test_analytical_path_remains_available_when_live_lmc_is_disabled(self) -> None:
        model = AnalyticalFragmentModel(dim=1, kernel=2, v=2., q=1., fragment_count=2.)
        status, fragments = model.sample(np.array([8.0]), np.random.default_rng(17))

        self.assertEqual(status, "ok")
        self.assertGreaterEqual(len(fragments), 2)
        self.assertTrue(all(float(np.sum(fragment)) > 0.0 for fragment in fragments))
        self.assertAlmostEqual(sum(float(np.sum(fragment)) for fragment in fragments), 8.0)


if __name__ == "__main__":
    unittest.main()
