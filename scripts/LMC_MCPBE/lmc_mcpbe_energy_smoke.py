# -*- coding: utf-8 -*-
"""One-event 2D smoke test for wmcpbe + aggregate pool + energy model.

Run this file directly from Spyder.  It deliberately uses only breakage and
one event, but requires the real online LMC path to read one aggregate from the
configured pool and the selected energy model to provide the breakage rate.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


def _bootstrap_project_paths() -> None:
    """Make the monorepo source packages importable in a Spyder file run."""
    project_root = Path(__file__).resolve().parents[2]
    source_paths = (
        project_root / "pbe-core" / "src",
        project_root / "lmc" / "src",
        project_root / "breakage-rate-model" / "src",
        project_root / "mcpbe" / "src",
    )
    for path in source_paths:
        if not path.is_dir():
            raise FileNotFoundError(f"Required project source directory is missing: {path}")
        path_text = str(path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)


_bootstrap_project_paths()

from wmcpbe import MCPBESolver  # noqa: E402
from wmcpbe.config import (
    RunRecipe, RunConfig, NumericsConfig, ExplicitPopulation,
    BreakageConfig, AggregateParameters, EnergyBreakageRate, LiveLMCFragments,
)
from wmcpbe.routes import create_solver


# =============================================================================
# Spyder configuration: edit only this section for parameter studies.
# =============================================================================

DATA_ROOT = Path(r"D:\Codex_tem\LMC")
MIXED_BREAKAGE_MODEL_KIND = "ann"  # "mlp", "ann", "powerlaw", or "parametric"
PURE_BREAKAGE_MODEL_KIND = "ann"
MIXED_BREAKAGE_MODEL_PATH = DATA_ROOT / "mixed_ann_model.pkl"
PURE_BREAKAGE_MODEL_PATH = DATA_ROOT / "pure_ann_model.pkl"
MIXED_AGGREGATE_POOL_ROOT = DATA_ROOT
PURE_AGGREGATE_POOL_ROOT = DATA_ROOT / "pure_agg_pool"
PURE_POOL_MAS = 0.5

# This temporary MLP was trained with energy-pool A0=1.0.  Keep this identical
# to the energy model and aggregate-pool lattice-cell scale unless both assets
# are regenerated on a different scale.
LMC_A0_RUNTIME = 1.0

# The currently available temporary model files predate persisted training
# volume metadata.  These bounds are therefore explicit and refer to
# log(V / LMC_A0_RUNTIME), not to raw PBE volume.
MIXED_MODEL_LOGV_BOUNDS = (float(np.log(100.0)), float(np.log(50_000.0)))
PURE_MODEL_LOGV_BOUNDS = (float(np.log(100.0)), float(np.log(50_000.0)))
WARN_MODEL_EXTRAPOLATION = True
WARN_POOL_OUT_OF_BOUNDS = True

# A 2D parent exposes X1.  Set X1 exactly to 1.0 or 0.0 to smoke-test the
# pure phase-1 or phase-2 route, respectively.
PARENT_VOLUME = 1_000.0
X1 = 0.5
INITIAL_PARTICLES = 4

# NO_FRAG and INT_BRE are historical ANN training features. Live fracture
# uses the strengths, gamma and the load configured by LiveLMCFragments.
NO_FRAG = 2
GAMMA = 1.0
INT_BRE = 0.0
DF = 1.8
MAS = 0.1
STR = np.array([1.0, 1.0, 1.0], dtype=float)

# The MLP adapter computes S(V) = E_in(V) / E_need(V).  These parameters are
# intentionally explicit because they set the event-time scale of the PBE.
LAMBDA_E = 1.0
ENERGY_EXPONENT = 1.0
RATE_MIN = 0.0
RATE_MAX = None

# Minimal PBE/event settings.  ``MAX_EVENTS=1`` is intentional: this script is
# an integration smoke test, not a statistically meaningful PBE simulation.
SEED = 42
END_TIME = 10.0
MAX_EVENTS = 1
BREAK_DW_CONST = 1.0
DELTA_CELLS = 0.1
MASS_CONSERVATION_RTOL = 1e-12  # double-precision summation check


def _pool_directory_name(df: float, mas: float) -> str:
    """Mirror the NPZ+SQLite aggregate-pool naming convention."""
    return f"aggregate_pool_Df{str(df).replace('.', 'p')}_MAS{mas:.2f}".replace(".", "p") + "_npz_single"


def _validate_configuration() -> None:
    """Fail before constructing a solver when external assets or controls are invalid."""
    for label, kind, path, root in (
        ("mixed", MIXED_BREAKAGE_MODEL_KIND, MIXED_BREAKAGE_MODEL_PATH, MIXED_AGGREGATE_POOL_ROOT),
        ("pure", PURE_BREAKAGE_MODEL_KIND, PURE_BREAKAGE_MODEL_PATH, PURE_AGGREGATE_POOL_ROOT),
    ):
        if kind not in {"mlp", "ann", "powerlaw", "parametric"}:
            raise ValueError(f"{label}_BREAKAGE_MODEL_KIND must select one of the four trained models.")
        if not path.is_file():
            raise FileNotFoundError(f"Selected {label} energy model does not exist: {path}")
        if not root.is_dir():
            raise FileNotFoundError(f"{label.capitalize()} aggregate-pool root does not exist: {root}")
    expected_pool = MIXED_AGGREGATE_POOL_ROOT / _pool_directory_name(DF, MAS)
    if not expected_pool.is_dir() or not (expected_pool / "pool_index.sqlite").is_file():
        raise FileNotFoundError(
            "No completed NPZ+SQLite aggregate pool matches the selected Df/MAS: "
            f"{expected_pool}"
        )
    if not np.isfinite(PARENT_VOLUME) or PARENT_VOLUME <= 0.0:
        raise ValueError("PARENT_VOLUME must be finite and positive.")
    if not np.isfinite(X1) or not 0.0 <= X1 <= 1.0:
        raise ValueError("X1 must lie in [0, 1] for this 2D smoke test.")
    if INITIAL_PARTICLES < 1 or MAX_EVENTS != 1:
        raise ValueError("INITIAL_PARTICLES must be positive and MAX_EVENTS must remain exactly 1.")
    if NO_FRAG < 2:
        raise ValueError("NO_FRAG must be at least 2.")
    if GAMMA <= 0.0 or LMC_A0_RUNTIME <= 0.0:
        raise ValueError("GAMMA and LMC_A0_RUNTIME must both be positive.")
    if np.asarray(STR, dtype=float).shape != (3,) or not np.all(np.isfinite(STR)):
        raise ValueError("STR must be a finite array with shape (3,).")
    if RATE_MIN < 0.0 or (RATE_MAX is not None and RATE_MAX < RATE_MIN):
        raise ValueError("Breakage-rate bounds are inconsistent.")
    if not np.isfinite(BREAK_DW_CONST) or BREAK_DW_CONST <= 0.0:
        raise ValueError("BREAK_DW_CONST must be finite and positive.")
    pure_pool = PURE_AGGREGATE_POOL_ROOT / _pool_directory_name(DF, PURE_POOL_MAS)
    if not pure_pool.is_dir() or not (pure_pool / "pool_index.sqlite").is_file():
        raise FileNotFoundError(f"No completed pure NPZ+SQLite aggregate pool matches Df/MAS: {pure_pool}")
    for label, bounds_value in (("mixed", MIXED_MODEL_LOGV_BOUNDS), ("pure", PURE_MODEL_LOGV_BOUNDS)):
        logV_bounds = np.asarray(bounds_value, dtype=float)
        if logV_bounds.shape != (2,) or not np.all(np.isfinite(logV_bounds)) or logV_bounds[0] >= logV_bounds[1]:
            raise ValueError(f"{label}_MODEL_LOGV_BOUNDS must be two finite increasing log-volume values.")


def _initial_particle_state() -> tuple[np.ndarray, np.ndarray]:
    """Build identical two-phase particles with unit representative weights."""
    phase_1 = PARENT_VOLUME * X1
    phase_2 = PARENT_VOLUME * (1.0 - X1)
    volumes = np.empty((3, INITIAL_PARTICLES), dtype=float)
    volumes[0, :] = phase_1
    volumes[1, :] = phase_2
    volumes[2, :] = PARENT_VOLUME
    return volumes, np.ones(INITIAL_PARTICLES, dtype=float)


def _build_solver() -> MCPBESolver:
    """Create one explicitly configured live-LMC realization."""
    volumes, weights = _initial_particle_state()
    recipe = RunRecipe(
        initial=ExplicitPopulation(volumes[:2], weights, 1.0),
        run=RunConfig(np.array([0.0, END_TIME]), SEED, MAX_EVENTS, True, strict_checks=True),
        numerics=NumericsConfig(1.0, BREAK_DW_CONST, False, False, False),
        shear_rate=1.0,
        breakage=BreakageConfig(
            rate=EnergyBreakageRate(
                mixed_model_kind=MIXED_BREAKAGE_MODEL_KIND,
                mixed_model_path=str(MIXED_BREAKAGE_MODEL_PATH),
                pure_model_kind=PURE_BREAKAGE_MODEL_KIND,
                pure_model_path=str(PURE_BREAKAGE_MODEL_PATH),
                mixed_logv_bounds=MIXED_MODEL_LOGV_BOUNDS,
                pure_logv_bounds=PURE_MODEL_LOGV_BOUNDS,
                lambda_energy=LAMBDA_E, energy_exponent=ENERGY_EXPONENT,
                rate_min=RATE_MIN, rate_max=RATE_MAX,
                warn_extrapolation=WARN_MODEL_EXTRAPOLATION,
            ),
            fragments=LiveLMCFragments(
                str(MIXED_AGGREGATE_POOL_ROOT), str(PURE_AGGREGATE_POOL_ROOT),
                WARN_POOL_OUT_OF_BOUNDS,
            ),
            aggregate=AggregateParameters(
                strengths=np.asarray(STR), fragment_count=NO_FRAG, gamma=GAMMA,
                fractal_dimension=DF, mixed_mas=MAS, pure_mas=PURE_POOL_MAS,
                cell_volume=LMC_A0_RUNTIME, interaction_breakage=INT_BRE,
                delta_cells=DELTA_CELLS, allow_loops=True, accept_all_cracks=False,
                weighted_start=False, aspect_ratio=1.0,
            ),
        ),
    )
    return create_solver(recipe)


def run_smoke() -> dict[str, object]:
    """Run one real breakage event and verify the energy-model and pool pathways."""
    _validate_configuration()
    solver = _build_solver()
    if solver.lmc_live is None or solver.lmc_breakage_adapter is None:
        raise RuntimeError("Live LMC or energy breakage-rate adapter was not initialized.")

    initial_phase_volume = np.sum(solver.state.V_flat[:2, : solver.state.a_tot], axis=1)
    initial_propensity = float(solver.breakage_cache.sampler.total())
    if not np.isfinite(initial_propensity) or initial_propensity <= 0.0:
        raise FloatingPointError(
            f"Initial total breakage propensity must be finite and positive, got {initial_propensity}."
        )

    adapter = solver.lmc_breakage_adapter
    features, _normalized_volume = adapter._build_features_batch(solver.state)
    predicted_log_energy = adapter._predict_log_energy(features)
    if not np.all(np.isfinite(predicted_log_energy)):
        raise FloatingPointError("Energy model produced non-finite log-energy predictions.")

    try:
        solver.solve()
    finally:
        # ``solve`` already clears the cache on normal completion; ``close``
        # also handles failures before that cleanup point.
        solver.lmc_live.close()

    pool = solver.lmc_live.mixed_pool if 0.0 < X1 < 1.0 else solver.lmc_live.pure_pool
    pool_stats = pool.debug_stats()
    if pool_stats["pool_read_calls"] < 1 or pool_stats["pool_npz_file_opens"] < 1:
        raise RuntimeError("No aggregate-pool sample was read during the breakage event.")
    if solver.sim_break_events != 1.0:
        raise RuntimeError(
            f"Expected exactly one simulated breakage event, got {solver.sim_break_events}."
        )

    final_phase_volume = np.sum(solver.state.V_flat[:2, : solver.state.a_tot], axis=1)
    if not np.allclose(
        final_phase_volume,
        initial_phase_volume,
        rtol=MASS_CONSERVATION_RTOL,
        atol=0.0,
    ):
        raise RuntimeError(
            "Phase-wise volume was not conserved by the live-LMC breakage event: "
            f"initial={initial_phase_volume}, final={final_phase_volume}."
        )

    result = {
        "initial_particles": int(INITIAL_PARTICLES),
        "final_particles": int(solver.state.a_tot),
        "initial_total_breakage_propensity": initial_propensity,
        "simulated_breakage_events": float(solver.sim_break_events),
        "real_breakage_events": float(solver.real_break_events),
        "initial_phase_volume": initial_phase_volume,
        "final_phase_volume": final_phase_volume,
        "mixed_energy_model_active_features": tuple(adapter.mixed_model.active_feature_names),
        "pure_energy_model_active_features": tuple(adapter.pure_model.active_feature_names),
        "log_energy_range": (
            float(np.min(predicted_log_energy)),
            float(np.max(predicted_log_energy)),
        ),
        "pool_stats": pool_stats,
    }
    print("Smoke test passed.")
    for name, value in result.items():
        print(f"  {name}: {value}")
    return result


if __name__ == "__main__":
    SMOKE_RESULT = run_smoke()
