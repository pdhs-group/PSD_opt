"""Small constant-kernel dry runs with an explicit weighted-volume check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


# Run directly from a checkout without installing the historical solver packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wmcpbe import run_agglomeration, run_breakage, run_mixed
from wmcpbe.config import (
    AgglomerationConfig,
    AnalyticalBreakageRate,
    AnalyticalFragments,
    BreakageConfig,
    ExplicitPopulation,
    NumericsConfig,
    RunConfig,
    RunRecipe,
)


def make_recipe(route: str, seed: int) -> RunRecipe:
    """Volumes in m^3, times in seconds; one solid component, fixed Vc."""
    if route not in ("agg", "break", "mix"):
        raise ValueError("route must be agg, break or mix")
    aggregation = None
    fragmentation = None
    if route in ("agg", "mix"):
        aggregation = AgglomerationConfig(
            kernel=3,                    # Constant beta = correction [m^3/s].
            correction=1e-16,
            efficiency=np.array([1.0]),
            size_model=1,
            x_sel=0.310601,
            y_sel=1.06168,
        )
    if route in ("break", "mix"):
        fragmentation = BreakageConfig(
            rate=AnalyticalBreakageRate(
                kernel=1, p1=1.0, p2=1.0, p3=1.0, p4=1.0,
            ),                         # Constant single-particle rate 1/s.
            fragments=AnalyticalFragments(
                kernel=2, v=2.0, q=1.0, cdf_points=1000,
            ),                         # Binary volume-conserving splitting.
        )
    return RunRecipe(
        initial=ExplicitPopulation(
            component_volumes=np.linspace(1e-18, 2e-18, 8)[None, :],
            weights=np.full(8, 2.0),
            control_volume=1e-15,
        ),
        run=RunConfig(
            output_times=np.linspace(0.0, 0.2, 5),
            seed=seed,
            max_events=1000,
            verbose=False,
            debug=False,
        ),
        numerics=NumericsConfig(
            agg_packet_weight=0.5,
            break_packet_weight=0.5,
            exponential_time=True,
            sum_prop_pair=False,
            double_control_volume=False,
        ),
        shear_rate=1.0,
        agglomeration=aggregation,
        breakage=fragmentation,
        reconstruction=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("agg", "break", "mix"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    recipe = make_recipe(args.route, args.seed)
    if args.route == "agg":
        solver = run_agglomeration(recipe)
    elif args.route == "break":
        solver = run_breakage(recipe)
    else:
        solver = run_mixed(recipe)

    state = solver.state
    initial_volume = recipe.initial.component_volumes @ recipe.initial.weights
    final_volume = state.V_flat[:-1, :state.a_tot] @ state.W[:state.a_tot]
    # Relative tolerance covers float64 accumulation over this small event run.
    np.testing.assert_allclose(final_volume, initial_volume, rtol=5e-14, atol=0.0)
    state.validate()
    print(json.dumps({
        "route": args.route,
        "seed": args.seed,
        "active_representatives": state.a_tot,
        "simulated_agglomeration_events": solver.sim_agg_events,
        "simulated_breakage_events": solver.sim_break_events,
        "initial_component_volume_m3": initial_volume.tolist(),
        "final_component_volume_m3": final_volume.tolist(),
        "relative_volume_error": ((final_volume - initial_volume) / initial_volume).tolist(),
        "saved_times_s": solver.t_vec[:len(solver.results.V_save)].tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
