# mcpbe

See the [WMCPBE manual](docs/index.md) and the [HTML build instructions](docs/README.md).

The `mcpbe` 0.8 distribution provides the weighted dry-particle and wet
granulation solver. Import the public API from `wmcpbe`. The `mcpbe` package
root exports the same classes and route functions. Dry runs take a `RunRecipe`;
wet runs take a `GranulationRecipe` from `wmcpbe.granulation`.

Install the base distribution from this repository with Python 3.11 and
`python -m pip install ./mcpbe`. It requires NumPy and Numba. For analytical
dry and wet routes there are no model packages or external data to install.
For live fracture and/or an energy surrogate, install the corresponding extra,
e.g. `python -m pip install ./lmc ./breakage-rate-model "./mcpbe[live-lmc,energy]"`
from the repository root. The live extra requires LMC 0.7.1 or later in the
0.7 series. This distinguishes the build containing `lmc_mod` from the older
0.7.0 wheel. Supply the
actual pool directories and trained-model paths in the recipe.

Open `scripts/examples/simple_mcpbe.py` in Spyder. Select one route with
`ROUTE`, set `STRICT_CHECKS = True` for diagnostics, and run the file. The
script gives the units for each physical input and leaves the solved instance
in `solver` for inspection. Its wet example isolates droplet feed. For coupled
collision, breakage, feed and continuous processes use `mcpbe/script/granulation_example.py`.

## Run a dry route

From the repository root, use the project Python environment:

```powershell
& 'C:\Users\px2030\miniforge3\envs\Opt-env\python.exe' mcpbe/script/dry_routes_example.py agg
& 'C:\Users\px2030\miniforge3\envs\Opt-env\python.exe' mcpbe/script/dry_routes_example.py break
& 'C:\Users\px2030\miniforge3\envs\Opt-env\python.exe' mcpbe/script/dry_routes_example.py mix
```

The example uses a small constant-kernel population, checks weighted component
volume conservation and prints event counts. The first execution includes Numba
compilation; it is not a performance benchmark.

Construct a `RunRecipe` from `wmcpbe.config`, then use the matching public route:

| Entry point | Required process configuration |
| --- | --- |
| `run_agglomeration(recipe)` | `agglomeration`, no `breakage` |
| `run_breakage(recipe)` | `breakage`, no `agglomeration` |
| `run_mixed(recipe)` | Both processes |
| `create_solver(recipe)` | Build an initialized run; call `solve()` explicitly |

`RunRecipe` combines one initial population, `RunConfig`, `NumericsConfig`,
`shear_rate`, the selected processes, and optional reconstruction. Choose exactly
one initial-condition type: `ExplicitPopulation`, `GeneratedPopulation`, or
`CDFPopulation`. Explicit input contains only component-volume rows; the solver
constructs its redundant total-volume row. Use a consistent set of units in
initial volumes, control volume, time and kernel coefficients.

`RunConfig.output_times` starts at zero and its last value defines the final
requested time. `RunConfig.max_events` is the event limit. There is no separate
`maxiter`, `t_total`, or private initialization sequence at the public boundary.
Configuration objects are frozen and copy their input arrays. Change a recipe
with `dataclasses.replace` and create a new run.

Each run can be solved once. A second `solve()` raises an error; continuing a
previous trajectory is not implemented. The route functions return the solved
solver, including snapshots, event counters and post-processing methods.
Snapshots now belong to `solver.results` (for example,
`solver.results.V_save`, `.W_save`, `.t_left` and `.t_right`). Particle buffers
belong to `solver.state`; each process owns its rates, packet sizes and sampler
in `solver.aggregation_cache` or `solver.breakage_cache`. Direct users of the
former solver-level snapshot/cache attributes must update these accesses.
The recipe construction and route entry signatures are unchanged.
Check `solver.completed` and `solver.termination_reason` after a single run.
Reaching the end time or an absorbing population completes the run; hitting the
event limit or cancellation leaves an incomplete trajectory. Its current state
can still be inspected, but repeat execution raises an error rather than
aggregating or publishing that truncated trajectory as a completed experiment.

```python
from wmcpbe import create_solver

solver = create_solver(recipe)
solver.solve()
state = solver.state
components = state.V_flat[:-1, :state.a_tot]
weights = state.W[:state.a_tot]
weighted_component_volume = components @ weights
moments, times = solver.calc_moments_over_time()
```

`state.V_flat`, `state.W`, and `state.X` contain capacity buffers. Only the first
`state.a_tot` entries are active. `state.V_flat[-1]` is the component-volume sum;
`state.X` is its equivalent spherical diameter; `state.Vc` is control volume.
Treat runtime buffers as read-only to callers: editing them bypasses rate and
sampler maintenance. Wet granulation requires additional, distinct state and is
not provided by these dry entry points.

## Models and implementation boundaries

| Module | Responsibility |
| --- | --- |
| `config.py`, `routes.py` | Validated recipes and public route entry points |
| `dry/solver.py`, `dry/base.py`, `dry/initialization.py` | Dry solver assembly and initialization |
| `dry/state.py`, `dry/runtime.py` | Dry particle storage, process caches and recorded output |
| `dry/engine.py`, `dry/clock.py` | Event scheduling, packet timing and cross-process rate refresh |
| `dry/aggregation.py`, `dry/breakage.py` | Weighted physical event updates |
| `models/breakage.py`, `kernels/` | Mathematical rates, shared fragment sampling and compiled kernels |
| `models/lmc.py`, `models/energy.py` | Optional live-LMC and energy-model integration |
| `dry/reconstruction.py`, `dry/fenwick.py` | Numerical population reconstruction and weighted sampling |
| `dry/repeats.py`, `dry/postprocessing.py` | Repeated runs, persistence, moments and PSD |

Engine and repeat execution are ordinary functions bound at the solver facade;
they no longer add mixin inheritance. State owns reserve/append/remove/replace
and control-volume duplication. The solver coordinates matching cache changes;
physical process operators maintain only their own process cache.

`RunConfig.strict_checks` defaults to `False`. It disables repeated full-state
scans at internal stage boundaries, while initial input/configuration checks,
shape checks and invalid-rate rejection remain active. Acceptance tests set it
to `True`; strict and fast modes preserve the same arithmetic and RNG stream.

`BreakageConfig.rate` and `.fragments` are independent choices. Rates use
`AnalyticalBreakageRate` or `EnergyBreakageRate`; daughters use
`AnalyticalFragments` or `LiveLMCFragments`. External aggregate models also
require explicit `AggregateParameters`. Mathematical rate evaluation and packet
weight correction are separate. Agglomeration similarly distinguishes collision
frequency from collision acceptance.

Live daughters use the load-driven `lmc_mod.FractureModel`. The NPZ/SQLite
pools supply intact material grids. Pure A parents use the pure B pool geometry
with A bond strengths. Each daughter receives its share of each parent phase
by lattice cell count. One connected component at the end of loading consumes
an attempt and leaves the parent eligible for another independent load history.
Parents smaller than two cell volumes cannot split. The model's retained bond
cost is separate from the energy surrogate used for PBE rates.

`LiveLMCFragments` exposes the load history, AA/AB/BB bond costs, axial
preference, loading axis, nucleation and propagation rates, unloading rule and
stopping fraction. Defaults follow the new LMC smoke case. The aggregate
strengths and gamma come from the recipe. Historical ANN features such as
`fragment_count` and `interaction_breakage` do not prescribe the live fracture.

The active dry mathematical route owns its initialization and kernels and does
not import `pbe_core`, LMC or the energy-model package. External dependencies are
loaded only when their models are selected. Historical unweighted and weighted
sources are archived separately under `mcpbe/src/wmcpbe_old_1126/{mcpbe,wmcpbe}`
in the repository and excluded from the distribution. Earlier diagnostic variants
are under `tmp/mcpbe/src/`. Only for an archival run in a separate process,
prepend the appropriate archive root to the module search path. Historical
validation drivers that import those names still require their archived sources.

## Repeated experiments

Repeats use the initial population and event limit in `solver.recipe`. Each
worker creates a fresh solver from the recipe and its assigned seed; runtime
arrays, RNG state, adapters and reconstruction history are not copied from the
parent. Repeats therefore also work after the parent run has completed.

```python
results, psd = solver.solve_repeats(
    N=2, seeds=[11, 29], workers=2,
    psd_enable=True, psd_basis="volume", psd_x_grid=diameter_grid,
)
```

The result order follows the seed order even if workers finish out of order.
Omitting `seeds` uses `SeedSequence(base_seed).spawn(N)`; `base_seed` defaults to
42 independently of the single-run seed. The return value is always
`(results, psd_info)`, with `psd_info=None` when PSD output is disabled. The caller
must use the usual `if __name__ == "__main__":` guard when starting multiprocessing
from a Windows script.

Disk output requires `workers=1`, `dump_results=True` and an explicit
`dump_directory`. PSD disk output also requires a fixed `psd_x_grid` or
`psd_Q_grid`. It writes moments, time coordinates, seeds and metadata; supplying
an existing output directory replaces those named result files. Old
`solver.dump_pth` and repeat-call initial-condition arguments are removed.

## Numerical changes and validation

- Pure-phase 2D mathematical breakage now uses the same phase dispatch for full
  and single-particle rate evaluation. Previously, those paths could return
  different rates, so affected trajectories intentionally change.
- When all event rates are zero, the unchanged population is recorded at the
  remaining finite output times without drawing random numbers.
- A single weighted representative with positive self-collision propensity is
  rejected: the present agglomeration clock contains `a/(a-1)`. This limit does
  not have a validated one-representative treatment.
- The established event clock and left/right snapshot convention otherwise
  remain explicit. Output times are sampling requests, not a replacement for
  event times. `exponential_time` and `sum_prop_pair` select numerical behavior
  and must not be changed merely to tune speed.

The test suite includes frozen trajectories, conservation checks, model parity,
invalid configurations, route isolation, and per-seed serial/parallel agreement.
Run the relevant tests with the project Python, for example:

```powershell
& 'C:\Users\px2030\miniforge3\envs\Opt-env\python.exe' -m unittest discover -s mcpbe/tests -p 'test_wmcpbe_*.py'
```

S4 now provides `run_granulation(GranulationRecipe(...))` in `wmcpbe.granulation`
and `wmcpbe.routes`: wet events, whole-droplet nucleation, continuous processes,
explicit liquid accounting and wet PSDs. See
[`granulation/README.md`](src/wmcpbe/granulation/README.md) for model mapping,
units, the changed wet coupling clock, acceptance evidence and unsupported
combinations. Run `mcpbe/script/granulation_example.py` in Spyder; use
`run_example(strict_checks=True)` for conservation checks.

The wet clock uses bounded integrated hazard and exact-time snapshots; it does not
promise the student's original trajectories. Dry numerical behavior remains as
specified above. Wet reconstruction and wet external fracture models remain
unsupported. Optimizer integration is a separate project. Shared initialization and identical kernels across
`dpbe`, `qmom` and `wmcpbe` are no longer a development requirement.
