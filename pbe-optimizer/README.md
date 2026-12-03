# pbe-optimizer

Open `examples/fit_case.py` in Spyder for a complete single-candidate evaluation
and a six-trial search. Its configuration selects Excel or HDF5 for equivalent
observations. The example prints its new output directory.

## Connect a simulator

Supply a function `simulate(initial, parameters, seeds, requests) -> ModelOutput`
in the case definition. Treat initial conditions and requests as read-only.
Construct fresh simulation state per evaluation. Return a prediction for each
request name and the effective parameter mapping. Requests carry measurement
times in seconds, the grid, basis and unit. Distribution matrices are
**diameter × time** and scalar series are **time**. Only readers see file paths
and only the objective sees observed values.

The discrete adapter accepts `DiscreteInitial` and native DPBE parameter names.
It supports native-grid scoring or explicit KDE on a measurement grid with a
zero left boundary. The weighted MC adapter accepts the **refactored dry
WMCPBE 0.8 RunRecipe** directly. For example, given a configured dry recipe
and a prepared observation:

```python
from pbe_optimizer import Case, Problem, evaluate
from pbe_optimizer.backends.wmcpbe import simulate

case = Case("breakage", simulate, recipe, {}, (31, 32), (observation,), 1.0)
problem = Problem((case,), ("breakage.rate.p1",), "sum", strict_checks=True)
result = evaluate(problem, {"breakage.rate.p1": 1.0})
```

Here the recipe must contain an analytical breakage rate with field `p1`.
The adapter updates recipe fields by explicit paths, then calls
`create_solver(recipe).solve_repeats(...)` with the specified seeds. A
`Q` request scores the mean CDF over repeats. An `x50` request uses the
solver's median of that mean curve on the requested grid.

## Supply data and weights

`read_case(case, reader, path, specs)` attaches named observations before
search starts. A new reader returns an `Observation` per spec; direct array
construction also works. HDF5 time groups use the `exp_t` attribute and the
number or volume datasets used by the original measurements. Set the
declared diameter unit to the file's unit. To initialize a dry recipe from
measured particles, `read_initial_particles` returns spherical volumes from
`d_agg` in metres, and the measured control volume.

Each observation's metric is evaluated over its selected times and grid.
The case score is the weighted sum of its observations. The problem
aggregates case scores by weighted sum or weighted mean. Specify a weight
of `1/n` for each of n equally weighted replicate observations when their
mean is desired. The former synthetic DPBE extra grid-size division can be
expressed as an observation weight. Repeated experiments and simulation
seeds are independent. The supported metrics are MSE, RMSE, MAE and the
historical column-normalized KL(model, experiment) with its 1e-19 floor.

## Search and recovery

`new_run` creates a new run directory. Define physical bounds with
`("linear", lo, hi)`, `("log", lo, hi)`, `("int", lo, hi)` (both inclusive)
or `("choice", a, b, ...)`. In particular, an old log10 interval
`(-7, -5)` becomes `("log", 1e-7, 1e-5)`.

`run_search(run, total)` advances to a total completed count. For parallel
candidates set `batch_size` at creation, initialize Ray in the entry script
and call `run_search(run, total, use_ray=True)`. The driver commits each score,
the Optuna sampler state and pending candidates together in SQLite. An unfinished
simulation is recomputed from its recorded inputs. Use the original software
environment and external model assets for recovery and replay. Only open trusted
run databases: the problem and search state are serialized Python objects.

`replay(run, trial_number)` returns the full evaluation again.
`warm_candidates` imports candidate values for re-evaluation in a new study;
use `legacy_data_name` and `variables` to project older SQLite rows onto the
new search variables. `confirm` stores a finalist and a baseline under distinct
labels with a separate seed set. The human-readable manifest and individual
trial summaries are in the SQLite `config` and `trials` tables.

