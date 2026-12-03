# Granulation (S4)

`GranulationSolver(GranulationRecipe(...)).solve()` / `run_granulation(recipe)`
run wet aggregation, breakage, droplet nucleation and continuous processes.
The dry `RunRecipe` and wet `GranulationRecipe` are different interfaces.
Run `mcpbe/script/granulation_example.py` in Spyder; all parameters are in the
script. Its values illustrate the route and are not an experimental calibration.
The continuous-only `wet_continuous_example.py` remains useful for ODE checks.

## State and ownership

`WetParticleState` owns solid component volumes (one or two components), weights,
pore volume P, total liquid L, internal liquid I and control volume. Units are
m³, seconds and particle multiplicities. Required bounds are solid > 0, weight > 0,
P,L >= 0 and 0 <= I <= min(P,L). External liquid is L-I. Poreless particles have
P=I=0 and diagnostic saturation zero; NaN is never a particle type.

- solid volume = sum of solid components;
- dry volume = solid + pores;
- hydrodynamic volume = dry + external liquid.

`events.py` changes particle state; models do not reach into another process's
sampler. `solver.py` owns the clock, event selection and full rate refresh.
`nucleation.py` owns the liquid ledger. `solver.results` owns snapshots and PSDs.
The existing analytical fragment sampler, RunConfig and NumericsConfig are reused.
Wet event storage is separate from DryParticleState because their state differs.
There is no kernel registry, legacy mapping, optimizer adapter or extra dependency.

## Source and model mapping

Read-only source:
`D:\Codex_tem\Eric_MA\PSD_opt-thesis-submission\PSD_opt-thesis-submission\mcpbe\src\wmcpbe`.
The following source paths are relative to that directory. Blueprints and the
student's generic kernel-management framework are not runtime dependencies.

| Source | Explicit new model / parameters |
| --- | --- |
| `kernels/aggregation/constant.py`, `sum_kernel.py` | `Collision("constant"/"sum", coefficient=CORR_BETA)`; sum uses dry or hydro volumes derived from the selected radii |
| `aggregation/shear_chin1998.py` | `Collision("shear", CORR_BETA*G)` |
| `aggregation/brownian_tsouris1995.py` | `Collision("brownian", 2*CORR_BETA*kT/(3*viscosity))` |
| `aggregation/eke_darelius2005.py`, `etm_darelius2005.py`, `kinetic_blend.py` | `Collision("kinetic", CORR_BETA*n**c, exponent=3*blend)`; blend 0 = equal speed, 1 = EKE, 2 = ETM |
| `agglomeration_acceptance/fittable.py` | `ProbabilityAcceptance(probability)` |
| `agglomeration_acceptance/stokes_krit.py`, `stokes_dynamik.py`, `stokes_eke_dynamik.py` | `StokesAcceptance(U, viscosity, rho_solid, rho_liquid, roughness, reference_reduced_mass)`; U=U_ref*n**c for dynamic models; explicit reduced mass selects EKE velocity |
| `porosity_growth/volume_mixing.py`, `cone_model.py`, `incomplete_mixing.py` | `PorosityModel(kind, nucleation_porosity, aggregation_factor, breakage_factor)`; volume mixing uses zero factors; incomplete mixing's original collapse fraction is .1 |
| `breakage/power_law.py`, `powerlaw_rumpf.py`, `powerlaw_rumpf_dynamic.py` | `WetBreakageRate(kernel, coefficient=P1, exponent=P2, shear_factor=G or n**c, strength)`; no strength means plain power law |
| `continuous_processes/liquid_internalization.py` | `LiquidInternalization(rate)`; analytical Braumann internalization |
| `continuous_processes/porosity_compression.py`, `porosity_compression_dynamik.py` | `PorosityCompression(rate or rate*n**c, minimum_porosity)` |
| `continuous_processes/porosity_compression_dynamik_rumpf.py` | `RumpfCompression(rate*n**c, minimum_porosity, strength)`; strength frozen within each substep, as in the source |
| `continuous_processes/liq_internalisation_agglomeration.py` | `collision_liquid_transfer=True`; geometric contact internalization and pore-loss externalization |
| `mcpbe_nucleation.py`, `liquid_distribution/uniform_weighted.py` | `LiquidFeed(flow_rate, droplet_volume, start, stop, packet_weight, internal_fraction)`; targets sampled by particle multiplicity |

All kernel paths after the first two rows are under `kernels/`. The effective
coefficients remove duplicate solver/kernel parameter ownership. Supply the same
mixer speed in the explicit formulas; the example shows where each exponent enters.
For kinetic kernels the coefficient has units m**(1+exponent/2)/s. Breakage kernels
1 and 2 are P1 and P1*Vdry; 3 and 4 are P1*shear_factor*Vdry**P2. Rumpf divides these
rates by strength [Pa]; poreless particles are unbreakable under this model.
Compression uses rate [1/s], or rate [Pa/s] divided by Rumpf strength.

`RumpfStrength(primary_diameter, dry_factor, alpha, surface_tension, contact_angle)`
requires the primary diameter explicitly, rather than guessing it from a solver.
Surface tension is N/m, densities kg/m³, viscosity Pa s, angle radians, velocity m/s.
Rumpf uses the source saturation regimes (<.3, .3–.8, >.8). No strength floor,
porosity clamp or base-rate fallback is used. The cone model retains its explicit
.9999 geometric porosity ceiling, and pore loss stops at zero. Pore-capacity
limits externalize liquid; they never remove total liquid.

## Coupling and numerical behavior

The source loop advances an MC event, samples the next clock, then applies
continuous evolution and nucleation. Those operations can change event rates
after the next physical event time has already been chosen. S4 therefore makes
an explicit numerical change: a bounded, piecewise-constant integrated-hazard
clock. This is not a claim of identical student trajectories.

**Accepted approximation (2026-11-11):** the student scheduler was deliberately
constructed with known splitting error. The current bounded clock is also an
approximation: frozen substep rates, split continuous evolution and endpoint
droplet deposition leave time-discretization error. It does not compute an exact
physical event time. Its use is accepted with this limitation; application-specific
step sensitivity remains necessary.

A higher-accuracy reference could integrate the continuous state together with
`dH/dt = lambda(x,t)` and terminate at `H-E = 0` (E is a hazard threshold, not the
time endpoint). The user reports high cost and Jacobian/convergence difficulties
in earlier consideration of a solve_ivp approach. That alternative is not
implemented here, and those difficulties are not a claim about every ODE method.

At each step, compute packet-corrected collision and breakup intensities. Keep
one residual unit-exponential hazard (or 1 when exponential_time=False). Stop
at the earliest event, max_step, requested output, or feed-window boundary.
Advance internalization then compression for that interval. If the hazard is
exhausted, select the MC event using the frozen intensities and evaluate acceptance
on the current wet state. Deposit newly available liquid; apply optional numerical
population control; refresh rates. Otherwise subtract rate*dt and retain the
remaining hazard. Changes in rates never reuse a stale physical waiting time.

The existing pair-packet factors, self-pair term W*(W-1), and a/(a-1)/(2*CV)
normalization are retained. Breakup intensity is W*S/min(packet,W). Continuous
subsystems and the wet engine must have the same max_step and strict_checks.
`sum_prop_pair=True` is rejected: the source's post-event logarithmic-mean clock
cannot be combined with this integrated-hazard clock. The dry clock is unchanged.
Changing max_step or the output grid can change wet trajectories because both
bound continuous steps; use step refinement for each scientific application.

At each requested time, `results.left` is the state after continuous evolution
and before same-time MC/deposition; `results.right` is after those operations.
Both carry the requested physical time and independent arrays. Ledger series
belong to the right snapshots. `results.psd(index, basis="solid"/"dry"/
"hydrodynamic", measure="number"/"volume")` returns diameters and cumulative PSD.
This exact-time convention differs from the dry solver's bracketing convention.

## Liquid and population accounting

Feed flow is m³/s in the **initial** control volume. Its window is [start,stop];
only the overlap with the run is supplied. The ledger retains supplied, deposited
and remainder volumes in that reference volume even after control-volume doubling.
At snapshots:

    initial_CV/current_CV * sum(W*L) + remainder = initial_liquid + supplied

The same scaling preserves each solid component inventory. Whole nominal droplets
accumulate between deposits. Powder is collected by forced physical aggregation
until the selected target can accommodate one droplet by the source criterion
Vdry >= L + droplet_volume. A fractional representative weight changes how many
such droplets are represented, never the volume of an individual nominal droplet.
Multiple hits can put multiple whole droplets in one granule. At feed stop or run
end, the remaining volume becomes one smaller final droplet, with no discarded
small-positive balance. `internal_fraction` explicitly selects initial internal
allocation; pore capacity limits remain physical externalization.

`merge_equal_particles=True` combines only identical intensive wet states by adding
weights. It preserves number and all inventories, unlike physical aggregation.
Approximate merging of different sizes is not introduced. Optional population
duplication doubles arrays and control volume together. `events` is a computational
budget; physical event counters are weighted counts in the initial control volume.

## Errors, supported scope and acceptance

Invalid inputs, nonfinite rates, invalid daughter states, exhausted event budgets,
and the undefined single-representative self-collision clock raise. Strict mode
adds full internal state scans; the default fast mode preserves boundary, shape,
rate and event protections. Neither mode catches errors to switch models.
Wet reconstruction is explicitly unsupported. The migrated wet fragment route uses
AnalyticalFragments; dry ANN/LMC combinations are not implicitly attached to wet
state. The inherited endpoint CDF grid can produce a zero-volume daughter for some
parameters/draws; this is an explicit failure, not a skipped fragment or resample.
No legacy NaN or inferred-initial-porosity compatibility layer is supplied.

The analytical equal-capacity internalization correction from the first S4 batch
remains: P=L=1, I0=.2, k=2, dt=.1 gives .310344827586207, whereas the student's
fallback gives 1. Ordinary unequal-capacity source cases agree to roundoff.

Acceptance commands (project Python):

- `-m unittest discover -s mcpbe/tests -p 'test_*.py' -v`
- `-B mcpbe/tests/validation/compare_granulation_source.py`

The tests cover 1D/2D pair/self events and breakup conservation, complete mixed runs,
source model formulas, liquid windows/remainder, powder collection, zero-MC evolution,
three PSD bases, snapshot ownership, control-volume scaling, strict/fast equality,
seed reproducibility and explicit failures. Convergence has three separate checks:
continuous ODE vs independent integration; first event vs integrated analytical
hazard; full mixed trajectory refinement with the same selected event sequence.
These are solver acceptance checks, not experimental validation or a claim of
statistical equivalence to the original student scheduler. Dry frozen fixtures
are neither regenerated nor expanded. Performance work and optimizer changes are
outside S4.

With collisions enabled, the wet solver recomputes all pair rates and reuses its
dense O(N²) result buffer while the representative count stays constant. With
collisions disabled, the solver allocates no pair matrix. An explicit call to
`intensities()` returns a read-only, zero-stride (N, N) view for that process.
Call `.copy()` if a writable diagnostic matrix is needed.
