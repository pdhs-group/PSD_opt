"""Explicit, serializable recipes for the dry weighted Monte Carlo routes."""
from __future__ import annotations

from dataclasses import dataclass, fields
import numpy as np


def _array(owner, name, *, ndim):
    value = np.array(getattr(owner, name), dtype=float, copy=True)
    if value.ndim != ndim or value.size == 0 or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a nonempty finite {ndim}D array")
    value.setflags(write=False)
    object.__setattr__(owner, name, value)
    return value


def _positive(value, name, *, zero=False):
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")


def _integer(value, name, *, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class _ArrayConfig:
    def __reduce__(self):
        # Numpy pickle does not retain readonly flags; rebuild through validation.
        return type(self), tuple(getattr(self, field.name) for field in fields(self))


@dataclass(frozen=True)
class ExplicitPopulation(_ArrayConfig):
    component_volumes: np.ndarray
    weights: np.ndarray
    control_volume: float
    compression_count: int = 0
    compression_basis: str = "Q3"

    def __post_init__(self):
        v = _array(self, "component_volumes", ndim=2)
        w = _array(self, "weights", ndim=1)
        if v.shape[0] not in (1, 2) or v.shape[1] != w.size:
            raise ValueError("component_volumes must have 1 or 2 rows and one column per weight")
        if np.any(v < 0) or np.any(v.sum(axis=0) <= 0) or np.any(w <= 0):
            raise ValueError("particles require nonnegative components, positive total volumes and weights")
        _positive(self.control_volume, "control_volume")
        _integer(self.compression_count, "compression_count", minimum=0)
        if self.compression_basis not in ("Q0", "Q3"):
            raise ValueError("compression_basis must be Q0 or Q3")
        if self.compression_count > 0 and not np.all(w == 1):
            raise ValueError("initial quantile compression currently requires unit input weights")

    @property
    def dim(self):
        return self.component_volumes.shape[0]


@dataclass(frozen=True)
class GeneratedPopulation(_ArrayConfig):
    concentrations: np.ndarray
    diameters: np.ndarray
    distributions: tuple[str, ...]
    sigmas: np.ndarray
    particle_count: int
    compression_count: int = 0
    compression_basis: str = "Q3"

    def __post_init__(self):
        c = _array(self, "concentrations", ndim=1)
        d = _array(self, "diameters", ndim=1)
        sig = _array(self, "sigmas", ndim=1)
        object.__setattr__(self, "distributions", tuple(self.distributions))
        if c.size not in (1, 2) or d.shape != c.shape or sig.shape != c.shape or len(self.distributions) != c.size:
            raise ValueError("generated population fields must have matching dimensions of 1 or 2")
        if np.any(c < 0) or c.sum() <= 0 or np.any(d <= 0) or np.any(sig < 0):
            raise ValueError("invalid generated population concentration, diameter or sigma")
        if any(p not in ("mono", "norm", "weibull") for p in self.distributions):
            raise ValueError("distributions must be mono, norm or weibull")
        _integer(self.particle_count, "particle_count")
        _integer(self.compression_count, "compression_count", minimum=0)
        if self.compression_basis not in ("Q0", "Q3"):
            raise ValueError("compression_basis must be Q0 or Q3")

    @property
    def dim(self):
        return self.concentrations.size


@dataclass(frozen=True)
class CDFPopulation(_ArrayConfig):
    x_grid: np.ndarray
    cdf: np.ndarray
    basis: str
    n_ref: int
    target_n: int
    control_volume: float
    total_volume: float | None = None

    def __post_init__(self):
        x = _array(self, "x_grid", ndim=1)
        q = _array(self, "cdf", ndim=1)
        if x.size < 2 or x.shape != q.shape or np.any(x < 0) or np.any(np.diff(x) <= 0):
            raise ValueError("CDF requires at least two strictly increasing nonnegative diameters")
        if np.any(np.diff(q) < 0) or q[0] < 0 or q[-1] != 1 or np.unique(q).size < 2:
            raise ValueError("CDF must be nondegenerate, monotone, and normalized to 1")
        if x[0] == 0 and q[0] != 0:
            raise ValueError("a zero-diameter grid boundary cannot carry positive particle probability")
        if self.basis not in ("number", "volume"):
            raise ValueError("CDF basis must be number or volume")
        _integer(self.n_ref, "n_ref")
        _integer(self.target_n, "target_n")
        _positive(self.control_volume, "control_volume")
        if self.basis == "volume":
            if self.total_volume is None:
                raise ValueError("volume CDF requires total_volume")
            _positive(self.total_volume, "total_volume")
        elif self.total_volume is not None:
            raise ValueError("total_volume is only used by volume CDF initialization")

    @property
    def dim(self):
        return 1


@dataclass(frozen=True)
class AgglomerationConfig(_ArrayConfig):
    kernel: int
    correction: float
    efficiency: np.ndarray
    size_model: int
    x_sel: float
    y_sel: float

    def __post_init__(self):
        a = _array(self, "efficiency", ndim=1)
        if self.kernel not in (1, 2, 3, 4) or self.size_model not in (1, 2):
            raise ValueError("unsupported agglomeration kernel or size model")
        if np.any(a < 0) or np.any(a > 1):
            raise ValueError("efficiency must be between 0 and 1")
        _positive(self.correction, "correction", zero=True)
        if not np.all(np.isfinite((self.x_sel, self.y_sel))):
            raise ValueError("size dependence parameters must be finite")


@dataclass(frozen=True)
class AnalyticalBreakageRate:
    kernel: int
    p1: float
    p2: float
    p3: float
    p4: float
    volume_basis: str | None = None

    def __post_init__(self):
        if self.kernel not in (1, 2, 3, 4):
            raise ValueError("unsupported breakage rate kernel")
        if not np.all(np.isfinite((self.p1, self.p2, self.p3, self.p4))):
            raise ValueError("breakage rate coefficients must be finite")
        _positive(self.p1, "p1", zero=True)
        _positive(self.p3, "p3", zero=True)
        if self.kernel == 2:
            if self.volume_basis not in ("total", "component_product"):
                raise ValueError("breakage rate kernel 2 requires volume_basis='total' or 'component_product'")
        elif self.volume_basis is not None:
            raise ValueError("volume_basis is only used by breakage rate kernel 2")


@dataclass(frozen=True)
class AnalyticalFragments:
    kernel: int
    v: float
    q: float
    cdf_points: int = 1000

    def __post_init__(self):
        if self.kernel not in (1, 2, 3, 4, 5):
            raise ValueError("unsupported analytical fragment kernel")
        _positive(self.v, "fragment v")
        if not np.isfinite(self.q):
            raise ValueError("fragment q must be finite")
        if self.kernel == 3 and (self.q <= 0 or self.v <= 1):
            raise ValueError("product-power fragment kernel requires q > 0 and v > 1")
        _integer(self.cdf_points, "cdf_points", minimum=2)


@dataclass(frozen=True)
class AggregateParameters(_ArrayConfig):
    strengths: np.ndarray
    fragment_count: int
    gamma: float
    fractal_dimension: float
    mixed_mas: float
    pure_mas: float
    cell_volume: float
    interaction_breakage: float
    delta_cells: float
    allow_loops: bool
    accept_all_cracks: bool
    weighted_start: bool
    aspect_ratio: float

    def __post_init__(self):
        strength = _array(self, "strengths", ndim=1)
        if strength.shape != (3,) or np.any(strength <= 0):
            raise ValueError("strengths must contain three positive values")
        _integer(self.fragment_count, "fragment_count", minimum=2)
        for name in ("gamma", "cell_volume", "aspect_ratio"):
            _positive(getattr(self, name), name)
        _positive(self.delta_cells, "delta_cells", zero=True)
        if not np.all(np.isfinite((self.fractal_dimension, self.mixed_mas, self.pure_mas, self.interaction_breakage))):
            raise ValueError("aggregate model parameters must be finite")


@dataclass(frozen=True)
class EnergyBreakageRate:
    mixed_model_kind: str
    mixed_model_path: str
    pure_model_kind: str
    pure_model_path: str
    mixed_logv_bounds: tuple[float, float] | None
    pure_logv_bounds: tuple[float, float] | None
    lambda_energy: float
    energy_exponent: float
    rate_min: float
    rate_max: float | None
    warn_extrapolation: bool

    def __post_init__(self):
        for name in ("mixed_model_path", "pure_model_path"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty path")
        _positive(self.lambda_energy, "lambda_energy")
        _positive(self.rate_min, "rate_min", zero=True)
        if not np.isfinite(self.energy_exponent):
            raise ValueError("energy_exponent must be finite")
        if self.rate_max is not None:
            _positive(self.rate_max, "rate_max")
            if self.rate_max < self.rate_min:
                raise ValueError("rate_max must be >= rate_min")
        for name in ("mixed_logv_bounds", "pure_logv_bounds"):
            bounds = getattr(self, name)
            if bounds is not None:
                bounds = tuple(bounds)
                if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
                    raise ValueError(f"{name} must contain two increasing finite bounds")
                object.__setattr__(self, name, bounds)


@dataclass(frozen=True)
class LiveLMCFragments:
    mixed_pool_dir: str
    pure_pool_dir: str
    warn_out_of_bounds: bool
    load_times: tuple[float, ...] = (0., 10.)
    load_amplitudes: tuple[float, ...] = (2.,)
    break_cost: tuple[float, float, float] = (1., 1., 1.)
    kappa: float = 4.
    loading_axis: str = "x"
    nucleation_rate: float = 0.02
    propagation_rate: float = 1.
    unloading: str = "prescribed"
    stop_fraction: float = 0.05

    def __post_init__(self):
        if not self.mixed_pool_dir or not self.pure_pool_dir:
            raise ValueError("live LMC requires both mixed and pure pools")
        for name in ("load_times", "load_amplitudes", "break_cost"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True)
class BreakageConfig:
    rate: AnalyticalBreakageRate | EnergyBreakageRate
    fragments: AnalyticalFragments | LiveLMCFragments
    aggregate: AggregateParameters | None = None

    def __post_init__(self):
        if not isinstance(self.rate, (AnalyticalBreakageRate, EnergyBreakageRate)) or not isinstance(self.fragments, (AnalyticalFragments, LiveLMCFragments)):
            raise TypeError("breakage rate and fragment models must be explicit supported configurations")
        external = isinstance(self.rate, EnergyBreakageRate) or isinstance(self.fragments, LiveLMCFragments)
        if external != (self.aggregate is not None):
            raise ValueError("aggregate parameters are required exactly when an external aggregate model is selected")
        if self.aggregate is not None and not isinstance(self.aggregate, AggregateParameters):
            raise TypeError("aggregate must be AggregateParameters")


@dataclass(frozen=True)
class RunConfig(_ArrayConfig):
    output_times: np.ndarray
    seed: int | np.random.SeedSequence
    max_events: int
    verbose: bool = False
    debug: bool = False
    strict_checks: bool = False

    def __post_init__(self):
        t = _array(self, "output_times", ndim=1)
        if t.size < 2 or t[0] != 0 or np.any(np.diff(t) <= 0):
            raise ValueError("output_times must start at zero and strictly increase to a positive end time")
        if not isinstance(self.seed, np.random.SeedSequence):
            _integer(self.seed, "seed", minimum=0)
        _integer(self.max_events, "max_events")


@dataclass(frozen=True)
class NumericsConfig:
    agg_packet_weight: float
    break_packet_weight: float
    exponential_time: bool
    sum_prop_pair: bool
    double_control_volume: bool

    def __post_init__(self):
        _positive(self.agg_packet_weight, "agg_packet_weight")
        _positive(self.break_packet_weight, "break_packet_weight")
        for name in ("exponential_time", "sum_prop_pair", "double_control_volume"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise TypeError(f"{name} must be boolean")


@dataclass(frozen=True)
class ReconstructionConfig:
    method: str
    max_particles: int
    every_events: int
    bins: int
    log_grid: bool
    tail_protect: int
    rs_target: int
    rs_min_per_cell: int
    rs_max_per_cell: int
    qmx_small: float
    qmx_tail: float
    qmx_small_method: str
    qmx_mid_method: str
    qmx_tail_method: str
    cooldown_events: int = 50
    pm4_condition_max: float = 1e12
    pm4_weight_epsilon: float = 1e-14
    pm4c_variance_epsilon: float = 1e-30

    def __post_init__(self):
        methods = ("CAM", "RS", "2PM", "4PM", "4PMC", "QMX")
        if self.method not in methods:
            raise ValueError("unsupported reconstruction method")
        for name in ("max_particles", "every_events", "tail_protect", "cooldown_events"):
            _integer(getattr(self, name), name, minimum=0)
        for name in ("bins", "rs_target", "rs_min_per_cell", "rs_max_per_cell"):
            _integer(getattr(self, name), name)
        if self.rs_max_per_cell < self.rs_min_per_cell or not 0 <= self.qmx_small < self.qmx_tail <= 1:
            raise ValueError("invalid reconstruction population or quantile limits")
        submethods = ("CAM", "RS", "2PM", "4PM", "4PMC")
        if self.qmx_small_method not in submethods or self.qmx_mid_method not in submethods or self.qmx_tail_method not in (*submethods, "NONE"):
            raise ValueError("unsupported QMX component method")
        for name in ("pm4_condition_max", "pm4_weight_epsilon", "pm4c_variance_epsilon"):
            _positive(getattr(self, name), name)


@dataclass(frozen=True)
class RunRecipe:
    initial: ExplicitPopulation | GeneratedPopulation | CDFPopulation
    run: RunConfig
    numerics: NumericsConfig
    shear_rate: float
    agglomeration: AgglomerationConfig | None = None
    breakage: BreakageConfig | None = None
    reconstruction: ReconstructionConfig | None = None

    def __post_init__(self):
        if not isinstance(self.initial, (ExplicitPopulation, GeneratedPopulation, CDFPopulation)):
            raise TypeError("choose exactly one explicit initial population configuration")
        if not isinstance(self.run, RunConfig) or not isinstance(self.numerics, NumericsConfig):
            raise TypeError("run and numerics must be explicit configuration objects")
        if self.agglomeration is None and self.breakage is None:
            raise ValueError("at least one process must be selected")
        if self.agglomeration is not None:
            if not isinstance(self.agglomeration, AgglomerationConfig):
                raise TypeError("agglomeration must be AgglomerationConfig")
            if self.agglomeration.efficiency.size != self.initial.dim**2:
                raise ValueError("efficiency must contain dim**2 values")
        if self.breakage is not None:
            if not isinstance(self.breakage, BreakageConfig):
                raise TypeError("breakage must be BreakageConfig")
            rate = self.breakage.rate
            if self.initial.dim == 1 and isinstance(rate, AnalyticalBreakageRate) and rate.kernel == 2 and rate.volume_basis != "total":
                raise ValueError("1D breakage rate kernel 2 requires volume_basis='total'")
            if self.initial.dim == 2 and isinstance(self.breakage.fragments, AnalyticalFragments) and self.breakage.fragments.kernel == 3:
                raise ValueError("analytical fragment kernel 3 is not implemented for 2D")
        if self.reconstruction is not None and not isinstance(self.reconstruction, ReconstructionConfig):
            raise TypeError("reconstruction must be ReconstructionConfig or None")
        _positive(self.shear_rate, "shear_rate", zero=True)

    @property
    def process_type(self):
        if self.agglomeration is not None and self.breakage is not None:
            return "mix"
        return "agglomeration" if self.agglomeration is not None else "breakage"
