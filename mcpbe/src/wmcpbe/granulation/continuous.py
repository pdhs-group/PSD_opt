"""Student-model internalization followed by exponential pore compression.

Source: thesis-submission wmcpbe/kernels/continuous_processes, November 2026.
No Euler fallback, NaN sentinel, saturation repair or inferred model selection.
"""
from dataclasses import dataclass
import numpy as np

from .state import WetParticleState
from .models import RumpfCompression


@dataclass(frozen=True)
class LiquidInternalization:
    rate: float  # 1 / (m³ s)

    def __post_init__(self):
        if not np.isfinite(self.rate) or self.rate < 0:
            raise ValueError("Internalization rate must be finite and nonnegative")

    def advance(self, pore, liquid, internal, dt):
        """Exact solution of I' = k (L-I)(P-I), including L=P.

        Integrate the smaller remaining capacity; the exponent is nonpositive.
        The equal-capacity rational solution is the analytic limit, not a
        replacement model selected after a numerical failure.
        """
        if self.rate == 0 or dt == 0:
            return internal.copy()
        remaining = np.minimum(pore - internal, liquid - internal)
        difference = np.abs(pore - liquid)
        evolved = remaining.copy()
        equal = difference == 0
        evolved[equal] = remaining[equal] / (1.0 + self.rate * remaining[equal] * dt)
        unequal = ~equal
        delta = difference[unequal]
        available = remaining[unequal]
        exponent = -self.rate * delta * dt
        denominator = delta + available * (-np.expm1(exponent))
        evolved[unequal] = available * delta * np.exp(exponent) / denominator
        return np.minimum(pore, liquid) - evolved


@dataclass(frozen=True)
class PorosityCompression:
    rate: float  # 1 / s
    minimum_porosity: float

    def __post_init__(self):
        if not np.isfinite(self.rate) or self.rate < 0:
            raise ValueError("Compression rate must be finite and nonnegative")
        if not np.isfinite(self.minimum_porosity) or not 0 <= self.minimum_porosity < 1:
            raise ValueError("minimum_porosity must be in [0, 1)")

    def advance(self, state, dt):
        if self.rate == 0 or dt == 0:
            return
        porosity = state.porosity
        active = porosity > self.minimum_porosity
        updated = self.minimum_porosity + (porosity[active] - self.minimum_porosity) * np.exp(-self.rate * dt)
        state.pore_volume[active] = state.solid_volume[active] * updated / (1.0 - updated)
        # Collapsing pores expel excess internal liquid to the external film.
        state.internal_liquid[:] = np.minimum(state.internal_liquid, state.pore_volume)


@dataclass(frozen=True)
class ContinuousConfig:
    internalization: LiquidInternalization | None
    compression: PorosityCompression | RumpfCompression | None
    max_step: float  # s; one clock owns both sub-processes
    strict_checks: bool = False

    def __post_init__(self):
        if self.internalization is None and self.compression is None:
            raise ValueError("Select at least one continuous process")
        if self.internalization is not None and not isinstance(self.internalization, LiquidInternalization):
            raise TypeError("Unsupported internalization model")
        if self.compression is not None and not isinstance(self.compression, (PorosityCompression, RumpfCompression)):
            raise TypeError("Unsupported compression model")
        if not np.isfinite(self.max_step) or self.max_step <= 0:
            raise ValueError("max_step must be finite and positive")


def advance_continuous(state: WetParticleState, config: ContinuousConfig, dt: float):
    """One split step; the coupled event engine must supply its elapsed time."""
    if not np.isfinite(dt) or dt < 0 or dt > config.max_step:
        raise ValueError("dt must be finite and within [0, max_step]")
    state.validate(strict=config.strict_checks)
    if dt == 0:
        return
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if config.internalization is not None:
            state.internal_liquid[:] = config.internalization.advance(
                state.pore_volume, state.liquid_volume, state.internal_liquid, dt)
        if config.compression is not None:
            config.compression.advance(state, dt)
    state.validate(strict=config.strict_checks)


@dataclass(frozen=True)
class WetSnapshot:
    time: float
    component_volumes: np.ndarray
    weights: np.ndarray
    pore_volume: np.ndarray
    liquid_volume: np.ndarray
    internal_liquid: np.ndarray
    control_volume: float

    @classmethod
    def capture(cls, time, state):
        return cls(time, state.component_volumes.copy(), state.weights.copy(),
                   state.pore_volume.copy(), state.liquid_volume.copy(),
                   state.internal_liquid.copy(), state.control_volume)


def evolve_continuous(initial: WetParticleState, config: ContinuousConfig, output_times):
    """Continuous-only validation runner; it performs no collision or nucleation.

    Returns independent snapshots at the requested physical times. The initial
    population is never modified. Use run_granulation for the coupled route.
    """
    times = np.asarray(output_times, dtype=float)
    if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)) or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("output_times must start at zero and increase strictly")
    state = initial.copy()
    snapshots = [WetSnapshot.capture(0.0, state)]
    time = 0.0
    for target in times[1:]:
        while time < target:
            dt = min(config.max_step, target - time)
            if time + dt == time:
                raise FloatingPointError("Continuous step cannot advance the clock")
            advance_continuous(state, config, dt)
            time = target if dt == target - time else time + dt
        snapshots.append(WetSnapshot.capture(float(target), state))
    return snapshots
