"""Explicit recipe for the coupled wet route; no legacy kernel-name mapping."""
from dataclasses import dataclass
import numpy as np

from ..config import RunConfig, NumericsConfig, AnalyticalFragments, _positive
from .state import WetParticleState
from .continuous import ContinuousConfig
from .models import Collision, ProbabilityAcceptance, StokesAcceptance, PorosityModel, WetBreakageRate


@dataclass(frozen=True)
class LiquidFeed:
    flow_rate: float  # m³/s in the initial control volume
    droplet_volume: float  # m³ per physical droplet
    start: float
    stop: float
    packet_weight: float
    internal_fraction: float  # explicit fraction for arriving droplets

    def __post_init__(self):
        for name in ("flow_rate", "droplet_volume", "packet_weight"):
            _positive(getattr(self, name), name)
        if not np.isfinite(self.start) or not np.isfinite(self.stop) or not 0 <= self.start < self.stop:
            raise ValueError("Liquid addition requires 0 <= start < stop")
        if not np.isfinite(self.internal_fraction) or not 0 <= self.internal_fraction <= 1:
            raise ValueError("internal_fraction must be in [0,1]")

    def volume_at(self, time):
        return self.flow_rate*max(0., min(time,self.stop)-self.start)


@dataclass(frozen=True)
class GranulationRecipe:
    initial: WetParticleState
    run: RunConfig
    numerics: NumericsConfig
    max_step: float
    collision: Collision | None
    acceptance: ProbabilityAcceptance | StokesAcceptance | None
    porosity: PorosityModel
    breakage: WetBreakageRate | None
    fragments: AnalyticalFragments | None
    continuous: ContinuousConfig | None
    feed: LiquidFeed | None
    collision_liquid_transfer: bool
    merge_equal_particles: bool = False
    reconstruction: None = None
    collision_basis: str = "dry"

    def __post_init__(self):
        if not isinstance(self.initial, WetParticleState):
            raise TypeError("Granulation requires WetParticleState, never a dry state")
        self.initial.validate(strict=True)
        if not isinstance(self.run, RunConfig) or not isinstance(self.numerics, NumericsConfig):
            raise TypeError("run and numerics must be explicit configurations")
        _positive(self.max_step, "max_step")
        if self.numerics.sum_prop_pair:
            raise ValueError("The coupled hazard clock does not use a post-event logarithmic mean")
        if self.reconstruction is not None:
            raise NotImplementedError("Wet reconstruction has not been validated")
        if self.collision_basis not in ("dry", "hydrodynamic"):
            raise ValueError("Collision diameter basis must be dry or hydrodynamic")
        if not isinstance(self.porosity, PorosityModel):
            raise TypeError("Select a wet porosity model explicitly")
        for model, expected in ((self.collision, Collision), (self.breakage, WetBreakageRate),
                                (self.fragments, AnalyticalFragments), (self.feed, LiquidFeed),
                                (self.continuous, ContinuousConfig)):
            if model is not None and not isinstance(model, expected):
                raise TypeError(f"Unsupported model: {type(model).__name__}")
        if (self.collision is None) != (self.acceptance is None):
            raise ValueError("Collision and acceptance must be selected together")
        if self.acceptance is not None and not isinstance(self.acceptance, (ProbabilityAcceptance, StokesAcceptance)):
            raise TypeError("Unsupported acceptance model")
        if (self.breakage is None) != (self.fragments is None):
            raise ValueError("Breakage rate and fragment distribution must be selected together")
        if all(x is None for x in (self.collision,self.breakage,self.continuous,self.feed)):
            raise ValueError("Select at least one wet process")
        if self.continuous is not None:
            if self.continuous.max_step != self.max_step:
                raise ValueError("Continuous processes and the coupled clock must use the same max_step")
            if self.continuous.strict_checks != self.run.strict_checks:
                raise ValueError("Use one strict_checks setting for the entire run")
        for value in (self.collision_liquid_transfer,self.merge_equal_particles):
            if not isinstance(value,bool):
                raise TypeError("Process switches must be bool")
