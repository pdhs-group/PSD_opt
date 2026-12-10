"""Wet MC/continuous coupling with a bounded, piecewise-constant hazard.

The pending *hazard*, not a precomputed physical event time, survives continuous
steps and feed/output boundaries. This is an explicit numerical change from the
student's event-first split; the dry solver's clock remains unchanged.

Approximate coupling: rates are frozen within each bounded step, continuous
operators are split, and liquid is deposited at step endpoints. The event time
approximates the integrated-hazard condition; it is not an exact wet-process clock.
"""
from dataclasses import dataclass, field
import numpy as np

from ..models.breakage import AnalyticalFragmentModel
from .config import GranulationRecipe
from .continuous import advance_continuous, WetSnapshot
from .events import agglomerate, break_particle, merge_equal_particles
from .models import Collision
from .nucleation import LiquidLedger, pick


@dataclass
class WetResults:
    left: list = field(default_factory=list)
    right: list = field(default_factory=list)
    liquid_supplied: list = field(default_factory=list)
    liquid_remainder: list = field(default_factory=list)
    event_times: list = field(default_factory=list)
    event_types: list = field(default_factory=list)

    def psd(self, index, *, basis, measure):
        snap = self.right[index]
        solid = snap.component_volumes.sum(axis=0)
        if basis == "solid": volume = solid
        elif basis == "dry": volume = solid+snap.pore_volume
        elif basis == "hydrodynamic": volume = solid+snap.pore_volume+snap.liquid_volume-snap.internal_liquid
        else: raise ValueError("PSD basis must be solid, dry or hydrodynamic")
        diameter = (6*volume/np.pi)**(1/3)
        if measure == "number": weights = snap.weights
        elif measure == "volume": weights = snap.weights*volume
        else: raise ValueError("PSD measure must be number or volume")
        order = np.argsort(diameter)
        cumulative = np.cumsum(weights[order])
        return diameter[order],cumulative/cumulative[-1]


class GranulationSolver:
    def __init__(self, recipe: GranulationRecipe):
        if not isinstance(recipe,GranulationRecipe):
            raise TypeError("GranulationSolver requires GranulationRecipe")
        self.recipe = recipe
        self.state = recipe.initial.copy()
        self.rng = np.random.default_rng(recipe.run.seed)
        self.results = WetResults()
        self.ledger = None if recipe.feed is None else LiquidLedger(recipe.feed,self.state.control_volume)
        self.completed = False
        self.termination_reason = None
        self.time = 0.
        self.events = 0
        self.agglomerations = self.breakages = self.nucleations = self.forced_agglomerations = 0.
        self.merged_representatives = 0
        self._has_solved = False
        self._initial_count = len(self.state.weights)
        self.reference_volume = self.state.control_volume
        self.fragment_model = None
        if recipe.fragments is not None:
            f = recipe.fragments
            dim = self.state.component_volumes.shape[0]
            if f.kernel == 1: count = 4.
            elif f.kernel == 2: count = 2.
            elif f.kernel == 3: count = f.v
            elif f.kernel == 4: count = (f.v+1)/f.v
            elif dim == 1: count = (f.v+2)/f.v
            else: count = (2*f.v+1)*(f.v+2)/(2*f.v*(f.v+1))
            if count < 2 or not np.isfinite(count):
                raise ValueError("Wet fragment distribution requires at least two expected fragments")
            self.fragment_model = AnalyticalFragmentModel(dim=dim,kernel=f.kernel,v=f.v,q=f.q,fragment_count=count)
            self.fragment_model.build_tables(f.cdf_points)

    def count_event(self):
        if self.events >= self.recipe.run.max_events:
            raise RuntimeError("Wet event budget exhausted; no completed result is available")
        self.events += 1

    def intensities(self):
        """Return rates and radii. Disabled collisions have a read-only zero view."""
        radii = self.state.diameters(self.recipe.collision_basis)/2
        pair = self._collision_rates(radii, None)
        if pair is None:
            pair = np.broadcast_to(0., (len(radii), len(radii)))
        breakup = self._breakage_rates()
        return pair, np.zeros(len(radii)) if breakup is None else breakup, radii

    def _collision_rates(self, radii, pair):
        model = self.recipe.collision
        if model is None:
            return None
        weights = self.state.weights
        n = len(weights)
        if pair is None or pair.shape != (n, n):
            pair = np.empty((n, n))
        packets = np.minimum(self.recipe.numerics.agg_packet_weight, weights)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            beta = model.matrix(radii)
            self_pairs = np.flatnonzero(weights > 1.)
            self_beta = beta[self_pairs, self_pairs]
            np.multiply(weights[:, None], weights, out=pair)
            pair *= beta
            # Built-in kernels own their output. A custom kernel can return cached rates.
            denominator = beta if type(model) is Collision and beta.dtype == pair.dtype else None
            denominator = np.minimum(packets[:, None], packets, out=denominator)
            pair /= denominator
            np.fill_diagonal(pair, 0.)
            w = weights[self_pairs]
            pair[self_pairs, self_pairs] = w*(w-1)*self_beta/np.minimum(packets[self_pairs], w/2)
            if n == 1 and pair[0, 0] > 0:
                raise RuntimeError("One weighted representative has an undefined a/(a-1) collision clock")
            if n > 1:
                pair *= n/(2*self.state.control_volume*(n-1))
        if not np.all(np.isfinite(pair)) or np.any(pair < 0):
            raise ValueError("Wet event intensity must be finite and nonnegative")
        return pair

    def _breakage_rates(self):
        if self.recipe.breakage is None:
            return None
        weights = self.state.weights
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rates = weights*self.recipe.breakage.rates(self.state)/np.minimum(self.recipe.numerics.break_packet_weight, weights)
        if not np.all(np.isfinite(rates)) or np.any(rates < 0):
            raise ValueError("Wet event intensity must be finite and nonnegative")
        return rates

    def _event(self, pair, breakup, aggregation_total, breakage_total):
        self.count_event()
        if aggregation_total and (not breakage_total or self.rng.random()*(aggregation_total+breakage_total) < aggregation_total):
            i = pick(pair.sum(axis=1),self.rng)
            j = pick(pair[i],self.rng)
            radii = self.state.diameters(self.recipe.collision_basis)/2
            if self.recipe.acceptance.accept(self.state,i,j,radii,self.rng):
                packet = min(self.recipe.numerics.agg_packet_weight,
                             self.state.weights[i]/2 if i==j else min(self.state.weights[i],self.state.weights[j]))
                agglomerate(self.state,i,j,packet,self.recipe.porosity,self.recipe.collision_liquid_transfer)
                self.agglomerations += packet*self.reference_volume/self.state.control_volume
            kind = "collision"
        else:
            parent = pick(breakup,self.rng)
            status,fragments = self.fragment_model.sample(self.state.component_volumes[:,parent],self.rng)
            if status != "ok":
                raise RuntimeError(f"Unexpected wet fragment status: {status}")
            packet = min(self.recipe.numerics.break_packet_weight,self.state.weights[parent])
            break_particle(self.state,parent,fragments,packet,self.recipe.porosity,self.recipe.collision_liquid_transfer)
            self.breakages += packet*self.reference_volume/self.state.control_volume
            kind = "breakage"
        self.results.event_times.append(self.time)
        self.results.event_types.append(kind)

    def _population_control(self):
        if self.recipe.merge_equal_particles:
            self.merged_representatives += merge_equal_particles(self.state)
        if self.recipe.numerics.double_control_volume and len(self.state.weights) <= self._initial_count/2:
            self.state.component_volumes = np.tile(self.state.component_volumes,2)
            for name in ("weights","pore_volume","liquid_volume","internal_liquid"):
                setattr(self.state,name,np.tile(getattr(self.state,name),2))
            self.state.control_volume *= 2

    def _save(self, left):
        self.results.left.append(left)
        self.results.right.append(WetSnapshot.capture(self.time,self.state))
        self.results.liquid_supplied.append(0. if self.ledger is None else self.ledger.supplied)
        self.results.liquid_remainder.append(0. if self.ledger is None else self.ledger.remainder)

    def solve(self):
        if self._has_solved:
            raise RuntimeError("Create a fresh wet run from its recipe instead of solving twice")
        self._has_solved = True
        times = self.recipe.run.output_times
        self._save(WetSnapshot.capture(0.,self.state))
        output = 1
        hazard = None
        pair = None
        while self.time < times[-1]:
            if self.recipe.collision is not None:
                radii = self.state.diameters(self.recipe.collision_basis)/2
                pair = self._collision_rates(radii, pair)
            breakup = self._breakage_rates()
            aggregation_total = 0. if pair is None else float(pair.sum())
            breakage_total = 0. if breakup is None else float(breakup.sum())
            total = aggregation_total + breakage_total
            if not np.isfinite(total):
                raise FloatingPointError("Total wet event intensity overflow")
            if total > 0 and hazard is None:
                hazard = float(self.rng.exponential()) if self.recipe.numerics.exponential_time else 1.
            boundary = min(self.time+self.recipe.max_step,float(times[output]))
            if self.ledger is not None:
                for point in (self.recipe.feed.start,self.recipe.feed.stop):
                    if self.time < point < boundary: boundary = point
            dt_boundary = min(self.recipe.max_step,boundary-self.time)
            dt_event = np.inf if total == 0 else hazard/total
            event = dt_event <= dt_boundary
            dt = dt_event if event else dt_boundary
            if dt < 0 or (not event and self.time+dt == self.time):
                raise FloatingPointError("Wet clock cannot advance")
            if self.recipe.continuous is not None:
                advance_continuous(self.state,self.recipe.continuous,dt)
            self.time = self.time+dt if event else boundary
            save = self.time == times[output]
            left = WetSnapshot.capture(self.time,self.state) if save else None
            if event:
                self._event(pair, breakup, aggregation_total, breakage_total)
                hazard = None
            elif hazard is not None:
                hazard -= total*dt
                if hazard < 0:
                    raise FloatingPointError("Negative residual hazard")
            if self.ledger is not None:
                self.ledger.advance(self,self.time,finalize=self.time == times[-1])
            self._population_control()
            self.state.validate(strict=self.recipe.run.strict_checks)
            if save:
                self._save(left)
                output += 1
        self.completed = True
        self.termination_reason = "end_time"
        return self


def run_granulation(recipe):
    return GranulationSolver(recipe).solve()
