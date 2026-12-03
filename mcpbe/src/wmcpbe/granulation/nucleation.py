"""Whole-droplet deposition and an explicit reference-volume liquid ledger."""
import numpy as np
from .events import agglomerate, append_particle, consume


def pick(weights, rng):
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Sampling weights must be finite and nonnegative")
    cumulative = np.cumsum(weights)
    if cumulative[-1] <= 0 or not np.isfinite(cumulative[-1]):
        raise ValueError("Cannot sample an empty event intensity")
    index = int(np.searchsorted(cumulative,rng.random()*cumulative[-1],side="right"))
    if index == len(weights):
        raise FloatingPointError("Sampling coordinate reached the upper endpoint")
    return index


class LiquidLedger:
    def __init__(self, feed, reference_volume):
        self.feed = feed
        self.reference_volume = reference_volume
        self.supplied = 0.
        self.deposited = 0.
        self.remainder = 0.
        self.nominal_droplets = 0.

    def _one_droplet(self, solver, volume, physical_budget):
        state = solver.state
        scale = self.reference_volume/state.control_volume
        packet_limit = min(self.feed.packet_weight,physical_budget/scale)
        i = pick(state.weights,solver.rng)
        while state.component_volumes[:, i].sum() + state.pore_volume[i] < state.liquid_volume[i]+volume:
            j = pick(state.weights,solver.rng)
            packet = min(packet_limit,state.weights[i]/2 if i == j else min(state.weights[i],state.weights[j]))
            solver.count_event()
            i = agglomerate(state,i,j,packet,solver.recipe.porosity,solver.recipe.collision_liquid_transfer)
            solver.forced_agglomerations += packet*scale
        packet = min(packet_limit,state.weights[i])
        solver.count_event()
        components = state.component_volumes[:,i].copy()
        pore = state.pore_volume[i]
        if pore == 0:
            epsilon = solver.recipe.porosity.nucleation_porosity
            pore = components.sum()*epsilon/(1-epsilon)
        liquid = state.liquid_volume[i]+volume
        internal = min(pore,liquid,state.internal_liquid[i]+self.feed.internal_fraction*volume)
        consume(state,{i:packet})
        append_particle(state,components,packet,pore,liquid,internal)
        solver.nucleations += packet*scale
        return packet

    def _place(self, solver, volume, budget):
        scale = self.reference_volume/solver.state.control_volume
        original = budget
        while budget > 0:
            packet = self._one_droplet(solver,volume,budget)
            if packet == budget/scale:
                budget = 0.
            else:
                remaining = budget-packet*scale
                if not 0 <= remaining < budget:
                    raise FloatingPointError("Droplet budget did not decrease")
                budget = remaining
        self.nominal_droplets += original*volume/self.feed.droplet_volume
        return original*volume

    def advance(self, solver, time, *, finalize=False):
        supplied = self.feed.volume_at(time)
        if supplied < self.supplied:
            raise ValueError("Liquid ledger time moved backwards")
        self.remainder += supplied-self.supplied
        self.supplied = supplied
        nominal = self.feed.droplet_volume
        count = int(self.remainder/nominal)
        if count:
            delivered = self._place(solver,nominal,float(count))
            self.remainder -= delivered
            self.deposited += delivered
        if (finalize or time >= self.feed.stop) and self.remainder > 0:
            # Student's explicit closure rule: one smaller final physical droplet.
            delivered = self._place(solver,self.remainder,1.)
            self.deposited += delivered
            self.remainder = 0.
        if self.remainder < 0:
            raise FloatingPointError("Negative liquid remainder")
