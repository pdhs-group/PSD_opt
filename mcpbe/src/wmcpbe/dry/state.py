"""Owned particle buffers for a dry weighted Monte Carlo trajectory."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(slots=True)
class DryParticleState:
    """One owner for particle coordinates, weights and control volume.

    Only columns ``:a_tot`` are active. ``V_flat[-1]`` is the explicitly
    maintained sum of component volumes; ``X`` is its equivalent diameter.
    Unused capacity is storage, not physical particles. Configuration and
    process-specific propensities do not belong to this object.
    Storage methods own structural mutations; physical operators update active
    particles. Callers must treat runtime buffers as read-only.
    """

    V_flat: np.ndarray
    W: np.ndarray
    X: np.ndarray
    a_tot: int
    _cap: int
    Vc: float

    @property
    def dim(self) -> int:
        return self.V_flat.shape[0] - 1

    def reserve(self, capacity):
        """Grow storage without touching process rates or sampling trees."""
        if capacity <= self._cap:
            return
        volumes = np.zeros((self.dim + 1, capacity), dtype=float)
        weights = np.zeros(capacity, dtype=float)
        diameters = np.zeros(capacity, dtype=float)
        volumes[:, :self.a_tot] = self.V_flat[:, :self.a_tot]
        weights[:self.a_tot] = self.W[:self.a_tot]
        diameters[:self.a_tot] = self.X[:self.a_tot]
        self.V_flat, self.W, self.X = volumes, weights, diameters
        self._cap = capacity

    def remove(self, index):
        """Swap with the last particle and clear the released slot."""
        if not 0 <= index < self.a_tot:
            raise IndexError("column index out of range")
        last = self.a_tot - 1
        if index != last:
            self.V_flat[:, index] = self.V_flat[:, last]
            self.X[index] = self.X[last]
            self.W[index] = self.W[last]
        self.V_flat[:, last] = 0.0
        self.X[last] = self.W[last] = 0.0
        self.a_tot = last

    def append(self, components, weight):
        """Insert into reserved storage; caller coordinates process caches."""
        if components.shape != (self.dim,):
            raise ValueError("components must have shape (dim,)")
        if self.a_tot >= self._cap:
            raise RuntimeError("Reserve particle capacity before insertion")
        index = self.a_tot
        volume = float(np.sum(components))
        self.V_flat[:-1, index] = components
        self.V_flat[-1, index] = volume
        self.X[index] = (6.0 * volume / math.pi) ** (1.0 / 3.0)
        self.W[index] = weight
        self.a_tot += 1
        return index

    def duplicate_control_volume(self):
        count = self.a_tot
        if self._cap < 2 * count:
            self.reserve(int(2 * count * 1.2) + 8)
        self.V_flat[:, count:2 * count] = self.V_flat[:, :count]
        self.W[count:2 * count] = self.W[:count]
        self.X[count:2 * count] = self.X[:count]
        self.a_tot *= 2
        self.Vc *= 2.0

    def replace(self, components, weights):
        count = len(components)
        if weights.shape != (count,) or count > self._cap:
            raise ValueError("Replacement weights/capacity do not match the population")
        self.V_flat[:] = 0.0
        self.W[:] = 0.0
        self.X[:] = 0.0
        for index, column in enumerate(components):
            column = np.asarray(column, dtype=float)
            if column.shape != (self.dim,):
                raise ValueError("Representative column must have shape (dim,)")
            self.V_flat[:-1, index] = column
            self.V_flat[-1, index] = float(np.sum(column))
            self.W[index] = weights[index]
        self.X[:count] = (6.0 * self.V_flat[-1, :count] / math.pi) ** (1.0 / 3.0)
        self.a_tot = count

    def validate(self, *, strict=True) -> None:
        """Reject invalid state at setup/reconstruction boundaries.

        The total-volume row must be the component sum computed in the same
        array order. It is a redundant state value, not an independently
        measured quantity, so no physical tolerance or repair is applied.
        """
        if self.V_flat.ndim != 2 or self.dim not in (1, 2):
            raise ValueError("V_flat must have shape (dim + 1, capacity), with dim=1 or 2.")
        if self._cap != self.V_flat.shape[1] or self.W.shape != (self._cap,) or self.X.shape != (self._cap,):
            raise ValueError("Particle buffers must have the same declared capacity.")
        if not isinstance(self.a_tot, (int, np.integer)) or not 0 <= self.a_tot <= self._cap:
            raise ValueError("Active particle count must be an integer within capacity.")
        if not np.isfinite(self.Vc) or self.Vc <= 0.0:
            raise ValueError("Vc must be finite and strictly positive.")
        if not strict:
            return
        volumes = self.V_flat[:, :self.a_tot]
        weights = self.W[:self.a_tot]
        diameters = self.X[:self.a_tot]
        if not np.all(np.isfinite(volumes)) or np.any(volumes[:-1] < 0.0) or np.any(volumes[-1] <= 0.0):
            raise ValueError("Active particle volumes must be finite, non-negative and have positive totals.")
        if not np.array_equal(volumes[-1], np.sum(volumes[:-1], axis=0)):
            raise ValueError("Total particle volume must equal the sum of component volumes.")
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("Active particle weights must be finite and strictly positive.")
        if not np.all(np.isfinite(diameters)) or np.any(diameters <= 0.0):
            raise ValueError("Active particle diameters must be finite and strictly positive.")
        # Identical expression and operation order to MCPBEBase._vol2diam;
        # X is derived state, so this check has no tolerance or repair step.
        expected_diameters = (6.0 * volumes[-1] / math.pi) ** (1.0 / 3.0)
        if not np.array_equal(diameters, expected_diameters):
            raise ValueError("Particle diameters must match their total volumes.")
