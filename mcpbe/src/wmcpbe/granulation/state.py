"""Wet particle volumes in m³, weights as multiplicities, control volume in m³.

Pore volume and internal liquid are independent conserved/geometric quantities.
Porosity, saturation and the three particle sizes are derived, never aliases
for the dry solver's redundant total-volume row.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(slots=True)
class WetParticleState:
    component_volumes: np.ndarray
    weights: np.ndarray
    pore_volume: np.ndarray
    liquid_volume: np.ndarray
    internal_liquid: np.ndarray
    control_volume: float

    def __post_init__(self):
        for name in ("component_volumes", "weights", "pore_volume", "liquid_volume", "internal_liquid"):
            setattr(self, name, np.array(getattr(self, name), dtype=float, copy=True))
        self.validate(strict=True)

    @property
    def solid_volume(self):
        return self.component_volumes.sum(axis=0)

    @property
    def dry_volume(self):
        return self.solid_volume + self.pore_volume

    @property
    def external_liquid(self):
        return self.liquid_volume - self.internal_liquid

    @property
    def hydrodynamic_volume(self):
        return self.dry_volume + self.external_liquid

    @property
    def porosity(self):
        return self.pore_volume / self.dry_volume

    @property
    def saturation(self):
        # A poreless particle has zero internal liquid and saturation zero.
        return np.divide(self.internal_liquid, self.pore_volume,
                         out=np.zeros_like(self.pore_volume), where=self.pore_volume > 0)

    def diameters(self, basis):
        if basis == "solid":
            volumes = self.solid_volume
        elif basis == "dry":
            volumes = self.dry_volume
        elif basis == "hydrodynamic":
            volumes = self.hydrodynamic_volume
        else:
            raise ValueError("PSD basis must be solid, dry or hydrodynamic")
        return (6.0 * volumes / np.pi) ** (1.0 / 3.0)

    def component_inventory(self):
        return self.component_volumes @ self.weights

    def liquid_inventory(self):
        return float(self.liquid_volume @ self.weights)

    def validate(self, *, strict):
        if self.component_volumes.ndim != 2 or self.component_volumes.shape[0] not in (1, 2):
            raise ValueError("component_volumes must have shape (1 or 2, particle_count)")
        count = self.component_volumes.shape[1]
        if count == 0:
            raise ValueError("A wet population must contain particles")
        for name in ("weights", "pore_volume", "liquid_volume", "internal_liquid"):
            if getattr(self, name).shape != (count,):
                raise ValueError(f"{name} must have one entry per particle")
        if not np.isfinite(self.control_volume) or self.control_volume <= 0:
            raise ValueError("control_volume must be finite and positive")
        if not strict:
            return
        for name in ("component_volumes", "weights", "pore_volume", "liquid_volume", "internal_liquid"):
            array = getattr(self, name)
            if not np.all(np.isfinite(array)) or np.any(array < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if np.any(self.weights <= 0) or np.any(self.solid_volume <= 0):
            raise ValueError("Weights and solid particle volumes must be positive")
        if np.any(self.internal_liquid > self.liquid_volume) or np.any(self.internal_liquid > self.pore_volume):
            raise ValueError("Internal liquid cannot exceed total liquid or pore volume")

    def copy(self):
        return WetParticleState(self.component_volumes, self.weights, self.pore_volume,
                                self.liquid_volume, self.internal_liquid, self.control_volume)
