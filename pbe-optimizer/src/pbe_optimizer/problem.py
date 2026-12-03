"""Data passed between readers, simulation adapters, and the objective."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class Request:
    quantity: str                # q, Q, x50, or an adapter-specific observable
    basis: str
    unit: str                    # PSD diameter unit (density per unit for q)
    times: np.ndarray            # seconds, selected fit times
    grid: np.ndarray | None      # including for x50 when inversion requires a grid

    def __post_init__(self):
        for name in ("times", "grid"):
            if name == "grid" and self.grid is None:
                if self.quantity in ("q", "Q"):
                    raise ValueError("PSD grid required")
                continue
            axis = np.array(getattr(self, name), dtype=float, copy=True)
            if axis.ndim != 1 or not axis.size or not np.all(np.isfinite(axis)) or not np.all(np.diff(axis) > 0):
                raise ValueError(f"{name} must be a finite, strictly increasing vector")
            axis.setflags(write=False)
            object.__setattr__(self, name, axis)


@dataclass(frozen=True)
class Observation:
    name: str
    request: Request
    values: np.ndarray           # (diameter, time), or (time,) for a scalar
    metric: str
    weight: float

    def __post_init__(self):
        r = self.request
        shape = (r.times.size,)
        if r.grid is not None and r.quantity != "x50":
            shape = (r.grid.size, r.times.size)
        values = np.array(self.values, dtype=float, copy=True)
        if values.shape != shape:
            raise ValueError(f"{self.name}: expected observation shape {shape}")
        if not isfinite(self.weight) or self.weight <= 0 or self.metric not in ("MSE", "RMSE", "MAE", "KL"):
            raise ValueError(f"{self.name}: invalid metric or weight")
        if self.metric == "KL" and r.quantity not in ("q", "Q"):
            raise ValueError("KL requires q or Q")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class ModelOutput:
    predictions: dict[str, np.ndarray]
    parameters: dict             # actual mapped physical parameters


@dataclass(frozen=True)
class Case:
    name: str
    model: Callable
    initial: object              # model-specific configuration and initial condition
    fixed: dict
    seeds: tuple[int, ...]       # empty for deterministic models
    observations: tuple[Observation, ...]
    weight: float


@dataclass(frozen=True)
class Problem:
    cases: tuple[Case, ...]
    variables: tuple[str, ...]
    reduction: str               # sum or weighted mean of case losses
    strict_checks: bool = False


@dataclass
class CaseResult:
    predictions: dict[str, np.ndarray]
    parameters: dict
    seeds: tuple[int, ...]
    losses: dict[str, float]     # unweighted, before case aggregation
    loss: float


@dataclass
class Evaluation:
    loss: float
    cases: dict[str, CaseResult]
