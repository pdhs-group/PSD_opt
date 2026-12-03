"""Explicit inputs for a phenomenological, finite-load fracture process."""
from dataclasses import dataclass, asdict
import numpy as np
from .kernels import trajectory, parallel_batch


@dataclass(frozen=True)
class Parameters:
    strength: tuple
    break_cost: tuple
    gamma: float
    kappa: float
    loading_axis: str
    nucleation_rate: float
    propagation_rate: float
    unloading: str
    stop_fraction: float
    max_events: int


@dataclass(frozen=True)
class LoadHistory:
    times: np.ndarray
    drive: np.ndarray
    face_membership: np.ndarray

    @classmethod
    def from_amplitudes(cls, grid, times, amplitudes, spatial_weights, axis):
        """Piecewise constant dimensionless drive. Time uses the rate parameters' unit."""
        spatial = np.asarray(spatial_weights, float)
        a = np.asarray(amplitudes, float)
        if spatial.shape != (len(grid.edges),) or a.ndim != 1:
            raise ValueError("One spatial weight per edge and one amplitude per interval required")
        return cls(np.asarray(times, float), a[:, None]*spatial[None, :], grid.faces(axis))


class FractureModel:
    def __init__(self, grid, parameters, load, *, strict_checks=False, nucleation_weights=None):
        """Optional interval/edge multipliers act only on nucleation; None means all ones."""
        self.grid, self.parameters, self.load = grid, parameters, load
        self.strict_checks = bool(strict_checks)
        p = parameters
        for name in ("strength", "break_cost"):
            values = np.asarray(getattr(p, name), float)
            if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(name+" must contain positive finite AA/AB/BB values")
        for name in ("gamma", "nucleation_rate", "propagation_rate"):
            v = getattr(p, name)
            if not np.isfinite(v) or v <= 0:
                raise ValueError(name+" must be positive and finite")
        if not np.isfinite(p.kappa) or p.kappa < 0 or p.loading_axis not in ("x", "y"):
            raise ValueError("Invalid axial preference")
        if p.unloading not in ("prescribed", "two_face_quasistatic"):
            raise ValueError("Select prescribed or two_face_quasistatic unloading explicitly")
        if not np.isfinite(p.stop_fraction) or not 0 <= p.stop_fraction <= .5:
            raise ValueError("stop_fraction must be in [0,.5]; zero means observe full loading")
        if isinstance(p.max_events, (bool, np.bool_)) or not isinstance(p.max_events, (int, np.integer)) or not 0 <= p.max_events <= len(grid.edges):
            raise ValueError("max_events must be an integer in [0, initial edges]")
        times, drive = np.asarray(load.times, float), np.asarray(load.drive, float)
        if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or times[0] != 0 or np.any(np.diff(times) <= 0):
            raise ValueError("Load times must start at zero and strictly increase")
        if drive.shape != (len(times)-1, len(grid.edges)) or not np.all(np.isfinite(drive)) or np.any(drive < 0):
            raise ValueError("Invalid nonnegative piecewise constant edge drive")
        nw = np.ones_like(drive) if nucleation_weights is None else np.asarray(nucleation_weights, float)
        if nw.shape != drive.shape or not np.all(np.isfinite(nw)) or np.any(nw < 0):
            raise ValueError("nucleation_weights must match drive shape and be finite and nonnegative")
        self.nucleation_weights = np.ascontiguousarray(nw)
        faces = np.asarray(load.face_membership)
        if faces.dtype != np.bool_ or faces.shape != (len(grid.active), 2) or not np.all(faces.any(axis=0)) or np.any(faces.all(axis=1)):
            raise ValueError("Two nonempty disjoint loading cell sets required")
        orientation = np.exp(p.kappa*(grid.normal_axis == (0 if p.loading_axis == "x" else 1)))
        if not np.all(np.isfinite(orientation)):
            raise ValueError("Axial preference overflows")
        self.strength = np.asarray(p.strength, float)[grid.types]
        self.cost = np.asarray(p.break_cost, float)[grid.types]
        self._args = (len(grid.active), grid.edges, grid.junctions, grid.incident,
                      grid.boundary, grid.material.shape[1]+1, self.strength,
                      orientation, np.ascontiguousarray(times), np.ascontiguousarray(drive),
                      self.nucleation_weights,
                      np.ascontiguousarray(faces), p.unloading == "two_face_quasistatic",
                      p.gamma, p.nucleation_rate, p.propagation_rate, p.stop_fraction, p.max_events)

    def run(self, seeds, *, parallel=True):
        seeds = np.asarray(seeds)
        if seeds.ndim != 1 or len(seeds) == 0 or seeds.dtype.kind not in "iu" or np.any(seeds < 0) or np.any(seeds > 2**32-1):
            raise ValueError("Provide a nonempty vector of uint32-range integer seeds")
        if len(np.unique(seeds)) != len(seeds):
            raise ValueError("Duplicate realization seeds")
        seeds = seeds.astype(np.int64)
        if parallel:
            values = parallel_batch(*self._args, seeds)
            rows = [tuple(value[i] for value in values) for i in range(len(seeds))]
        else:
            rows = [trajectory(*self._args, int(seed)) for seed in seeds]
        records = []
        names = ("load_ended", "primary_effective_split_reached", "event_budget_exhausted", "all_bonds_broken")
        for seed, row in zip(seeds, rows):
            count, status, ended, edge, time, start, root = row
            record = dict(algorithm="lmc_mod_competing_tips_v1.1", seed=int(seed),
                status=names[status], time_end=float(ended), parameters=asdict(self.parameters),
                edge_ids=edge[:count].copy(), event_times=time[:count].copy(),
                start_junctions=start[:count].copy(), crack_roots=root[:count].copy())
            if self.strict_checks:
                from .statistics import analyze
                analyze(self, record, strict_checks=True)
            records.append(record)
        return records
