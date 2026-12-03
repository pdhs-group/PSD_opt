"""Concrete dry-particle rate and fragment models, selected once per run."""

from dataclasses import dataclass
from functools import lru_cache
import math
from operator import index

import numpy as np

from .kernels.breakage import (
    calc_B_R_1d_jit, calc_B_R_2d_flat_jit,
    calc_break_rate_1d, calc_break_rate_2d_flat,
)
from .kernels.sampling import _build_table_1d_jit, _build_tables_2d_jit
from .model_status import LMCLiveUnbreakable


@dataclass(frozen=True)
class MathematicalBreakageRateModel:
    """Intrinsic single-particle rates; packet weights belong to the operator."""

    dim: int
    kernel: int
    volume_basis: str | None
    shear_rate: float
    p1: float
    p2: float
    p3: float
    p4: float

    def __post_init__(self):
        if self.dim not in (1, 2):
            raise ValueError("Mathematical breakage supports dim=1 or dim=2.")
        if self.kernel not in (1, 2, 3, 4):
            raise ValueError("Unsupported mathematical breakage rate kernel.")
        if self.kernel == 2:
            if self.volume_basis not in ("total", "component_product"):
                raise ValueError("Rate kernel 2 requires an explicit volume basis.")
            if self.dim == 1 and self.volume_basis != "total":
                raise ValueError("One-dimensional rate kernel 2 requires total volume.")
        elif self.volume_basis is not None:
            raise ValueError("Volume basis is only used by rate kernel 2.")

    def compute_rates_full(self, state):
        n = state.a_tot
        rates = np.zeros(n, dtype=float)
        if n == 0:
            return rates
        volume = state.V_flat[-1, :n]
        if self.dim == 1:
            return calc_B_R_1d_jit(volume, rates, self.p1, self.p2,
                                   self.shear_rate, self.kernel)
        return calc_B_R_2d_flat_jit(
            volume, rates, state.V_flat[0, :n], state.V_flat[1, :n],
            self.shear_rate, self.p1, self.p2, self.p3, self.p4,
            self.kernel, 1 if self.volume_basis == "component_product" else 2,
        )

    def compute_rate_single(self, state, i):
        n = state.a_tot
        if i < 0 or i >= n:
            raise IndexError("Breakage rate index is outside the active population.")
        volume = state.V_flat[-1, :n]
        if self.dim == 1:
            return float(calc_break_rate_1d(volume, self.p1, self.p2,
                                           self.shear_rate, self.kernel, i))
        v1, v2 = state.V_flat[0, :n], state.V_flat[1, :n]
        # Match the full kernel's pure-phase dispatch. In kernel 3 both phases
        # share p1/p2; the other kernels use p3/p4 for pure phase 2.
        if v1[i] == 0.0:
            p1, p2 = (self.p1, self.p2) if self.kernel == 3 else (self.p3, self.p4)
            return float(calc_break_rate_1d(volume, p1, p2, self.shear_rate, self.kernel, i))
        if v2[i] == 0.0:
            return float(calc_break_rate_1d(volume, self.p1, self.p2,
                                           self.shear_rate, self.kernel, i))
        return float(calc_break_rate_2d_flat(
            volume, v1, v2, self.shear_rate, self.p1, self.p2, self.p3,
            self.p4, self.kernel, 1 if self.volume_basis == "component_product" else 2, i,
        ))


class AnalyticalFragmentModel:
    """Sequential daughter sampling with process-local reuse of costly, read-only CDFs.

    Grid, rounding, clipping and RNG consumption match the original WMCPBE
    method. No solver or particle-population reference is retained.
    """

    def __init__(self, *, dim, kernel, v, q, fragment_count):
        self.dim = dim
        self.kernel = kernel
        self.v = v
        self.q = q
        self.fragment_count = fragment_count
        self._tables_ready = False
        self._cache = {}

    def build_tables(self, num_points=1000):
        if self.dim == 1 and self.kernel in (1, 2):
            key = (index(num_points), self.kernel, self.v, self.q)
            if key not in self._cache:
                self._cache[key] = self._build_1d_tables(*key)
            self._tables = self._cache[key]
        elif self.dim in (1, 2):
            self._tables = self._shared_tables(self.dim, num_points, self.kernel, self.v, self.q)
        else:
            raise ValueError("Analytical fragment tables require one or two components.")
        self._tables_ready = True

    @classmethod
    def _build_1d_tables(cls, num_points, kernel, v, q):
        rel = np.linspace(0.0, 1.0, num_points).astype(np.float64)
        cdf = _build_table_1d_jit(rel, v, q, kernel)
        cls._validate_cdf(cdf)
        return rel, cdf

    @classmethod
    @lru_cache(maxsize=1, typed=True)
    def _shared_tables(cls, dim, num_points, kernel, v, q):
        # Each worker retains only the last grid. Solvers already using it keep their reference.
        if dim == 1:
            tables = cls._build_1d_tables(num_points, kernel, v, q)
        else:
            rel1 = np.linspace(0.0, 1.0, num_points).astype(np.float64)
            rel2 = np.linspace(0.0, 1.0, num_points).astype(np.float64)
            rows, conditional = _build_tables_2d_jit(rel1, rel2, v, q, kernel)
            cls._validate_cdf(rows)
            cls._validate_cdf(conditional)
            tables = (rel1, rel2, rows, conditional)
        for array in tables:
            array.setflags(write=False)
        return tables

    @staticmethod
    def _validate_cdf(cdf):
        # Both normalization and cumulative summation involve n positive terms.
        # The 2*n*eps bound allows their floating-point accumulation error; it
        # neither modifies a CDF nor regularizes an endpoint-singular density.
        endpoint_roundoff = 2 * cdf.shape[-1] * np.finfo(np.float64).eps
        if (not np.all(np.isfinite(cdf)) or np.any(cdf < 0.0)
                or np.any(np.diff(cdf, axis=-1) < 0.0)
                or np.any(np.abs(cdf[..., -1] - 1.0) > endpoint_roundoff)):
            raise ValueError(
                "Analytical fragment CDF must be finite, monotone and normalized; "
                "the current endpoint grid cannot represent singular fragment densities."
            )

    def _sample_daughter(self, remaining, rng):
        if self.dim == 1:
            rel, cdf = self._tables
            u = float(rng.random())
            j = int(np.searchsorted(cdf, u, side="right"))
            if j >= rel.size:
                j = rel.size - 1
            r = float(rel[j])
            r = max(0.0, min(1.0, r))
            return np.array([r * remaining[0]], dtype=float)
        rel1, rel2, rows, conditional = self._tables
        u1 = float(rng.random())
        u2 = float(rng.random())
        i = int(np.searchsorted(rows, u1, side="right"))
        if i >= rel1.size:
            i = rel1.size - 1
        j = int(np.searchsorted(conditional[i], u2, side="right"))
        if j >= rel2.size:
            j = rel2.size - 1
        r1 = float(rel1[i])
        r2 = float(rel2[j])
        r1 = max(0.0, min(1.0, r1))
        r2 = max(0.0, min(1.0, r2))
        fragment = np.array([r1 * remaining[0], r2 * remaining[1]], dtype=float)
        fragment = np.minimum(fragment, remaining)
        return np.maximum(fragment, 0.0)

    def sample(self, parent, rng):
        if not self._tables_ready:
            self.build_tables()
        p = float(self.fragment_count)
        low, high = int(math.floor(p)), int(math.ceil(p))
        if low <= 1:
            low, high = 2, 2
        count = high if (rng.random() < (p - low)) else low
        remaining = parent.copy()
        fragments = []
        for _ in range(count - 1):
            fragment = self._sample_daughter(remaining, rng)
            fragments.append(fragment)
            remaining -= fragment
        fragments.append(remaining)
        return "ok", fragments


class LiveLMCFragmentModel:
    """Fragment supply from a configured live adapter, independent of rate choice."""

    def __init__(self, adapter):
        self.adapter = adapter

    def sample(self, parent, rng):
        try:
            fragments, _cost = self.adapter.sample_one_shot(parent, rng)
        except LMCLiveUnbreakable:
            return "disable", []
        return ("ok" if fragments else "reject"), fragments
