# Core simulation framework: initialization, capacity buffers, main loop,
# time stepping, doubling control volume, basic column ops.
from __future__ import annotations

import math
import os
import time
import warnings
from typing import Optional, Sequence, Any, Tuple

import numpy as np
from .initialization import WMCPBEInitialization
from .repeats import solve_repeats
from .engine import solve
from .runtime import ProcessCache, DryResults
from .fenwick_new import FenwickSampler
from .mcpbe_time_helper import MCPBETimeHelper
from .state import DryParticleState




class MCPBEBase(MCPBETimeHelper, WMCPBEInitialization):
    """Initialize runs and coordinate state operations with process caches."""

    solve = solve
    solve_repeats = solve_repeats

    # ---------------------------------------------------------------------
    # Construction / init
    # ---------------------------------------------------------------------
    def __init__(self, recipe):
        """Create one ready-to-run solver from its explicit recipe."""
        from pathlib import Path

        self.work_dir = Path.cwd()
        self.state: Optional[DryParticleState] = None
        self._open_mmaps = []
        self._dump_runtime_paths = {}
        self.aggregation_cache = ProcessCache()
        self.breakage_cache = ProcessCache()
        self.results = DryResults()
        self.initialize(recipe)
                        
    def _init_lmc(self):
        """Construct the selected models from explicit route parameters."""
        self.lmc_live = None
        self.lmc_breakage_adapter = None

        if self.use_lmc_live:
            from .lmc_adapter import LMCLiveAdapter

            br = self.recipe.breakage
            self.lmc_live = LMCLiveAdapter(br.fragments, br.aggregate, self.recipe.run.strict_checks)

        # -------------- Energy-surrogate breakage-rate model init (import on demand) --------------
        if self.lmc_use_breakage_model:
            self.lmc_mixed_MAS = float(self.lmc_mixed_MAS)
            self.lmc_mixed_breakage_model_path = self.lmc_mixed_breakage_model_path
            self.lmc_pure_breakage_model_path = self.lmc_pure_breakage_model_path
            self.lmc_mixed_breakage_model_kind = str(self.lmc_mixed_breakage_model_kind)
            self.lmc_pure_breakage_model_kind = str(self.lmc_pure_breakage_model_kind)
            self.lmc_mixed_breakage_model_logV_bounds = self.lmc_mixed_breakage_model_logV_bounds
            self.lmc_pure_breakage_model_logV_bounds = self.lmc_pure_breakage_model_logV_bounds
            from .breakage_adapter import BreakageRateAdapter

            self.lmc_breakage_adapter = BreakageRateAdapter(
                mixed_model_kind=self.lmc_mixed_breakage_model_kind,
                mixed_model_path=self.lmc_mixed_breakage_model_path,
                pure_model_kind=self.lmc_pure_breakage_model_kind,
                pure_model_path=self.lmc_pure_breakage_model_path,
                lambda_E=self.lmc_lambda_E,
                energy_exp=self.lmc_energy_exp,
                gamma=self.lmc_gamma,
                NO_FRAG=self.lmc_NO_FRAG,
                int_bre=self.lmc_int_bre,
                Df=self.lmc_Df,
                MAS=self.lmc_mixed_MAS,
                STR=self.lmc_STR,
                rate_min=self.lmc_rate_min,
                rate_max=self.lmc_rate_max,
                A0_run=self.lmc_A0_runtime,
                mixed_model_logV_bounds=self.lmc_mixed_breakage_model_logV_bounds,
                pure_model_logV_bounds=self.lmc_pure_breakage_model_logV_bounds,
                warn_model_extrapolation=self.lmc_warn_model_extrapolation,
            )

        if self.process_type in ("breakage", "mix"):
            self._prepare_break_config()

    
    # ---------------------------------------------------------------------
    # Validation & helpers
    # ---------------------------------------------------------------------
    def _validate_input_arrays(self):
        dim = self.dim
        for name in ("c", "x", "PGV", "SIG"):
            values = np.asarray(getattr(self, name))
            if values.shape != (dim,):
                raise ValueError(f"`{name}` must be a 1D array of length dim={dim}.")
        for name in ("c", "x", "SIG"):
            values = np.asarray(getattr(self, name), dtype=float)
            if not np.all(np.isfinite(values)) or np.any(values < 0.0):
                raise ValueError(f"`{name}` must contain finite non-negative values.")
        if np.any(np.asarray(self.x) == 0.0):
            raise ValueError("Primary diameters x must be strictly positive.")
        if not np.isfinite(self.a0) or self.a0 <= 0.0:
            raise ValueError("a0 must be finite and strictly positive.")

    def _growth_factor(self) -> float:
        """Dynamic capacity growth factor in [1.1, 2.0], more aggressive early in time."""
        T = float(getattr(self, "t_total", 1.0))
        t = float(getattr(self, "_elapsed", 0.0))
        r = 1.0 - min(max(t / max(T, 1e-12), 0.0), 1.0)
        f = 1.1 + 0.9 * r  # in [1.1, 2.0]
        return float(min(2.0, max(1.1, f)))

    def _compute_frag_num(self):
        """Expected number of fragments per break event from BREAKFVAL & v."""
        v = float(self.pl_v)
        bf = int(self.BREAKFVAL)
        if self.dim == 1:
            if bf == 1:
                p = 4.0
            elif bf == 2:
                p = 2.0
            elif bf == 3:
                p = v
            elif bf == 4:
                p = (v + 1.0) / max(v, 1e-12)
            elif bf == 5:
                p = (v + 2.0) / max(v, 1e-12)
            else:
                raise ValueError(f"Unsupported BREAKFVAL={bf} for 1D.")
        else:
            if bf == 1:
                p = 4.0
            elif bf == 2:
                p = 2.0
            elif bf == 3:
                raise ValueError("BREAKFVAL=3 (product function) not implemented for 2D!")
            elif bf == 4:
                p = (v + 1.0) / max(v, 1e-12)
            elif bf == 5:
                p = (2.0 * v + 1.0) * (v + 2.0) / (2.0 * max(v, 1e-12) * (v + 1.0))
            else:
                raise ValueError(f"Unsupported BREAKFVAL={bf} for 2D.")
        if p <= 1.0:
            raise ValueError(
                f"Expected number of fragments p={p:.3f} must be > 1. Check BREAKFVAL/pl_v."
            )
        self.frag_num = float(p)

    # ---------------------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------------------
    def _initialize_particles(
        self,
        init_Vc: bool = True,
        V_flat: Optional[np.ndarray] = None,
        W_init: Optional[np.ndarray] = None,
        init_cdf: Optional[dict] = None,
        Vc: Optional[float] = None,
    ):
        """
        Initialize particle arrays (V_flat, X) and NEW: weight array W.
        This version keeps the original DSMC logic, but adds weight tracking.
        """
        dim = int(self.dim)
        if dim not in (1, 2):
            raise ValueError("Dry particle state supports dim=1 or dim=2.")
        if init_cdf is not None and (V_flat is not None or W_init is not None):
            raise ValueError("init_cdf cannot be combined with explicit particle volumes or weights.")
        if init_Vc and Vc is not None:
            raise ValueError("Provide either init_Vc=True or an explicit Vc, not both.")
        if not init_Vc:
            if Vc is None or not np.isfinite(Vc) or Vc <= 0.0:
                raise ValueError("init_Vc=False requires an explicit finite positive Vc.")
            if V_flat is None and init_cdf is None:
                raise ValueError("init_Vc=False requires explicit particle volumes or init_cdf.")
        if init_Vc:
            self._validate_input_arrays()
            self.c = np.asarray(self.c, dtype=float)
            self.x = np.asarray(self.x, dtype=float)
            self.PGV = np.asarray(self.PGV)
            self.SIG = np.asarray(self.SIG, dtype=float)
            self.v = (self.x ** 3) * math.pi / 6.0
            self.n = np.round(self.c / self.v)
            self.n0 = float(np.sum(self.n))
            if self.n0 <= 0:
                raise ValueError("Total primary particle count `n0` must be > 0 (check c and x).")
            Vc = self.a0 / self.n0
            self.a = np.round(self.n * Vc).astype(int)
            total_cols = int(np.sum(self.a))
            if total_cols <= 0:
                raise ValueError("No particles to initialize (sum(a) == 0). Check c/x/PGV/SIG.")
    
        used_cdf_init = False
        if init_cdf is not None:
            V_init, W_cdf = self._build_init_from_cdf(init_cdf)
            used_cdf_init = True
        elif V_flat is None:
            V_init = np.zeros((dim + 1, total_cols), dtype=float)
            cnt = 0
            for i in range(dim):
                ai = int(self.a[i])
                if ai <= 0:
                    continue
                p = str(self.PGV[i])
                if p == "mono":
                    V_init[i, cnt : cnt + ai] = self.v[i]
                elif p == "norm":
                    mu = self.v[i]
                    sig = float(self.SIG[i]) * mu
                    V_init[i, cnt : cnt + ai] = self._rng.normal(mu, sig, ai)
                elif p == "weibull":
                    V_init[i, cnt : cnt + ai] = self._rng.weibull(2.0, ai) * (self.SIG[i] * self.v[i])
                else:
                    raise ValueError(
                        f"Unsupported PGV[{i}]='{p}'. Use 'mono' | 'norm' | 'weibull'."
                    )
                cnt += ai
    
            # The total row is derived explicitly; invalid draws are rejected.
            V_init[-1, :] = np.sum(V_init[:dim, :], axis=0)
        else:
            V_init = np.asarray(V_flat, dtype=float)

        if V_init.ndim != 2 or V_init.shape[0] != dim + 1 or V_init.shape[1] == 0:
            raise ValueError("V_flat must be a non-empty array with shape (dim + 1, particles).")
        if not np.all(np.isfinite(V_init)) or np.any(V_init[:dim] < 0.0) or np.any(V_init[-1] <= 0.0):
            raise ValueError("Initial particle volumes must be finite, non-negative and have positive totals.")
        if not np.array_equal(V_init[-1], np.sum(V_init[:dim], axis=0)):
            raise ValueError("Total particle volume must equal the sum of component volumes.")
    
        if W_init is not None:
            W_init = np.asarray(W_init, dtype=float)
            if W_init.ndim != 1 or W_init.size != V_init.shape[1]:
                raise ValueError(
                    "W_init must have the same number of entries as V_flat columns."
                )
            if not np.all(np.isfinite(W_init)) or np.any(W_init <= 0.0):
                raise ValueError("Initial particle weights must be finite and strictly positive.")

        a0_eff = V_init.shape[1]
        if a0_eff <= 0:
            raise ValueError("No particles initialized after filtering non-positive volumes.")
        
        # -------------------------
        # Optional: compress initial particles & define weights
        # -------------------------
        if used_cdf_init:
            a0_eff_new = int(a0_eff)
            W_new = np.asarray(W_cdf, dtype=float)
        elif W_init is not None:
            a0_eff_new = int(a0_eff)
            W_new = np.asarray(W_init, dtype=float)
        else:
            V_eff_init = int(getattr(self, "V_eff_init", 0) or 0)
            V_eff_mod = str(getattr(self, "V_eff_mod", "Q0") or "Q0")

            if V_eff_init > 0 and V_eff_init < a0_eff:
                V_new, W_new = self._compress_init_by_quantile(V_init, V_eff_init, V_eff_mod)
                V_init = V_new
                a0_eff_new = int(V_eff_init)
            else:
                a0_eff_new = int(a0_eff)
                W_new = np.ones(a0_eff_new, dtype=float)
        
        # -------------------------
        # Capacity buffers (use *compressed* length)
        # -------------------------
        cap = max(a0_eff_new + max(8, a0_eff_new // 10), 16)
        volume_buffer = np.zeros((dim + 1, cap), dtype=float)
        volume_buffer[:, :a0_eff_new] = V_init
        diameter_buffer = np.zeros(cap, dtype=float)
        diameter_buffer[:a0_eff_new] = self._vol2diam(volume_buffer[-1, :a0_eff_new])
        
        # -------------------------
        # Weight array W (use *compressed* length)
        # -------------------------
        weight_buffer = np.zeros(cap, dtype=float)
        weight_buffer[:a0_eff_new] = W_new
        state = DryParticleState(volume_buffer, weight_buffer, diameter_buffer, a0_eff_new, int(cap), float(Vc))
        state.validate(strict=self.recipe.run.strict_checks)
        self.state = state

        # -------------------------
        # Time & saved snapshots
        # -------------------------
        if self.t_vec is None:
            steps = max(1, int(self.t_total // max(1, self.t_write)))
            self.t_vec = np.linspace(0.0, float(self.t_total), steps + 1)
    
        # Expected fragment number for breakage
        if self.process_type in ("breakage", "mix") and not self.use_lmc_live:
            self._compute_frag_num()

        self._recon_count = 0
        self._recon_last_iter = 0
        self._recon_cooldown_until_iter = -1
    
        # Save initial state (only active slice)
        self.V0 = self.state.V_flat[:, :self.state.a_tot].copy()
        self.X0 = self.state.X[:self.state.a_tot].copy()
        self.W0 = self.state.W[:self.state.a_tot].copy()
    
        self.V0_save = [self.V0.copy()]
        self.W0_save = [self.W0.copy()]
    
        self.results.V_save = [self.state.V_flat[:, :self.state.a_tot].copy()]
        self.results.W_save = [self.state.W[:self.state.a_tot].copy()]
    
        self.results.Vc_save = [float(self.state.Vc)]
        self.step = 1
    
        # left/right snapshot containers for post-processing
        self.results.V_save_left = [self.state.V_flat[:, :self.state.a_tot].copy()]
        self.results.W_save_left = [self.state.W[:self.state.a_tot].copy()]
        self.results.t_left = [0.0]
        self.results.t_right = [0.0]

        # Reference active-column count for control-volume doubling.
        # Important when V_eff_init compression is enabled: using raw a0 can
        # trigger premature doubling right after initialization.
        self._cv_a_ref = int(self.state.a_tot)

    def _build_init_from_cdf(self, init_cdf: dict) -> tuple[np.ndarray, np.ndarray]:
        """Build weighted initial particles directly from experimental CDF data.

        Expected keys in `init_cdf`:
          - x_grid: diameter grid
          - cdf: cumulative distribution on x_grid
          - basis: "number" (Q0) or "volume" (Q3)
          - n_ref: positive reference represented-particle count
          - target_n: positive number of representatives
        For volume basis, total_vol_ref is also required. Inputs must already
        be finite, sorted and normalized; no data repair is performed here.
        """
        if int(self.dim) != 1:
            raise ValueError("CDF-based initialization currently supports dim=1 only.")

        x = np.asarray(init_cdf["x_grid"], dtype=float)
        cdf = np.asarray(init_cdf["cdf"], dtype=float)
        if x.ndim != 1 or cdf.ndim != 1 or x.size < 2 or x.shape != cdf.shape:
            raise ValueError("init_cdf requires same-length 1D x_grid and cdf with at least two points.")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(cdf)):
            raise ValueError("init_cdf coordinates and probabilities must be finite.")
        if np.any(x < 0.0) or np.any(np.diff(x) <= 0.0) or (x[0] == 0.0 and cdf[0] != 0.0):
            raise ValueError("init_cdf diameters must be strictly increasing and non-negative; zero requires zero cumulative probability.")
        if cdf[0] < 0.0 or np.any(np.diff(cdf) < 0.0) or cdf[-1] != 1.0:
            raise ValueError("init_cdf probabilities must be non-negative, monotone and normalized to 1.")

        basis = init_cdf["basis"]
        if basis not in ("number", "volume"):
            raise ValueError(f"Unsupported init_cdf basis={basis!r}; use 'number' or 'volume'.")

        # keep unique CDF points for inverse interpolation cdf -> x
        c_u, idx_u = np.unique(cdf, return_index=True)
        x_u = x[idx_u]
        if c_u.size < 2:
            raise ValueError("init_cdf cdf is degenerate.")

        if c_u[0] > 0.0:
            c_u = np.concatenate(([0.0], c_u))
            x_u = np.concatenate(([x_u[0]], x_u))
        n_ref = init_cdf["n_ref"]
        target_n = init_cdf["target_n"]
        for name, value in (("n_ref", n_ref), ("target_n", target_n)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"init_cdf {name} must be a positive integer.")

        q = (np.arange(target_n, dtype=float) + 0.5) / float(target_n)
        x_rep = np.interp(q, c_u, x_u)
        v_rep = (math.pi / 6.0) * x_rep ** 3

        if basis == "number":
            w_each = float(n_ref) / float(target_n)
            w_rep = np.full(target_n, w_each, dtype=float)
        else:
            total_vol_ref = float(init_cdf["total_vol_ref"])
            if (not np.isfinite(total_vol_ref)) or total_vol_ref <= 0.0:
                raise ValueError("Volume CDF initialization requires a finite positive total_vol_ref.")
            rep_vol_each = total_vol_ref / float(target_n)
            w_rep = rep_vol_each / v_rep

        V_init = np.zeros((2, target_n), dtype=float)
        V_init[0, :] = v_rep
        V_init[1, :] = v_rep
        return V_init, w_rep


    def _validate_packet_weight_configuration(self, process_type: str) -> None:
        """Reject removed packet controls and validate active fixed weights."""
        legacy_attributes = (
            "break_dW_min",
            "break_dW_max",
            "break_dW_mode",
            "agg_dW_min",
            "agg_dW_max",
            "agg_dW_mode",
            "agg_dW_alpha",
        )
        for attribute_name in legacy_attributes:
            if hasattr(self, attribute_name):
                raise AttributeError(
                    f"`{attribute_name}` is no longer supported. "
                    "Use `break_dW_const` or `agg_dW_const` instead."
                )

        if process_type in ("agglomeration", "mix"):
            agg_dW_const = float(self.agg_dW_const)
            if not math.isfinite(agg_dW_const) or agg_dW_const <= 0.0:
                raise ValueError("`agg_dW_const` must be a positive finite value.")
        if process_type in ("breakage", "mix"):
            break_dW_const = float(self.break_dW_const)
            if not math.isfinite(break_dW_const) or break_dW_const <= 0.0:
                raise ValueError("`break_dW_const` must be a positive finite value.")

    def _initialize_samplers(self):
        """Build (or resize) samplers for agglomeration/breakage based on process_type."""
        pt = self.process_type
        self._validate_packet_weight_configuration(pt)

        # Agglomeration
        if pt in ("agglomeration", "mix"):
            self._rebuild_all_propensities()  # from AgglomerationMixin
            if self.aggregation_cache.rates is None or self.aggregation_cache.rates.shape[0] < self.state._cap:
                buf = np.zeros(self.state._cap, dtype=float)
                if self.aggregation_cache.rates is not None:
                    buf[:self.state.a_tot] = self.aggregation_cache.rates[:self.state.a_tot]
                self.aggregation_cache.rates = buf
            self.aggregation_cache.sampler = FenwickSampler(self.aggregation_cache.rates[:self.state.a_tot])
        else:
            self.aggregation_cache.rates = np.zeros(self.state._cap, dtype=float)
            self.aggregation_cache.packet = np.zeros(self.state._cap, dtype=float)
            self.aggregation_cache.sampler = None

        # Breakage
        if pt in ("breakage", "mix"):
            self._calc_break_rates_full()  # from BreakageMixin
            self.breakage_cache.sampler = FenwickSampler(self.breakage_cache.rates[:self.state.a_tot])
        else:
            self.breakage_cache.rates = np.zeros(self.state._cap, dtype=float)
            self.breakage_cache.packet = np.zeros(self.state._cap, dtype=float)
            self.breakage_cache.sampler = None

    def _compress_init_by_quantile(
        self,
        V_init: np.ndarray,
        V_eff_init: int,
        V_eff_mod: str = "Q0",
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compress initial particles (columns) to V_eff_init representatives by uniform quantiles
        on the *vertical axis* (CDF value), using either:
    
          - Q0: number-CDF  (each original column has equal probability mass)
                -> output weights are equal: W = N / V_eff_init
          - Q3: volume-CDF  (probability mass proportional to Vtot)
                -> output weights are generally unequal, chosen so each representative carries
                   equal "represented volume" share: W_k = (total_volume / V_eff_init) / Vtot_k
    
        Returns:
          V_new: shape (dim+1, V_eff_init)
          W_new: shape (V_eff_init,)
        """
        if V_eff_init <= 0:
            raise ValueError("V_eff_init must be > 0 for compression.")
    
        V_eff_mod = str(V_eff_mod).strip().upper()
        V = np.asarray(V_init, dtype=float)
        if V.ndim != 2:
            raise ValueError("V_init must be a 2D array (dim+1, N).")
    
        N = int(V.shape[1])
        if V_eff_init >= N:
            # no-op: keep all, weights=1
            return V.copy(), np.ones(N, dtype=float)
    
        Vtot = np.asarray(V[-1, :], dtype=float)
        if np.any(~np.isfinite(Vtot)) or np.any(Vtot <= 0.0):
            raise ValueError("Compression requires finite, positive Vtot in V_init[-1,:].")
    
        # sort by Vtot
        order = np.argsort(Vtot)
        V_sorted = V[:, order]
        Vtot_sorted = Vtot[order]
    
        # midpoint quantiles
        q = (np.arange(V_eff_init, dtype=float) + 0.5) / float(V_eff_init)
    
        def pick_indices_from_cdf(cdf: np.ndarray, qgrid: np.ndarray) -> np.ndarray:
            idx = np.searchsorted(cdf, qgrid, side="left")
            return np.clip(idx, 0, cdf.size - 1).astype(int)
    
        if V_eff_mod == "Q0":
            # number-CDF
            cdf = (np.arange(N, dtype=float) + 1.0) / float(N)
            pick = pick_indices_from_cdf(cdf, q)
            V_new = V_sorted[:, pick].copy()
    
            w_each = float(N) / float(V_eff_init)
            W_new = np.full(V_eff_init, w_each, dtype=float)
            return V_new, W_new
    
        if V_eff_mod == "Q3":
            # volume-CDF (mass proportional to Vtot)
            tot_vol = float(np.sum(Vtot_sorted))
            if not np.isfinite(tot_vol) or tot_vol <= 0.0:
                raise ValueError("Invalid total volume for Q3 compression.")
    
            cdf = np.cumsum(Vtot_sorted) / tot_vol
            pick = pick_indices_from_cdf(cdf, q)
            V_new = V_sorted[:, pick].copy()
    
            # equal represented volume share per representative
            rep_vol_each = tot_vol / float(V_eff_init)
            Vp = np.maximum(V_new[-1, :].astype(float), 1e-300)
            W_new = rep_vol_each / Vp
            return V_new, W_new
    
        raise ValueError(f"Unknown V_eff_mod='{V_eff_mod}'. Use 'Q0' or 'Q3'.")

    # ---------------------------------------------------------------------
    # Capacity management
    # ---------------------------------------------------------------------
    def _ensure_capacity_for(self, extra: int):
        """Ensure capacity for `a_tot + extra` active columns. Grow with factor in [1.1, 2.0]."""
        need = self.state.a_tot + int(extra)
        if self.state._cap >= need:
            return
        old_cap = self.state._cap
        factor = self._growth_factor()
        new_cap = int(max(math.ceil(old_cap * factor), need))
    
        self.state.reserve(new_cap)
        self.aggregation_cache.resize(new_cap, self.state.a_tot)
        self.breakage_cache.resize(new_cap, self.state.a_tot)

        # Print expansion info
        if self.VERBOSE:
            print(
                f"[MC-PBE] Capacity grown at t={self._elapsed:.6g} "
                f"after {self._iter_count} events: cap {old_cap} -> {new_cap} "
                f"(x{new_cap/max(old_cap,1):.2f})"
            )


    def _maybe_double_control_volume(self, elapsed_time: float, iter_count: int):
        """Duplicate state to keep statistics when particle count drops (agglomeration dominates)."""
        if self.process_type not in ("agglomeration", "mix"):
            return
        if self.state.a_tot <= 0:
            return

        # Use compressed-initial active count as baseline to avoid false trigger
        # when V_eff_init << a0.
        a_ref = self._cv_a_ref

        if self.state.a_tot > a_ref / 2:
            return

        old_a = self.state.a_tot
        old_Vc = float(self.state.Vc)

        old_cap = self.state._cap
        self.state.duplicate_control_volume()
        for cache in (self.aggregation_cache, self.breakage_cache):
            if self.state._cap != old_cap:
                cache.resize(self.state._cap, old_a)
            elif cache.packet is not None:
                cache.packet[:self.state.a_tot] = np.concatenate((cache.packet[:old_a], cache.packet[:old_a]))

        if hasattr(self, "W0") and isinstance(self.W0, np.ndarray):
            # Keep the original initial support fixed; control-volume doubling
            # only changes the represented multiplicity of that support.
            self.W0 *= 2.0

        # Rebuild samplers from active slices
        if self.process_type in ("agglomeration", "mix"):
            self._rebuild_all_propensities()
            self.aggregation_cache.sampler = FenwickSampler(self.aggregation_cache.rates[:self.state.a_tot])
        if self.process_type in ("breakage", "mix"):
            self._calc_break_rates_full()
            self.breakage_cache.sampler = FenwickSampler(self.breakage_cache.rates[:self.state.a_tot])
        if self.VERBOSE:    
            print(
                f"[MC-PBE] Control volume doubled at t={elapsed_time:.6g} after {iter_count} events: "
                f"a_tot {old_a} -> {self.state.a_tot}, Vc {old_Vc:.6g} -> {self.state.Vc:.6g}"
            )

    # ---------------------------------------------------------------------
    # Utilities
    # ---------------------------------------------------------------------
    def _vol2diam(self, V: np.ndarray) -> np.ndarray:
        return (6.0 * V / math.pi) ** (1.0 / 3.0)


    # ---------------------------------------------------------------------
    # Main solve loop
    # ---------------------------------------------------------------------
    






    # ---------------------------------------------------------------------
    # Column ops (capacity style)
    # ---------------------------------------------------------------------
    def _remove_particle_column(self, j: int):
        last = self.state.a_tot - 1
        self.state.remove(j)
        self.aggregation_cache.remove(j, last)
        self.breakage_cache.remove(j, last)

    def _append_particle_column(self, frag_vols: np.ndarray):
        self._ensure_capacity_for(1)
        idx = self.state.append(np.asarray(frag_vols, dtype=float), 1.0)
        for cache in (self.aggregation_cache, self.breakage_cache):
            if cache.packet is not None:
                cache.packet[idx] = 0.0
            if cache.sampler is not None:
                cache.sampler.append(float(cache.rates[idx]))

    def _ensure_break_sampler(self):
        """(Re)build break sampler from active slice if needed."""
        if self.breakage_cache.sampler is None:
            self.breakage_cache.sampler = FenwickSampler(self.breakage_cache.rates[:self.state.a_tot])
    
    def _close(self, gc_clean=True):
        self._close_open_mmaps()

        cancel_flag = getattr(self, "cancel_flag", None)
        cancelled = isinstance(cancel_flag, dict) and bool(cancel_flag.get("cancel", False))
        if cancelled:
            dump_paths = getattr(self, "_dump_runtime_paths", {}) or {}
            for key in ("moments", "cdf_vals"):
                pth = dump_paths.get(key, None)
                if pth and os.path.exists(pth):
                    try:
                        os.remove(pth)
                    except OSError:
                        pass

        self.state = None
        self.aggregation_cache = None
        self.breakage_cache = None
        self.results = None
        self.V0 = self.X0 = self.V0_save = None
        if self.lmc_live is not None:
            self.lmc_live.close()
        self.lmc_live = None
        if gc_clean:
            import gc
            gc.collect()

    def _close_open_mmaps(self):
        handles = getattr(self, "_open_mmaps", None)
        if not handles:
            self._open_mmaps = []
            return

        for mm in list(handles):
            try:
                mm.flush()
            except Exception:
                pass
            try:
                mmap_obj = getattr(mm, "_mmap", None)
                if mmap_obj is not None:
                    mmap_obj.close()
            except Exception:
                pass
        self._open_mmaps = []
            
    def _check_state_before_solve(self):
        """Validate required state and samplers before starting a trajectory."""
        if self.state is None:
            raise RuntimeError("Particle state is not initialized.")
        self.state.validate(strict=self.recipe.run.strict_checks)
        if self.state.dim != self.dim:
            raise ValueError("Particle state dimension differs from the solver configuration.")
        tv = np.asarray(self.t_vec, dtype=float)
        if tv.ndim != 1 or tv.size == 0 or not np.all(np.isfinite(tv)) or not np.all(np.diff(tv) > 0):
            raise ValueError("t_vec must be a non-empty finite, strictly increasing 1D array.")
        pt = self.process_type
        if pt not in ("agglomeration", "breakage", "mix"):
            raise ValueError(f"Unsupported process_type={pt!r}.")
        if pt in ("agglomeration", "mix") and self.aggregation_cache.sampler is None:
            raise RuntimeError("Agglomeration sampler is not initialized.")
        if pt in ("breakage", "mix") and self.breakage_cache.sampler is None:
            raise RuntimeError("Breakage sampler is not initialized.")

    def _log_debug_config(self):
        """Display the actual run recipe, not inactive historical parameters."""
        print("[MC-PBE]", self.recipe)
        print(f"[MC-PBE] active={self.state.a_tot}, capacity={self.state._cap}, Vc={self.state.Vc}")
