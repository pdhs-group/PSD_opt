# Agglomeration mixin: beta/alpha hooks, r_agg rebuild (JIT), single agglomeration event.
from __future__ import annotations

import numpy as np

from .fenwick_new import FenwickSampler
from .kernels.sampling import (
    nb_pick_partner_weighted_pair_delta,
    nb_rebuild_ragg_weighted_pair_delta,
)

# External JIT kernel for Î²(i,j)
from .kernels.aggregation import calc_beta as _kb_beta


class MCPBEAgg:
    """Agglomeration logic:
    - _beta: wrapper to JIT kernel
    - _alpha_ccm: 2D alpha based on component fractions (kept for parity)
    - _rebuild_all_propensities: parallel JIT rebuild of pair-delta corrected r_i
    - _do_one_agg: single event with incremental r updates + swap-pop removal
    """

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------
    def _alpha_ccm(self, idx1: int, idx2: int) -> float:
        """2D collision efficiency from component fractions and alpha_prim (length 4)."""
        if self.dim == 1:
            return float(self.alpha_prim if np.ndim(self.alpha_prim) == 0 else np.mean(self.alpha_prim))

        V = self.state.V_flat
        Vi0 = V[0, idx1]; Vi1 = V[1, idx1]; Vti = Vi0 + Vi1
        Vj0 = V[0, idx2]; Vj1 = V[1, idx2]; Vtj = Vj0 + Vj1
        if Vti <= 0.0 or Vtj <= 0.0:
            return 0.0
        p0 = (Vi0 / Vti) * (Vj0 / Vtj)
        p1 = (Vi0 / Vti) * (Vj1 / Vtj)
        p2 = (Vi1 / Vti) * (Vj0 / Vtj)
        p3 = (Vi1 / Vti) * (Vj1 / Vtj)
        ap = np.asarray(self.alpha_prim, dtype=float)
        if ap.size != 4:
            ap = np.ones(4, dtype=float)
        return float(p0 * ap[0] + p1 * ap[1] + p2 * ap[2] + p3 * ap[3])

    def _beta(self, i: int, j: int) -> float:
        """Pair kernel Î²(i,j) via external JIT calc_beta (radii array = X/2)."""
        return float(_kb_beta(int(self.COLEVAL), float(self.CORR_BETA), float(getattr(self, "G", 1.0)), self.state.X / 2.0, i, j))

    # ------------------------------------------------------------------
    # r_agg maintenance (full rebuild)
    # ------------------------------------------------------------------
    def _rebuild_all_propensities(self):
        """Rebuild weighted agglomeration propensities with shared packet correction."""
        a = self.state.a_tot
        if a <= 0:
            if self.aggregation_cache.rates is None or self.aggregation_cache.rates.shape[0] < self.state._cap:
                self.aggregation_cache.rates = np.zeros(self.state._cap, dtype=float)
            else:
                self.aggregation_cache.rates[:] = 0.0
            if self.aggregation_cache.packet is not None:
                self.aggregation_cache.packet[:] = 0.0
            return

        R = (self.state.X[:a] * 0.5).astype(np.float64)
        W = np.asarray(self.state.W[:a], dtype=np.float64)
        dW_const = float(self.agg_dW_const)
        delta = self._delta_from_weights(W, dW_const=dW_const)
        if self.aggregation_cache.packet is None or self.aggregation_cache.packet.shape[0] < self.state._cap:
            self.aggregation_cache.packet = np.zeros(self.state._cap, dtype=float)
        self.aggregation_cache.packet[:a] = delta
        beta = float(self.CORR_BETA)
        # Unit packets and integral weights give each row the same partner sum.
        # Bound its integer numerator so all partial sums in the pair kernel are exact.
        if (a >= 128 and self.COLEVAL == 3 and dW_const == 1. and beta >= np.finfo(float).tiny
                and W.max() <= (2**53 // beta.as_integer_ratio()[0]) // a
                and np.all(W >= 1.) and np.array_equal(W, np.floor(W)) and np.all(R > 0.)):
            r = W * ((W.sum() - 1.) * beta)
        else:
            r = nb_rebuild_ragg_weighted_pair_delta(self.COLEVAL, beta, self.G, R, W, delta)
        np.maximum(r, 0.0, out=r)

        if self.aggregation_cache.rates is None or self.aggregation_cache.rates.shape[0] < self.state._cap:
            self.aggregation_cache.rates = np.zeros(self.state._cap, dtype=float)
        self.aggregation_cache.rates[:a] = r
        if self.aggregation_cache.rates.shape[0] > a:
            self.aggregation_cache.rates[a:] = 0.0
        if self.aggregation_cache.packet.shape[0] > a:
            self.aggregation_cache.packet[a:] = 0.0

    def _compute_agg_dW(self, i: int, j: int) -> float:
        """Compute the fixed packet size Î”W for one agglomeration event."""
        Wi = float(self.state.W[i])
        Wj = float(self.state.W[j])
        if Wi <= 0.0 or Wj <= 0.0:
            return 0.0

        dW_const = float(self.agg_dW_const)
        dW = dW_const
        delta_i = self._update_delta_single(i, cache=self.aggregation_cache, dW_const=dW_const)
        delta_j = self._update_delta_single(j, cache=self.aggregation_cache, dW_const=dW_const)
        if i == j:
            if delta_i <= 0.0 or Wi <= 1.0:
                return 0.0
            delta_ii = min(float(delta_i), 0.5 * Wi)
            if delta_ii <= 0.0:
                return 0.0
            if dW > delta_ii:
                dW = delta_ii
        else:
            if dW > Wi:
                dW = Wi
            if dW > Wj:
                dW = Wj
            if delta_i > 0.0 and dW > delta_i:
                dW = delta_i
            if delta_j > 0.0 and dW > delta_j:
                dW = delta_j
        if not np.isfinite(dW) or dW <= 0.0:
            return 0.0
        return float(dW)

    # ------------------------------------------------------------------
    # Single agglomeration event
    # ------------------------------------------------------------------
    def _do_one_agg(self):
        a = self.state.a_tot
        if a < 2:
            self._last_agg_dW = 0.0
            return False
        # default packet for rejected/empty attempts
        self._last_agg_dW = 0.0

        # 1) pick first partner by r_i
        i = self.aggregation_cache.sampler.sample(self._rng)

        # 2) weighted partner sampling + acceptance (numba)
        R = (self.state.X[:a] * 0.5).astype(np.float64)
        W = np.asarray(self.state.W[:a], dtype=np.float64)
        if self.dim == 1:
            alpha1d = float(self.alpha_prim if np.ndim(self.alpha_prim) == 0 else np.mean(self.alpha_prim))
            alpha4 = np.zeros(4, dtype=np.float64)
            V0 = np.asarray(self.state.V_flat[0, :a], dtype=np.float64)
            V1 = np.zeros_like(V0)
        else:
            alpha1d = 1.0
            ap = np.asarray(self.alpha_prim, dtype=np.float64)
            alpha4 = ap if ap.size == 4 else np.ones(4, dtype=np.float64)
            V0 = np.asarray(self.state.V_flat[0, :a], dtype=np.float64)
            V1 = np.asarray(self.state.V_flat[1, :a], dtype=np.float64)

        SIZEEVAL = int(getattr(self, "SIZEEVAL", 1))
        X_SEL = float(getattr(self, "X_SEL", 0.31))
        Y_SEL = float(getattr(self, "Y_SEL", 1.06))
        Vmean2 = float(np.mean(self.V0[-1, :]) ** 2) if hasattr(self, "V0") else float(np.mean(self.state.V_flat[-1, :a]) ** 2)

        u_sel = float(self._rng.random())
        u_acc = float(self._rng.random())
        Wi_selected = float(W[i])
        partner_total = (
            float(self.aggregation_cache.rates[i]) / Wi_selected
            if Wi_selected > 0.0
            else 0.0
        )
        j, pick_w = nb_pick_partner_weighted_pair_delta(
            i,
            int(self.COLEVAL), float(self.CORR_BETA), float(getattr(self, "G", 1.0)),
            R,
            W,
            np.asarray(self.aggregation_cache.packet[:a], dtype=np.float64),
            partner_total,
            V0, V1, int(self.dim),
            float(alpha1d), alpha4, SIZEEVAL, X_SEL, Y_SEL, Vmean2,
            u_sel, u_acc,
        )
        if j < 0 or pick_w <= 0.0:
            return False
        # 3) fixed packet size Î”W for this accepted event
        dW = self._compute_agg_dW(i, j)
        if dW <= 0.0:
            return False
        self._last_agg_dW = dW

        # 4) create one new compute particle for merged products with weight dW
        Vi = self.state.V_flat[: self.dim, i].copy()
        Vj = self.state.V_flat[: self.dim, j].copy()
        Vnew = Vi + Vj

        self._append_particle_column(Vnew)
        new_idx = self.state.a_tot - 1
        self.state.W[new_idx] = dW

        # 5) consume dW from parents (self-agglomeration consumes 2*dW from one packet)
        if i == j:
            if i < self.state.a_tot:
                w_now = float(self.state.W[i])
                w_rem = w_now - 2.0 * dW
                if w_rem > 0.0:
                    self.state.W[i] = w_rem
                else:
                    self._remove_particle_column(i)
        else:
            for idx in sorted({int(i), int(j)}, reverse=True):
                if idx >= self.state.a_tot:
                    continue
                w_now = float(self.state.W[idx])
                w_rem = w_now - dW
                if w_rem > 0.0:
                    self.state.W[idx] = w_rem
                else:
                    self._remove_particle_column(idx)

        # 6) full weighted agglomeration propensity refresh (simple and consistent)
        self._rebuild_all_propensities()
        self.aggregation_cache.sampler = FenwickSampler(self.aggregation_cache.rates[: self.state.a_tot])

        return True
