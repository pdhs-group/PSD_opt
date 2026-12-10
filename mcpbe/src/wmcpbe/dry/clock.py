from __future__ import annotations

import math
from typing import Optional

import numpy as np


def ensure_delta_array(solver, cache) -> np.ndarray:
    arr = cache.packet
    cap = int(solver.state._cap)
    if arr is None or arr.shape[0] < cap:
        arr = np.zeros(max(8, cap), dtype=float)
        cache.packet = arr
    return arr


def delta_from_weights(W: np.ndarray, dW_const: float) -> np.ndarray:
    delta = np.minimum(np.asarray(W, dtype=float), float(dW_const))
    delta = np.where(np.isfinite(delta) & (delta > 0.0), delta, 0.0)
    return delta


def update_delta_single(
    solver,
    i: int,
    *,
    cache,
    dW_const: float,
) -> float:
    arr = ensure_delta_array(solver, cache)
    a_tot = int(solver.state.a_tot)
    if i < 0 or i >= a_tot:
        return 0.0
    Wi = float(solver.state.W[i])
    delta = min(float(dW_const), Wi) if (np.isfinite(Wi) and Wi > 0.0) else 0.0
    arr[i] = delta
    return float(delta)


def log_mean_positive(x: float, y: float) -> float:
    if (not np.isfinite(x)) or (not np.isfinite(y)) or x <= 0.0 or y <= 0.0:
        return float("nan")
    if np.isclose(x, y, rtol=1e-12, atol=0.0):
        return 0.5 * (x + y)
    return (y - x) / math.log(y / x)


def dt_agg_from_sum_prop(a_tot: int, Vc: float, sum_prop: float) -> float:
    if a_tot < 2 or sum_prop <= 0.0:
        return float("inf")
    return 2.0 * float(Vc) * (a_tot - 1) / (a_tot * sum_prop)


def dt_agg_from_sum_prop_pair(a_tot: int, Vc: float, sum_prop_before: float, sum_prop_after: float) -> float:
    if a_tot < 2:
        return float("inf")
    prop_eff = log_mean_positive(float(sum_prop_before), float(sum_prop_after))
    if (not np.isfinite(prop_eff)) or prop_eff <= 0.0:
        return float("inf")
    return 2.0 * float(Vc) * (a_tot - 1) / (a_tot * prop_eff)


def dt_break_from_sum_prop(sum_prop: float) -> float:
    if sum_prop <= 0.0:
        return float("inf")
    return 1.0 / sum_prop

def dt_break_from_sum_prop_pair(sum_prop_before: float, sum_prop_after: float) -> float:
    prop_eff = log_mean_positive(float(sum_prop_before), float(sum_prop_after))
    if (not np.isfinite(prop_eff)) or prop_eff <= 0.0:
        return float("inf")
    return 1.0 / prop_eff


def agg_rate_from_sum_prop(a_tot: int, Vc: float, sum_prop: float) -> float:
    if a_tot < 2 or sum_prop <= 0.0:
        return 0.0
    return float(a_tot) * float(sum_prop) / (2.0 * float(Vc) * (float(a_tot) - 1.0))


def mix_total_rate_from_sum_prop(a_tot: int, Vc: float, sum_prop_agg: float, sum_prop_break: float) -> float:
    return agg_rate_from_sum_prop(a_tot, Vc, sum_prop_agg) + max(float(sum_prop_break), 0.0)

class MCPBETimeHelper:
    def _draw_time_multiplier(self) -> float:
        if not self.exp_time_step:
            return 1.0
        rng = self._rng
        u = max(float(rng.random()), 1e-300)
        return -math.log(u)

    def _build_agg_dt_strategy(self):
        use_pair = self.sum_prop_pair

        def initial_dt(sum_prop: float) -> float:
            return self._dt_agg_from_sum_prop(float(sum_prop)) * self._draw_time_multiplier()

        if use_pair:
            def event_dt(sum_prop_before: float, sum_prop_after: float) -> float:
                return self._dt_agg_from_sum_prop_pair(
                    float(sum_prop_before), float(sum_prop_after)
                ) * self._draw_time_multiplier()
        else:
            def event_dt(sum_prop_before: float, _sum_prop_after: float) -> float:
                return self._dt_agg_from_sum_prop(float(sum_prop_before)) * self._draw_time_multiplier()

        return initial_dt, event_dt

    def _build_break_dt_strategy(self):
        use_pair = self.sum_prop_pair

        def initial_dt(sum_prop: float) -> float:
            return self._dt_break_from_sum_prop(float(sum_prop)) * self._draw_time_multiplier()

        if use_pair:
            def event_dt(sum_prop_before: float, sum_prop_after: float) -> float:
                return self._dt_break_from_sum_prop_pair(
                    float(sum_prop_before), float(sum_prop_after)
                ) * self._draw_time_multiplier()
        else:
            def event_dt(sum_prop_before: float, _sum_prop_after: float) -> float:
                return self._dt_break_from_sum_prop(float(sum_prop_before)) * self._draw_time_multiplier()

        return initial_dt, event_dt

    def _build_mix_dt_strategy(self):
        use_pair = self.sum_prop_pair

        def initial_dt(total_rate: float) -> float:
            if total_rate <= 0.0:
                return float("inf")
            return (1.0 / float(total_rate)) * self._draw_time_multiplier()

        if use_pair:
            def event_dt(total_rate_before: float, total_rate_after: float) -> float:
                prop_eff = self._log_mean_positive(float(total_rate_before), float(total_rate_after))
                if (not np.isfinite(prop_eff)) or prop_eff <= 0.0:
                    return float("inf")
                return (1.0 / prop_eff) * self._draw_time_multiplier()
        else:
            def event_dt(total_rate_before: float, _total_rate_after: float) -> float:
                if total_rate_before <= 0.0:
                    return float("inf")
                return (1.0 / float(total_rate_before)) * self._draw_time_multiplier()

        return initial_dt, event_dt

    def _delta_from_weights(self, W: np.ndarray, *, dW_const: float) -> np.ndarray:
        return delta_from_weights(W, dW_const)

    def _update_delta_single(self, i: int, *, cache, dW_const: float) -> float:
        return update_delta_single(self, i, cache=cache, dW_const=dW_const)

    @staticmethod
    def _log_mean_positive(x: float, y: float) -> float:
        return log_mean_positive(x, y)

    def _dt_agg(self) -> float:
        a = self.state.a_tot
        if a < 2:
            return float("inf")
        return self._dt_agg_from_sum_prop(float(np.sum(self.aggregation_cache.rates[:a])))

    def _dt_agg_from_sum_prop(self, sum_prop: float) -> float:
        return dt_agg_from_sum_prop(int(self.state.a_tot), float(self.state.Vc), float(sum_prop))

    def _dt_agg_from_sum_prop_pair(self, sum_prop_before: float, sum_prop_after: float) -> float:
        return dt_agg_from_sum_prop_pair(
            int(self.state.a_tot), float(self.state.Vc), float(sum_prop_before), float(sum_prop_after)
        )

    def _dt_break(self) -> float:
        if self.state.a_tot <= 0:
            return float("inf")
        return self._dt_break_from_sum_prop(float(np.sum(self.breakage_cache.rates[:self.state.a_tot])))

    def _dt_break_from_sum_prop(self, sum_prop: float) -> float:
        return dt_break_from_sum_prop(float(sum_prop))

    def _dt_break_from_sum_prop_pair(self, sum_prop_before: float, sum_prop_after: float) -> float:
        return dt_break_from_sum_prop_pair(float(sum_prop_before), float(sum_prop_after))

    def _agg_rate_from_sum_prop(self, sum_prop: float) -> float:
        return agg_rate_from_sum_prop(int(self.state.a_tot), float(self.state.Vc), float(sum_prop))

    def _mix_total_rate_from_sum_prop(self, sum_prop_agg: float, sum_prop_break: float) -> float:
        return mix_total_rate_from_sum_prop(
            int(self.state.a_tot), float(self.state.Vc), float(sum_prop_agg), float(sum_prop_break)
        )
