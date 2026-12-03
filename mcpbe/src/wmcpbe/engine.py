"""Dry weighted-event scheduling and explicit cross-process maintenance."""
from __future__ import annotations

import time
import numpy as np
from .fenwick_new import FenwickSampler


def _refresh_other_process(solver, event: str) -> None:
    """Refresh the other process after an accepted population change."""
    if event == "agglomeration" and solver.breakage_cache.sampler is not None:
        solver._calc_break_rates_full()
        solver.breakage_cache.sampler = FenwickSampler(solver.breakage_cache.rates[:solver.state.a_tot])
    elif event == "breakage" and solver.aggregation_cache.sampler is not None:
        solver._rebuild_all_propensities()
        solver.aggregation_cache.sampler = FenwickSampler(solver.aggregation_cache.rates[:solver.state.a_tot])


def solve(solver):
    if solver.state is None:
        raise RuntimeError("Initialize a run before solving.")
    if solver._has_solved:
        raise RuntimeError("A run can be solved once; create a new run from its recipe.")
    solver._check_state_before_solve()
    solver._has_solved = True
    maxiter = solver.recipe.run.max_events
    t0 = time.time()
    count = 0
    current_time = 0.0
    solver.termination_reason = None
    solver.completed = False
    solver.sim_agg_events = 0.0
    solver.sim_break_events = 0.0
    solver.real_agg_events = 0.0
    solver.real_break_events = 0.0
    solver.results.sim_agg_events_save = [0.0]
    solver.results.sim_break_events_save = [0.0]
    solver.results.real_agg_events_save = [0.0]
    solver.results.real_break_events_save = [0.0]

    pt = solver.process_type
    if pt not in ("agglomeration", "breakage", "mix"):
        raise ValueError(f"Unsupported dry process: {pt!r}")
    agg_total_propensity = (
        (lambda: float(solver.aggregation_cache.sampler.total()))
        if solver.aggregation_cache.sampler is not None
        else (lambda: float(np.sum(solver.aggregation_cache.rates[:solver.state.a_tot])))
    )
    break_total_propensity = (
        (lambda: float(solver.breakage_cache.sampler.total()))
        if solver.breakage_cache.sampler is not None
        else (lambda: float(np.sum(solver.breakage_cache.rates[:solver.state.a_tot])))
    )
    for name, total in (("agglomeration", agg_total_propensity()),
                        ("breakage", break_total_propensity())):
        if not np.isfinite(total) or total < 0:
            raise ValueError(f"Invalid {name} total event intensity: {total}")
    agg_initial_dt, agg_event_dt = solver._build_agg_dt_strategy()
    break_initial_dt, break_event_dt = solver._build_break_dt_strategy()
    mix_initial_dt, mix_event_dt = solver._build_mix_dt_strategy()

    timer_agg = (agg_initial_dt(agg_total_propensity())
                 if pt == "agglomeration" and agg_total_propensity() > 0 else float("inf"))
    timer_break = (break_initial_dt(break_total_propensity())
                   if pt == "breakage" and break_total_propensity() > 0 else float("inf"))
    if pt == "mix":
        agg_prop0 = agg_total_propensity()
        break_prop0 = break_total_propensity()
        mix_rate0 = solver._mix_total_rate_from_sum_prop(agg_prop0, break_prop0)
        timer_mix = mix_initial_dt(mix_rate0) if mix_rate0 > 0 else float("inf")
    else:
        timer_mix = float("inf")

    if solver.VERBOSE:
        if np.isfinite(timer_agg):
            print(f"Initial dt_agg = {timer_agg:.3e} s")
        if np.isfinite(timer_break):
            print(f"Initial dt_break = {timer_break:.3e} s")
        if np.isfinite(timer_mix):
            print(f"Initial dt_mix = {timer_mix:.3e} s")

    if solver.mcpbe_debug:
        solver._log_debug_config()

    next_save_idx = 1 if len(solver.t_vec) > 1 else 0
    solver._elapsed = 0.0
    solver._iter_count = 0

    cancel_flag = getattr(solver, "cancel_flag", None)
    while current_time <= float(solver.t_vec[-1]) and count < maxiter:
        if cancel_flag is not None and cancel_flag.get("cancel", False):
            solver.termination_reason = "cancelled"
            break
        # keep context for logging/expansion
        solver._elapsed = current_time
        solver._iter_count = count
        if (solver.aggregation_cache.sampler is not None and solver.state.a_tot == 1
                and solver.aggregation_cache.sampler.total() > 0.0):
            raise RuntimeError(
                "The a/(a-1) agglomeration clock is undefined for one weighted "
                "representative with solver-collisions. Increase the representative "
                "population or use a validated population-control configuration."
            )

        # The pending event time is already known. Preserve its left state
        # only when this event crosses an output time; do not change the
        # clock update or the left/right snapshot convention.
        t_prev = current_time
        next_event_time = timer_agg if pt == "agglomeration" else timer_break if pt == "breakage" else timer_mix
        if pt == "agglomeration":
            rate_now = solver._agg_rate_from_sum_prop(agg_total_propensity())
        elif pt == "breakage":
            rate_now = break_total_propensity()
        else:
            rate_now = solver._mix_total_rate_from_sum_prop(agg_total_propensity(), break_total_propensity())
        if not np.isfinite(rate_now) or rate_now < 0:
            raise ValueError("Total event rate must be finite and nonnegative")
        if rate_now == 0:
            next_event_time = float("inf")
        if np.isnan(next_event_time):
            raise ValueError("Non-finite event clock")
        if next_event_time == float("inf"):
            # An absorbing population has no further physical events. Record
            # its unchanged state at finite requested times, without RNG draws.
            while next_save_idx < len(solver.t_vec):
                solver.results.V_save.append(solver.state.V_flat[:, :solver.state.a_tot].copy())
                solver.results.W_save.append(solver.state.W[:solver.state.a_tot].copy())
                solver.results.V_save_left.append(solver.state.V_flat[:, :solver.state.a_tot].copy())
                solver.results.W_save_left.append(solver.state.W[:solver.state.a_tot].copy())
                solver.results.Vc_save.append(float(solver.state.Vc))
                solver.results.t_left.append(current_time)
                solver.results.t_right.append(float(solver.t_vec[next_save_idx]))
                for name in ("sim_agg_events", "sim_break_events", "real_agg_events", "real_break_events"):
                    getattr(solver.results, name + "_save").append(getattr(solver, name))
                solver.step += 1
                next_save_idx += 1
            solver._elapsed = float(solver.t_vec[-1])
            solver.termination_reason = "absorbing_population"
            solver.completed = True
            break
        will_save = next_save_idx < len(solver.t_vec) and next_event_time >= solver.t_vec[next_save_idx]
        if will_save:
            V_prev_active = solver.state.V_flat[:, :solver.state.a_tot].copy()
            W_prev_active = solver.state.W[:solver.state.a_tot].copy()

        if pt == "agglomeration":
            sum_prop_before = agg_total_propensity()
            if solver._do_one_agg():
                _refresh_other_process(solver, "agglomeration")
            last_agg_dW = float(max(0.0, float(getattr(solver, "_last_agg_dW", 0.0))))
            solver.real_agg_events += last_agg_dW
            if last_agg_dW > 0.0:
                solver.sim_agg_events += 1.0
            sum_prop_after = agg_total_propensity()
            elapsed_time = timer_agg
            dtd_agg = agg_event_dt(sum_prop_before, sum_prop_after)
            timer_agg += dtd_agg
        elif pt == "breakage":
            # total propensity BEFORE the event (Î”t uses event Î”W over pre-event propensity)
            sum_prop_before = break_total_propensity()
            if solver._do_one_break():
                _refresh_other_process(solver, "breakage")
            last_break_dW = float(max(0.0, float(getattr(solver, "_last_break_dW", 0.0))))
            solver.real_break_events += last_break_dW
            if last_break_dW > 0.0:
                solver.sim_break_events += 1.0
            sum_prop_after = break_total_propensity()
            elapsed_time = timer_break
            dtd_break = break_event_dt(sum_prop_before, sum_prop_after)
            timer_break += dtd_break
        else:  # mix
            agg_prop_before = agg_total_propensity()
            break_prop_before = break_total_propensity()
            agg_rate_before = solver._agg_rate_from_sum_prop(agg_prop_before)
            break_rate_before = max(float(break_prop_before), 0.0)
            total_rate_before = agg_rate_before + break_rate_before
            if total_rate_before <= 0.0:
                break

            u_event = float(solver._rng.random()) * total_rate_before
            if u_event < agg_rate_before:
                if solver._do_one_agg():
                    _refresh_other_process(solver, "agglomeration")
                last_agg_dW = float(max(0.0, float(getattr(solver, "_last_agg_dW", 0.0))))
                solver.real_agg_events += last_agg_dW
                if last_agg_dW > 0.0:
                    solver.sim_agg_events += 1.0
            else:
                if solver._do_one_break():
                    _refresh_other_process(solver, "breakage")
                last_break_dW = float(max(0.0, float(getattr(solver, "_last_break_dW", 0.0))))
                solver.real_break_events += last_break_dW
                if last_break_dW > 0.0:
                    solver.sim_break_events += 1.0

            agg_prop_after = agg_total_propensity()
            break_prop_after = break_total_propensity()
            total_rate_after = solver._mix_total_rate_from_sum_prop(agg_prop_after, break_prop_after)
            elapsed_time = timer_mix
            dtd_mix = mix_event_dt(total_rate_before, total_rate_after)
            timer_mix += dtd_mix

        current_time = float(elapsed_time)
        solver._elapsed = current_time

        # current "right" state after this event
        V_right_active = solver.state.V_flat[:, :solver.state.a_tot]
        W_right_active = solver.state.W[:solver.state.a_tot]

        # Save snapshots at requested times (active slice only)
        while next_save_idx < len(solver.t_vec) and elapsed_time >= solver.t_vec[next_save_idx]:
            assert will_save, "Output time crossed without a pre-event snapshot"
            # right snapshots: same behavior as original code
            solver.results.V_save.append(V_right_active.copy())
            solver.results.W_save.append(W_right_active.copy())

            solver.results.Vc_save.append(float(solver.state.Vc))
            solver.step += 1

            # left/right metadata for this time point
            solver.results.V_save_left.append(V_prev_active.copy())
            solver.results.W_save_left.append(W_prev_active.copy())

            solver.results.t_left.append(t_prev)
            solver.results.t_right.append(elapsed_time)
            solver.results.sim_agg_events_save.append(float(solver.sim_agg_events))
            solver.results.sim_break_events_save.append(float(solver.sim_break_events))
            solver.results.real_agg_events_save.append(float(solver.real_agg_events))
            solver.results.real_break_events_save.append(float(solver.real_break_events))

            next_save_idx += 1
            if solver.VERBOSE:    
                print(
                    f"[MC-PBE] Calculate t={elapsed_time:.6g} after {solver._iter_count} events "
                    f"(sim agg={solver.sim_agg_events:.6g}, sim break={solver.sim_break_events:.6g}, "
                    f"real agg={solver.real_agg_events:.6g}, real break={solver.real_break_events:.6g})"
                )
        # agglomeration-dominated safety (duplicate CV)
        if solver.maybe_double_control_volume:
            solver._maybe_double_control_volume(current_time, count)
        solver.maybe_reconstruct(iter_count=solver._iter_count, reason=f"post_event_{pt}")

        count += 1
        # if count%100 == 0: print([f"[Test] events = {count}"])
    if solver.termination_reason is None:
        solver.completed = solver._elapsed >= float(solver.t_vec[-1])
        solver.termination_reason = "end_time" if solver.completed else "event_limit"
    if solver.use_lmc_live and solver.lmc_live is not None:
        solver.lmc_live.close()
    solver.MACHINE_TIME = time.time() - t0
    if solver.VERBOSE:
        print(
            f"[MC-PBE] The calculation took {getattr(solver,'MACHINE_TIME',0.0):.4g}s "
            f"after {count} events "
            f"(sim agg={solver.sim_agg_events:.6g}, sim break={solver.sim_break_events:.6g}, "
            f"real agg={solver.real_agg_events:.6g}, real break={solver.real_break_events:.6g})"
        )
    return solver


