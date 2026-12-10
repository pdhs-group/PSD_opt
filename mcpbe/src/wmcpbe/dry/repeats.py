"""Repeat execution, aggregation and persistence for weighted MC-PBE runs.

Workers reconstruct a fresh solver from the immutable run recipe and an
explicit repeat seed. Runtime caches, RNG state and live model handles are never
copied from the parent solver.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any, Optional, Sequence, Tuple

import numpy as np


def _build_repeat_seeds(
    N: int,
    base_seed: int = 42,
    seeds: Optional[Sequence[int]] = None,
) -> Sequence[int]:
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("N must be a positive integer.")
    if seeds is None:
        master = np.random.SeedSequence(base_seed)
        seeds = master.spawn(N)
    if len(seeds) != N:
        raise ValueError("Length of seeds must equal N.")
    return seeds


def _resolve_repeat_psd_request(
    psd_enable: bool,
    psd_x_grid: Optional[np.ndarray] = None,
    psd_Q_grid: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    if not psd_enable:
        return {"grid_mode": None, "psd_x_grid": None, "psd_Q_grid": None}

    if psd_x_grid is not None and psd_Q_grid is not None:
        warnings.warn(
            "Both psd_x_grid and psd_Q_grid are provided; psd_x_grid will be used and Q(x) will be computed.",
            RuntimeWarning,
        )
        return {
            "grid_mode": "Q_of_x",
            "psd_x_grid": np.asarray(psd_x_grid, dtype=float),
            "psd_Q_grid": None,
        }

    if psd_x_grid is not None:
        return {
            "grid_mode": "Q_of_x",
            "psd_x_grid": np.asarray(psd_x_grid, dtype=float),
            "psd_Q_grid": None,
        }

    if psd_Q_grid is not None:
        return {
            "grid_mode": "x_of_Q",
            "psd_x_grid": None,
            "psd_Q_grid": np.asarray(psd_Q_grid, dtype=float),
        }

    return {"grid_mode": None, "psd_x_grid": None, "psd_Q_grid": None}


def _run_repeat_records(
    solver,
    N: int = 5,
    base_seed: int = 42,
    seeds: Optional[Sequence[int]] = None,
    workers: int = 1,
    psd_enable: bool = False,
    psd_basis: str = "volume",
    psd_x_grid: Optional[np.ndarray] = None,
    psd_Q_grid: Optional[np.ndarray] = None,
    collect_hist2d_edges: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    collect_event_stats: bool = False,
) -> Tuple[list[dict[str, Any]], dict[str, Any]]:
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer.")

    seeds = _build_repeat_seeds(N=N, base_seed=base_seed, seeds=seeds)
    psd_request = _resolve_repeat_psd_request(
        psd_enable=psd_enable,
        psd_x_grid=psd_x_grid,
        psd_Q_grid=psd_Q_grid,
    )

    if workers > 1 and psd_enable and psd_request["grid_mode"] is None:
        warnings.warn(
            "parallel PSD: neither psd_x_grid nor psd_Q_grid is provided. "
            "Falling back to returning full CDF lists from workers (may be slow due to serialization). "
            "For speed, provide psd_x_grid or psd_Q_grid.",
            RuntimeWarning,
        )

    hist2d_x_edges = None
    hist2d_y_edges = None
    collect_hist2d = collect_hist2d_edges is not None
    if collect_hist2d:
        hist2d_x_edges = np.asarray(collect_hist2d_edges[0], dtype=float)
        hist2d_y_edges = np.asarray(collect_hist2d_edges[1], dtype=float)

    cancel_flag = getattr(solver, "cancel_flag", None)

    payloads: list[dict[str, Any]] = []
    for idx in range(N):
        payloads.append(
            {
                "idx": idx,
                "recipe": solver.recipe,
                "seed": seeds[idx],
                "cancel_flag": cancel_flag,
                "suppress_verbose": workers > 1,
                "psd_enable": psd_enable,
                "psd_basis": psd_basis,
                "psd_time_scheme": "interp",
                "psd_grid_mode": psd_request["grid_mode"],
                "psd_x_grid": psd_request["psd_x_grid"],
                "psd_Q_grid": psd_request["psd_Q_grid"],
                "collect_hist2d": collect_hist2d,
                "hist2d_x_edges": hist2d_x_edges,
                "hist2d_y_edges": hist2d_y_edges,
                "collect_event_stats": collect_event_stats,
            }
        )

    records: list[dict[str, Any] | None] = [None] * N

    if workers == 1:
        for payload in payloads:
            if cancel_flag is not None and cancel_flag.get("cancel", False):
                break
            records[payload["idx"]] = _mcpbe_run_single_parallel(payload)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            pending: dict[Any, int] = {}
            next_payload_idx = 0

            while next_payload_idx < len(payloads) and len(pending) < workers:
                if cancel_flag is not None and cancel_flag.get("cancel", False):
                    break
                payload = payloads[next_payload_idx]
                future = executor.submit(_mcpbe_run_single_parallel, payload)
                pending[future] = payload["idx"]
                next_payload_idx += 1

            while pending:
                done, _ = wait(tuple(pending.keys()), return_when=FIRST_COMPLETED)
                for future in done:
                    idx = pending.pop(future)
                    try:
                        records[idx] = future.result()
                    except Exception as exc:
                        for other in pending:
                            other.cancel()
                        raise RuntimeError(f"[parallel] worker {idx} failed: {exc}") from exc

                while next_payload_idx < len(payloads) and len(pending) < workers:
                    if cancel_flag is not None and cancel_flag.get("cancel", False):
                        break
                    payload = payloads[next_payload_idx]
                    future = executor.submit(_mcpbe_run_single_parallel, payload)
                    pending[future] = payload["idx"]
                    next_payload_idx += 1

    completed_records = [record for record in records if record is not None]
    return completed_records, psd_request


def solve_repeats(
    solver,
    N: int = 5,
    base_seed: int = 42,
    seeds: Optional[Sequence[int]] = None,
    workers: int = 1,
    psd_enable: bool = False,
    psd_basis: str = "volume",                 # "volume" or "number"
    psd_x_grid: Optional[np.ndarray] = None,   # if given -> output Q(x)
    psd_Q_grid: Optional[np.ndarray] = None,   # if given -> output x(Q)
    dump_results: bool = False,
    dump_directory: Optional[str] = None,
):
    """Run independent realizations of the same recipe.

    One worker runs repeats in the calling process. Multiple workers use a
    process pool. Dump mode requires one worker and an explicit directory.

    Return ``(results, psd_info)``. Each result contains ``seed_info``,
    ``t_vec`` and ``moments``. With PSD enabled, ``psd_info`` includes
    ``t_vec`` and ``x_50`` with shape ``(T,)``. With a diameter grid,
    ``Q_mean`` has shape ``(M, T)``. With a cumulative fraction grid,
    ``x_mean`` has shape ``(T, M)``. With PSD disabled, ``psd_info`` is
    ``None``.
    """
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    if dump_results and workers > 1:
        raise ValueError("dump_results=True is only supported with workers == 1.")
    if dump_results and dump_directory is None:
        raise ValueError("dump_results=True requires dump_directory.")
    if not dump_results and dump_directory is not None:
        raise ValueError("dump_directory requires dump_results=True.")

    # ----- build seeds -----
    seeds = _build_repeat_seeds(N=N, base_seed=base_seed, seeds=seeds)

    # warn if PSD grids are given but PSD is disabled
    if not psd_enable and (psd_x_grid is not None or psd_Q_grid is not None):
        warnings.warn(
            "psd_enable=False but psd_x_grid/psd_Q_grid are provided; PSD computation will be skipped.",
            RuntimeWarning,
        )

    if not dump_results:
        repeat_records, psd_request = _run_repeat_records(solver, 
            N=N,
            base_seed=base_seed,
            seeds=seeds,
            workers=workers,
            psd_enable=psd_enable,
            psd_basis=psd_basis,
            psd_x_grid=psd_x_grid,
            psd_Q_grid=psd_Q_grid,
        )

        results = [record["result"] for record in repeat_records]
        if not psd_enable:
            return results, None

        t_vec_psd_list = [record.get("psd_t_vec") for record in repeat_records]
        t_vec_ref = None
        for t_vec_local in t_vec_psd_list:
            if t_vec_local is not None and len(t_vec_local) > 0:
                t_vec_ref = np.asarray(t_vec_local, dtype=float)
                break

        if t_vec_ref is None:
            psd_info = {
                "basis": psd_basis,
                "mode": None,
                "t_vec": None,
                "x_grid": None,
                "Q_mean": None,
                "Q_grid": None,
                "x_mean": None,
                "x_50": None,
                "note": "No PSD snapshots were available.",
            }
            return results, psd_info

        for t_vec_local in t_vec_psd_list:
            if t_vec_local is None or len(t_vec_local) == 0:
                continue
            if len(t_vec_ref) != len(t_vec_local) or not np.allclose(
                t_vec_ref, t_vec_local, rtol=1e-6, atol=1e-12
            ):
                warnings.warn(
                    "t_vec differs between repeats. PSD averaging assumes identical t_vec; "
                    "results may be inconsistent.",
                    RuntimeWarning,
                )
                break

        psd_grid_mode = psd_request["grid_mode"]
        x_grid_user = psd_request["psd_x_grid"]
        Q_grid_user = psd_request["psd_Q_grid"]

        if psd_grid_mode is not None:
            T = int(len(t_vec_ref))
            psd_info: dict[str, Any] = {
                "basis": psd_basis,
                "mode": psd_grid_mode,
                "t_vec": np.asarray(t_vec_ref, dtype=float),
                "note": (
                    "PSD computed at all saved times (aligned with t_vec) "
                    "and averaged over all repeats."
                ),
            }

            psd_pack_list = [record.get("psd_pack") for record in repeat_records]
            if any(pack is None for pack in psd_pack_list):
                raise RuntimeError("[repeat] PSD gridded mode but some repeats returned no psd_pack.")

            if psd_grid_mode == "Q_of_x":
                if x_grid_user is None:
                    raise RuntimeError("[repeat] Q_of_x gridded mode requires psd_x_grid.")
                M = int(x_grid_user.shape[0])
                Q_sum = np.zeros((T, M), dtype=float)
                Q_count = np.zeros(T, dtype=int)

                for pack in psd_pack_list:
                    Q_vals = np.asarray(pack["vals"], dtype=float)
                    cnt = np.asarray(pack["count"], dtype=int)
                    for it in range(T):
                        if cnt[it] > 0:
                            Q_sum[it] += Q_vals[it]
                            Q_count[it] += 1

                Q_mean = np.empty_like(Q_sum)
                for it in range(T):
                    if Q_count[it] > 0:
                        Q_mean[it] = Q_sum[it] / float(Q_count[it])
                    else:
                        Q_mean[it] = np.nan

                psd_info["x_grid"] = x_grid_user
                psd_info["Q_mean"] = Q_mean.T

                x_50 = np.full(T, np.nan, dtype=float)
                for it in range(T):
                    x_50[it] = solver._invert_cdf_monotone(x_grid_user, Q_mean[it, :], q=0.5)
                psd_info["x_50"] = x_50
                return results, psd_info

            if psd_grid_mode == "x_of_Q":
                if Q_grid_user is None:
                    raise RuntimeError("[repeat] x_of_Q gridded mode requires psd_Q_grid.")
                M = int(Q_grid_user.shape[0])
                x_sum = np.zeros((T, M), dtype=float)
                x_count = np.zeros(T, dtype=int)

                for pack in psd_pack_list:
                    x_vals = np.asarray(pack["vals"], dtype=float)
                    cnt = np.asarray(pack["count"], dtype=int)
                    for it in range(T):
                        if cnt[it] > 0:
                            x_sum[it] += x_vals[it]
                            x_count[it] += 1

                x_mean = np.empty_like(x_sum)
                for it in range(T):
                    if x_count[it] > 0:
                        x_mean[it] = x_sum[it] / float(x_count[it])
                    else:
                        x_mean[it] = np.nan

                psd_info["Q_grid"] = Q_grid_user
                psd_info["x_mean"] = x_mean

                x_50 = np.full(T, np.nan, dtype=float)
                q = 0.5
                hit = np.where(np.isclose(Q_grid_user, q, rtol=0.0, atol=1e-12))[0]
                if hit.size > 0:
                    j = int(hit[0])
                    x_50 = x_mean[:, j].astype(float, copy=False)
                else:
                    for it in range(T):
                        xq = np.asarray(x_mean[it], dtype=float)
                        mask = np.isfinite(Q_grid_user) & np.isfinite(xq)
                        if not np.any(mask):
                            x_50[it] = float("nan")
                            continue
                        Qm = Q_grid_user[mask]
                        xm = xq[mask]
                        order = np.argsort(Qm)
                        Qm = Qm[order]
                        xm = xm[order]
                        xm = np.maximum.accumulate(xm)
                        if Qm[0] > q or Qm[-1] < q:
                            x_50[it] = float("nan")
                        else:
                            x_50[it] = float(np.interp(q, Qm, xm))
                psd_info["x_50"] = x_50
                return results, psd_info

            raise RuntimeError(f"[repeat] Unknown psd_grid_mode={psd_grid_mode!r}.")

        cdf_repeats = [record.get("cdf_list") for record in repeat_records]
        if any(cdf_list is None for cdf_list in cdf_repeats):
            raise RuntimeError("[repeat] PSD enabled but some repeats returned no cdf_list.")

        psd_info = solver.aggregate_psd_repeats(
            cdf_repeats=cdf_repeats,
            t_vec=t_vec_ref,
            psd_basis=psd_basis,
            psd_x_grid=psd_x_grid,
            psd_Q_grid=psd_Q_grid,
        )
        return results, psd_info

    # ----- serial dump path (supports PSD memmap output) -----
    if workers == 1:
        if dump_results:
            if psd_enable and psd_x_grid is None and psd_Q_grid is None:
                raise ValueError(
                    "dump_results=True with psd_enable=True requires psd_x_grid or psd_Q_grid "
                    "to ensure fixed-length PSD arrays for memmap storage."
                )

            dump_dir = os.fspath(dump_directory)
            os.makedirs(dump_dir, exist_ok=True)

            meta_path = os.path.join(dump_dir, "meta.json")
            tvec_path = os.path.join(dump_dir, "t_vec.npy")
            seeds_path = os.path.join(dump_dir, "seeds.jsonl")
            moments_path = os.path.join(dump_dir, "moments.npy")
            cdf_vals_path = os.path.join(dump_dir, "cdf_vals.npy")

            solver._open_mmaps = []
            solver._dump_runtime_paths = {
                "meta": meta_path,
                "t_vec": tvec_path,
                "seeds": seeds_path,
                "moments": moments_path,
                "cdf_vals": cdf_vals_path,
            }

            for pth in (moments_path, cdf_vals_path):
                if os.path.exists(pth):
                    try:
                        os.remove(pth)
                    except OSError:
                        pass

            cancel_flag = getattr(solver, "cancel_flag", None)
            psd_mode = None
            psd_grid = None
            if psd_enable:
                if psd_x_grid is not None and psd_Q_grid is not None:
                    warnings.warn(
                        "Both psd_x_grid and psd_Q_grid are provided; psd_x_grid will be used and Q(x) will be stored.",
                        RuntimeWarning,
                    )
                    psd_mode = "Q_of_x"
                    psd_grid = np.asarray(psd_x_grid, dtype=float)
                elif psd_x_grid is not None:
                    psd_mode = "Q_of_x"
                    psd_grid = np.asarray(psd_x_grid, dtype=float)
                else:
                    psd_mode = "x_of_Q"
                    psd_grid = np.asarray(psd_Q_grid, dtype=float)

            t_vec_ref: Optional[np.ndarray] = None
            moments_mm = None
            cdf_vals_mm = None
            moment_ij_shape: Optional[tuple[int, int]] = None
            n_done = 0

            with open(seeds_path, "w", encoding="utf-8") as fseed:
                for k in range(N):
                    if cancel_flag is not None and cancel_flag.get("cancel", False):
                        break

                    sk = seeds[k]
                    m = _create_repeat_solver(solver.recipe, sk, suppress_verbose=False)
                    if cancel_flag is not None:
                        m.cancel_flag = cancel_flag
                    seed_info = _seed_info(sk)
                    m.solve()
                    if not m.completed:
                        raise RuntimeError(
                            f"Repeat {k} did not complete: {m.termination_reason}."
                        )

                    mu, tv = m.calc_moments_over_time(normalize=True)
                    mu = np.asarray(mu, dtype=float)
                    tv = np.asarray(tv, dtype=float)
                    if mu.ndim != 3:
                        raise RuntimeError(f"Unexpected moments shape {mu.shape}; expected 3D array.")
                    mi, mj, T = mu.shape
                    P = int(mi * mj)
                    mu_tp = mu.reshape(P, T).T

                    if t_vec_ref is None:
                        t_vec_ref = tv.copy()
                        np.save(tvec_path, t_vec_ref)
                        moments_mm = np.lib.format.open_memmap(
                            moments_path, mode="w+", dtype="float64", shape=(N, T, P)
                        )
                        solver._open_mmaps.append(moments_mm)
                        moments_mm[:] = np.nan
                        moment_ij_shape = (int(mi), int(mj))

                        if psd_enable:
                            M = int(psd_grid.shape[0])
                            cdf_vals_mm = np.lib.format.open_memmap(
                                cdf_vals_path, mode="w+", dtype="float64", shape=(N, T, M)
                            )
                            solver._open_mmaps.append(cdf_vals_mm)
                            cdf_vals_mm[:] = np.nan
                    else:
                        if len(t_vec_ref) != len(tv) or not np.allclose(
                            t_vec_ref, tv, rtol=1e-6, atol=1e-12
                        ):
                            raise RuntimeError(
                                "t_vec differs between repeats in dump_results mode; "
                                "cannot write variable-length records to fixed-shape memmap."
                            )
                        if moment_ij_shape is None or moment_ij_shape != (mi, mj):
                            raise RuntimeError(
                                "Moment tensor shape differs between repeats in dump_results mode."
                            )

                    moments_mm[n_done, :, :] = mu_tp
                    fseed.write(json.dumps(seed_info, ensure_ascii=False) + "\n")

                    if psd_enable:
                        cdf_list, t_vec_local = m.compute_psd_cdf_over_time(
                            psd_basis=psd_basis,
                            time_scheme="interp",
                        )
                        t_vec_local = np.asarray(t_vec_local, dtype=float)
                        if len(t_vec_local) != len(t_vec_ref) or not np.allclose(
                            t_vec_local, t_vec_ref, rtol=1e-6, atol=1e-12
                        ):
                            raise RuntimeError(
                                "PSD t_vec differs between repeats in dump_results mode; "
                                "cannot write variable-length records to fixed-shape memmap."
                            )

                        for it in range(T):
                            cdf = cdf_list[it] if it < len(cdf_list) else None
                            if cdf is None:
                                continue
                            x_sorted, Q_sorted = cdf
                            if psd_mode == "Q_of_x":
                                vals = m._eval_Q_of_x(x_sorted, Q_sorted, psd_grid)
                            else:
                                vals = m._eval_x_of_Q(x_sorted, Q_sorted, psd_grid)
                            cdf_vals_mm[n_done, it, :] = vals

                    n_done += 1

            if moments_mm is not None:
                moments_mm.flush()
            if cdf_vals_mm is not None:
                cdf_vals_mm.flush()

            solver._close_open_mmaps()

            if t_vec_ref is None or n_done == 0:
                meta = {
                    "N": int(N),
                    "n_done": int(n_done),
                    "dim": int(solver.dim),
                    "psd_enable": bool(psd_enable),
                    "dump_results": True,
                    "note": "No repeats completed.",
                }
                with open(meta_path, "w", encoding="utf-8") as fmeta:
                    json.dump(meta, fmeta, ensure_ascii=False, indent=2)
                return [], None

            meta = {
                "N": int(N),
                "n_done": int(n_done),
                "dim": int(solver.dim),
                "t_vec_len": int(len(t_vec_ref)),
                "t_vec_path": "t_vec.npy",
                "moments_shape": [int(N), int(moments_mm.shape[1]), int(moments_mm.shape[2])],
                "moments_tensor_ij": [int(moment_ij_shape[0]), int(moment_ij_shape[1])],
                "moments_path": "moments.npy",
                "seeds_path": "seeds.jsonl",
                "psd_enable": bool(psd_enable),
                "psd_mode": psd_mode,
                "dump_results": True,
            }
            if psd_enable:
                meta["cdf_vals_shape"] = [int(N), int(cdf_vals_mm.shape[1]), int(cdf_vals_mm.shape[2])]
                meta["cdf_vals_path"] = "cdf_vals.npy"
                if psd_mode == "Q_of_x":
                    meta["psd_x_grid"] = psd_grid.tolist()
                else:
                    meta["psd_Q_grid"] = psd_grid.tolist()

            with open(meta_path, "w", encoding="utf-8") as fmeta:
                json.dump(meta, fmeta, ensure_ascii=False, indent=2)

            t_vec_loaded = np.load(tvec_path)
            moments_loaded = np.load(moments_path, mmap_mode="r")
            with open(seeds_path, "r", encoding="utf-8") as fseed:
                seed_lines = [json.loads(line) for line in fseed if line.strip()]

            mi, mj = int(moment_ij_shape[0]), int(moment_ij_shape[1])
            T = int(moments_loaded.shape[1])
            P = int(moments_loaded.shape[2])
            if P != mi * mj:
                raise RuntimeError("Invalid moments memmap shape: P != mi*mj")

            results: list[dict[str, Any]] = []
            for i in range(n_done):
                mu_tp = np.asarray(moments_loaded[i], dtype=float)
                mu_rec = mu_tp.T.reshape(mi, mj, T)
                seed_info = seed_lines[i] if i < len(seed_lines) else {"seed_index": i}
                results.append({"seed_info": seed_info, "t_vec": t_vec_loaded, "moments": mu_rec})

            if not psd_enable:
                return results, None

            cdf_vals_loaded = np.load(cdf_vals_path, mmap_mode="r")
            T = int(cdf_vals_loaded.shape[1])
            M = int(cdf_vals_loaded.shape[2])

            psd_info: dict[str, Any] = {
                "basis": psd_basis,
                "mode": psd_mode,
                "t_vec": np.asarray(t_vec_loaded, dtype=float),
                "note": (
                    "PSD computed at all saved times (aligned with t_vec) "
                    "and averaged over all repeats."
                ),
            }

            if psd_mode == "Q_of_x":
                Q_sum = np.zeros((T, M), dtype=float)
                Q_count = np.zeros(T, dtype=int)
                for i in range(n_done):
                    vals_i = np.asarray(cdf_vals_loaded[i], dtype=float)
                    for it in range(T):
                        row = vals_i[it]
                        if np.any(np.isfinite(row)):
                            Q_sum[it] += np.nan_to_num(row, nan=0.0)
                            Q_count[it] += 1

                Q_mean = np.full((T, M), np.nan, dtype=float)
                for it in range(T):
                    if Q_count[it] > 0:
                        Q_mean[it] = Q_sum[it] / float(Q_count[it])

                x_grid = np.asarray(psd_grid, dtype=float)
                psd_info["x_grid"] = x_grid
                psd_info["Q_mean"] = Q_mean.T

                x_50 = np.full(T, np.nan, dtype=float)
                for it in range(T):
                    x_50[it] = solver._invert_cdf_monotone(x_grid, Q_mean[it, :], q=0.5)
                psd_info["x_50"] = x_50
            else:
                x_sum = np.zeros((T, M), dtype=float)
                x_count = np.zeros(T, dtype=int)
                for i in range(n_done):
                    vals_i = np.asarray(cdf_vals_loaded[i], dtype=float)
                    for it in range(T):
                        row = vals_i[it]
                        if np.any(np.isfinite(row)):
                            x_sum[it] += np.nan_to_num(row, nan=0.0)
                            x_count[it] += 1

                x_mean = np.full((T, M), np.nan, dtype=float)
                for it in range(T):
                    if x_count[it] > 0:
                        x_mean[it] = x_sum[it] / float(x_count[it])

                Q_grid = np.asarray(psd_grid, dtype=float)
                psd_info["Q_grid"] = Q_grid
                psd_info["x_mean"] = x_mean

                x_50 = np.full(T, np.nan, dtype=float)
                q = 0.5
                hit = np.where(np.isclose(Q_grid, q, rtol=0.0, atol=1e-12))[0]
                if hit.size > 0:
                    j = int(hit[0])
                    x_50 = x_mean[:, j].astype(float, copy=False)
                else:
                    for it in range(T):
                        xq = np.asarray(x_mean[it], dtype=float)
                        mask = np.isfinite(Q_grid) & np.isfinite(xq)
                        if not np.any(mask):
                            x_50[it] = float("nan")
                            continue
                        Qm = Q_grid[mask]
                        xm = xq[mask]
                        order = np.argsort(Qm)
                        Qm = Qm[order]
                        xm = xm[order]
                        xm = np.maximum.accumulate(xm)
                        if Qm[0] > q or Qm[-1] < q:
                            x_50[it] = float("nan")
                        else:
                            x_50[it] = float(np.interp(q, Qm, xm))
                psd_info["x_50"] = x_50

            return results, psd_info




def _seed_info(seed):
    if isinstance(seed, np.random.SeedSequence):
        return {"spawn_key": tuple(seed.spawn_key)}
    return {"seed": int(seed)}


def _create_repeat_solver(recipe, seed, *, suppress_verbose):
    # Import here to avoid a routes -> solver -> repeats import cycle.
    from ..routes import create_solver

    run = replace(
        recipe.run,
        seed=seed,
        verbose=False if suppress_verbose else recipe.run.verbose,
    )
    return create_solver(replace(recipe, run=run))


def _mcpbe_run_single_parallel(payload: dict):
    recipe = payload["recipe"]
    seed_k = payload["seed"]

    # PSD opts
    psd_enable = bool(payload.get("psd_enable", False))
    psd_basis = payload.get("psd_basis", "volume")
    psd_time_scheme = payload.get("psd_time_scheme", "interp")
    psd_grid_mode = payload.get("psd_grid_mode", None)  # None | "Q_of_x" | "x_of_Q"
    psd_x_grid = payload.get("psd_x_grid", None)
    psd_Q_grid = payload.get("psd_Q_grid", None)
    cancel_flag = payload.get("cancel_flag", None)
    suppress_verbose = bool(payload.get("suppress_verbose", False))
    collect_hist2d = bool(payload.get("collect_hist2d", False))
    hist2d_x_edges = payload.get("hist2d_x_edges", None)
    hist2d_y_edges = payload.get("hist2d_y_edges", None)
    collect_event_stats = bool(payload.get("collect_event_stats", False))

    obj = _create_repeat_solver(recipe, seed_k, suppress_verbose=suppress_verbose)
    if cancel_flag is not None:
        obj.cancel_flag = cancel_flag
    seed_info = _seed_info(seed_k)
    obj.solve()
    if not obj.completed:
        raise RuntimeError(
            f"Repeat {payload['idx']} did not complete: {obj.termination_reason}."
        )

    # 5) collect moments
    mu, tv = obj.calc_moments_over_time(normalize=True)
    core_res = {"seed_info": seed_info, "t_vec": tv, "moments": mu}
    record: dict[str, Any] = {
        "idx": int(payload.get("idx", -1)),
        "result": core_res,
    }

    if collect_hist2d:
        if hist2d_x_edges is None or hist2d_y_edges is None:
            raise RuntimeError("collect_hist2d=True requires hist2d_x_edges and hist2d_y_edges.")
        record["hist2d_stack"] = _mcpbe_build_hist2d_stack(
            obj,
            x_edges=np.asarray(hist2d_x_edges, dtype=float),
            y_edges=np.asarray(hist2d_y_edges, dtype=float),
        )

    if collect_event_stats:
        record["event_stats"] = {
            "sim_agg_events": float(getattr(obj, "sim_agg_events", np.nan)),
            "sim_break_events": float(getattr(obj, "sim_break_events", np.nan)),
            "real_agg_events": float(getattr(obj, "real_agg_events", np.nan)),
            "real_break_events": float(getattr(obj, "real_break_events", np.nan)),
        }

    if not psd_enable:
        return record

    # 6) compute CDF list locally (no serialization of cdf itself unless fallback)
    if not hasattr(obj, "compute_psd_cdf_over_time"):
        raise AttributeError(
            "psd_enable=True but solver has no method compute_psd_cdf_over_time()."
        )

    cdf_list, t_vec_local = obj.compute_psd_cdf_over_time(
        psd_basis=psd_basis,
        time_scheme=psd_time_scheme,
    )

    # Fast path: return gridded arrays
    if psd_grid_mode in ("Q_of_x", "x_of_Q"):
        if psd_grid_mode == "Q_of_x":
            if psd_x_grid is None:
                raise RuntimeError("psd_grid_mode='Q_of_x' but psd_x_grid is None.")
            x_grid = np.asarray(psd_x_grid, dtype=float)
            T = int(len(t_vec_local))
            M = int(x_grid.shape[0])
            vals = np.full((T, M), np.nan, dtype=float)
            cnt = np.zeros(T, dtype=int)

            for it, cdf in enumerate(cdf_list):
                if cdf is None:
                    continue
                x_sorted, Q_sorted = cdf
                vals[it, :] = obj._eval_Q_of_x(x_sorted, Q_sorted, x_grid)
                cnt[it] = 1

            psd_pack = {"mode": "Q_of_x", "vals": vals, "count": cnt}
            record["psd_pack"] = psd_pack
            record["psd_t_vec"] = t_vec_local
            return record

        else:  # "x_of_Q"
            if psd_Q_grid is None:
                raise RuntimeError("psd_grid_mode='x_of_Q' but psd_Q_grid is None.")
            Q_grid = np.asarray(psd_Q_grid, dtype=float)
            T = int(len(t_vec_local))
            M = int(Q_grid.shape[0])
            vals = np.full((T, M), np.nan, dtype=float)
            cnt = np.zeros(T, dtype=int)

            for it, cdf in enumerate(cdf_list):
                if cdf is None:
                    continue
                x_sorted, Q_sorted = cdf
                vals[it, :] = obj._eval_x_of_Q(x_sorted, Q_sorted, Q_grid)
                cnt[it] = 1

            psd_pack = {"mode": "x_of_Q", "vals": vals, "count": cnt}
            record["psd_pack"] = psd_pack
            record["psd_t_vec"] = t_vec_local
            return record

    # Slow fallback: return full cdf_list (compatible but heavy)
    record["cdf_list"] = cdf_list
    record["psd_t_vec"] = t_vec_local
    return record


def _mcpbe_build_hist2d_stack(
    obj: Any,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    t_count = min(len(obj.results.V_save), len(obj.results.W_save), len(obj.t_vec))
    stack = []
    for tidx in range(t_count):
        v_snap = np.asarray(obj.results.V_save[tidx], dtype=float)
        w_snap = np.asarray(obj.results.W_save[tidx], dtype=float)
        hist, _, _ = np.histogram2d(
            v_snap[0, :],
            v_snap[1, :],
            bins=[x_edges, y_edges],
            weights=w_snap,
        )
        stack.append(hist)
    return np.asarray(stack, dtype=float)

