"""Basic entry script for the advanced 2D validation workflow."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np

def _bootstrap_project_paths() -> None:
    root = Path(__file__).resolve().parents[3]
    candidate_paths = [
        root,
        root / "scripts" / "pbe_validation" / "new",
    ]
    for path in candidate_paths:
        path_str = str(path)
        if path.exists() and path_str not in sys.path:
            sys.path.insert(0, path_str)


_bootstrap_project_paths()

from pbe_validation_advance import (  # noqa: E402
    DirichletInitialCondition,
    PBEValidationAdvanced,
)
from validation import (  # noqa: E402
    CaseConfig,
    DPBEVariantConfig,
    ValidationConfig,
    WMCPBEVariantConfig,
)

HERE = Path(__file__).resolve().parent
RAW = "print_moment_error_summary_01_raw_repeats.h5"
HISTORY = HERE / "exports_first_validation_old" / RAW
RUNS = HERE / "first_validation_runs"


def experiment(short=False):
    case = CaseConfig(
        dim=2,
        kernel="const",
        process="mix",
        t_vec=np.arange(0.0, 10.0 + 1e-12, 1.0),
        x=2e-3,
        beta0=1e-6,
        p1=1e-1,
        p2=1.0,
        use_psd=False,
    )

    config = ValidationConfig(
        case=case,
        dpbe_variants=[
            DPBEVariantConfig(name="dPBE", grid="geo", ns=20, s=2, enabled=True),
        ],
        wmcpbe_variants=[
            WMCPBEVariantConfig(
                name="MCPBE",
                repeats=40,
                attrs={
                    "a0": 10000,
                    "V_eff_init": 0,
                    "recon_enable": False,
                    "recon_N_max": 4000,
                    "recon_bins": 30,
                    "recon_method": "4PMC",
                    "break_dW_const": 1,
                    "agg_dW_const": 1,
                },
            ),
            WMCPBEVariantConfig(
                name="WMCPBE",
                repeats=40,
                attrs={
                    "a0": 10000,
                    "V_eff_init": 1000,
                    "recon_enable": True,
                    "recon_N_max": 4000,
                    "recon_bins": 30,
                    "recon_method": "4PMC",
                    "break_dW_const": 20,
                    "agg_dW_const": 2,
                },
            ),
        ],
        qmom_variants=[],
        reference_dpbe_name="dPBE",
    )

    init_dist = DirichletInitialCondition(
        alpha_x=1.5,
        alpha_y=3.0,
        alpha_rest=3.0,
        x_min_scale=2.0,
        x_max_scale=1e-2,
        y_min_scale=2.0,
        y_max_scale=1e-2,
        total_number=1e4,
        volume_concentration=None,
    )

    return config, init_dist


class ArchivedValidation(PBEValidationAdvanced):
    def _prepare_repeat_call(self, variant, settings, vc, v_flat, w_init):
        from wmcpbe_old_1126.wmcpbe import MCPBESolver

        case = self.config.case
        solver = MCPBESolver(dim=case.dim, t_vec=case.t_vec, verbose=True, load_attr=False, init=False)
        solver.CDF_method = "disc"
        solver.process_type = case.process
        solver.G = case.g
        solver.alpha_prim = np.ones(case.dim ** 2)
        solver.recon_RS_target = 1000
        self.runner._apply_case_params(solver)
        self.runner._apply_attrs(solver, variant.attrs)
        return partial(solver._run_repeat_records, maxiter=variant.maxiter, init_Vc=False,
                       Vc=vc, V_flat=v_flat, W_init=w_init)


def write_json(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def progress(folder, **changes):
    path = folder / "status.json"
    status = json.loads(path.read_text("utf-8")) if path.exists() else {}
    status.update(changes, updated_utc=datetime.now(timezone.utc).isoformat())
    write_json(path, status)


def run_version(folder, version, smoke):
    import h5py
    import matplotlib.pyplot as plt
    from numba import get_num_threads

    validator = ArchivedValidation if version == "archive" else PBEValidationAdvanced
    export = folder / version
    export.mkdir()
    for stage in ("warmup", "timed"):
        config, init_dist = experiment(short=smoke or stage == "warmup")
        for variant in config.wmcpbe_variants:
            variant.strict_checks = smoke
        if stage == "warmup":
            for variant in config.wmcpbe_variants:
                variant.repeats = 1
        advanced = validator(config, init_dist, export_dir=export)
        result = advanced.run(on_variant=lambda name: progress(
            folder, version=version, stage=stage, method=name, worker_pid=os.getpid(),
            numba_threads=get_num_threads(),
        ))

    progress(folder, stage="export", method=None)
    advanced.print_moment_error_summary(result)
    if version == "archive":
        return
    reference = folder / "archive" / RAW if smoke else HISTORY
    with h5py.File(reference, "r") as h5:
        np.testing.assert_array_equal(h5["time_s"][:], result.base_result.time)
        for name, edges in (("x_edges", result.reference_x_edges), ("y_edges", result.reference_y_edges)):
            np.testing.assert_array_equal(h5["reference"][name][:], edges)
        snapshots = {g.attrs["method_name"]: g["psd_counts"][:, -1].mean(axis=0)
                     for g in h5["methods"].values()}
    advanced.plot_selected_moments(result, relative=True)
    advanced.plot_psd_snapshot(result, t_index=-1, two_d=True, marginal=True, total=True, q0=True, q3=True,
                               reference_snapshots=snapshots, reference_label=str(reference))
    advanced.plot_error_time_pareto(result)
    advanced.plot_moment_variances(result)
    plt.close("all")


def run_job(folder, smoke=False):
    from first_validation_compare import compare

    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    progress(folder, state="running", stage="starting", pid=os.getpid(),
             mode="smoke" if smoke else "formal", history=str(HISTORY), workers=1,
             thread_policy="inherit", numba_threads=None, current_strict_checks=smoke, base_seed=42, repeats=2,
             time_s=experiment(short=smoke)[0].case.t_vec.tolist())
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    try:
        if not HISTORY.is_file():
            raise FileNotFoundError(HISTORY)
        for version in ("archive", "current"):
            log = folder / f"{version}.log"
            progress(folder, version=version, stage="loading", method=None, log=str(log), worker_pid=None)
            with log.open("x", encoding="utf-8") as stream:
                subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
                                str(folder), version, str(int(smoke))], cwd=HERE, env=env,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        progress(folder, stage="compare", version=None, worker_pid=None)
        current = folder / "current" / RAW
        archive = folder / "archive" / RAW
        report = {
            "history_vs_current": compare(HISTORY, current, initial_only=smoke),
            "archive_vs_current": compare(archive, current, timed=True),
            "history_vs_archive": compare(HISTORY, archive, initial_only=smoke),
        }
        write_json(folder / "comparison.json", report)
        exact = all(method["exact"] for pair in report.values() for method in pair.values())
        if smoke and not exact:
            raise AssertionError("Smoke comparison differs; see comparison.json")
        progress(folder, state="completed", stage="done", exact_saved_outputs=exact,
                 comparison=str(folder / "comparison.json"))
    except Exception as error:
        progress(folder, state="failed", worker_pid=None, error=str(error))
        raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run_version(Path(sys.argv[2]), sys.argv[3], bool(int(sys.argv[4])))
    else:
        run_job(RUNS / datetime.now().strftime("formal_%Y%m%d_%H%M%S_%f"))
