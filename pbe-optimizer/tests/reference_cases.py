"""Direct solver references. Run this file explicitly to create a NEW baseline."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import json
import tomllib
import numpy as np

DP_TIMES = np.array([0., .1, .2])
DP_SETTINGS = dict(NS=8, process_type="agglomeration", COLEVAL=3, CORR_BETA=1e-16)
SEEDS = (31, 32)
MC_GRID = np.linspace(0., 3e-6, 7)
REFERENCE = Path(__file__).with_name("solver_reference.json")


def recipe():
    from wmcpbe import (AgglomerationConfig, ExplicitPopulation, NumericsConfig,
                        RunConfig, RunRecipe)
    return RunRecipe(
        initial=ExplicitPopulation(np.linspace(1e-18, 2e-18, 8)[None, :],
                                   np.full(8, 2.), 1e-15),
        run=RunConfig(output_times=np.linspace(0., .2, 5), seed=42,
                      max_events=1000, verbose=False, debug=False),
        numerics=NumericsConfig(agg_packet_weight=.5, break_packet_weight=.5,
                                exponential_time=True, sum_prop_pair=False,
                                double_control_volume=False),
        shear_rate=1., agglomeration=AgglomerationConfig(3, 1e-16, np.ones(1), 1, .310601, 1.06168),
        breakage=None, reconstruction=None)


def baseline():
    from dpbe.dpbe_base import DPBESolver
    from wmcpbe import create_solver
    import wmcpbe
    d = DPBESolver(dim=1, t_vec=DP_TIMES, load_attr=False, **DP_SETTINGS)
    d.core.full_init(calc_alpha=False)
    d.core.solve_PBE(t_vec=DP_TIMES)
    assert d.calc_status
    np.testing.assert_allclose(d.V @ d.N, (d.V @ d.N)[0], rtol=1e-8)
    grid = d.post.calc_x_uni()
    q = np.column_stack([d.post.return_distribution(t=i, flag="qx", q_type="q3")[0]
                         for i in range(len(DP_TIMES))])
    for i in range(q.shape[1]):
        q[:, i] /= d.post.calc_Qx(grid, q[:, i]).max()
    Q = d.post.re_calc_distribution(grid, qx=q, flag="Qx")[0]
    rec = recipe()
    s = create_solver(rec)
    _, psd = s.solve_repeats(N=len(SEEDS), seeds=SEEDS, workers=1, psd_enable=True,
                             psd_basis="volume", psd_x_grid=MC_GRID)
    root = Path(wmcpbe.__file__).parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    out = {}
    for key, x, t, pred, unit in [
            ("dpbe", grid, DP_TIMES, Q, "um"),
            ("wmcpbe", MC_GRID, rec.run.output_times, psd["Q_mean"], "m")]:
        # A frozen initial CDF at all measurement times gives a nonzero test loss.
        target = np.repeat(pred[:, :1], len(t), axis=1)
        loss = float(np.mean((pred - target)**2))
        out[key] = dict(grid=x.tolist(), times=t.tolist(), unit=unit, basis="volume",
                        target=target.tolist(), Q=pred.tolist(), mse=loss, total=loss)
    out["dpbe"]["parameters"] = DP_SETTINGS
    source_version = tomllib.loads((root.parents[1]/"pyproject.toml").read_text())["tool"]["poetry"]["version"]
    out["wmcpbe"].update(version=source_version, installed_metadata_version=version("mcpbe"), source_sha256=digest.hexdigest(),
                         seeds=SEEDS, correction=rec.agglomeration.correction,
                         input_definition="reference_cases.recipe")
    return out


if __name__ == "__main__":
    result = baseline()
    with REFERENCE.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
