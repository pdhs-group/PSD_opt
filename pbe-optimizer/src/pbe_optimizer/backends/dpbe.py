"""Discrete PBE on its native grid, or explicitly regridded by KDE."""
from dataclasses import dataclass
import numpy as np
from ..objective import indices
from ..problem import ModelOutput


@dataclass(frozen=True)
class DiscreteInitial:
    dim: int
    times: np.ndarray
    numbers: np.ndarray | None     # initial populations on solver cells; None uses DPBE initialization
    smoothing: bool = False
    role: str = "main"


def aggregation_parameters(params, dim, role):
    p = dict(params)
    if role == "M":
        for source, target in (("pl_P3", "pl_P1"), ("pl_P4", "pl_P2")):
            if source in p:
                p[target] = p.pop(source)
    components = {key for key in p if key.startswith("corr_agg_")}
    if components:
        if "corr_agg" in p or components not in ({"corr_agg_0"}, {"corr_agg_0", "corr_agg_1", "corr_agg_2"}):
            raise ValueError("specify the complete aggregation coefficient vector exactly once")
        p["corr_agg"] = [p.pop(key) for key in sorted(components)]
    if "corr_agg" not in p:
        return p
    a = np.atleast_1d(p.pop("corr_agg")).astype(float)
    if a.shape not in ((1,), (3,)) or not np.all(np.isfinite(a)) or a.max() <= 0 or np.any(a < 0):
        raise ValueError("corr_agg requires one or three nonnegative coefficients with positive maximum")
    if "alpha_prim" in p:
        raise ValueError("alpha_prim conflicts with corr_agg")
    if "CORR_BETA" not in p:
        p["CORR_BETA"] = 10.**np.ceil(np.log10(a.max()))
    if p["CORR_BETA"] <= 0:
        raise ValueError("CORR_BETA must be positive")
    a /= p["CORR_BETA"]
    if dim == 2 and role == "main" and len(a) == 3:
        p["alpha_prim"] = a[[0, 1, 1, 2]]
    elif dim == 1 and (len(a) == 1 or role in ("NM", "M")):
        p["alpha_prim"] = a[[-1 if role == "M" else 0]]
    else:
        raise ValueError("corr_agg dimensionality and component role disagree")
    return p


def simulate(initial, parameters, seeds, requests):
    from dpbe.dpbe_base import DPBESolver
    if seeds or initial.dim not in (1, 2) or initial.role not in ("main", "NM", "M"):
        raise ValueError("expected deterministic 1D/2D DPBE and a valid component role")
    p = aggregation_parameters(parameters, initial.dim, initial.role)
    t = np.asarray(initial.times, dtype=float)
    if t.ndim != 1 or len(t) < 2 or t[0] != 0 or not np.all(np.diff(t) > 0):
        raise ValueError("DPBE output times must increase from zero")
    d = DPBESolver(dim=initial.dim, t_vec=t, load_attr=False)
    for key, value in p.items():
        if key not in vars(d) or key.startswith("_") or key in ("dim","t_vec","core","post","visualization","disc"):
            raise ValueError(f"unknown or reserved DPBE parameter {key!r}")
        setattr(d, key, value)
    d._reset_params()
    d.core.full_init(calc_alpha=False, init_N=initial.numbers is None)
    if initial.numbers is not None:
        n = np.asarray(initial.numbers)
        if n.shape != (d.NS,) * initial.dim or np.any(n < 0) or not np.all(np.isfinite(n)):
            raise ValueError("invalid initial DPBE population")
        d.N = np.zeros(n.shape + (len(t),))
        d.N[..., 0] = n
    d.core.solve_PBE(t_vec=t)
    if not d.calc_status:
        raise RuntimeError("DPBE integration failed")
    native = d.post.calc_x_uni()  # micrometres
    predictions = {}
    for name, req in requests.items():
        basis = {"number":"q0", "volume":"q3"}[req.basis]
        scale = {"um":1., "m":1e-6}[req.unit]
        native_request = req.grid is None or np.array_equal(req.grid, native * scale)
        x = native if native_request else np.asarray(req.grid) / scale
        if initial.smoothing and (x[0] != 0 or len(x) < 3):
            raise ValueError("DPBE KDE requires a zero boundary and at least two positive grid points")
        selected = indices(t, req.times)
        q = np.zeros((len(x), len(selected)))
        for j, i in enumerate(selected):
            if initial.smoothing:
                from sklearn.neighbors import KernelDensity
                weights, = d.post.return_distribution(t=i, flag="sum_uni", q_type=basis)
                kde = KernelDensity(kernel="epanechnikov", bandwidth="scott")
                kde.fit(native[1:, None], sample_weight=np.where(weights[1:] <= 0, 1e-20, weights[1:]))
                q[1:, j] = np.exp(kde.score_samples(x[1:, None]))
                q[1:, j] /= d.post.calc_Qx(x[1:], q[1:, j])[-1]
            else:
                if not native_request:
                    raise ValueError("native DPBE scoring needs the native grid; select KDE for a measured grid")
                q[:, j], = d.post.return_distribution(t=i, flag="qx", q_type=basis)
            q[:, j] /= d.post.calc_Qx(x, q[:, j]).max()
        if req.quantity == "q":
            predictions[name] = q / scale
        elif req.quantity in ("Q", "x50"):
            flag = {"Q":"Qx", "x50":"x_50"}[req.quantity]
            values, = d.post.re_calc_distribution(x, qx=q, flag=flag)
            predictions[name] = values * scale if req.quantity == "x50" else values
        else:
            raise ValueError(f"unsupported DPBE observable {req.quantity}")
    return ModelOutput(predictions, p)
