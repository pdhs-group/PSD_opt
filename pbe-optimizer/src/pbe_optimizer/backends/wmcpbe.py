"""Dry WMCPBE RunRecipe integration; every repeat starts with its explicit seed."""
from dataclasses import fields, replace
import numpy as np
from ..objective import indices
from ..problem import ModelOutput


def _with_parameters(config, parameters):
    """Apply sibling fields together, so recipe validation sees the final combination."""
    valid = {field.name for field in fields(config)}
    direct, nested = {}, {}
    for path, value in parameters.items():
        first, dot, tail = path.partition(".")
        if first not in valid:
            raise ValueError(f"unknown WMCPBE parameter {path!r}")
        if dot:
            nested.setdefault(first, {})[tail] = value
        else:
            direct[first] = value
    if direct.keys() & nested.keys():
        raise ValueError("a recipe field and its children cannot both be replaced")
    for key, changes in nested.items():
        direct[key] = _with_parameters(getattr(config, key), changes)
    return replace(config, **direct)


def simulate(initial, parameters, seeds, requests):
    from wmcpbe import create_solver
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("WMCPBE needs explicit, distinct repeat seeds")
    for path in parameters:
        if path.split(".")[0] not in {"agglomeration", "breakage", "shear_rate", "numerics", "reconstruction"}:
            raise ValueError(f"unknown or reserved recipe path {path!r}")
    recipe = _with_parameters(initial, parameters)
    for req in requests.values():
        if req.quantity not in ("q", "Q", "x50") or req.basis not in ("number", "volume") or req.grid is None:
            raise ValueError("WMCPBE needs a number/volume PSD request on an explicit diameter grid")
        indices(recipe.run.output_times, req.times)
    solver = create_solver(recipe)
    predictions, calculated = {}, {}
    for name, req in requests.items():
        scale = {"m":1., "um":1e-6}[req.unit]
        x = np.asarray(req.grid, dtype=float)
        metres = x * scale
        key = (req.basis, metres.tobytes())
        if key not in calculated:
            _, info = solver.solve_repeats(N=len(seeds), seeds=seeds, workers=1, psd_enable=True,
                                           psd_basis=req.basis, psd_x_grid=metres)
            calculated[key] = info
        info = calculated[key]
        idx = indices(info["t_vec"], req.times)
        cumulative = info["Q_mean"][:, idx]
        if req.quantity == "Q":
            predictions[name] = cumulative
        elif req.quantity == "x50":
            predictions[name] = info["x_50"][idx] / scale
        else:
            if np.any(cumulative[0] != 0):
                raise ValueError("density conversion needs a zero-CDF left boundary")
            density = np.zeros_like(cumulative)
            density[1:] = np.diff(cumulative, axis=0) / np.diff(x)[:, None]
            predictions[name] = density
    return ModelOutput(predictions, dict(parameters))
