"""Workbook and HDF5 readers. All model inputs are prepared before searching."""
from dataclasses import replace
import numpy as np
from .problem import Observation, Request


def read_excel(path, *, sheet, times, basis, unit, quantity, name, metric, weight,
               source_quantity=None, zero_boundary=False):
    """Circular Equivalent Diameter rows and HH:MM:SS[.ffffff] columns.

    source_quantity may be q, Q or counts. Counts are converted on the native
    diameter grid with spherical-volume weighting for a volume-based PSD.
    """
    from pbe_core.func.func_read_exp import write_read_exp
    reader = write_read_exp(str(path), read=True, sheet_name=sheet)
    frame = reader.get_exp_data(times)
    x = frame.index.to_numpy(dtype=float)
    values = frame.to_numpy(dtype=float)
    if zero_boundary:
        if x[0] <= 0:
            raise ValueError("adding a zero boundary requires positive first diameter")
        x = np.r_[0., x]
        values = np.vstack((np.zeros(values.shape[1]), values))
    source = quantity if source_quantity is None else source_quantity
    if source not in ("Q", "q", "counts") or quantity not in ("Q", "q", "x50"):
        raise ValueError("unsupported Excel source/observation")
    if source != quantity:
        if source == "counts":
            factors = {"number":np.ones_like(x), "volume":np.pi * x**3 / 6}[basis]
            mass = factors[:, None] * values
            cumulative = np.cumsum(mass, axis=0) / mass.sum(axis=0)
        elif source == "q":
            cumulative = np.vstack((np.zeros(values.shape[1]),
                                    np.cumsum(values[1:] * np.diff(x)[:, None], axis=0)))
        else:
            cumulative = values
        if quantity == "x50":
            if np.any(cumulative[0] > .5) or np.any(cumulative[-1] < .5):
                raise ValueError("experimental CDF does not cover its median")
            values = np.array([np.interp(.5, col, x) for col in cumulative.T])
        elif quantity == "q":
            values = np.vstack((np.zeros(values.shape[1]), np.diff(cumulative, axis=0) / np.diff(x)[:, None]))
        else:
            values = cumulative
    return Observation(name, Request(quantity, basis, unit, np.asarray(times), x), values, metric, weight)


def _groups_at(h5, times):
    groups = list(h5.values())
    t = np.array([group.attrs["exp_t"] for group in groups])
    for time in times:
        idx = np.flatnonzero(np.isclose(t, time, atol=1e-8, rtol=0))
        if idx.size != 1:
            raise ValueError(f"expected one HDF5 measurement at {time} s, found {idx.size}")
        yield groups[idx[0]]


def read_hdf5(path, *, times, basis, unit, quantity, name, metric, weight):
    import h5py
    keys = {"number":("x_dis","q0_sum_log","x50_Q0"),
            "volume":("d3_cent","q3_sum_agg","x50_Q3")}[basis]
    if quantity not in ("Q", "x50"):
        raise ValueError("HDF5 stores cumulative distributions and medians")
    with h5py.File(path, "r") as h5:
        groups = list(_groups_at(h5, times))
        grid = groups[0][keys[0]][:]
        if any(not np.array_equal(group[keys[0]][:], grid) for group in groups[1:]):
            raise ValueError("measurement grids differ between HDF5 groups")
        if quantity == "Q":
            values = np.column_stack([g[keys[1]][:] for g in groups])
        else:
            values = np.array([g.attrs[keys[2]] for g in groups])
    return Observation(name, Request(quantity, basis, unit, np.asarray(times), grid), values, metric, weight)


def read_initial_particles(path, time):
    """Return spherical particle volumes (m³) and control volume (m³); d_agg is in metres."""
    import h5py
    with h5py.File(path, "r") as h5:
        g, = _groups_at(h5, [time])
        diameters = g["d_agg"][:]
        if diameters.ndim != 1 or np.any(diameters <= 0):
            raise ValueError("initial particle diameters must be a positive vector")
        return np.pi/6 * diameters**3, float(g.attrs["Vc"])


def read_case(case, reader, path, observations):
    """Attach named observation specifications to an explicitly configured case."""
    return replace(case, observations=tuple(reader(path, **spec) for spec in observations))
