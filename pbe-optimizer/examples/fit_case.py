"""Run directly or step through in Spyder. Each worksheet stores a diameter CDF."""
from pathlib import Path
import tempfile
import numpy as np
from pbe_optimizer import Case, ModelOutput, Problem, evaluate
from pbe_optimizer.data import read_case, read_excel, read_hdf5
from pbe_optimizer.search import new_run, run_search


def model(initial, parameters, seeds, requests):
    if seeds or set(parameters) != {"growth"}:
        raise ValueError("expected deterministic growth model")
    out = {}
    for name, req in requests.items():
        if (req.quantity, req.basis, req.unit) != ("Q", "number", "um"):
            raise ValueError("example predicts number CDF on micrometre grid")
        size = initial + parameters["growth"] * req.times
        out[name] = np.minimum(req.grid[:, None] / size, 1.)
    return ModelOutput(out, parameters)


def sample_files(directory):
    import h5py
    import pandas as pd
    x = np.array([0., 1., 2., 3.])
    y = np.column_stack((np.minimum(x, 1.), np.minimum(x / 2., 1.)))
    frame = pd.DataFrame(y, index=x, columns=["00:00:00","00:00:01"])
    frame.index.name = "Circular Equivalent Diameter"
    frame.to_excel(directory / "example.xlsx", sheet_name="Q0")
    with h5py.File(directory / "example.h5", "x") as h5:
        for i in range(2):
            g = h5.create_group(str(i))
            g.attrs["exp_t"] = float(i)
            g["x_dis"], g["q0_sum_log"] = x, y[:,i]


if __name__ == "__main__":
    STRICT_CHECKS = False
    FORMAT = "excel"                 # or "hdf5"
    MODEL = model
    CANDIDATE = {"growth": 1.}
    SPACE = {"growth": ("linear", .25, 2.)}
    SEARCH_SEED, TRIALS = 42, 6
    directory = Path(tempfile.mkdtemp(prefix="pbe-fit-"))
    sample_files(directory)
    spec = dict(times=np.array([0.,1.]), basis="number", unit="um", quantity="Q",
                name="size", metric="MSE", weight=1.)
    empty = Case("growth experiment", MODEL, 1., {}, (), (), 1.)
    if FORMAT == "excel":
        case = read_case(empty, read_excel, directory/"example.xlsx", [dict(spec, sheet="Q0")])
    elif FORMAT == "hdf5":
        case = read_case(empty, read_hdf5, directory/"example.h5", [spec])
    else:
        raise ValueError(FORMAT)
    problem = Problem((case,), tuple(SPACE), "sum", strict_checks=STRICT_CHECKS)
    single = evaluate(problem, CANDIDATE)
    print(single.cases[case.name].losses)
    new_run(directory/"fit", problem, SPACE, sampler="TPE", search_seed=SEARCH_SEED)
    best, loss = run_search(directory/"fit", TRIALS)
    print(directory, best, loss)
