"""Shared saving and Spyder workflow for the new DEM-comparison model."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import numba
from .geometry import BondGrid
from .model import FractureModel, Parameters, LoadHistory
from .statistics import analyze, replay


def write_json(path, value):
    def encode(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(value, default=encode, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def save_realization(folder, model, record):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    summary = analyze(model, record, strict_checks=model.strict_checks)
    intact, labels, _, _ = replay(len(model.grid.active), model.grid.edges, record["edge_ids"])
    hb, vb = model.grid.bond_arrays(intact)
    np.savez_compressed(folder/"state.npz", M=model.grid.material, Hbond=hb, Vbond=vb,
                        active=model.grid.active, labels=labels, edges=model.grid.edges,
                        edge_ids=record["edge_ids"], event_times=record["event_times"],
                        start_junctions=record["start_junctions"], crack_roots=record["crack_roots"])
    write_json(folder/"trajectory.json", record)
    write_json(folder/"summary.json", summary)
    return summary


def snapshot_sources(folder):
    folder = Path(folder)
    dest = folder/"source_snapshot"
    dest.mkdir(exist_ok=False)
    import lmc.grid, lmc.func_jit
    sources = list(Path(__file__).parent.glob("*.py")) + [Path(lmc.grid.__file__), Path(lmc.func_jit.__file__)]
    hashes = {}
    for source in sources:
        name = source.parent.name+"_"+source.name
        data = source.read_bytes()
        (dest/name).write_bytes(data)
        hashes[str(source)] = hashlib.sha256(data).hexdigest()
    write_json(folder/"source_hashes.json", hashes)


def environment():
    return dict(python=sys.executable, numpy=np.__version__, numba=numba.__version__,
                numba_threads=numba.get_num_threads(), backend="CPU NumPy/Numba",
                kernel=str(Path(__file__).parent/"kernels.py"))


def run(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/"config.json", config)
    write_json(root/"environment.json", environment())
    write_json(root/"completion.json", {"status": "running"})
    source = Path(config["source_npz"])
    with np.load(source, allow_pickle=False) as data:
        grid = BondGrid.from_material(data["M"])
        hb, vb = grid.bond_arrays(np.ones(len(grid.edges), bool))
        # Initial damage is not inferred or discarded when importing a pool.
        if not np.array_equal(hb, data["Hbond"]) or not np.array_equal(vb, data["Vbond"]):
            raise ValueError("Input must be an intact material pool, not a damaged state")
    parameters = Parameters(**config["parameters"])
    weights = np.ones(len(grid.edges))
    load = LoadHistory.from_amplitudes(grid, config["load_times"], config["load_amplitudes"],
                                      weights, parameters.loading_axis)
    model = FractureModel(grid, parameters, load, strict_checks=config["strict_checks"])
    np.savez_compressed(root/"load.npz", times=load.times, drive=load.drive, faces=load.face_membership,
                        nucleation_weights=model.nucleation_weights)
    if config["strict_checks"]:
        snapshot_sources(root)
        write_json(root/"input_hash.json", {str(source): hashlib.sha256(source.read_bytes()).hexdigest()})
    records = model.run(config["seeds"], parallel=config["parallel"])
    summaries = [save_realization(root/f"seed_{r['seed']:010d}", model, r) for r in records]
    write_json(root/"summaries.json", summaries)
    write_json(root/"completion.json", {"status": "completed", "realizations": len(records),
               "algorithm": "lmc_mod_competing_tips_v1.1", "physical_calibration": False})
    return root
