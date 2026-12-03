"""Run the 10x10 two-phase LMC example with the adjacent JSON configuration."""

from datetime import datetime
import json
from pathlib import Path

import numpy as np
from numba import set_num_threads

from lmc_mod import BondGrid
from lmc_mod.workflow import run


CONFIG_PATH = Path(__file__).resolve().with_suffix(".json")


def main():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    set_num_threads(config["threads"])

    # Equal-volume cells give an exact A:B volume ratio of 40:60.
    layout_rng = np.random.default_rng(config["material_seed"])
    phases = np.repeat(np.array([1, 2], dtype=np.uint8), [40, 60])
    layout_rng.shuffle(phases)
    grid = BondGrid.from_material(phases.reshape(10, 10))
    horizontal, vertical = grid.bond_arrays(np.ones(len(grid.edges), dtype=bool))

    output_base = (CONFIG_PATH.parent / config["output"]).resolve()
    case_dir = output_base / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    case_dir.mkdir(parents=True, exist_ok=False)
    source = case_dir / "initial_grid.npz"
    np.savez_compressed(source, M=grid.material, Hbond=horizontal, Vbond=vertical)

    config["source_npz"] = str(source)
    config["output"] = str(case_dir / "results")
    return run(config)


if __name__ == "__main__":
    print(main())
