"""Live load-driven fracture on mixed and pure aggregate-pool grids."""
import numpy as np
from lmc.agg_pool_npz_sqlite import AggPool
from lmc.grid import GridFactory
from lmc_mod import BondGrid, FractureModel, LoadHistory, Parameters, analyze

from .model_status import LMCLiveUnbreakable


class LMCLiveAdapter:
    def __init__(self, fragments, aggregate, strict_checks):
        self.fragments = fragments
        self.aggregate = aggregate
        self.strict_checks = strict_checks
        self.mixed_pool = AggPool(fragments.mixed_pool_dir, warn_out_of_bounds=fragments.warn_out_of_bounds)
        self.pure_pool = AggPool(fragments.pure_pool_dir, warn_out_of_bounds=fragments.warn_out_of_bounds)

    def close(self):
        self.mixed_pool.close_pool_cache()
        self.pure_pool.close_pool_cache()

    @staticmethod
    def _AX1_from_Vparent(V_parent: np.ndarray) -> tuple[float, float]:
        V = np.asarray(V_parent, dtype=float)
        if V.ndim != 1 or V.size not in (1, 2):
            raise ValueError("V_parent must be a one- or two-component vector.")
        if not np.all(np.isfinite(V)) or np.any(V < 0.0):
            raise ValueError("V_parent must contain finite non-negative volumes.")
        A = float(np.sum(V))
        if not np.isfinite(A) or A <= 0.0:
            raise ValueError("V_parent must have finite positive total volume.")
        return A, 1.0 if V.size == 1 else float(V[0] / A)

    def sample_one_shot(self, V_parent, rng, *, seed=None):
        """Return daughter component volumes and retained bond cost for one load history."""
        parent = np.asarray(V_parent, dtype=float)
        volume, x1 = self._AX1_from_Vparent(parent)
        agg, cfg = self.aggregate, self.fragments
        cells = volume / agg.cell_volume
        if not np.isfinite(cells):
            raise ValueError("Invalid normalized parent volume.")
        if cells < 2:
            raise LMCLiveUnbreakable("Parent has less than two lattice-cell volumes.")
        local = np.random.default_rng(rng.integers(0, 2**31 - 1) if seed is None else seed)
        mixed = parent.size == 2 and np.all(parent > 0)
        pool = self.mixed_pool if mixed else self.pure_pool
        material, horizontal, vertical = pool.sample_grid(
            agg.fractal_dimension, agg.mixed_mas if mixed else agg.pure_mas,
            cells, x1 if mixed else 0., local, interp="bilinear",
        )
        hb, vb, _ = GridFactory._build_bonds_from_M(material)
        if not np.array_equal(horizontal, hb) or not np.array_equal(vertical, vb):
            raise ValueError("Live LMC requires intact aggregate-pool bonds.")
        if mixed:
            if not (np.any(material == 1) and np.any(material == 2)):
                raise ValueError("Mixed pool sample is missing a parent phase.")
        else:
            if np.any(material == 1):
                raise ValueError("Pure pool at X1=0 must contain phase B only.")
            if parent[0] > 0:
                material = np.where(material == 2, 1, material)

        grid = BondGrid.from_material(material)
        p = Parameters(tuple(agg.strengths), cfg.break_cost, agg.gamma, cfg.kappa,
                       cfg.loading_axis, cfg.nucleation_rate, cfg.propagation_rate,
                       cfg.unloading, cfg.stop_fraction, len(grid.edges))
        load = LoadHistory.from_amplitudes(grid, cfg.load_times, cfg.load_amplitudes,
                                           np.ones(len(grid.edges)), p.loading_axis)
        model = FractureModel(grid, p, load, strict_checks=self.strict_checks)
        record, = model.run([local.integers(0, 2**31 - 1)], parallel=False)
        result = analyze(model, record, strict_checks=self.strict_checks)
        cost = result["cost_retained"]
        if not np.isfinite(cost) or cost < 0:
            raise ValueError("Invalid retained LMC bond cost.")
        if len(result["fragment_sizes"]) == 1:
            return [], cost
        counts = np.column_stack((result["fragment_phase_A"], result["fragment_phase_B"]))[:, :parent.size]
        # Pool representatives approximate the parent composition. Map each phase independently.
        present = parent > 0
        daughters = np.zeros(counts.shape, dtype=float)
        daughters[:, present] = counts[:, present] / counts[:, present].sum(axis=0) * parent[present]
        if not np.all(np.isfinite(daughters)) or np.any(daughters.sum(axis=1) <= 0):
            raise ValueError("Invalid daughter volumes from live LMC.")
        return list(daughters), cost
