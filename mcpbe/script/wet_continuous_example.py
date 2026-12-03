"""Spyder entry for the migrated wet continuous processes (no MC events)."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wmcpbe.granulation import (
    WetParticleState, ContinuousConfig, LiquidInternalization,
    PorosityCompression, evolve_continuous,
)

# Runtime configuration: SI units, independent solid/liquid/pore quantities.
STRICT_CHECKS = False
OUTPUT_TIMES = np.linspace(0.0, 2.0, 9)
MAX_STEP = 0.02
INTERNALIZATION_RATE = 3e12
COMPRESSION_RATE = 0.3
MINIMUM_POROSITY = 0.1


def run_example(*, strict_checks=STRICT_CHECKS):
    initial = WetParticleState(
        component_volumes=np.array([[.6, 2.], [.4, 0.]]) * 1e-12,
        weights=np.array([2., .5]),
        pore_volume=np.array([1., .5]) * 1e-12,
        liquid_volume=np.array([.3, .2]) * 1e-12,
        internal_liquid=np.array([.02, 0.]) * 1e-12,
        control_volume=1e-6,
    )
    config = ContinuousConfig(
        internalization=LiquidInternalization(INTERNALIZATION_RATE),
        compression=PorosityCompression(COMPRESSION_RATE, MINIMUM_POROSITY),
        max_step=MAX_STEP,
        strict_checks=strict_checks,
    )
    snapshots = evolve_continuous(initial, config, OUTPUT_TIMES)
    final = snapshots[-1]
    np.testing.assert_array_equal(final.component_volumes @ final.weights, initial.component_inventory())
    assert float(final.liquid_volume @ final.weights) == initial.liquid_inventory()
    print(f"{len(snapshots)} snapshots; solid and liquid inventories conserved")
    return snapshots


if __name__ == "__main__":
    snapshots = run_example()
