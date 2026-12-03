"""Small checks for interval/edge nucleation-only propensity multipliers."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from .model import FractureModel, LoadHistory
from .kernels import rates, advance_tip
from .smoke import model_for, assert_same, independent_check
from .statistics import analyze
from .workflow import write_json


def run_nucleation_smoke(output, *, baseline_file):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    model = model_for(np.ones((4, 4), int), strict=True)
    g, p = model.grid, model.parameters
    seeds = np.arange(12)
    records = model.run(seeds, parallel=False)
    write_json(root/"after.json", records)
    before = json.loads(Path(baseline_file).read_text(encoding="utf-8"))
    after = json.loads((root/"after.json").read_text(encoding="utf-8"))
    for a, b in zip(before, after):
        # The advertised version changed; trajectories, timing, state and inputs must not.
        a.pop("algorithm"); b.pop("algorithm")
        assert a == b
    assert len(before) == len(after) == 12
    ones = FractureModel(g, p, model.load, strict_checks=True,
                         nucleation_weights=np.ones_like(model.load.drive))
    for a, b in zip(records, ones.run(seeds, parallel=True)):
        assert_same(a, b)
    checks = ["prechange_12_seed_trajectories_exact_except_version", "explicit_ones_exact"]

    count, stride = len(g.edges), g.material.shape[1]+1
    e = int(np.flatnonzero(np.all(g.locations == [0, 1, 1], axis=1))[0])
    tips = np.zeros(len(g.incident), bool)
    previous = np.full(len(tips), -1, np.int64)
    degree = np.zeros(len(tips), np.int64)
    advance_tip(e, -1, 0, g.junctions, g.boundary, stride, tips, previous,
                previous.copy(), degree)
    intact = np.ones(count, bool); intact[e] = False
    args = (np.full(count, 4.), np.ones(count), np.ones(count), intact,
            g.junctions, g.incident, tips, previous, degree, stride,
            3., .1, 1., np.ones(len(g.active), bool), g.edges)
    base = rates(*args, np.ones(count))
    multiplier = np.arange(count, dtype=float)/4
    weighted = rates(*args, multiplier)
    np.testing.assert_array_equal(weighted[:count], base[:count]*multiplier)
    np.testing.assert_array_equal(weighted[count:], base[count:])
    zero = rates(*args, np.zeros(count))
    assert not zero[:count].any() and zero[count:].sum() > 0
    np.testing.assert_array_equal(zero[count:], base[count:])
    checks.append("nucleation_multiplier_only_growth_exact_and_zero_nucleation_allowed")

    # Only one eligible seed is enabled; later intervals disable all new nucleation.
    load = LoadHistory(np.array([0., 1., 2.]), np.full((2, count), 2.), g.faces("x"))
    weights = np.zeros_like(load.drive); weights[0, e] = 1.
    staged = FractureModel(g, replace(p, nucleation_rate=100.), load,
                          strict_checks=True, nucleation_weights=weights)
    record = staged.run([82], parallel=False)[0]
    assert record["edge_ids"][0] == e
    assert np.count_nonzero(record["start_junctions"] == -1) == 1
    assert len(record["edge_ids"]) > 1
    independent_check(staged, record)
    all_zero = FractureModel(g, p, model.load, strict_checks=True,
                             nucleation_weights=np.zeros_like(model.load.drive))
    empty = all_zero.run([82], parallel=False)[0]
    assert len(empty["edge_ids"]) == 0 and empty["status"] == "load_ended"
    checks.append("zero_nucleation_model_and_seeded_crack_growth")

    varied = np.ones_like(load.drive)
    varied[0, :count//2] = 4.
    varied[1, :count//2] = .5
    slow = FractureModel(g, p, load, strict_checks=True, nucleation_weights=varied)
    fast = FractureModel(g, p, load, strict_checks=False, nucleation_weights=varied)
    serial = slow.run(seeds, parallel=False)
    parallel = slow.run(seeds, parallel=True)
    quick = fast.run(seeds, parallel=True)
    for a, b, c in zip(serial, parallel, quick):
        assert_same(a, b); assert_same(a, c)
        independent_check(slow, a)
        summary = analyze(slow, a, strict_checks=True)
        assert sum(summary["fragment_sizes"]) == len(g.active)
    checks.append("varying_interval_weights_strict_fast_serial_parallel_cost_connectivity")

    invalid = [np.ones((count,)), np.ones((2, count)),
               np.full_like(model.load.drive, np.nan),
               np.full_like(model.load.drive, np.inf),
               np.full_like(model.load.drive, -1.)]
    for weights in invalid:
        for strict in (False, True):
            try:
                FractureModel(g, p, model.load, strict_checks=strict, nucleation_weights=weights)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid nucleation weights accepted")
    checks.append("invalid_shape_nan_inf_negative_rejected_in_both_modes")
    result = {"status": "passed", "checks": checks, "physical_calibration": False,
              "baseline_file": str(Path(baseline_file).resolve())}
    write_json(root/"acceptance.json", result)
    return result
