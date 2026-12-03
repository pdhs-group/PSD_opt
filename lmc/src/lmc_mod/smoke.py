"""Analytical/topological smoke checks and a small warm Numba benchmark."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from numba import get_num_threads, set_num_threads
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .geometry import BondGrid
from .model import Parameters, LoadHistory, FractureModel
from .kernels import rates, advance_tip, components
from .statistics import analyze, replay
from .workflow import write_json, save_realization, snapshot_sources, environment


def model_for(m, *, strict=True, **changes):
    grid = BondGrid.from_material(m)
    p = Parameters((1., 1., 1.), (1., 1., 1.), 8., 4., "x", .02, 1.,
                   "prescribed", .05, len(grid.edges))
    p = replace(p, **changes)
    load = LoadHistory.from_amplitudes(grid, [0., 10.], [2.], np.ones(len(grid.edges)), p.loading_axis)
    return FractureModel(grid, p, load, strict_checks=strict)


def assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], np.ndarray):
            np.testing.assert_array_equal(a[key], b[key])
        else:
            assert a[key] == b[key], key


def independent_check(model, record):
    """SciPy graph traversal independently verifies every prefix and the 5% trigger."""
    grid = model.grid
    intact = np.ones(len(grid.edges), bool)
    previous = np.zeros(len(grid.active), int)
    f2s = []
    for e in record["edge_ids"]:
        parent = previous[grid.edges[e, 0]]
        members = previous == parent
        intact[e] = False
        edge = grid.edges[intact]
        matrix = coo_matrix((np.ones(len(edge)), (edge[:, 0], edge[:, 1])),
                            shape=(len(previous), len(previous)))
        _, labels = connected_components(matrix, directed=False)
        _, sizes = np.unique(labels[members], return_counts=True)
        f2s.append(0 if len(sizes) == 1 else sorted(sizes)[-2])
        ours, _ = components(len(previous), grid.edges, intact)
        np.testing.assert_array_equal(ours[:, None] == ours, labels[:, None] == labels)
        previous = labels
    _, _, _, series = replay(len(previous), grid.edges, record["edge_ids"])
    np.testing.assert_array_equal(series[:, 2], f2s)
    if model.parameters.stop_fraction > 0 and record["status"] == "primary_effective_split_reached":
        assert f2s[-1] >= model.parameters.stop_fraction*len(previous)
        assert all(v < model.parameters.stop_fraction*len(previous) for v in f2s[:-1])


def run_smoke(output, *, benchmark_repeats=64, threads=4):
    root = Path(output); root.mkdir(parents=True, exist_ok=False)
    write_json(root/"completion.json", {"status": "running"})
    snapshot_sources(root)
    checks = []
    start = perf_counter()
    model = model_for(np.ones((4, 4), int))
    serial = model.run(np.arange(8), parallel=False)
    compile_serial = perf_counter()-start
    old_threads = get_num_threads()
    try:
        set_num_threads(threads)
        write_json(root/"environment.json", environment())
        start = perf_counter()
        parallel = model.run(np.arange(8), parallel=True)
        compile_parallel = perf_counter()-start
        for a, b in zip(serial, parallel):
            assert_same(a, b)
            independent_check(model, a)
        fast = model_for(np.ones((4, 4), int), strict=False).run(np.arange(8), parallel=True)
        set_num_threads(1)
        one_thread = model.run(np.arange(8), parallel=True)
        for a, b, c in zip(serial, fast, one_thread):
            assert_same(a, b); assert_same(a, c)
        set_num_threads(threads)
        checks.append("serial_parallel_threads_and_strict_fast_exact")

        # A single interior seed edge supplies independently selectable opposite tips.
        g = model.grid; stride = g.material.shape[1]+1
        e = int(np.flatnonzero(np.all(g.locations == [0, 1, 1], axis=1))[0])
        tips = np.zeros(len(g.incident), bool); previous = np.full(len(tips), -1, np.int64)
        roots = previous.copy(); degree = np.zeros(len(tips), np.int64)
        advance_tip(e, -1, 0, g.junctions, g.boundary, stride, tips, previous, roots, degree)
        j0, j1 = g.junctions[e]
        assert tips[j0] and tips[j1] and previous[j0] != previous[j1]
        intact = np.ones(len(g.edges), bool); intact[e] = False
        weights = rates(np.full(len(g.edges), 4.), np.ones(len(g.edges)), np.ones(len(g.edges)),
            intact, g.junctions, g.incident, tips, previous, degree, stride, 3., .1, 1.,
            np.ones(len(g.active), bool), g.edges, np.ones(len(g.edges)))
        for j in (j0, j1):
            assert weights[len(g.edges)+4*j:len(g.edges)+4*j+4].sum() > 0
        # Strength acts on EVERY propagation candidate, with rate (drive/S - 1)*gamma.
        candidate = int(np.flatnonzero(weights[len(g.edges):] > 0)[0])
        j, slot = divmod(candidate, 4); weak = g.incident[j, slot]
        strength = np.ones(len(g.edges)); strength[weak] = 2.
        varied = rates(np.full(len(g.edges), 4.), strength, np.ones(len(g.edges)),
            intact, g.junctions, g.incident, tips, previous, degree, stride, 3., .1, 1.,
            np.ones(len(g.active), bool), g.edges, np.ones(len(g.edges)))
        np.testing.assert_allclose(varied[len(g.edges)+candidate]/weights[len(g.edges)+candidate], 1/3)
        strength[weak] = 4.
        blocked = rates(np.full(len(g.edges), 4.), strength, np.ones(len(g.edges)),
            intact, g.junctions, g.incident, tips, previous, degree, stride, 3., .1, 1.,
            np.ones(len(g.active), bool), g.edges, np.ones(len(g.edges)))
        assert blocked[len(g.edges)+candidate] == 0
        checks.append("interior_two_tips_strength_and_threshold_at_growth")

        # Both tips of one internal seed grow in a prescribed three-stage drive.
        drive = np.zeros((3, len(g.edges)))
        drive[0, e] = 2.
        pair = [int(np.flatnonzero(np.all(g.locations == [0, r, 1], axis=1))[0]) for r in (0, 2)]
        drive[1, pair] = 2.
        last = int(np.flatnonzero(np.all(g.locations == [0, 3, 1], axis=1))[0])
        drive[2, last] = 2.
        staged_load = LoadHistory(np.array([0., 1., 2., 3.]), drive, g.faces("x"))
        staged = FractureModel(g, replace(model.parameters, nucleation_rate=100., propagation_rate=100.),
                              staged_load, strict_checks=True)
        staged_record = staged.run([82], parallel=False)[0]
        assert staged_record["edge_ids"][0] == e and len(staged_record["edge_ids"]) == 4
        assert set(staged_record["start_junctions"][1:3]) == set(g.junctions[e])
        assert np.all(staged_record["crack_roots"] == 0)
        assert np.all(staged_record["event_times"][1:3] >= 1.) and staged_record["event_times"][3] >= 2.
        save_realization(root/"two_tip_staged", staged, staged_record)
        checks.append("both_tips_grow_with_local_time_dependent_drive")

        # Transposing geometry and loading axis preserves every initial edge rate.
        original = model_for(np.ones((4, 6), int))
        rotated = model_for(np.ones((6, 4), int), loading_axis="y")
        def initial_rates(m):
            q = m.grid; p = m.parameters
            orientation = np.exp(p.kappa*(q.normal_axis == (0 if p.loading_axis == "x" else 1)))
            return rates(m.load.drive[0], m.strength, orientation,
                np.ones(len(q.edges), bool), q.junctions, q.incident,
                np.zeros(len(q.incident), bool), np.full(len(q.incident), -1, np.int64),
                np.zeros(len(q.incident), np.int64), q.material.shape[1]+1,
                p.gamma, p.nucleation_rate, p.propagation_rate, np.ones(len(q.active), bool), q.edges,
                m.nucleation_weights[0])[:len(q.edges)]
        a_rates, b_rates = initial_rates(original), initial_rates(rotated)
        rotated_ids = {tuple(loc): i for i, loc in enumerate(rotated.grid.locations)}
        for i, (axis, r, c) in enumerate(original.grid.locations):
            assert a_rates[i] == b_rates[rotated_ids[(1-axis, c, r)]]
        checks.append("transpose_loading_axis_rate_symmetry")

        # A closed four-edge path around an interior cell is legal and separates it.
        locs = [(0, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
        loop_edges = [int(np.flatnonzero(np.all(g.locations == loc, axis=1))[0]) for loc in locs]
        tips[:] = False; previous[:] = -1; roots[:] = -1; degree[:] = 0
        advance_tip(loop_edges[0], -1, 0, g.junctions, g.boundary, stride, tips, previous, roots, degree)
        for edge in loop_edges[1:]:
            starts = [j for j in g.junctions[edge] if tips[j]]
            assert starts
            advance_tip(edge, starts[0], 1, g.junctions, g.boundary, stride, tips, previous, roots, degree)
        assert not tips.any()
        intact[:] = True; intact[loop_edges] = False
        _, sizes = components(len(g.active), g.edges, intact)
        assert sorted(sizes.tolist()) == [1, 15]
        checks.append("natural_loop_closure_and_tip_coalescence")

        # Weak loading is a legitimate no-event state; a finite event budget is separate.
        low = LoadHistory.from_amplitudes(g, [0., 1., 2.], [0., 1.], np.ones(len(g.edges)), "x")
        low_model = FractureModel(g, model.parameters, low, strict_checks=True)
        record = low_model.run([1], parallel=False)[0]
        assert record["status"] == "load_ended" and len(record["edge_ids"]) == 0
        record = model_for(g.material, max_events=1).run([1], parallel=False)[0]
        assert record["status"] == "event_budget_exhausted" and len(record["edge_ids"]) == 1
        assert model_for(g.material, max_events=0).run([1], parallel=False)[0]["status"] == "event_budget_exhausted"
        checks.append("subthreshold_load_and_zero_finite_budget")

        # Manufacture a one-cell detachment followed by a qualifying mother split.
        # This tests event statistics independently of the stochastic sampler.
        lookup = {tuple(loc): i for i, loc in enumerate(g.locations)}
        damage_path = [(0, 0, 0), (1, 0, 0)] + [(0, r, 1) for r in range(4)]
        fixture = dict(algorithm="fixture", seed=0, status="primary_effective_split_reached",
            edge_ids=np.array([lookup[loc] for loc in damage_path]), event_times=np.arange(1., 7.),
            start_junctions=np.full(6, -1), crack_roots=np.arange(6))
        fixture_model = model_for(g.material, stop_fraction=.1)
        independent_check(fixture_model, fixture)
        report = analyze(fixture_model, fixture, strict_checks=True)
        event = next(r["event"] for r in report["threshold_events"] if r["threshold"] == .1)
        assert event["parent_size"] == 15 and event["global_pre_broken"] == 5
        assert event["parent_pre_broken"] == 3
        checks.append("micro_detachment_then_effective_parent_not_global_fragment")

        # A mixed 4x6 grid checks phase/cost bookkeeping and finite loading after separation.
        mixed = np.ones((4, 6), int); mixed[:, 3:] = 2
        mixed_model = model_for(mixed, break_cost=(1., 2., 3.), strength=(1., 1.2, 1.5),
                                unloading="two_face_quasistatic", stop_fraction=0.)
        records = mixed_model.run(np.arange(10, 18), parallel=True)
        for i, record in enumerate(records):
            independent_check(mixed_model, record)
            summary = save_realization(root/f"mixed_{i:02d}", mixed_model, record)
            assert sum(summary["fragment_phase_A"]) == 12 and sum(summary["fragment_phase_B"]) == 12
            assert np.array_equal(np.array(summary["fragment_phase_A"])+summary["fragment_phase_B"], summary["fragment_sizes"])
            with np.load(root/f"mixed_{i:02d}"/"state.npz") as saved:
                assert np.count_nonzero(saved["Hbond"] == -1)+np.count_nonzero(saved["Vbond"] == -1) == len(record["edge_ids"])
            # With instantaneous two-face unloading, no further events follow loss of the load path.
            _, labels, _, series = replay(len(mixed_model.grid.active), mixed_model.grid.edges, record["edge_ids"])
            faces = mixed_model.load.face_membership
            spans = set(labels[faces[:, 0]]) & set(labels[faces[:, 1]])
            if not spans:
                assert series[-1, 1] > 0 and record["status"] == "load_ended"
        checks.append("mixed_cost_phase_conservation_roundtrip_and_quasistatic_unloading")

        invalid = [dict(gamma=0.), dict(kappa=-1.), dict(strength=(0., 1., 1.)),
                   dict(max_events=1.5), dict(unloading="guess"), dict(stop_fraction=.6)]
        for change in invalid:
            try:
                model_for(g.material, **change)
            except ValueError:
                pass
            else:
                raise AssertionError(change)
        try:
            model.run([2, 2])
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate seed accepted")
        checks.append("invalid_inputs_rejected")

        from .workflow import run
        pool = root/"input_pool.npz"
        hb, vb = model.grid.bond_arrays(np.ones(len(model.grid.edges), bool))
        np.savez_compressed(pool, M=model.grid.material, Hbond=hb, Vbond=vb)
        from dataclasses import asdict
        config = dict(output=str(root/"workflow"), source_npz=str(pool),
            parameters=asdict(model.parameters), load_times=[0., 10.], load_amplitudes=[2.],
            seeds=[42], parallel=True, strict_checks=True)
        run(config)
        assert json.loads((root/"workflow/completion.json").read_text())["status"] == "completed"
        with np.load(root/"workflow/load.npz") as saved:
            np.testing.assert_array_equal(saved["nucleation_weights"], np.ones_like(saved["drive"]))
        try:
            run(config)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Output overwrite was allowed")
        checks.append("pool_import_workflow_and_no_overwrite")

        # Warm benchmark of the actual fused kernels, plus complete per-case analysis cost.
        bench = model_for(np.ones((20, 20), int), strict=False)
        seeds = np.arange(1000, 1000+benchmark_repeats)
        bench.run([999], parallel=False); bench.run([999], parallel=True)
        elapsed_serial, elapsed_parallel = [], []
        for _ in range(3):
            start = perf_counter(); a = bench.run(seeds, parallel=False)
            elapsed_serial.append(perf_counter()-start)
            start = perf_counter(); b = bench.run(seeds, parallel=True)
            elapsed_parallel.append(perf_counter()-start)
        for x, y in zip(a, b):
            assert_same(x, y)
        start = perf_counter()
        summaries = [analyze(bench, record, strict_checks=True) for record in b]
        stats_seconds = perf_counter()-start
        # Independent graph traversal on representative benchmark inputs only.
        independent_check(bench, b[0]); independent_check(bench, b[-1])
        save_realization(root/"example_20x20", bench, b[0])
        write_json(root/"benchmark_summaries.json", summaries)
        timing = dict(repeats=benchmark_repeats, threads=threads, shape=[20,20],
            initial_edges=len(bench.grid.edges), serial_seconds=elapsed_serial,
            parallel_seconds=elapsed_parallel, serial_median=float(np.median(elapsed_serial)),
            parallel_median=float(np.median(elapsed_parallel)),
            speedup=float(np.median(elapsed_serial)/np.median(elapsed_parallel)),
            statistics_seconds=stats_seconds, serial_first_use_seconds=compile_serial,
            parallel_first_use_seconds=compile_parallel,
            events_min=min(len(r["edge_ids"]) for r in b), events_max=max(len(r["edge_ids"]) for r in b))
        checks.append("20x20_warm_benchmark_and_exact_serial_parallel")
        result = dict(status="passed", strict_checks=True, checks=checks, timing=timing,
                      physical_calibration=False, parameter_fitting=False)
        write_json(root/"acceptance.json", result)
        write_json(root/"completion.json", result)
        (root/"report.md").write_text(
            "# lmc_mod 新内核烟测\n\n"+"\n".join("- 通过："+c for c in checks)+
            "\n\n```json\n"+json.dumps(timing, indent=2)+"\n```\n\n"
            "本轮为算法与软件验收；未拟合DEM。时间为事件率所定义的模型时间，非已标定物理秒。"
            "two_face_quasistatic是瞬时准静态卸载近似，不含储能、惯性或接触传力。\n", encoding="utf-8")
        return root
    finally:
        set_num_threads(old_threads)
