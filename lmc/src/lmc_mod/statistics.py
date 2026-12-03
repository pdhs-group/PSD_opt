"""Effective mother events and unique-edge cost; no crack-attempt rollback semantics."""
import numpy as np
from numba import njit
from .kernels import components


@njit(cache=True)
def replay(n, edges, edge_ids):
    intact = np.ones(len(edges), np.bool_)
    labels = np.zeros(n, np.int64)
    sizes = np.array([n], np.int64)
    series = np.zeros((len(edge_ids), 3), np.int64)
    for i in range(len(edge_ids)):
        e = edge_ids[i]
        parent_size = sizes[labels[edges[e, 0]]]
        intact[e] = False
        new_labels, new_sizes = components(n, edges, intact)
        series[i, 0] = len(new_sizes)
        if len(new_sizes) > len(sizes):
            a = new_sizes[new_labels[edges[e, 0]]]
            series[i, 1] = parent_size
            series[i, 2] = min(a, parent_size-a)
        labels, sizes = new_labels, new_sizes
    return intact, labels, sizes, series


def analyze(model, record, *, strict_checks=False):
    g, p = model.grid, model.parameters
    ids = np.asarray(record["edge_ids"])
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(g.edges)) or len(np.unique(ids)) != len(ids):
        raise ValueError("Broken edge log must contain unique valid IDs")
    intact, labels, sizes, series = replay(len(g.active), g.edges, ids)
    broken = ~intact
    cut = broken & (labels[g.edges[:, 0]] != labels[g.edges[:, 1]])
    total = float(model.cost[broken].sum())
    reports = []
    thresholds = sorted(set([.01, .05, .1] + ([p.stop_fraction] if p.stop_fraction > 0 else [])))
    for fraction in thresholds:
        found = np.flatnonzero(series[:, 2] >= fraction*len(g.active))
        if len(found) == 0:
            reports.append(dict(threshold=fraction, status="not_observed", event=None))
            continue
        k = int(found[0]); trigger = ids[k]
        before = np.ones(len(g.edges), np.bool_); before[ids[:k]] = False
        before_labels, _ = components(len(g.active), g.edges, before)
        after = before.copy(); after[trigger] = False
        after_labels, _ = components(len(g.active), g.edges, after)
        members = before_labels == before_labels[g.edges[trigger, 0]]
        parent_edges = members[g.edges[:, 0]] & members[g.edges[:, 1]]
        parent_pre = ~before & parent_edges
        future_cut = parent_edges & (after_labels[g.edges[:, 0]] != after_labels[g.edges[:, 1]])
        child_pre = parent_pre & ~future_cut
        denom = int(parent_edges.sum())
        f2 = int(series[k, 2]); parent_size = int(series[k, 1])
        event = dict(event_index=k, time=float(record["event_times"][k]), trigger_edge=int(trigger),
            parent_size=parent_size, child_sizes=[parent_size-f2, f2],
            f2_initial=f2/len(g.active), f2_parent=f2/parent_size,
            parent_initial_edges=denom, global_pre_broken=k,
            global_pre_broken_fraction=k/len(g.edges), parent_pre_broken=int(parent_pre.sum()),
            parent_pre_fraction=float(parent_pre.sum()/denom),
            child_internal_pre_broken=int(child_pre.sum()), child_internal_pre_fraction=float(child_pre.sum()/denom),
            future_cut_pre_broken=int((parent_pre & future_cut).sum()),
            cut_qxx=float(np.mean(g.normal_axis[future_cut] == 0)),
            cost_before=float(model.cost[~before].sum()), cost_trigger=float(model.cost[trigger]),
            cost_parent_pre=float(model.cost[parent_pre].sum()),
            cost_child_internal_pre=float(model.cost[child_pre].sum()),
            cost_future_cut_pre=float(model.cost[parent_pre & future_cut].sum()))
        reports.append(dict(threshold=fraction, status="observed", event=event))
    order = np.argsort(-sizes, kind="stable")
    out = dict(algorithm=record["algorithm"], seed=record["seed"], status=record["status"],
        broken_bonds=len(ids), nucleations=int(np.sum(record["start_junctions"] < 0)),
        propagation_steps=int(np.sum(record["start_junctions"] >= 0)),
        fragment_sizes=sizes[order].tolist(), fragment_component_ids=order.tolist(),
        fragment_phase_A=np.bincount(labels, weights=(g.material.ravel()[g.active] == 1).astype(int)).astype(int)[order].tolist(),
        fragment_phase_B=np.bincount(labels, weights=(g.material.ravel()[g.active] == 2).astype(int)).astype(int)[order].tolist(),
        cost_retained=total, cost_component_cut=float(model.cost[cut].sum()),
        cost_component_internal=float(model.cost[broken & ~cut].sum()),
        component_internal_broken=int((broken & ~cut).sum()), threshold_events=reports)
    if strict_checks:
        assert sizes.sum() == len(g.active)
        assert len(ids) == len(record["event_times"]) == len(record["start_junctions"]) == len(record["crack_roots"])
        assert np.all(np.diff(record["event_times"]) > 0)
        assert np.all(record["event_times"] < model.load.times[-1])
        assert np.all(record["event_times"] >= 0)
        # Summing the same positive terms in different orders has an O(E*eps) rounding bound.
        tol = 4*len(g.edges)*np.finfo(float).eps*total
        assert abs(total-out["cost_component_cut"]-out["cost_component_internal"]) <= tol
        for item in reports:
            e = item["event"]
            if e is not None:
                assert sum(e["child_sizes"]) == e["parent_size"]
                assert e["parent_pre_broken"] == e["child_internal_pre_broken"]+e["future_cut_pre_broken"]
                assert abs(e["cost_parent_pre"]-e["cost_child_internal_pre"]-e["cost_future_cut_pre"]) <= tol
        if p.stop_fraction > 0:
            reached = np.flatnonzero(series[:, 2] >= p.stop_fraction*len(g.active))
            assert (len(reached) > 0) == (record["status"] == "primary_effective_split_reached")
            if len(reached):
                assert reached[0] == len(ids)-1
    return out
