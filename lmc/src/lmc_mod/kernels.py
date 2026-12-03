"""Sequential Gillespie trajectories, parallelized only over independent seeds."""
import numpy as np
from numba import njit, prange
from lmc.func_jit import uf_find, uf_union


@njit(cache=True)
def components(n, edges, intact):
    parent = np.arange(n, dtype=np.int32)
    rank = np.zeros(n, np.int32)
    for e in range(len(edges)):
        if intact[e]:
            uf_union(parent, rank, edges[e, 0], edges[e, 1])
    mapping = np.full(n, -1, np.int64)
    labels = np.empty(n, np.int64)
    sizes = np.zeros(n, np.int64)
    count = 0
    for i in range(n):
        root = uf_find(parent, i)
        if mapping[root] < 0:
            mapping[root] = count
            count += 1
        labels[i] = mapping[root]
        sizes[labels[i]] += 1
    return labels, sizes[:count]


@njit(cache=True)
def direction(a, b, stride):
    delta = b-a
    if delta == -stride:
        return 0
    if delta == stride:
        return 1
    if delta == -1:
        return 2
    return 3


@njit(cache=True)
def rates(drive, strength, orientation, intact, junctions, incident, tips,
          previous, degree, stride, gamma, nucleation_rate, propagation_rate,
          load_active, edges, nucleation_weights):
    """One nucleation channel per pristine edge, one channel per tip/exit."""
    ecount = len(edges)
    weights = np.zeros(ecount + 4*len(incident))
    base = np.zeros(ecount)
    for e in range(ecount):
        if intact[e] and load_active[edges[e, 0]]:
            # Positive-part overstress is the explicit activation law, not a clamp repair.
            excess = drive[e]/strength[e]-1.0
            if excess > 0:
                base[e] = excess*orientation[e]
                j0, j1 = junctions[e]
                if degree[j0] == 0 and degree[j1] == 0:
                    weights[e] = nucleation_rate*base[e]*nucleation_weights[e]
    for j in range(len(incident)):
        if not tips[j]:
            continue
        for slot in range(4):
            e = incident[j, slot]
            if e < 0 or base[e] == 0:
                continue
            other = junctions[e, 1] if junctions[e, 0] == j else junctions[e, 0]
            factor = gamma if direction(j, other, stride) == previous[j] else 1.0
            weights[ecount+4*j+slot] = propagation_rate*base[e]*factor
    return weights


@njit(cache=True)
def advance_tip(e, start, event, junctions, boundary, stride, tips, previous, roots, degree):
    """Nucleation creates two tips; meeting a crack merges tips without healing."""
    j0, j1 = junctions[e]
    if start < 0:
        for j, other in ((j0, j1), (j1, j0)):
            tips[j] = not boundary[j]
            previous[j] = direction(other, j, stride)
            roots[j] = event
        root = event
    else:
        other = j1 if start == j0 else j0
        root = roots[start]
        tips[start] = False
        if degree[other] > 0 or boundary[other]:
            tips[other] = False
        else:
            tips[other] = True
            previous[other] = direction(start, other, stride)
            roots[other] = root
    degree[j0] += 1
    degree[j1] += 1
    return root


@njit(cache=True)
def trajectory(n, edges, junctions, incident, boundary, stride, strength, orientation,
               times, drive, nucleation_weights, faces, unload, gamma, nr, gr, stop_fraction, budget, seed):
    np.random.seed(seed)
    intact = np.ones(len(edges), np.bool_)
    tips = np.zeros(len(incident), np.bool_)
    previous = np.full(len(incident), -1, np.int64)
    roots = np.full(len(incident), -1, np.int64)
    degree = np.zeros(len(incident), np.int64)
    edge_log = np.full(budget, -1, np.int64)
    time_log = np.zeros(budget)
    start_log = np.full(budget, -1, np.int64)
    root_log = np.full(budget, -1, np.int64)
    labels = np.zeros(n, np.int64)
    sizes = np.array([n], np.int64)
    load_active = np.ones(n, np.bool_)
    count = 0
    t = times[0]
    status = 0  # 0=load ended; 1=effective split; 2=budget; 3=all bonds broken
    if budget == 0:
        return count, 2, t, edge_log, time_log, start_log, root_log
    for frame in range(len(drive)):
        while t < times[frame+1]:
            weights = rates(drive[frame], strength, orientation, intact, junctions,
                            incident, tips, previous, degree, stride, gamma, nr, gr,
                            load_active, edges, nucleation_weights[frame])
            total = weights.sum()
            if not np.isfinite(total):
                raise ValueError("Non-finite total event rate")
            if total == 0:
                t = times[frame+1]
                break
            # 1-rand is in (0,1]; interval-boundary resampling is valid for piecewise constant hazards.
            wait = -np.log(1.0-np.random.random())/total
            if t+wait >= times[frame+1]:
                t = times[frame+1]
                break
            if t+wait == t:
                raise ValueError("Event time increment is below floating-point resolution")
            t += wait
            target = np.random.random()*total
            cumulative = 0.0
            channel = -1
            for k in range(len(weights)):
                cumulative += weights[k]
                if target < cumulative:
                    channel = k
                    break
            if channel < 0:
                raise RuntimeError("Event channel sampling failed")
            if channel < len(edges):
                e, start = channel, -1
            else:
                start = (channel-len(edges))//4
                e = incident[start, (channel-len(edges)) % 4]
            parent_id = labels[edges[e, 0]]
            parent_size = sizes[parent_id]
            intact[e] = False
            root = advance_tip(e, start, count, junctions, boundary, stride,
                               tips, previous, roots, degree)
            edge_log[count], time_log[count] = e, t
            start_log[count], root_log[count] = start, root
            count += 1
            new_labels, new_sizes = components(n, edges, intact)
            if len(new_sizes) > len(sizes):
                a = new_sizes[new_labels[edges[e, 0]]]
                b = parent_size-a
                if stop_fraction > 0 and min(a, b) >= stop_fraction*n:
                    return count, 1, t, edge_log, time_log, start_log, root_log
                if unload:
                    has_left = np.zeros(len(new_sizes), np.bool_)
                    has_right = np.zeros(len(new_sizes), np.bool_)
                    for i in range(n):
                        if faces[i, 0]:
                            has_left[new_labels[i]] = True
                        if faces[i, 1]:
                            has_right[new_labels[i]] = True
                    for i in range(n):
                        lab = new_labels[i]
                        load_active[i] = has_left[lab] and has_right[lab]
            labels, sizes = new_labels, new_sizes
            if count == len(edges):
                return count, 3, t, edge_log, time_log, start_log, root_log
            if count == budget:
                return count, 2, t, edge_log, time_log, start_log, root_log
    return count, status, t, edge_log, time_log, start_log, root_log


@njit(cache=True, parallel=True)
def parallel_batch(n, edges, junctions, incident, boundary, stride, strength, orientation,
                   times, drive, nucleation_weights, faces, unload, gamma, nr, gr, stop_fraction, budget, seeds):
    counts = np.empty(len(seeds), np.int64)
    statuses = np.empty(len(seeds), np.int64)
    ended = np.empty(len(seeds))
    edge_logs = np.empty((len(seeds), budget), np.int64)
    time_logs = np.empty((len(seeds), budget))
    start_logs = np.empty((len(seeds), budget), np.int64)
    root_logs = np.empty((len(seeds), budget), np.int64)
    for i in prange(len(seeds)):
        result = trajectory(n, edges, junctions, incident, boundary, stride, strength,
                            orientation, times, drive, nucleation_weights, faces, unload, gamma, nr, gr,
                            stop_fraction, budget, seeds[i])
        counts[i], statuses[i], ended[i] = result[0], result[1], result[2]
        edge_logs[i], time_logs[i], start_logs[i], root_logs[i] = result[3:]
    return counts, statuses, ended, edge_logs, time_logs, start_logs, root_logs
