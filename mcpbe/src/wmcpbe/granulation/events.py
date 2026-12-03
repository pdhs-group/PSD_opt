"""Weighted wet events; no process updates another process's rate cache."""
import numpy as np
from .models import collision_internalization


def _append_columns(state, columns, weights, pores, liquids, internals):
    state.component_volumes = np.concatenate((state.component_volumes, columns), axis=1)
    state.weights = np.concatenate((state.weights, weights))
    state.pore_volume = np.concatenate((state.pore_volume, pores))
    state.liquid_volume = np.concatenate((state.liquid_volume, liquids))
    state.internal_liquid = np.concatenate((state.internal_liquid, internals))


def append_particle(state, components, weight, pore, liquid, internal):
    components = np.asarray(components, dtype=float)
    if components.shape != (state.component_volumes.shape[0],):
        raise ValueError("Fragment components have the wrong dimension")
    if (not np.all(np.isfinite(components)) or np.any(components < 0) or components.sum() <= 0
            or not np.all(np.isfinite([weight,pore,liquid,internal])) or weight <= 0
            or min(pore,liquid,internal) < 0 or internal > min(pore,liquid)):
        raise ValueError("Invalid wet particle produced by an event")
    _append_columns(state, components[:, None], [weight], [pore], [liquid], [internal])
    return len(state.weights)-1


def consume(state, amounts):
    for index,amount in amounts.items():
        if not np.isfinite(amount) or not 0 < amount <= state.weights[index]:
            raise ValueError("Event consumption exceeds the available particle weight")
    for index,amount in amounts.items():
        state.weights[index] -= amount
    # Only exactly exhausted parents are removed. No positive residual is discarded.
    for index in sorted((i for i in amounts if state.weights[i] == 0),reverse=True):
        last = len(state.weights)-1
        state.component_volumes[:,index] = state.component_volumes[:,last]
        state.component_volumes = state.component_volumes[:,:last].copy()
        for name in ("weights","pore_volume","liquid_volume","internal_liquid"):
            values = getattr(state,name)
            values[index] = values[last]
            setattr(state,name,values[:last].copy())


def agglomerate(state, i, j, packet, porosity, transfer):
    limit = state.weights[i]/2 if i == j else min(state.weights[i],state.weights[j])
    if not np.isfinite(packet) or not 0 < packet <= limit:
        raise ValueError("Invalid agglomeration packet")
    components = state.component_volumes[:,i]+state.component_volumes[:,j]
    pore = porosity.merged_pore(state,i,j)
    liquid = state.liquid_volume[i]+state.liquid_volume[j]
    internal = state.internal_liquid[i]+state.internal_liquid[j]
    if transfer:
        internal += collision_internalization(state.dry_volume[i],state.dry_volume[j],
                                              state.external_liquid[i],state.external_liquid[j])
    internal = min(internal,pore,liquid)  # physical pore filling, excess stays external
    consume(state,{i:2*packet} if i == j else {i:packet,j:packet})
    return append_particle(state,components,packet,pore,liquid,internal)


def break_particle(state, parent, fragments, packet, porosity, transfer):
    columns = np.asarray(fragments,dtype=float).T
    if (columns.ndim != 2 or columns.shape[0] != state.component_volumes.shape[0]
            or columns.shape[1] < 2 or not np.all(np.isfinite(columns))
            or np.any(columns < 0) or np.any(columns.sum(axis=0) <= 0)):
        raise ValueError("Breakage must produce at least two valid wet fragments")
    # Summation roundoff only: no conservation correction or normalization.
    scale = state.component_volumes[:,parent]
    tolerance = 8*columns.shape[1]*np.finfo(float).eps*scale
    if np.any(np.abs(columns.sum(axis=1)-scale) > tolerance):
        raise ValueError("Fragment model does not conserve every solid component")
    volumes = columns.sum(axis=0)
    fractions = volumes/volumes.sum()
    pores = porosity.fragment_pores(state,parent,volumes)
    liquid = state.liquid_volume[parent]*fractions
    internal = state.internal_liquid[parent]
    if transfer and state.pore_volume[parent] > 0:
        internal *= min(1.,pores.sum()/state.pore_volume[parent])
    internals = np.minimum(internal*fractions,np.minimum(pores,liquid))
    if (not np.all(np.isfinite([pores, liquid, internals])) or np.any(internals < 0)
            or np.any(internals > pores) or np.any(internals > liquid)):
        raise ValueError("Invalid wet particle produced by an event")
    consume(state,{parent:packet})
    _append_columns(state, columns, np.full(volumes.size, packet), pores, liquid, internals)


def merge_equal_particles(state):
    """Numerical population control: combine only identical intensive states."""
    seen = {}
    remove = []
    for i in range(len(state.weights)):
        key = tuple(state.component_volumes[:,i]) + (state.pore_volume[i],state.liquid_volume[i],state.internal_liquid[i])
        if key in seen:
            state.weights[seen[key]] += state.weights[i]
            remove.append(i)
        else:
            seen[key] = i
    if remove:
        state.component_volumes = np.delete(state.component_volumes,remove,axis=1)
        for name in ("weights","pore_volume","liquid_volume","internal_liquid"):
            setattr(state,name,np.delete(getattr(state,name),remove))
    return len(remove)
