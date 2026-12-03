"""Cell graph and its dual crack graph, using the existing material encoding."""
from dataclasses import dataclass
import numpy as np
from lmc.grid import GridFactory
from .kernels import components


@dataclass
class BondGrid:
    material: np.ndarray
    edges: np.ndarray
    locations: np.ndarray
    types: np.ndarray
    junctions: np.ndarray
    incident: np.ndarray
    boundary: np.ndarray
    active: np.ndarray
    normal_axis: np.ndarray

    @classmethod
    def from_material(cls, material):
        """M uses 0=void, 1=A, 2=B. Initial material graph must be connected."""
        m = np.asarray(material)
        if m.ndim != 2 or min(m.shape) < 1 or not np.all(np.isin(m, [0, 1, 2])):
            raise ValueError("Expected a nonempty 2D material array with codes 0/1/2")
        m = np.array(m, dtype=np.uint8, order="C", copy=True)
        h, w = m.shape
        active = np.flatnonzero(m.ravel()).astype(np.int64)
        if active.size < 2:
            raise ValueError("At least two occupied cells are required")
        ids = np.full(m.size, -1, np.int64)
        ids[active] = np.arange(active.size)
        hb, vb, _ = GridFactory._build_bonds_from_M(m)
        edges, locations, types, junctions = [], [], [], []
        for axis, bonds in enumerate((hb, vb)):
            for r, c in np.argwhere(bonds != -1):
                a = r * w + c
                edges.append((ids[a], ids[a + (1 if axis == 0 else w)]))
                locations.append((axis, r, c))
                types.append({11: 0, 12: 1, 22: 2}[int(bonds[r, c])])
                if axis == 0:
                    junctions.append((r*(w+1)+c+1, (r+1)*(w+1)+c+1))
                else:
                    junctions.append(((r+1)*(w+1)+c, (r+1)*(w+1)+c+1))
        edges = np.asarray(edges, np.int64).reshape(-1, 2)
        if len(edges) == 0:
            raise ValueError("No initial bonds")
        _, sizes = components(active.size, edges, np.ones(len(edges), np.bool_))
        if len(sizes) != 1:
            raise ValueError("Initial aggregate must be connected")
        junctions = np.asarray(junctions, np.int64)
        incident = np.full(((h+1)*(w+1), 4), -1, np.int64)
        degree = np.zeros(len(incident), np.int64)
        for e, pair in enumerate(junctions):
            for j in pair:
                incident[j, degree[j]] = e
                degree[j] += 1
        # A crack reaching a void/exterior junction stops at that free surface.
        boundary = np.ones(len(incident), np.bool_)
        for r in range(1, h):
            for c in range(1, w):
                boundary[r*(w+1)+c] = not np.all(m[r-1:r+1, c-1:c+1] > 0)
        locations = np.asarray(locations, np.int64)
        return cls(m, edges, locations, np.asarray(types, np.int64), junctions,
                   incident, boundary, active, locations[:, 0].copy())

    def faces(self, axis):
        if axis not in ("x", "y"):
            raise ValueError("axis must be x or y")
        h, w = self.material.shape
        coord = self.active % w if axis == "x" else self.active // w
        return np.column_stack((coord == coord.min(), coord == coord.max()))

    def bond_arrays(self, intact):
        hb, vb, _ = GridFactory._build_bonds_from_M(self.material)
        for e in np.flatnonzero(~intact):
            axis, r, c = self.locations[e]
            (hb if axis == 0 else vb)[r, c] = -1
        return hb, vb
