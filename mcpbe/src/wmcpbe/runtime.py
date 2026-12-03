"""Per-run process caches and recorded output; neither owns particle state."""
from dataclasses import dataclass, field
import numpy as np

from .fenwick_new import FenwickSampler


@dataclass
class ProcessCache:
    rates: np.ndarray | None = None
    packet: np.ndarray | None = None
    sampler: FenwickSampler | None = None

    def resize(self, capacity, active):
        for name in ("rates", "packet"):
            values = getattr(self, name)
            if values is not None:
                buffer = np.zeros(capacity, dtype=float)
                buffer[:active] = values[:active]
                setattr(self, name, buffer)

    def remove(self, index, last):
        for values in (self.rates, self.packet):
            if values is not None:
                values[index], values[last] = values[last], values[index]
                values[last] = 0.0
        if self.sampler is not None:
            self.sampler.remove(index)


@dataclass
class DryResults:
    V_save: list = field(default_factory=list)
    W_save: list = field(default_factory=list)
    Vc_save: list = field(default_factory=list)
    V_save_left: list = field(default_factory=list)
    W_save_left: list = field(default_factory=list)
    t_left: list = field(default_factory=list)
    t_right: list = field(default_factory=list)
    sim_agg_events_save: list = field(default_factory=list)
    sim_break_events_save: list = field(default_factory=list)
    real_agg_events_save: list = field(default_factory=list)
    real_break_events_save: list = field(default_factory=list)
