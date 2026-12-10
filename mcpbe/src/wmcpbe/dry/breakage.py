# Packet breakage operator; rate and fragment models are selected at setup.
from __future__ import annotations

import numpy as np

from ..models.breakage import MathematicalBreakageRateModel, AnalyticalFragmentModel, LiveLMCFragmentModel

class MCPBEBreak:
    """Apply packet events and maintain only this process's event intensities."""

    def _prepare_break_config(self) -> None:
        """Select independent rate and fragment models once for this run."""
        if self.lmc_use_breakage_model:
            if self.lmc_breakage_adapter is None:
                raise RuntimeError("Energy rate model has not been initialized.")
            self.breakage_rate_model = self.lmc_breakage_adapter
        else:
            rate = self.recipe.breakage.rate
            self.breakage_rate_model = MathematicalBreakageRateModel(
                dim=int(self.dim), kernel=int(rate.kernel),
                volume_basis=rate.volume_basis, shear_rate=float(self.G),
                p1=float(rate.p1), p2=float(rate.p2),
                p3=float(rate.p3), p4=float(rate.p4),
            )
        if self.use_lmc_live:
            if self.lmc_live is None:
                raise RuntimeError("Live LMC fragment model has not been initialized.")
            self.fragment_model = LiveLMCFragmentModel(self.lmc_live)
        else:
            self.fragment_model = AnalyticalFragmentModel(
                dim=int(self.dim), kernel=int(self.BREAKFVAL),
                v=float(self.pl_v), q=float(self.pl_q),
                fragment_count=float(self.frag_num),
            )

    # ------------------------------------------------------------------
    # Breakage rate (full table and single-point)
    # ------------------------------------------------------------------
    def _calc_break_rates_full(self):
        """Convert intrinsic rates S_i to packet event intensities W_i*S_i/delta_i."""
        a = self.state.a_tot
        if a <= 0:
            return
        cap = self.state._cap
        if (self.breakage_cache.rates is None
                or self.breakage_cache.rates.shape[0] < cap):
            self.breakage_cache.rates = np.zeros(max(8, cap), dtype=float)
        if (self.breakage_cache.packet is None
                or self.breakage_cache.packet.shape[0] < cap):
            self.breakage_cache.packet = np.zeros(max(8, cap), dtype=float)
        weights = self.state.W[:a]
        delta = self._delta_from_weights(weights, dW_const=float(self.break_dW_const))
        self.breakage_cache.packet[:a] = delta
        rates = np.asarray(self.breakage_rate_model.compute_rates_full(self.state), dtype=float)
        if rates.shape != (a,) or not np.all(np.isfinite(rates)) or np.any(rates < 0.0):
            raise ValueError("Intrinsic breakage rates must have one finite nonnegative value per active particle.")
        prop = np.divide(weights * rates, delta, out=np.zeros_like(weights), where=delta > 0.0)
        if not np.all(np.isfinite(prop)):
            raise ValueError("Packet breakage intensities must be finite.")
        self.breakage_cache.rates[:a] = prop
        self.breakage_cache.rates[a:] = 0.0
        self.breakage_cache.packet[a:] = 0.0

    def _break_rate_single(self, i: int) -> float:
        """Packet intensity using the same intrinsic rate definition as a rebuild."""
        if i < 0 or i >= self.state.a_tot:
            return 0.0
        weight = float(self.state.W[i])
        if weight <= 0.0:
            self.breakage_cache.packet[i] = 0.0
            return 0.0
        delta = self._update_delta_single(i, cache=self.breakage_cache, dW_const=float(self.break_dW_const))
        if delta <= 0.0:
            return 0.0
        rate = float(self.breakage_rate_model.compute_rate_single(self.state, i))
        if not np.isfinite(rate) or rate < 0.0:
            raise ValueError("Intrinsic breakage rate must be finite and nonnegative.")
        value = weight * rate / delta
        if not np.isfinite(value):
            raise ValueError("Packet breakage intensity must be finite.")
        return float(value)

    # ------------------------------------------------------------------
    # Single breakage event (multi-fragment)
    # ------------------------------------------------------------------

    # Apply fragments and maintain breakage intensities; the engine updates
    # any other active process after a successful population change.
    def _break_apply_and_maintain(self, k: int, frags: list[np.ndarray], dW: float, Vrem_k: np.ndarray) -> bool:
        """Apply one *packet* breakage event.
    
        Interpretation:
          - Parent compute particle k represents W[k] real particles of volume Vk.
          - This call breaks dW of those real particles (dW can be non-integer).
          - The remaining (W[k]-dW) real particles stay at the same Vk (same compute particle k).
          - Broken products are represented by appending fragment compute particles,
            each with weight = dW and volume equal to the fragment volume of ONE real parent.
        """
        if (not frags) or (dW <= 0.0):
            return False
        w_parent_old = float(self.state.W[k])
        if w_parent_old <= 0.0:
            self._mark_unbreakable(k)
            return False
        dW = float(min(dW, w_parent_old))
        if dW <= 0.0:
            self._mark_unbreakable(k)
            return False
        Vrem_ref = np.asarray(Vrem_k, dtype=float).copy()
        resample_attempts = 0
        max_resample = 1000
        while True:
            fragments = [np.asarray(f, dtype=float) for f in frags]
            volumes = [f.sum() for f in fragments]
            if resample_attempts == max_resample or not any(v <= 0.0 for v in volumes):
                break
            status_retry, frags_retry = self._break_build_fragments(Vrem_ref.copy())
            if status_retry == "disable":
                self._mark_unbreakable(k)
                return False
            if status_retry == "ok" and frags_retry:
                frags = frags_retry
            resample_attempts += 1

        frags = [f for f, v in zip(fragments, volumes) if v > 0.0]
        if not frags:
            return False
    
        # 1) Append ALL fragments as new particles, each carrying weight dW
        for f in frags:
            self._append_particle_column(f)
            new_idx = self.state.a_tot - 1
    
            self.state.W[new_idx] = dW
    
            br_new = self._break_rate_single(new_idx)  # already returns W*Si
            self.breakage_cache.rates[new_idx] = br_new
            if self.breakage_cache.sampler is not None:
                self.breakage_cache.sampler.update(new_idx, br_new)
    
        # 2) Reduce parent weight but keep its volume unchanged
        w_rem = w_parent_old - dW
        self.state.W[k] = w_rem
        if w_rem > 0.0:
            br_k = self._break_rate_single(k)  # uses new W[k]
            self.breakage_cache.rates[k] = br_k
            if self.breakage_cache.sampler is not None:
                self.breakage_cache.sampler.update(k, br_k)
        else:
            # Parent population fully consumed -> remove compute particle k
            self._remove_particle_column(k)

        return True

    # Mark particle as unbreakable: zero out breakage rate and update sampler.
    def _mark_unbreakable(self, k: int) -> None:
        self.breakage_cache.rates[k] = 0.0
        if self.breakage_cache.packet is not None:
            self.breakage_cache.packet[k] = 0.0
        if self.breakage_cache.sampler is not None:
            self.breakage_cache.sampler.update(k, 0.0)
    
    def _break_build_fragments(self, Vrem_k: np.ndarray) -> tuple[str, list[np.ndarray]]:
        return self.fragment_model.sample(Vrem_k, self._rng)
    
    def _compute_dW(self, k: int) -> float:
        """Compute packet size delta_i for breakage."""
        if k < 0 or k >= self.state.a_tot:
            return 0.0
        if self.breakage_cache.packet is not None:
            dW = float(self.breakage_cache.packet[k])
        else:
            dW = self._update_delta_single(k, cache=self.breakage_cache, dW_const=float(self.break_dW_const))
        if not np.isfinite(dW) or dW <= 0.0:
            return 0.0
        return float(dW)

    def _do_one_break(self): 
        # Main entry: preprocess -> generate fragments -> unified maintenance.
        self._last_break_dW = 0.0
        if self.state.a_tot < 1:
            return False
        self._ensure_break_sampler()
    
        # If no breakable weight exists, return directly.
        if self.breakage_cache.sampler.total() <= 0.0:
            return False
        for _ in range(max(1, self.state.a_tot)):
            if self.breakage_cache.sampler.total() <= 0.0:
                return False
            k = self.breakage_cache.sampler.sample(self._rng)
    
            # Available weight represented by this compute particle
            Wk0 = float(self.state.W[k])
            if Wk0 <= 0.0:
                self._mark_unbreakable(k)
                continue
    
            dW_total = self._compute_dW(k)
            if dW_total <= 0.0:
                self._mark_unbreakable(k)
                continue

            # Store real-event count consumed by this packet event for dt update in solve().
            self._last_break_dW = float(dW_total)

            # Single packet event (no additional chunking, fixed N=1).
            if k >= self.state.a_tot:
                return False
            Wk_now = float(self.state.W[k])
            if Wk_now <= 0.0:
                return False
            dW = min(float(dW_total), Wk_now)
            if dW <= 0.0:
                return False
            if self.dim == 1:
                Vrem_k = np.array([self.state.V_flat[0, k]], dtype=float)
            else:
                Vrem_k = np.array([self.state.V_flat[0, k], self.state.V_flat[1, k]], dtype=float)

            status, frags = self._break_build_fragments(Vrem_k)

            if status == "disable":
                # No physical packet was broken: only remove this particle's
                # future propensity.  The solver's real-event counter must
                # therefore not include the unsuccessful live-LMC attempt.
                self._last_break_dW = 0.0
                self._mark_unbreakable(k)
                return False
            if status == "reject":
                self._last_break_dW = 0.0
                return False
            if status == "ok":
                changed = self._break_apply_and_maintain(k, frags, dW, Vrem_k)
                if not changed:
                    self._last_break_dW = 0.0
                return changed
            raise ValueError(f"Unknown fragment model status: {status}")
        return False


