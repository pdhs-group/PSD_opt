"""Initialize one weighted Monte Carlo run from an explicit recipe."""
import numpy as np


class WMCPBEInitialization:
    """Own configuration application and the one-time initialization sequence."""

    def initialize(self, recipe):
        """Initialize one fresh run from its complete, immutable recipe."""
        from ..config import (
            RunRecipe, ExplicitPopulation, GeneratedPopulation, CDFPopulation,
            AnalyticalBreakageRate, AnalyticalFragments, EnergyBreakageRate,
            LiveLMCFragments,
        )

        if not isinstance(recipe, RunRecipe):
            raise TypeError("recipe must be a RunRecipe")
        if self.state is not None:
            raise RuntimeError("a solver can only be initialized once; create a new run from its recipe")
        self.dim = recipe.initial.dim
        self.recipe = recipe
        self.t_vec = recipe.run.output_times.copy()
        self.t_total = float(self.t_vec[-1])
        self.t_num = self.t_vec.size
        self._rng = np.random.default_rng(recipe.run.seed)
        self.VERBOSE = recipe.run.verbose
        self.mcpbe_debug = recipe.run.debug
        self.process_type = recipe.process_type
        self.G = recipe.shear_rate
        self.agg_dW_const = recipe.numerics.agg_packet_weight
        self.break_dW_const = recipe.numerics.break_packet_weight
        self.exp_time_step = recipe.numerics.exponential_time
        self.sum_prop_pair = recipe.numerics.sum_prop_pair
        self.maybe_double_control_volume = recipe.numerics.double_control_volume
        self._has_solved = False

        agg = recipe.agglomeration
        if agg is not None:
            self.COLEVAL = agg.kernel
            self.CORR_BETA = agg.correction
            self.alpha_prim = agg.efficiency.copy()
            self.SIZEEVAL = agg.size_model
            self.X_SEL = agg.x_sel
            self.Y_SEL = agg.y_sel

        br = recipe.breakage
        self.use_lmc_live = br is not None and isinstance(br.fragments, LiveLMCFragments)
        self.lmc_use_breakage_model = br is not None and isinstance(br.rate, EnergyBreakageRate)
        if br is not None:
            if isinstance(br.rate, AnalyticalBreakageRate):
                self.BREAKRVAL = br.rate.kernel
                self.pl_P1, self.pl_P2 = br.rate.p1, br.rate.p2
                self.pl_P3, self.pl_P4 = br.rate.p3, br.rate.p4
            if isinstance(br.fragments, AnalyticalFragments):
                self.BREAKFVAL = br.fragments.kernel
                self.pl_v, self.pl_q = br.fragments.v, br.fragments.q
                self.fragment_cdf_points = br.fragments.cdf_points
            if br.aggregate is not None:
                model = br.aggregate
                self.lmc_STR = model.strengths.copy()
                self.lmc_NO_FRAG = model.fragment_count
                self.lmc_gamma = model.gamma
                self.lmc_Df = model.fractal_dimension
                self.lmc_mixed_MAS = model.mixed_mas
                self.lmc_A0_runtime = model.cell_volume
                self.lmc_int_bre = model.interaction_breakage
            if isinstance(br.rate, EnergyBreakageRate):
                model = br.rate
                self.lmc_mixed_breakage_model_kind = model.mixed_model_kind
                self.lmc_mixed_breakage_model_path = model.mixed_model_path
                self.lmc_pure_breakage_model_kind = model.pure_model_kind
                self.lmc_pure_breakage_model_path = model.pure_model_path
                self.lmc_mixed_breakage_model_logV_bounds = model.mixed_logv_bounds
                self.lmc_pure_breakage_model_logV_bounds = model.pure_logv_bounds
                self.lmc_lambda_E = model.lambda_energy
                self.lmc_energy_exp = model.energy_exponent
                self.lmc_rate_min = model.rate_min
                self.lmc_rate_max = model.rate_max
                self.lmc_warn_model_extrapolation = model.warn_extrapolation

        recon = recipe.reconstruction
        self.recon_enable = recon is not None
        if recon is not None:
            for target, value in (
                ("recon_method", recon.method), ("recon_N_max", recon.max_particles),
                ("recon_every_events", recon.every_events), ("recon_bins", recon.bins),
                ("recon_grid_log", recon.log_grid), ("recon_tail_protect", recon.tail_protect),
                ("recon_RS_target", recon.rs_target), ("recon_RS_min_per_cell", recon.rs_min_per_cell),
                ("recon_RS_max_per_cell", recon.rs_max_per_cell), ("recon_QMX_q_small", recon.qmx_small),
                ("recon_QMX_q_tail", recon.qmx_tail), ("recon_QMX_small_method", recon.qmx_small_method),
                ("recon_QMX_mid_method", recon.qmx_mid_method), ("recon_QMX_tail_method", recon.qmx_tail_method),
                ("recon_cooldown_events", recon.cooldown_events), ("recon_4pm_cond_max", recon.pm4_condition_max),
                ("recon_4pm_eps_w", recon.pm4_weight_epsilon), ("recon_4pmc_eps_var", recon.pm4c_variance_epsilon),
            ):
                setattr(self, target, value)
        self._recon_count = 0
        self._recon_last_iter = 0
        self._recon_cooldown_until_iter = -1

        initial = recipe.initial
        if isinstance(initial, GeneratedPopulation):
            self.c = initial.concentrations.copy()
            self.x = initial.diameters.copy()
            self.PGV = np.asarray(initial.distributions)
            self.SIG = initial.sigmas.copy()
            self.a0 = initial.particle_count
            self.V_eff_init = initial.compression_count
            self.V_eff_mod = initial.compression_basis
            self._initialize_particles(init_Vc=True)
        elif isinstance(initial, ExplicitPopulation):
            volumes = np.vstack((initial.component_volumes, initial.component_volumes.sum(axis=0)))
            self.V_eff_init = initial.compression_count
            self.V_eff_mod = initial.compression_basis
            weights = None if initial.compression_count > 0 else initial.weights.copy()
            self._initialize_particles(
                init_Vc=False, V_flat=volumes, W_init=weights,
                Vc=initial.control_volume,
            )
        elif isinstance(initial, CDFPopulation):
            payload = dict(x_grid=initial.x_grid.copy(), cdf=initial.cdf.copy(),
                           basis=initial.basis, n_ref=initial.n_ref, target_n=initial.target_n)
            if initial.total_volume is not None:
                payload["total_vol_ref"] = initial.total_volume
            self._initialize_particles(init_Vc=False, init_cdf=payload, Vc=initial.control_volume)
        self._init_lmc()
        self._initialize_samplers()
        if br is not None and isinstance(br.fragments, AnalyticalFragments):
            self.fragment_model.build_tables(num_points=br.fragments.cdf_points)
        return self
