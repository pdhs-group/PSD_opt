"""WMCPBE 单路线示例。在 Spyder 修改下面的参数后运行，返回值 solver 可直接检查。

开发干破碎模型时，先单独运行 breakage。要比较碎片分布，保持种子和速率配置不变，
只改 AnalyticalFragments。速率与碎片模型在 wmcpbe/models/breakage.py，
干破碎与聚并事件分别在 wmcpbe/dry/breakage.py 和 wmcpbe/dry/aggregation.py。
granulation 只演示整滴加液；完整湿碰撞、破碎、内渗和压实见 mcpbe/script/granulation_example.py。
使用真实 ANN 速率和 live LMC 碎片的破碎单路线见 scripts/LMC_MCPBE/lmc_mcpbe_energy_smoke.py。
"""
import numpy as np

from wmcpbe import (
    AgglomerationConfig, AnalyticalBreakageRate, AnalyticalFragments, BreakageConfig,
    ExplicitPopulation, NumericsConfig, RunConfig, RunRecipe,
    run_agglomeration, run_breakage, run_granulation, run_mixed,
)
from wmcpbe.granulation import GranulationRecipe, LiquidFeed, PorosityModel, WetParticleState


ROUTE = "breakage"  # agglomeration / breakage / mix / granulation，每次只跑一条
SEED = 42
STRICT_CHECKS = False  # 排查非法状态时开启，保留原 traceback 和同一随机流
OUTPUT_TIMES_S = np.linspace(0., 0.5, 6)
MAX_EVENTS = 2000
PARTICLE_VOLUMES_M3 = np.linspace(1e-15, 2e-15, 24)  # 单个真实粒子的一相固体体积
WEIGHT = 2.0  # 每个代表粒子对应的真实粒子数
CONTROL_VOLUME_M3 = 1e-12
PACKET_WEIGHT = 1.0  # 每次事件处理的真实粒子数上限
BETA_M3_S = 2e-14  # 常数碰撞核，m³/s
BREAK_RATE_S_INV = 2.0  # 一维常数破碎核的单粒子速率，1/s


def run_example(route=ROUTE, *, seed=SEED, strict_checks=STRICT_CHECKS):
    if route not in ("agglomeration", "breakage", "mix", "granulation"):
        raise ValueError(f"Unknown route: {route}")
    volumes = PARTICLE_VOLUMES_M3[None, :]  # 行为固体组分，列为代表粒子
    weights = np.full(volumes.shape[1], WEIGHT)
    run = RunConfig(OUTPUT_TIMES_S, seed, MAX_EVENTS, strict_checks=strict_checks)
    numerics = NumericsConfig(
        agg_packet_weight=PACKET_WEIGHT, break_packet_weight=PACKET_WEIGHT,
        exponential_time=True, sum_prop_pair=False, double_control_volume=False,
    )
    if route == "granulation":
        zero = np.zeros_like(weights)
        initial = WetParticleState(volumes, weights, .2 * volumes[0], zero, zero, CONTROL_VOLUME_M3)
        feed = LiquidFeed(flow_rate=1e-15, droplet_volume=1e-16, start=0., stop=.5,
                          packet_weight=1., internal_fraction=0.)  # m³/s、m³、s、s、个数、比例
        recipe = GranulationRecipe(
            initial=initial, run=run, numerics=numerics, max_step=.02,  # s，湿法近似时钟的子步上限
            collision=None, acceptance=None, breakage=None, fragments=None, continuous=None,
            porosity=PorosityModel("volume_mixing", 0., 0., 0.), feed=feed,
            collision_liquid_transfer=False,
        )
        solver = run_granulation(recipe)
        ledger = solver.ledger
        print(f"Nucleations={solver.nucleations:g}, liquid supplied={ledger.supplied:.6g} m^3, "
              f"remainder={ledger.remainder:.6g} m^3")
        if strict_checks:
            np.testing.assert_allclose(solver.state.liquid_inventory() + ledger.remainder,
                                       feed.volume_at(run.output_times[-1]), rtol=1e-13, atol=0.)
        final_volume = solver.state.component_inventory()
    else:
        aggregation = None
        if route in ("agglomeration", "mix"):
            aggregation = AgglomerationConfig(
                kernel=3, correction=BETA_M3_S, efficiency=np.array([1.]),  # 接受概率
                size_model=1, x_sel=.31, y_sel=1.06,
            )
        breakage = None
        if route in ("breakage", "mix"):
            breakage = BreakageConfig(
                rate=AnalyticalBreakageRate(kernel=1, p1=BREAK_RATE_S_INV, p2=1., p3=1., p4=1.),
                fragments=AnalyticalFragments(kernel=2, v=2., q=1., cdf_points=256),  # 二元碎片，无量纲
            )
        recipe = RunRecipe(
            initial=ExplicitPopulation(volumes, weights, CONTROL_VOLUME_M3),
            run=run, numerics=numerics, shear_rate=1.,  # 1/s；此例的常数核不使用剪切率
            agglomeration=aggregation, breakage=breakage,
        )
        entry = {"agglomeration": run_agglomeration, "breakage": run_breakage, "mix": run_mixed}
        solver = entry[route](recipe)
        if not solver.completed:
            raise RuntimeError(f"{route}, seed={seed}: {solver.termination_reason}, max_events={MAX_EVENTS}")
        moments, times = solver.calc_moments_over_time(max_i=1, max_j=0)
        print(f"t={times[-1]:g} s, number concentration={moments[0, 0, -1]:.6g} m^-3, "
              f"aggregation/breakage events={solver.sim_agg_events:g}/{solver.sim_break_events:g}")
        state = solver.state
        final_volume = state.V_flat[:-1, :state.a_tot] @ state.W[:state.a_tot]
    print(f"{route}, seed={seed}, {solver.termination_reason}, final solid volume={final_volume} m^3")
    if strict_checks:
        np.testing.assert_allclose(final_volume, volumes @ weights, rtol=1e-13, atol=0.)
    return solver


if __name__ == "__main__":
    # Spyder 断点：查看 solver.recipe、solver.state 与 solver.results。
    # 干路线快照见 results.V_save/W_save 和 t_left/t_right；湿路线见 results.right 和 solver.ledger。
    solver = run_example()
