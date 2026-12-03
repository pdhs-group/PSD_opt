"""Spyder-ready coupled wet example; illustrative parameters, not a fitted case."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wmcpbe.config import RunConfig, NumericsConfig, AnalyticalFragments
from wmcpbe.granulation import (
    WetParticleState, GranulationRecipe, run_granulation, Collision,
    StokesAcceptance, PorosityModel, RumpfStrength, WetBreakageRate,
    LiquidFeed, LiquidInternalization, RumpfCompression, ContinuousConfig,
)

STRICT_CHECKS = False
SEED = 19
MAX_STEP = .01  # s; reduce for a time-step study
OUTPUT_TIMES = np.linspace(0., 1., 6)
MIXER_SPEED = 20.  # same speed unit as used to fit the three exponents
C_FREQUENCY, C_VELOCITY, C_BREAKAGE = .0995, .2852, .6699


def run_example(strict_checks=STRICT_CHECKS):
    diameter = np.linspace(35e-6, 65e-6, 12)
    solid = np.pi/6 * diameter**3
    initial = WetParticleState(
        component_volumes=np.vstack((.4*solid,.6*solid)),
        weights=np.full(12,2.),pore_volume=.2*solid,
        liquid_volume=.15*solid,internal_liquid=.05*solid,control_volume=1e-9,
    )
    strength = RumpfStrength(primary_diameter=35e-6,dry_factor=2.5,alpha=1.15,
                             surface_tension=.072,contact_angle=0.)
    recipe = GranulationRecipe(
        initial=initial,run=RunConfig(OUTPUT_TIMES,SEED,10000,strict_checks=strict_checks),
        numerics=NumericsConfig(agg_packet_weight=.5,break_packet_weight=.5,
                              exponential_time=True,sum_prop_pair=False,double_control_volume=False),
        max_step=MAX_STEP,
        collision=Collision("kinetic",1e-9*MIXER_SPEED**C_FREQUENCY,3.),
        acceptance=StokesAcceptance(velocity=.01*MIXER_SPEED**C_VELOCITY,viscosity=5.,
                                   solid_density=2500.,liquid_density=1000.,roughness=1e-8,
                                   reference_reduced_mass=2500.*np.pi/6*(35e-6)**3/2),
        porosity=PorosityModel("cone",0.,1.,1.),
        breakage=WetBreakageRate(3,1e17,1.,MIXER_SPEED**C_BREAKAGE,strength),
        fragments=AnalyticalFragments(2,2.,1.,1000),
        continuous=ContinuousConfig(
            LiquidInternalization(1e14),RumpfCompression(5000.*MIXER_SPEED**C_BREAKAGE,.1,strength),
            MAX_STEP,strict_checks),
        feed=LiquidFeed(flow_rate=2e-13,droplet_volume=3e-14,start=.1,stop=.7,
                        packet_weight=.5,internal_fraction=0.),
        collision_liquid_transfer=True,
    )
    solver=run_granulation(recipe)
    if strict_checks:
        for snapshot,supplied,remainder in zip(solver.results.right,solver.results.liquid_supplied,solver.results.liquid_remainder):
            scale=initial.control_volume/snapshot.control_volume
            np.testing.assert_allclose(snapshot.component_volumes@snapshot.weights*scale,
                                       initial.component_inventory(),rtol=3e-13,atol=0)
            np.testing.assert_allclose(snapshot.liquid_volume@snapshot.weights*scale+remainder,
                                       initial.liquid_inventory()+supplied,rtol=3e-13,atol=0)
    return solver


if __name__ == "__main__":
    solver=run_example()
    diameter,cumulative_volume=solver.results.psd(-1,basis="dry",measure="volume")
    print(f"Completed: {solver.completed}; physical events in initial control volume: "
          f"agg={solver.agglomerations:g}, break={solver.breakages:g}, nucleation={solver.nucleations:g}")
    print(f"Liquid supplied={solver.ledger.supplied:.6g} m³; remainder={solver.ledger.remainder:.6g} m³")
