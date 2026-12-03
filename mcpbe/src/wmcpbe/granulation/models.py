"""Concrete models migrated from the student's thesis-submission kernels.

SI units throughout. Mixer-speed scaling is explicit in the supplied effective
coefficients/velocities; no model reads or guesses a solver configuration.
"""
from dataclasses import dataclass
import numpy as np

from ..config import _positive


@dataclass(frozen=True)
class Collision:
    kind: str
    coefficient: float
    exponent: float | None = None

    def __post_init__(self):
        if self.kind not in ("constant", "sum", "shear", "brownian", "kinetic"):
            raise ValueError("Unknown wet collision model")
        _positive(self.coefficient, "collision coefficient", zero=True)
        if self.kind == "kinetic":
            if self.exponent is None or not np.isfinite(self.exponent) or not 0 <= self.exponent <= 6:
                raise ValueError("kinetic radius exponent must lie in [0, 6]")
        elif self.exponent is not None:
            raise ValueError("Only the kinetic collision model uses an exponent")

    def matrix(self, radii):
        r, s = radii[:, None], radii[None, :]
        if self.kind == "constant":
            return np.full((len(radii), len(radii)), self.coefficient)
        if self.kind == "sum":
            return self.coefficient * (4*np.pi/3) * (r**3 + s**3)
        if self.kind == "shear":
            return self.coefficient * (r+s)**3
        if self.kind == "brownian":
            return self.coefficient * (r+s)**2 / (r*s)
        return self.coefficient * (r+s)**2 * np.sqrt(r**(-self.exponent) + s**(-self.exponent))


@dataclass(frozen=True)
class ProbabilityAcceptance:
    probability: float

    def __post_init__(self):
        if not np.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("acceptance probability must be in [0, 1]")

    def accept(self, state, i, j, radii, rng):
        if self.probability in (0, 1):
            return bool(self.probability)
        return rng.random() < self.probability


@dataclass(frozen=True)
class StokesAcceptance:
    velocity: float
    viscosity: float
    solid_density: float
    liquid_density: float
    roughness: float
    reference_reduced_mass: float | None = None

    def __post_init__(self):
        for name in ("velocity", "viscosity", "solid_density", "liquid_density", "roughness"):
            _positive(getattr(self, name), name)
        if self.reference_reduced_mass is not None:
            _positive(self.reference_reduced_mass, "reference_reduced_mass")

    def accept(self, state, i, j, radii, rng):
        solid = self.solid_density * state.solid_volume[[i, j]]
        masses = solid + self.liquid_density * state.liquid_volume[[i, j]]
        dry = state.dry_volume[[i, j]]
        external = state.external_liquid[[i, j]]
        films = (3/(4*np.pi))**(1/3) * ((dry+external)**(1/3)-dry**(1/3))
        film = float(np.mean(films))
        if film <= self.roughness:
            return False
        restitution = np.sqrt(np.prod(solid/masses))
        reduced_mass = masses[0]*masses[1]/masses.sum()
        radius = 2*radii[i]*radii[j]/(radii[i]+radii[j])
        velocity = self.velocity
        if self.reference_reduced_mass is not None:
            velocity *= np.sqrt(self.reference_reduced_mass/reduced_mass)
        stokes = 2*reduced_mass*velocity/(3*np.pi*self.viscosity*radius**2)
        critical = (1+1/restitution)*np.log(film/self.roughness)
        if not np.isfinite(stokes) or not np.isfinite(critical):
            raise FloatingPointError("Nonfinite Stokes acceptance")
        return stokes < critical


@dataclass(frozen=True)
class PorosityModel:
    kind: str
    nucleation_porosity: float
    aggregation_factor: float
    breakage_factor: float

    def __post_init__(self):
        if self.kind not in ("volume_mixing", "cone", "incomplete_mixing"):
            raise ValueError("Unknown porosity model")
        if not np.isfinite(self.nucleation_porosity) or not 0 <= self.nucleation_porosity < 1:
            raise ValueError("nucleation_porosity must be in [0, 1)")
        _positive(self.aggregation_factor, "aggregation_factor", zero=True)
        _positive(self.breakage_factor, "breakage_factor", zero=True)
        if self.kind == "volume_mixing" and (self.aggregation_factor != 0 or self.breakage_factor != 0):
            raise ValueError("volume_mixing has no pore creation/collapse coefficients")
        if self.kind == "incomplete_mixing" and (self.aggregation_factor > 1 or not 0 <= self.breakage_factor <= .5):
            raise ValueError("Incomplete mixing requires trapped fraction <=1 and collapse fraction <=.5")

    @staticmethod
    def cone_volume(v1, v2):
        r, s = (3*np.asarray([v1, v2])/(4*np.pi))**(1/3)
        pill = np.pi/3*(r+s)*(r*r+r*s+s*s) + 2*np.pi/3*(r**3+s**3)
        return max(pill-v1-v2, np.pi/3*min(r, s)**3)

    def merged_pore(self, state, i, j):
        dry = state.dry_volume
        pore = state.pore_volume[i] + state.pore_volume[j]
        if self.kind == "cone":
            pore += self.aggregation_factor*self.cone_volume(dry[i], dry[j])
            # The source cone model's explicit geometric upper limit is .9999.
            solid = state.solid_volume[i]+state.solid_volume[j]
            return min(pore, solid*.9999/(1-.9999))
        if self.kind == "incomplete_mixing":
            liquid = state.liquid_volume[i]+state.liquid_volume[j]
            factor = self.aggregation_factor/(1+liquid/(.1*(dry[i]+dry[j])))
            saturation = (state.saturation[i]+state.saturation[j])/2
            if saturation > .8:
                factor *= max(.5, 1-(saturation-.8))
            pore += factor*min(dry[i], dry[j])
        return pore

    def fragment_pores(self, state, parent, solid_volumes):
        solid = state.component_volumes[:, parent].sum()
        fractions = solid_volumes/solid
        if self.kind == "volume_mixing":
            return state.pore_volume[parent]*fractions
        epsilon = state.pore_volume[parent] / (solid + state.pore_volume[parent])
        if self.kind == "incomplete_mixing":
            epsilon *= 1-self.breakage_factor
            return solid_volumes*epsilon/(1-epsilon)
        dry_fragments = solid_volumes/(1-epsilon)
        loss = sum(self.cone_volume(a,b) for a,b in zip(dry_fragments[:-1],dry_fragments[1:]))
        # Fracture removes geometric pore space only as far as zero pore volume.
        pore = max(0., state.pore_volume[parent]-self.breakage_factor*loss)
        return pore*fractions


@dataclass(frozen=True)
class RumpfStrength:
    primary_diameter: float
    dry_factor: float
    alpha: float
    surface_tension: float
    contact_angle: float

    def __post_init__(self):
        for name in ("primary_diameter", "dry_factor", "alpha", "surface_tension"):
            _positive(getattr(self, name), name)
        if not np.isfinite(self.contact_angle) or not 0 <= self.contact_angle < np.pi/2:
            raise ValueError("contact_angle must lie in [0, pi/2) radians")

    def evaluate(self, porosity, saturation):
        if not np.all(np.isfinite(porosity)) or np.any(porosity <= 0) or np.any(porosity >= 1):
            raise ValueError("Rumpf strength is defined only for 0 < porosity < 1")
        if not np.all(np.isfinite(saturation)) or np.any(saturation < 0) or np.any(saturation > 1):
            raise ValueError("Rumpf saturation must lie in [0, 1]")
        dry = self.dry_factor
        wet = 6*self.alpha*np.cos(self.contact_angle)
        fraction = (saturation-.3)/.5
        phi = np.where(saturation < .3, dry,
                       np.where(saturation > .8, wet*saturation,
                                (1-fraction)*dry+fraction*wet*.8))
        sigma = self.surface_tension/self.primary_diameter * phi*(1-porosity)/porosity
        if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
            raise ValueError("Rumpf strength must be finite and positive")
        return sigma


@dataclass(frozen=True)
class WetBreakageRate:
    kernel: int
    coefficient: float
    exponent: float
    shear_factor: float
    strength: RumpfStrength | None

    def __post_init__(self):
        if self.kernel not in (1, 2, 3, 4):
            raise ValueError("Breakage kernel must be 1, 2, 3 or 4")
        _positive(self.coefficient, "breakage coefficient", zero=True)
        _positive(self.shear_factor, "shear factor", zero=True)
        if not np.isfinite(self.exponent):
            raise ValueError("Breakage exponent must be finite")
        if self.strength is not None and not isinstance(self.strength, RumpfStrength):
            raise TypeError("Unsupported strength model")

    def rates(self, state):
        volume = state.dry_volume
        if self.kernel == 1:
            rates = np.full(volume.shape, self.coefficient)
        elif self.kernel == 2:
            rates = self.coefficient*volume
        else:
            rates = self.coefficient*self.shear_factor*volume**self.exponent
        if self.strength is not None:
            porous = state.pore_volume > 0
            # Source Rumpf law defines poreless primary particles as unbreakable.
            rates[~porous] = 0
            rates[porous] /= self.strength.evaluate(state.porosity[porous], state.saturation[porous])
        return rates


@dataclass(frozen=True)
class RumpfCompression:
    rate: float  # includes the explicit mixer-speed power
    minimum_porosity: float
    strength: RumpfStrength

    def __post_init__(self):
        _positive(self.rate, "compression rate", zero=True)
        if not np.isfinite(self.minimum_porosity) or not 0 <= self.minimum_porosity < 1:
            raise ValueError("minimum_porosity must be in [0,1)")
        if not isinstance(self.strength, RumpfStrength):
            raise TypeError("RumpfCompression requires a strength model")

    def advance(self, state, dt):
        epsilon = state.porosity
        active = epsilon > self.minimum_porosity
        sigma = self.strength.evaluate(epsilon[active],state.saturation[active])
        updated = self.minimum_porosity+(epsilon[active]-self.minimum_porosity)*np.exp(-self.rate/sigma*dt)
        state.pore_volume[active] = state.solid_volume[active]*updated/(1-updated)
        state.internal_liquid[:] = np.minimum(state.internal_liquid,state.pore_volume)


def collision_internalization(dry1, dry2, external1, external2):
    if external1 == 0 or external2 == 0:
        return 0.
    scale = np.cbrt(dry1+external1)+np.cbrt(dry2+external2)
    q1, q2 = np.cbrt(dry1)/scale, np.cbrt(dry2)/scale
    return float(np.sqrt(external1*external2*(1-np.sqrt(1-q1*q1))*(1-np.sqrt(1-q2*q2))))
