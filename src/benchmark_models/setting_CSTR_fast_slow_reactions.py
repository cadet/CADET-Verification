# -*- coding: utf-8 -*-
"""

This script defines a stirred tank in which fast reactions are kept in
equilibrium while a slow one moves that equilibrium, used to measure what the
fast reactions cost in rapid equilibrium compared to kinetic ones.

The fast reactions are the group liquid_reaction_000, which can be put into
rapid equilibrium, the slow ones are the group liquid_reaction_001, which is
always kinetic. There is neither inlet nor outlet. Every system starts off
equilibrium, and the solution is returned from one second on, when fast enough
kinetic reactions have reached the equilibrium.

The carbonate system and the Michaelis-Menten reaction have slow reactions of
their own. The other systems are the ones of setting_CSTR_reaction_equilibrium,
where all reactions are fast. Their solution would be constant, so a component
'feed' is added that slowly turns into one of the reacting components.

The fast rates are the slowest ones that reach the equilibrium before the first
returned time, for the carbonate system the ones of the literature.

"""

from dataclasses import dataclass
from typing import Optional

from addict import Dict
import numpy as np

from src.benchmark_models import setting_CSTR_reaction_equilibrium as tank


END_TIME = 100.0

# Rate constant in 1 / s at which the feed component is converted
FEED_RATE = 0.05


@dataclass(frozen=True)
class Reactions:
    """Mass action law reactions, one column and one rate constant each.

    The exponents are the ones of the stoichiometry unless they are stated.
    """

    stoichiometry: np.ndarray
    k_fwd: np.ndarray
    k_bwd: np.ndarray
    exponents_fwd: Optional[np.ndarray] = None
    exponents_bwd: Optional[np.ndarray] = None


@dataclass(frozen=True)
class System:
    """A reaction system and the concentrations it starts with in mol / m^3."""

    components: list
    initial: np.ndarray
    fast: Reactions
    slow: Reactions


def reactions(components, equations, solvent=None):
    """Reactions given as (educts, products, k_fwd, k_bwd).

    A reaction without educts has a constant rate. CADET-Core sets the rate of
    such a reaction to zero, so it is written as first order in the solvent,
    whose concentration is one and does not change.
    """

    shape = (len(components), len(equations))
    stoichiometry = np.zeros(shape)
    exponents_fwd = np.zeros(shape)

    for r, (educts, products, _, _) in enumerate(equations):
        for educt in educts:
            stoichiometry[components.index(educt), r] -= 1.0
        for product in products:
            stoichiometry[components.index(product), r] += 1.0
        for educt in educts or (solvent,):
            exponents_fwd[components.index(educt), r] += 1.0

    return Reactions(
        stoichiometry,
        np.array([equation[2] for equation in equations], dtype=float),
        np.array([equation[3] for equation in equations], dtype=float),
        exponents_fwd,
        np.maximum(stoichiometry, 0.0))


# %% Carbonate system

# Seawater at 25 degrees Celsius and salinity 35, with the rate constants of
# Zeebe & Wolf-Gladrow (2001), CO2 in Seawater, in kg, mol and s. The numbers
# are the ones of the reactions
#   1  CO2 <-> HCO3- + H+           4  HCO3- + OH- <-> CO3-- + H2O
#   2  CO2 + OH- <-> HCO3-          5  H2O <-> H+ + OH-
#   3  CO3-- + H+ <-> HCO3-         6  B(OH)3 + OH- <-> B(OH)4-
# Reaction 4 follows from 3 and 5, and rapid equilibrium takes independent
# reactions only, so it is left out for the kinetic reactions as well.
CARBONATE_RATES = {
    'a1': 3.7e-2, 'b1': 2.66e4,
    'a2': 4.05e3,
    'a3': 5.0e10, 'b3': 59.4,
    'a5': 1.4e-3, 'b5': 2.31e10,
    'a6': 1.04e7, 'b6': 249.0,
}

CARBONATE_COMPONENTS = ['CO2', 'HCO3-', 'CO3--', 'H+', 'OH-', 'B(OH)3',
                        'B(OH)4-', 'H2O']

# pH, dissolved inorganic carbon and boron in mol / kg
CARBONATE_PH = 8.2
CARBONATE_DIC = 1992.28e-6
CARBONATE_BORON = 416e-6

# Acid that is added at the start in mol / m^3
CARBONATE_ACID = 0.1


def carbonate():
    """The carbonate system of seawater after acid was added.

    The reactions of CO2 take seconds, the ones that only move a proton do not.
    A kilogram of seawater is taken as a liter.
    """

    k = CARBONATE_RATES

    K_1 = k['a1'] / k['b1']
    K_2 = k['b3'] / k['a3']
    K_W = k['a5'] / k['b5']
    K_B = k['a6'] / k['b6'] * K_W

    h = 10.0**-CARBONATE_PH
    co2 = CARBONATE_DIC / (1.0 + K_1 / h + K_1 * K_2 / h**2)
    borate = CARBONATE_BORON / (1.0 + h / K_B)

    equilibrium = 1e3 * np.array([
        co2, K_1 * co2 / h, K_1 * K_2 * co2 / h**2, h, K_W / h,
        CARBONATE_BORON - borate, borate, 1e-3])

    initial = equilibrium.copy()
    initial[CARBONATE_COMPONENTS.index('H+')] += CARBONATE_ACID

    # From kg / mol to m^3 / mol, the production of H+ from mol / kg to mol / m^3
    fast = [
        (('CO3--', 'H+'), ('HCO3-',), k['a3'] * 1e-3, k['b3']),
        ((), ('H+', 'OH-'), k['a5'] * 1e3, k['b5'] * 1e-3),
        (('B(OH)3', 'OH-'), ('B(OH)4-',), k['a6'] * 1e-3, k['b6']),
    ]
    slow = [
        (('CO2',), ('HCO3-', 'H+'), k['a1'], k['b1'] * 1e-3),
        (('CO2', 'OH-'), ('HCO3-',), k['a2'] * 1e-3, k['a2'] * K_W / K_1),
    ]

    return System(
        CARBONATE_COMPONENTS, initial,
        reactions(CARBONATE_COMPONENTS, fast, solvent='H2O'),
        reactions(CARBONATE_COMPONENTS, slow))


# %% Michaelis-Menten reaction

MICHAELIS_MENTEN_COMPONENTS = ['E', 'S', 'ES', 'P']

# Dissociation constant of the complex in mol / m^3, turnover number in 1 / s
MICHAELIS_MENTEN_KD = 1.0
MICHAELIS_MENTEN_KCAT = 1.0

# How much faster the complex dissociates than it reacts to the product
MICHAELIS_MENTEN_RATIO = 1e5


def michaelis_menten():
    """E + S <-> ES -> E + P, where binding is much faster than the turnover."""

    k_bwd = MICHAELIS_MENTEN_RATIO * MICHAELIS_MENTEN_KCAT

    fast = [(('E', 'S'), ('ES',), k_bwd / MICHAELIS_MENTEN_KD, k_bwd)]
    slow = [(('ES',), ('E', 'P'), MICHAELIS_MENTEN_KCAT, 0.0)]

    return System(
        MICHAELIS_MENTEN_COMPONENTS, np.array([0.1, 1.0, 0.0, 0.0]),
        reactions(MICHAELIS_MENTEN_COMPONENTS, fast),
        reactions(MICHAELIS_MENTEN_COMPONENTS, slow))


# %% The systems of setting_CSTR_reaction_equilibrium

def with_feed(components, stoichiometry, constants, initial, rate, target,
              amount):
    """Fast reactions and a component 'feed' that slowly turns into @p target."""

    components = list(components) + ['feed']
    constants = np.asarray(constants, dtype=float)

    fast = Reactions(
        np.vstack([stoichiometry, np.zeros(stoichiometry.shape[1])]),
        rate * constants, np.full(len(constants), float(rate)))

    return System(
        components, np.append(initial, amount), fast,
        reactions(components, [(('feed',), (target,), FEED_RATE, 0.0)]))


def generic(stoichiometry):
    """One of the systems without a meaning, its first component is fed."""

    n_comp, n_reac = stoichiometry.shape
    components = ['A_' + str(i) for i in range(n_comp)]

    return with_feed(
        components, stoichiometry, tank.equilibrium_constants(n_reac),
        tank.off_equilibrium_state(n_comp), 1e3, components[0], amount=1.0)


def buffer():
    """The buffer mixed from both feeds, slowly titrated with a strong acid."""

    return with_feed(
        tank.BUFFER_COMPONENTS, tank.buffer_stoichiometry(),
        tank.buffer_constants(), tank.buffer_mixed_state(), 1e8, 'H+',
        amount=10.0)


def metabolism():
    """The metabolic network with a slow uptake of A."""

    stoichiometry = tank.metabolism_stoichiometry()
    n_comp, n_reac = stoichiometry.shape

    return with_feed(
        tank.METABOLISM_COMPONENTS, stoichiometry,
        tank.equilibrium_constants(n_reac), tank.off_equilibrium_state(n_comp),
        1e4, 'A', amount=1.0)


SYSTEMS = {
    'carbonate': carbonate,
    'michaelisMenten': michaelis_menten,
    'buffer': buffer,
    'metabolism': metabolism,
    'small': lambda: generic(tank.chain_stoichiometry(3, 1)),
    'mediumSparse': lambda: generic(tank.chain_stoichiometry(20, 5)),
    'mediumDense': lambda: generic(tank.overlapping_stoichiometry(20, 5)),
    'largeSparse': lambda: generic(tank.chain_stoichiometry(50, 20)),
    'largeDense': lambda: generic(tank.overlapping_stoichiometry(50, 20)),
}


def reaction_group(group):
    """The CADET input of one group of mass action law reactions."""

    reaction = Dict()
    reaction.type = 'MASS_ACTION_LAW'
    reaction.mal_kfwd = group.k_fwd.tolist()
    reaction.mal_kbwd = group.k_bwd.tolist()
    reaction.mal_stoichiometry = group.stoichiometry.flatten().tolist()
    reaction.is_kinetic = 1

    if group.exponents_fwd is not None:
        reaction.mal_exponents_fwd = group.exponents_fwd.flatten().tolist()
        reaction.mal_exponents_bwd = group.exponents_bwd.flatten().tolist()

    return reaction


def get_model(system):
    """The tank with one of SYSTEMS, all of its reactions being kinetic."""

    system = SYSTEMS[system]()

    model = tank.get_model(system.initial)

    unit = model.input.model.unit_000
    unit.nreac_liquid = 2
    unit.liquid_reaction_000 = reaction_group(system.fast)
    unit.liquid_reaction_001 = reaction_group(system.slow)

    model.input.solver.sections.section_times = [0.0, END_TIME]
    model.input.solver.user_solution_times = np.linspace(1.0, END_TIME, 100)

    return model
