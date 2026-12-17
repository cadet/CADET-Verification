# -*- coding: utf-8 -*-
"""

This script defines a stirred tank and the reaction systems that are run in it
by setting_CSTR_fast_slow_reactions.

The tank has no spatial resolution and neither inlet nor outlet, so that the
reactions are what is measured.

"""

from addict import Dict
import numpy as np




def chain_stoichiometry(n_comp, n_reac):
    """Reactions A_r + A_r+1 <-> A_r+2, each sharing two components with the next.

    The components beyond the chain do not react. The conserved moieties couple
    the components of the chain only, which leaves their matrix sparse.
    """

    if n_comp < n_reac + 2:
        raise ValueError("A chain of " + str(n_reac) + " reactions needs "
                         + str(n_reac + 2) + " components")

    stoichiometry = np.zeros((n_comp, n_reac))

    for r in range(n_reac):
        stoichiometry[[r, r + 1], r] = -1.0
        stoichiometry[r + 2, r] = 1.0

    return stoichiometry


def overlapping_stoichiometry(n_comp, n_reac):
    """Reactions of three educts and three products spread over the components.

    The reactions overlap in components that lie far apart, so that the
    conserved moieties couple most of the components and their matrix is dense.
    """

    if n_comp < 17:
        raise ValueError("The overlapping reactions need 17 components")

    stoichiometry = np.zeros((n_comp, n_reac))

    for r in range(n_reac):
        components = (2 * r + np.array([0, 1, 3, 7, 11, 16])) % n_comp
        stoichiometry[components[:3], r] = -1.0
        stoichiometry[components[3:], r] = 1.0

    return stoichiometry


def equilibrium_constants(n_reac):
    """Equilibrium constant k_fwd / k_bwd of every reaction."""
    return np.ones(n_reac)


def off_equilibrium_state(n_comp):
    """Concentrations between one and two that increase with the component."""

    return 1.0 + np.arange(n_comp) / n_comp


# The dissociation reactions acid <-> base + H+ of a buffer of diaminopropane,
# diethanolamine, tris, imidazole, bis-tris, piperazine, acetate and lactate,
# with their equilibrium constants in mol / m^3
BUFFER_REACTIONS = [
    ('Dap+', 'Dap', 2.40e-8),
    ('Dap++', 'Dap+', 2.29e-6),
    ('Dea+', 'Dea', 1.31e-6),
    ('Trs+', 'Trs', 8.47e-6),
    ('Imi+', 'Imi', 1.02e-4),
    ('Bts+', 'Bts', 3.28e-4),
    ('Pip+', 'Pip', 1.86e-7),
    ('Pip++', 'Pip+', 4.60e-3),
    ('Ace', 'Ace-', 1.75e-2),
    ('Lac', 'Lac-', 1.38e-1),
]

BUFFER_COMPONENTS = [
    'H+', 'Dap', 'Dap+', 'Dap++', 'Dea', 'Dea+', 'Trs', 'Trs+', 'Imi', 'Imi+',
    'Bts', 'Bts+', 'Pip', 'Pip+', 'Pip++', 'Ace', 'Ace-', 'Lac', 'Lac-',
]


# The feeds of the buffer in mol / m^3, A at pH 10.0 and B at pH 3.56. They are in
# equilibrium up to the digits they are given with.
BUFFER_FEED_A = {
    'H+': 9.94e-8,
    'Dap': 1.87, 'Dap+': 7.78, 'Dap++': 0.33,
    'Dea': 9.29, 'Dea+': 0.70,
    'Trs': 9.87, 'Trs+': 0.11,
    'Imi': 9.97, 'Imi+': 9.76e-3,
    'Bts': 9.98, 'Bts+': 3.02e-3,
    'Pip': 6.49, 'Pip+': 3.47, 'Pip++': 7.44e-5,
    'Ace': 0.0, 'Ace-': 0.0,
    'Lac': 0.0, 'Lac-': 0.0,
}

BUFFER_FEED_B = {
    'H+': 0.27,
    'Dap': 7.42e-12, 'Dap+': 8.42e-5, 'Dap++': 9.99,
    'Dea': 4.81e-5, 'Dea+': 9.99,
    'Trs': 3.11e-4, 'Trs+': 9.99,
    'Imi': 3.73e-3, 'Imi+': 9.99,
    'Bts': 1.20e-2, 'Bts+': 9.99,
    'Pip': 1.15e-7, 'Pip+': 0.16, 'Pip++': 9.86,
    'Ace': 9.41, 'Ace-': 0.60,
    'Lac': 6.64, 'Lac-': 3.37,
}


def buffer_stoichiometry():
    """The dissociation reactions of the buffer, all of which share H+."""

    stoichiometry = np.zeros((len(BUFFER_COMPONENTS), len(BUFFER_REACTIONS)))

    for r, (acid, base, _) in enumerate(BUFFER_REACTIONS):
        stoichiometry[BUFFER_COMPONENTS.index(acid), r] = -1.0
        stoichiometry[BUFFER_COMPONENTS.index(base), r] = 1.0
        stoichiometry[BUFFER_COMPONENTS.index('H+'), r] = 1.0

    return stoichiometry


def buffer_constants():
    """Equilibrium constants of the buffer in mol / m^3."""

    return np.array([constant for _, _, constant in BUFFER_REACTIONS])


def buffer_mixed_state():
    """Equal parts of feed A and feed B in mol / m^3, before they react."""

    return np.array([0.5 * (BUFFER_FEED_A[name] + BUFFER_FEED_B[name])
                     for name in BUFFER_COMPONENTS])


# A metabolic network, a cycle that A enters and E leaves. The uptake of A is
# left out, the release of D and E is an exchange with the outside.
METABOLISM_REACTIONS = [
    (('A', 'D'), ('B',)),
    (('B',), ('C', 'E')),
    (('C',), ('D', 'E')),
    (('D',), ('A',)),
    (('D',), ('D_ex',)),
    (('E',), ('E_ex',)),
]

METABOLISM_COMPONENTS = ['A', 'B', 'C', 'D', 'E', 'D_ex', 'E_ex']


def metabolism_stoichiometry():
    """The reactions of the metabolic network, all of them reversible."""

    stoichiometry = np.zeros(
        (len(METABOLISM_COMPONENTS), len(METABOLISM_REACTIONS)))

    for r, (educts, products) in enumerate(METABOLISM_REACTIONS):
        for educt in educts:
            stoichiometry[METABOLISM_COMPONENTS.index(educt), r] = -1.0
        for product in products:
            stoichiometry[METABOLISM_COMPONENTS.index(product), r] = 1.0

    return stoichiometry


def get_model(initial):
    """The tank without reactions, given its initial concentrations in mol / m^3."""

    model = Dict()

    model.input.model.nunits = 1

    # No flow
    model.input.model.connections.nswitches = 1
    model.input.model.connections.switch_000.section = 0
    model.input.model.connections.switch_000.connections = []

    # Tank
    tank = model.input.model.unit_000
    tank.unit_type = 'STIRRED_TANK'
    tank.ncomp = len(initial)
    tank.npartype = 0
    tank.init_c = np.asarray(initial, dtype=float).tolist()
    tank.init_liquid_volume = 1e-3
    tank.use_analytic_jacobian = 1

    # The default solver fails to initialize the buffer in rapid equilibrium
    consistency_solver = tank.discretization.consistency_solver
    consistency_solver.solver_name = 'ATRN_RES'
    consistency_solver.init_damping = 1e-2
    consistency_solver.min_damping = 1e-4
    consistency_solver.max_iterations = 50

    # Time integration
    model.input.model.solver.gs_type = 1
    model.input.model.solver.max_krylov = 0
    model.input.model.solver.max_restarts = 10
    model.input.model.solver.schur_safety = 1e-8

    solver = model.input.solver
    solver.consistent_init_mode = 1
    solver.nthreads = 1
    solver.sections.nsec = 1
    solver.time_integrator.abstol = 1e-8
    solver.time_integrator.reltol = 1e-6
    solver.time_integrator.algtol = 1e-6
    solver.time_integrator.init_step_size = 1e-10
    solver.time_integrator.max_steps = 1000000

    # Return data
    model.input['return'].split_components_data = 0
    model.input['return'].unit_000.write_solution_outlet = 1

    return model
