# -*- coding: utf-8 -*-
"""The convection dispersion benchmarks of the transport study.

Five models, each swept with the reconstruction schemes and the operators that
apply to it, and each sweep repeated on a non-equidistant grid where the
geometry allows one. A sixth setting refines the bulk and the particle of a
general rate model in all four combinations of the two operators, since the
two are discretized independently and the mixed combinations have to converge
as well.

The methods of one model share a convergence json and are separate groups in
it, as everywhere. They cannot share the prefix of their simulation files
though: a file name carries the resolution and the operator, which does not
tell a second order reconstruction from a third order one, so each method
names its own files.
"""

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark_models import setting_COL1D_axial_transport
from src.benchmark_models import setting_COL1D_frustum_transport
from src.benchmark_models import setting_COL1D_radial_transport
from src.benchmark_models import setting_COL2D_axialTransport_2rad
from src.benchmark_models import setting_Col1D_lin_1comp_benchmark1
from src.benchmark_models import setting_MCT_transport_2channel
from src.benchmark_models import transport_grids


TIME_INTEGRATOR_FV = {
    'ABSTOL': 1e-8, 'RELTOL': 1e-8, 'ALGTOL': 1e-8,
    'USE_MODIFIED_NEWTON': False,
    'init_step_size': 1e-6,
    'max_steps': 500,
}

TIME_INTEGRATOR_DG = {
    'ABSTOL': 1e-12, 'RELTOL': 1e-10, 'ALGTOL': 1e-10,
    'USE_MODIFIED_NEWTON': True,
    'init_step_size': 1e-8,
    'max_steps': 1500,
}

TIME_INTEGRATOR_2D = {
    'ABSTOL': 1e-10, 'RELTOL': 1e-8, 'ALGTOL': 1e-10,
    'USE_MODIFIED_NEWTON': False,
    'init_step_size': 1e-10,
    'max_steps': 1000000,
}

FRUSTUM_SOLVER = {
    'GS_TYPE': 0, 'MAX_KRYLOV': 10, 'MAX_RESTARTS': 100, 'SCHUR_SAFETY': 0.1,
}

TWO_DIMENSIONAL_SOLVER = {
    'GS_TYPE': 1, 'MAX_KRYLOV': 0, 'MAX_RESTARTS': 10, 'SCHUR_SAFETY': 1.0e-8,
    'RADIAL_NCOL': 2, 'RADIAL_DISC_TYPE': 'EQUIDISTANT',
}

TWO_DIMENSIONAL_PARTICLE = {
    'SPATIAL_METHOD': 'FV', 'NCELLS': 1, 'DISC_TYPE': ['EQUIDISTANT'],
}


def weno(order, n_col):

    return {'NCOL': n_col,
            'SPATIAL_METHOD': 'FV', 'RECONSTRUCTION': 'WENO',
            'weno': {'WENO_ORDER': order, 'WENO_EPS': 1e-10,
                     'BOUNDARY_MODEL': 0},
            'USE_ANALYTIC_JACOBIAN': True, 'USE_MODIFIED_NEWTON': False}


def koren(n_col):

    return {'NCOL': n_col,
            'SPATIAL_METHOD': 'FV', 'RECONSTRUCTION': 'KOREN',
            'koren': {'KOREN_EPS': 1e-10},
            'USE_ANALYTIC_JACOBIAN': True, 'USE_MODIFIED_NEWTON': False}


def galerkin(polydeg, n_elem):

    return {'POLYDEG': polydeg, 'NELEM': n_elem,
            'SPATIAL_METHOD': 'DG',
            'USE_ANALYTIC_JACOBIAN': True, 'USE_MODIFIED_NEWTON': True}


def baseline(bulk, time_integrator, solver=None, particle=None):

    column = {'discretization': dict(bulk, **(solver or {}))}

    if particle is not None:
        column['particle_type_000'] = {'discretization': dict(particle)}

    return {
        'model': {'unit_001': column},
        'solver': {'time_integrator': dict(time_integrator)},
    }


def axial_count(bulk):
    """The field of @p bulk that states the axial resolution."""

    return 'NELEM' if bulk['SPATIAL_METHOD'] == 'DG' else 'NCOL'


def axially_named(bulk):
    """@p bulk with its axial count named the way a 2D column names it."""

    renamed = dict(bulk)
    renamed['AXIAL_' + axial_count(bulk)] = renamed.pop(axial_count(bulk))

    return renamed


def refine_bulk(bulk):

    key = axial_count(bulk)

    return dyadic('model/unit_001/discretization/'
                  + (key if key in bulk else 'AXIAL_' + key))


# Method label, the bulk discretization it starts from, the grid its faces are
# put on, the time integration it runs with, and the number of levels.
def methods(n_col, n_levels, grid, n_elem=2, dg_levels=None, with_weno2=True,
            with_koren_non_equidistant=False, with_galerkin=False):

    entries = []

    if with_weno2:
        entries.append(('WENO2', weno(2, n_col), None, TIME_INTEGRATOR_FV,
                        n_levels))

    entries.append(('WENO3', weno(3, n_col), None, TIME_INTEGRATOR_FV,
                    n_levels))
    entries.append(('WENO3nonEq', weno(3, n_col), grid, TIME_INTEGRATOR_FV,
                    n_levels))
    entries.append(('KOREN', koren(n_col), None, TIME_INTEGRATOR_FV, n_levels))

    if with_koren_non_equidistant:
        entries.append(('KORENnonEq', koren(n_col), grid, TIME_INTEGRATOR_FV,
                        n_levels))

    if with_galerkin:
        entries.append(('DGP3', galerkin(3, n_elem), None, TIME_INTEGRATOR_DG,
                        dg_levels))

    return entries


def register_study(setting, file_name, model, entries, reference,
                   transport_model, solver=None, grid_key='GRID_FACES',
                   two_dimensional=False, n_levels_small=3, n_comp=1,
                   n_bound=0, particle=None):
    """One model, one convergence json, one benchmark per method."""

    names = []

    for label, bulk, grid, time_integrator, n_levels in entries:

        if two_dimensional:
            bulk = axially_named(bulk)

        names.append(register(Benchmark(
            name=file_name(label),
            setting_name=setting,
            file_prefix=file_name(label),
            model=(model if grid is None
                   else transport_grids.on_grid(model, grid, key=grid_key)),
            baseline=baseline(bulk, time_integrator, solver, particle),
            refine=refine_bulk(bulk),
            n_levels=n_levels,
            n_levels_small=n_levels_small,
            reference=reference,
            transport_model=transport_model,
            n_comp=n_comp,
            n_bound=n_bound,
        )).name)

    return names


AXIAL = register_study(
    setting='COL1D_transport_1comp_benchmark1',
    file_name=lambda label: 'COL1D_transport_1comp_' + label + '_benchmark1',
    model=setting_COL1D_axial_transport,
    entries=methods(n_col=8, n_levels=10, dg_levels=6,
                    grid=transport_grids.grid_sinusoidal_perturbation,
                    with_galerkin=True),
    reference='axCOL1D_transport_1comp_DGP3_benchmark1_DG_P3Z256.h5',
    transport_model='COL1D',
)


RADIAL = register_study(
    setting='COL1D_radTransport_1comp_benchmark1',
    file_name=lambda label: 'radCOL1D_transport_1comp_' + label + '_benchmark1',
    model=setting_COL1D_radial_transport,
    entries=methods(n_col=8, n_levels=10,
                    grid=transport_grids.grid_radial_equivolume),
    reference='radCOL1D_transport_1comp_WENO3_benchmark1_FV_Z262144.h5',
    transport_model='COL1D',
)


FRUSTUM = register_study(
    setting='COL1D_frustumTransport_1comp_benchmark1',
    file_name=lambda label: ('frustumCOL1D_transport_1comp_' + label
                             + '_benchmark1'),
    model=setting_COL1D_frustum_transport,
    entries=methods(n_col=8, n_levels=10,
                    grid=transport_grids.grid_frustum_equivolume),
    reference='frustumCOL1D_transport_1comp_DGP3_benchmark1_DG_P3Z2048.h5',
    transport_model='COL1D',
    solver=FRUSTUM_SOLVER,
)


TWO_DIMENSIONAL = register_study(
    setting='COL2D_transport_1comp_benchmark1',
    file_name=lambda label: ('COL2D_transport_1comp_' + label
                             + '_axbenchmark1'),
    model=setting_COL2D_axialTransport_2rad,
    entries=[(label, bulk, grid, TIME_INTEGRATOR_2D, 7)
             for label, bulk, grid, _, _ in methods(
                 n_col=8, n_levels=7, with_weno2=False,
                 with_koren_non_equidistant=True,
                 grid=transport_grids.grid_sinusoidal_perturbation)],
    reference=None,
    transport_model='COL2D',
    solver=TWO_DIMENSIONAL_SOLVER,
    grid_key='AXIAL_GRID_FACES',
    two_dimensional=True,
    # The 2D column carries a particle type that is not resolved in space and
    # is therefore not refined, but still states how it is discretized.
    particle=TWO_DIMENSIONAL_PARTICLE,
)


MCT = register_study(
    setting='MCT_transport_1comp_benchmark1',
    file_name=lambda label: 'MCT_transport_1comp_' + label + '_benchmark1',
    model=setting_MCT_transport_2channel,
    entries=methods(n_col=8, n_levels=8, with_weno2=False,
                    with_koren_non_equidistant=True,
                    grid=transport_grids.grid_sinusoidal_perturbation),
    reference=None,
    transport_model='MCT',
)


# The bulk and the particle equations of the general rate model are
# discretized independently, so besides the two pure combinations the two
# mixed ones have to converge as well. Both directions are refined together,
# so a mixed combination converges at the order of its finite volume half.
MIXED_SETTING = 'GRM_dynLin_1comp_mixedDisc_benchmark1'

MIXED_TOLERANCES = {'ABSTOL': 1e-12, 'RELTOL': 1e-10, 'ALGTOL': 1e-10}

MIXED_BULK_SOLVER = {
    'GS_TYPE': 1, 'MAX_KRYLOV': 0, 'MAX_RESTARTS': 10, 'SCHUR_SAFETY': 1.0e-8,
    'USE_ANALYTIC_JACOBIAN': 1,
}

MIXED_WENO = {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3}

MIXED_POLYDEG = 3


def mixed_bulk(method, n_col):

    if method == 'FV':
        return dict(MIXED_BULK_SOLVER, SPATIAL_METHOD='FV', NCOL=n_col,
                    RECONSTRUCTION='WENO', weno=dict(MIXED_WENO))

    return dict(MIXED_BULK_SOLVER, SPATIAL_METHOD='DG',
                USE_COLLOCATION_DG=1, POLYDEG=MIXED_POLYDEG, NELEM=n_col)


def mixed_particle(method, n_cells):

    if method == 'FV':
        return {'SPATIAL_METHOD': 'FV', 'NCELLS': n_cells,
                'FV_BOUNDARY_ORDER': 2, 'DISC_TYPE': 'EQUIDISTANT'}

    return {'SPATIAL_METHOD': 'DG', 'PAR_POLYDEG': MIXED_POLYDEG,
            'PAR_NELEM': n_cells, 'DISC_TYPE': 'EQUIDISTANT'}


def mixed_refine(bulk_method, particle_method):

    return combine(
        dyadic('model/unit_001/discretization/'
               + ('NCOL' if bulk_method == 'FV' else 'NELEM')),
        dyadic('model/unit_001/particle_type_*/discretization/'
               + ('NCELLS' if particle_method == 'FV' else 'PAR_NELEM')),
    )


MIXED = []

for _bulk_method, _particle_method in (
        ('FV', 'FV'), ('DG', 'DG'), ('DG', 'FV'), ('FV', 'DG')):

    MIXED.append(register(Benchmark(
        name=(MIXED_SETTING + '_' + _bulk_method + 'bulk_'
              + _particle_method + 'par'),
        setting_name=MIXED_SETTING,
        model=setting_Col1D_lin_1comp_benchmark1,
        model_kwargs={'particle_type': 'GENERAL_RATE_PARTICLE'},
        baseline={
            'model': {'unit_001': {
                'discretization': mixed_bulk(_bulk_method, 8),
                'particle_type_000': {
                    'discretization': mixed_particle(_particle_method, 1)},
            }},
            'solver': {'time_integrator': dict(MIXED_TOLERANCES)},
        },
        refine=mixed_refine(_bulk_method, _particle_method),
        n_levels=5,
        reference='GRM_dynLin_1comp_benchmark1.h5',
        transport_model='GRM',
        n_comp=1,
    )).name)
