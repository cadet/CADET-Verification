# -*- coding: utf-8 -*-
"""The radial flow benchmarks of the chromatography study.

Three settings, LRM, LRMP and GRM with linear binding on a radial flow
cylinder, each in a finite volume and a discontinuous Galerkin variant, and
each in a plain and a sensitivity variant. The sensitivity variant adds three
parameter sensitivities and writes its own convergence file, which is why it
is a setting of its own rather than a flag.

USE_COLLOCATION_DG is deliberately left out of the discontinuous Galerkin
baselines: a radial flow cylinder has no collocation operator, and the
simulator rejects the value where it would mean anything.
"""

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark_models import setting_radCol1D_lin_1comp_benchmark1
from src.benchmark_models import setting_radCol1D_LRM_lin_1comp_benchmark1


TOLERANCES = {'ABSTOL': 1e-10, 'RELTOL': 1e-8, 'ALGTOL': 1e-8}

POLYDEG = 3

COLUMN = 'model/unit_001/discretization/'
PARTICLE = 'model/unit_001/particle_type_*/discretization/'

REFERENCE_DIR = 'CADET-Core_reference/chromatography/'

LRM = setting_radCol1D_LRM_lin_1comp_benchmark1
LRMP_AND_GRM = setting_radCol1D_lin_1comp_benchmark1


WENO = {'RECONSTRUCTION': 'WENO',
        'weno': {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3}}

# A model that resolves particles solves a Schur complement; one without them
# gives its iterative solver the settings of the second dictionary instead.
SCHUR_SOLVER = {'GS_TYPE': 1, 'MAX_KRYLOV': 0, 'MAX_RESTARTS': 10,
                'SCHUR_SAFETY': 1.0e-8}

PLAIN_SOLVER = {'GS_TYPE': 0, 'MAX_KRYLOV': 10, 'MAX_RESTARTS': 100,
                'SCHUR_SAFETY': 0.1}


def bulk_fv(n_col, solver):

    return dict(solver, **WENO, SPATIAL_METHOD='FV', NCOL=n_col,
                USE_ANALYTIC_JACOBIAN=1)


def bulk_dg(n_elem, solver=None):

    bulk = {'SPATIAL_METHOD': 'DG', 'POLYDEG': POLYDEG, 'NELEM': n_elem,
            'USE_ANALYTIC_JACOBIAN': 1}

    if solver is not None:
        bulk.update(solver)

    return bulk


def particle_fv(n_cells=1):

    return {'SPATIAL_METHOD': 'FV', 'NCELLS': n_cells,
            'FV_BOUNDARY_ORDER': 2, 'PAR_DISC_TYPE': 'EQUIDISTANT'}


def particle_dg(n_elem=1):

    return {'SPATIAL_METHOD': 'DG', 'PAR_POLYDEG': POLYDEG,
            'PAR_NELEM': n_elem, 'PAR_DISC_TYPE': 'EQUIDISTANT'}


def baseline(bulk, particle=None):

    column = {'discretization': bulk}

    if particle is not None:
        column['particle_type_000'] = {'discretization': particle}

    return {
        'model': {'unit_001': column},
        'solver': {'time_integrator': dict(TOLERANCES)},
    }


def refine(bulk_key, particle_key=None):

    axes = [dyadic(COLUMN + bulk_key)]

    if particle_key is not None:
        axes.append(dyadic(PARTICLE + particle_key))

    return combine(*axes)


# Setting, the particle type it runs, its reference, and the number of levels
# of its finite volume and its discontinuous Galerkin variant.
SETTINGS = [
    ('radLRM_dynLin_1comp', None,
     'radLRM_dynLin_1comp_benchmark1_DG_P3Z256.h5', 11, 7),
    ('radLRMP_dynLin_1comp', 'HOMOGENEOUS_PARTICLE',
     'radLRMP_dynLin_1comp_benchmark1_DG_P3Z128.h5', 7, 5),
    ('radGRM_dynLin_1comp', 'GENERAL_RATE_PARTICLE',
     'radGRM_dynLin_1comp_benchmark1_cDG_P3Z128_DGexInt_parP3parZ16.h5', 5, 4),
]

# The transport model the error is computed for, per particle.
TRANSPORT_MODEL = {
    None: 'LRM',
    'HOMOGENEOUS_PARTICLE': 'LRMP',
    'GENERAL_RATE_PARTICLE': 'GRM',
}

# The coarsest axial resolution of each setting, per method.
COARSEST = {
    'radLRM_dynLin_1comp': {'FV': 8, 'DG': 2},
    'radLRMP_dynLin_1comp': {'FV': 8, 'DG': 2},
    'radGRM_dynLin_1comp': {'FV': 8, 'DG': 8},
}


def _register(setting, particle_type, reference, n_levels, method,
              sensitivities):

    is_fv = method == 'FV'
    has_particle_grid = particle_type == 'GENERAL_RATE_PARTICLE'

    suffix = '_sensbenchmark1' if sensitivities else '_benchmark1'
    setting_name = setting + suffix

    model_kwargs = {'sensitivities': sensitivities}
    if particle_type is not None:
        model_kwargs['particle_type'] = particle_type

    particle = None
    if has_particle_grid:
        particle = particle_fv() if is_fv else particle_dg()

    return register(Benchmark(
        name=setting_name + '_' + method,
        setting_name=setting_name,
        model=LRM if particle_type is None else LRMP_AND_GRM,
        model_kwargs=model_kwargs,
        baseline=baseline(
            bulk_fv(COARSEST[setting][method],
                    SCHUR_SOLVER if particle_type is not None
                    else PLAIN_SOLVER) if is_fv
            else bulk_dg(COARSEST[setting][method],
                         SCHUR_SOLVER if particle_type is not None else None),
            particle),
        refine=refine(
            'NCOL' if is_fv else 'NELEM',
            None if not has_particle_grid
            else ('NCELLS' if is_fv else 'PAR_NELEM')),
        n_levels=n_levels,
        reference=REFERENCE_DIR + reference,
        transport_model=TRANSPORT_MODEL[particle_type],
        n_comp=1,
        include_sens=sensitivities,
        unit_id='001',
    ))


for _sensitivities in (False, True):
    for _method, _levels in (('FV', 3), ('DG', 4)):
        for _setting in SETTINGS:
            _register(_setting[0], _setting[1], _setting[2],
                      _setting[_levels], _method, _sensitivities)


def registered_names(method, sensitivities=False):
    """The three benchmarks of one method, in the established order."""

    suffix = '_sensbenchmark1' if sensitivities else '_benchmark1'

    return [setting + suffix + '_' + method for setting, _, _, _, _ in SETTINGS]
