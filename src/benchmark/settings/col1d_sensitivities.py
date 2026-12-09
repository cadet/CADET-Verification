# -*- coding: utf-8 -*-
"""The axial sensitivity benchmarks of the chromatography study.

Eight settings, each in a finite volume and a discontinuous Galerkin variant:
seven on the linear binding and the load-wash-elute models, and one with two
particle types. Each adds three parameter sensitivities to the model its plain
variant runs and compares the sensitivities rather than the solution, which is
why it is a setting of its own.

None of them has a reference, so the finest level is the reference and leaves
the convergence table. The discretizations are those of the plain variants,
which is where the shapes are imported from.
"""

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark.settings import col1d_binding
from src.benchmark.settings import col1d_lin_1comp
from src.benchmark_models import setting_Col1D_lin_1comp_benchmark1
from src.benchmark_models import setting_Col1D_SMA_4comp_LWE_benchmark1
from src.benchmark_models import setting_COL1D_GRMparType2_dynLin_2comp_benchmark1


LINEAR = setting_Col1D_lin_1comp_benchmark1
SMA = setting_Col1D_SMA_4comp_LWE_benchmark1
PARTICLE_TYPES = setting_COL1D_GRMparType2_dynLin_2comp_benchmark1

POLYDEG = 3


def tolerances(abstol):

    return {'ABSTOL': abstol, 'RELTOL': abstol * 100, 'ALGTOL': abstol * 100}


def linear_baseline(method, abstol, n_elem, n_particle):

    baseline = (col1d_lin_1comp.baseline_fv(n_elem, n_particle)
                if method == 'FV'
                else col1d_lin_1comp.baseline_dg(n_elem, n_particle))
    baseline['solver']['time_integrator'] = tolerances(abstol)

    return baseline


def sma_baseline(method, abstol, n_elem, n_particle):

    is_fv = method == 'FV'

    particles = None
    if n_particle is not None:
        particles = [col1d_binding.particle_fv(n_particle) if is_fv
                     else col1d_binding.particle_dg(POLYDEG, n_particle)]

    return col1d_binding.baseline(
        '000', abstol,
        col1d_binding.bulk_fv(n_elem) if is_fv
        else col1d_binding.bulk_dg(POLYDEG, n_elem),
        particles)


def particle_types_baseline(method, abstol, n_elem, n_particle):
    """The two particle type setting states its own linear solver settings."""

    is_fv = method == 'FV'

    bulk = {'SPATIAL_METHOD': 'FV', 'NCOL': n_elem,
            'RECONSTRUCTION': 'WENO',
            'weno': {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3},
            'GS_TYPE': 0, 'MAX_KRYLOV': 10, 'MAX_RESTARTS': 100,
            'SCHUR_SAFETY': 0.1} if is_fv else {
        'SPATIAL_METHOD': 'DG', 'POLYDEG': POLYDEG, 'NELEM': n_elem}

    bulk['USE_ANALYTIC_JACOBIAN'] = True

    def particle():
        if is_fv:
            return {'SPATIAL_METHOD': 'FV', 'NCELLS': n_particle,
                    'FV_BOUNDARY_ORDER': 2, 'PAR_DISC_TYPE': 'EQUIDISTANT'}
        return {'SPATIAL_METHOD': 'DG', 'PAR_POLYDEG': POLYDEG,
                'PAR_NELEM': n_particle, 'PAR_DISC_TYPE': 'EQUIDISTANT'}

    return {
        'model': {'unit_001': {
            'discretization': bulk,
            'particle_type_000': {'discretization': particle()},
            'particle_type_001': {'discretization': particle()},
        }},
        'solver': {'time_integrator': tolerances(abstol)},
    }


def refine(unit, method, has_particle_grid):

    column = 'model/unit_' + unit + '/'
    is_fv = method == 'FV'

    axes = [dyadic(column + 'discretization/' + ('NCOL' if is_fv else 'NELEM'))]

    if has_particle_grid:
        axes.append(dyadic(column + 'particle_type_*/discretization/'
                           + ('NCELLS' if is_fv else 'PAR_NELEM')))

    return combine(*axes)


# Setting name, the transport model the error is computed for, the model it
# belongs to, the study it runs, the unit the column is, the component count,
# the absolute tolerance, and per method the coarsest bulk and particle
# resolution and the number of levels.
SETTINGS = [
    ('LRM_dynLin_1comp_sensbenchmark1', 'LRM', LINEAR, 'LRM_sensbenchmark1',
     '001', 1, 1e-10, {'FV': (8, None, 4), 'DG': (2, None, 4)}),
    ('LRMP_dynLin_1comp_sensbenchmark1', 'LRMP', LINEAR, 'LRMP_sensbenchmark1',
     '001', 1, 1e-10, {'FV': (8, None, 4), 'DG': (2, None, 4)}),
    ('GRM_dynLin_1comp_sensbenchmark1', 'GRM', LINEAR, 'GRM_sensbenchmark1',
     '001', 1, 1e-10, {'FV': (8, 2, 4), 'DG': (4, 1, 4)}),
    ('GRM_dynLin_1comp_sensbenchmark2', 'GRM', LINEAR, 'GRM_sensbenchmark2',
     '001', 1, 1e-10, {'FV': (8, 2, 4), 'DG': (4, 1, 4)}),
    ('LRM_reqSMA_4comp_sensbenchmark1', 'LRM', SMA, 'LRM_sensbenchmark1',
     '000', 4, 1e-10, {'FV': (8, None, 4), 'DG': (4, None, 4)}),
    ('LRMP_reqSMA_4comp_sensbenchmark1', 'LRMP', SMA, 'LRMP_sensbenchmark1',
     '000', 4, 1e-10, {'FV': (8, None, 4), 'DG': (4, None, 4)}),
    ('GRM_reqSMA_4comp_sensbenchmark1', 'GRM', SMA, 'GRM_sensbenchmark1',
     '000', 4, 1e-8, {'FV': (8, 2, 3), 'DG': (4, 1, 3)}),
    ('GRMparType2_dynLin_2comp_sensbenchmark1', 'GRM', PARTICLE_TYPES,
     'sensbenchmark1', '001', 2, 1e-8, {'FV': (4, 2, 4), 'DG': (2, 1, 4)}),
]

BASELINES = {
    LINEAR: linear_baseline,
    SMA: sma_baseline,
    PARTICLE_TYPES: particle_types_baseline,
}


def _register(setting_name, transport_model, model, sensitivity, unit, n_comp,
              abstol, resolutions, method):

    n_elem, n_particle, n_levels = resolutions[method]

    return register(Benchmark(
        name=setting_name + '_' + method,
        setting_name=setting_name,
        model=model,
        model_kwargs={'sensitivity': sensitivity},
        baseline=BASELINES[model](method, abstol, n_elem, n_particle),
        refine=refine(unit, method, n_particle is not None),
        n_levels=n_levels,
        reference=None,
        transport_model=transport_model,
        n_comp=n_comp,
        include_sens=True,
        unit_id=unit,
    ))


for _method in ('FV', 'DG'):
    for _setting in SETTINGS:
        _register(*_setting, _method)


def registered_names(method, with_particle_types=False):
    """The benchmarks of one method, in the established order.

    The two particle type setting is a study of its own, which is why the
    entry point adds it separately.
    """

    settings = SETTINGS[-1:] if with_particle_types else SETTINGS[:-1]

    return [setting[0] + '_' + method for setting in settings]
