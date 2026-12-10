# -*- coding: utf-8 -*-
"""The axial chromatography benchmarks beyond linear binding.

Five settings, each in a finite volume and a discontinuous Galerkin variant:
the steric mass action load-wash-elute case study of Breuer et al. (2023) in
its three particle flavours, a setting with several particle types, and a
Langmuir case study. The linear binding settings of the same study are in
col1d_lin_1comp.

Only the Langmuir setting has a reference; the others take their finest level
as the reference, which is why their level counts are the ones the study has
always used rather than one more.
"""

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark_models import setting_Col1D_langLRM_2comp_benchmark1
from src.benchmark_models import setting_Col1D_SMA_4comp_LWE_benchmark1
from src.benchmark_models import setting_Col1D_XparTypeGR_lin_1comp_benchmark1


WENO = {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3}

BULK_COMMON = {'USE_ANALYTIC_JACOBIAN': 1}

# The linear solver settings belong to the finite volume operator alone.
FV_SOLVER = {
    'GS_TYPE': 1,
    'MAX_KRYLOV': 0,
    'MAX_RESTARTS': 10,
    'SCHUR_SAFETY': 1.0e-8,
}


def tolerances(abstol):
    """The three solver tolerances the study derives from one.

    The relative and the algebraic tolerance have always followed the absolute
    one at a hundred times its value, which is why they are not free here
    either.
    """

    return {'ABSTOL': abstol, 'RELTOL': abstol * 100, 'ALGTOL': abstol * 100}


def bulk_dg(polydeg, n_elem, collocation=1):

    return dict(BULK_COMMON, SPATIAL_METHOD='DG', USE_COLLOCATION_DG=collocation,
                POLYDEG=polydeg, NELEM=n_elem)


def bulk_fv(n_col):

    return dict(BULK_COMMON, **FV_SOLVER, SPATIAL_METHOD='FV', NCOL=n_col,
                RECONSTRUCTION='WENO', weno=dict(WENO))


def particle_dg(polydeg, n_elem=1):

    return {'SPATIAL_METHOD': 'DG', 'PAR_POLYDEG': polydeg,
            'PAR_NELEM': n_elem, 'PAR_DISC_TYPE': 'EQUIDISTANT'}


def particle_fv(n_cells=1):

    return {'SPATIAL_METHOD': 'FV', 'NCELLS': n_cells,
            'FV_BOUNDARY_ORDER': 2, 'PAR_DISC_TYPE': 'EQUIDISTANT'}


def baseline(unit, abstol, bulk, particles=None):
    """A complete discretization, rooted at the configuration's input group."""

    column = {'discretization': bulk}

    for particle_type, discretization in enumerate(particles or []):
        column['particle_type_' + str(particle_type).zfill(3)] = {
            'discretization': discretization}

    return {
        'model': {'unit_' + unit: column},
        'solver': {'time_integrator': tolerances(abstol)},
    }


def refine(unit, bulk_key, particle_key=None):
    """Halve the mesh width of every direction that is refined."""

    column = 'model/unit_' + unit + '/'
    axes = [dyadic(column + 'discretization/' + bulk_key)]

    if particle_key is not None:
        axes.append(dyadic(column + 'particle_type_*/discretization/'
                           + particle_key))

    return combine(*axes)


# Setting name, the model, the unit the column is, the keyword arguments that
# make the setting what it is, and the absolute tolerance it runs at.
SMA = setting_Col1D_SMA_4comp_LWE_benchmark1
PARTICLE_TYPES = setting_Col1D_XparTypeGR_lin_1comp_benchmark1
LANGMUIR = setting_Col1D_langLRM_2comp_benchmark1

PARTICLE_TYPE_KWARGS = {
    2: {
        'par_type_volfrac': [0.5, 0.5],
        'par_radius': [45E-6, 75E-6],
        'par_porosity': [0.75, 0.7],
        'nbound': [1, 1],
        'init_cp': [0.0, 0.0],
        'init_cs': [0.0, 0.0],
        'film_diffusion': [6.9E-6, 6E-6],
        'pore_diffusion': [5E-11, 3E-11],
        'surface_diffusion': [5E-11, 0.0],
        'adsorption_model': ['LINEAR', 'LINEAR'],
        'is_kinetic': [0, 1],
        'lin_ka': [35.5, 4.5],
        'lin_kd': [1.0, 0.15],
    },
    4: {
        'par_type_volfrac': [0.3, 0.35, 0.15, 0.2],
        'par_radius': [45E-6, 75E-6, 25E-6, 60E-6],
        'par_porosity': [0.75, 0.7, 0.8, 0.65],
        'nbound': [1, 1, 0, 1],
        'init_cp': [0.0, 0.0, 0.0, 0.0],
        'init_cs': [0.0, 0.0, 0.0, 0.0],
        'film_diffusion': [6.9E-6, 6E-6, 6.5E-6, 6.7E-6],
        'pore_diffusion': [6.07E-11, 5E-11, 3E-11, 4E-11],
        'surface_diffusion': [1E-11, 5E-11, 0.0, 0.0],
        'adsorption_model': ['LINEAR', 'LINEAR', 'NONE', 'LINEAR'],
        'is_kinetic': [0, 1, 0, 0],
        'lin_ka': [35.5, 4.5, 0, 0.25],
        'lin_kd': [1.0, 0.15, 0, 1.0],
    },
}

LANGMUIR_REFERENCE = ('CADET-Core_reference/chromatography/'
                      'LRM_lang_2comp_benchmark1.h5')


def particle_type_kwargs(n_particle_types):

    return dict(PARTICLE_TYPE_KWARGS[n_particle_types],
                par_method=0, npartype=n_particle_types)


def _register(name, setting_name, transport_model, model, unit, model_kwargs,
              baseline_, refine_, n_levels, n_comp, reference=None,
              n_bound=None):

    return register(Benchmark(
        name=name,
        setting_name=setting_name,
        model=model,
        model_kwargs=model_kwargs,
        baseline=baseline_,
        refine=refine_,
        n_levels=n_levels,
        reference=reference,
        transport_model=transport_model,
        n_comp=n_comp,
        n_bound=n_bound,
        unit_id=unit,
    ))


def _register_sma(method):
    """The load-wash-elute study in its three particle flavours."""

    is_fv = method == 0
    tag = 'FV' if is_fv else 'DG'

    bulk = (bulk_fv(8) if is_fv else bulk_dg(method, 4))
    particle = (particle_fv() if is_fv else particle_dg(method))

    for setting_name, transport_model, particle_type in (
            ('LRM_reqSMA_4comp_benchmark1', 'LRM', 'EQUILIBRIUM_PARTICLE'),
            ('LRMP_reqSMA_4comp_benchmark1', 'LRMP', 'HOMOGENEOUS_PARTICLE')):
        _register(
            name=setting_name + '_' + tag,
            setting_name=setting_name,
            transport_model=transport_model,
            model=SMA,
            unit='000',
            model_kwargs={'particle_type': particle_type},
            baseline_=baseline('000', 1e-10, dict(bulk)),
            refine_=refine('000', 'NCOL' if is_fv else 'NELEM'),
            n_levels=8 if is_fv else 7,
            n_comp=4,
        )

    _register(
        name='GRM_reqSMA_4comp_benchmark1_' + tag,
        setting_name='GRM_reqSMA_4comp_benchmark1',
        transport_model='GRM',
        model=SMA,
        unit='000',
        model_kwargs={'particle_type': 'GENERAL_RATE_PARTICLE'},
        baseline_=baseline('000', 1e-8, dict(bulk), [dict(particle)]),
        refine_=refine('000', 'NCOL' if is_fv else 'NELEM',
                       'NCELLS' if is_fv else 'PAR_NELEM'),
        n_levels=8 if is_fv else 7,
        n_comp=4,
    )


def _register_particle_types(method, n_particle_types):
    """The several particle type study, which runs with two types or four.

    Both are the same setting of the study, hence the same convergence file;
    which of the two runs is decided by the size of the run.
    """

    is_fv = method == 0

    _register(
        name=('GRM_' + str(n_particle_types) + 'parTypeLin_4comp_benchmark1_'
              + ('FV' if is_fv else 'DG')),
        setting_name='GRM_4parTypeLin_4comp_benchmark1',
        transport_model='GRM',
        model=PARTICLE_TYPES,
        unit='001',
        model_kwargs=particle_type_kwargs(n_particle_types),
        baseline_=baseline(
            '001', 1e-6,
            bulk_fv(8) if is_fv else bulk_dg(method, 2),
            [particle_fv() if is_fv else particle_dg(method)
             for _ in range(n_particle_types)]),
        refine_=refine('001', 'NCOL' if is_fv else 'NELEM',
                       'NCELLS' if is_fv else 'PAR_NELEM'),
        n_levels=4,
        n_comp=4,
    )


def _register_langmuir(method, abstol, n_elem, n_levels):

    is_fv = method == 0

    _register(
        name='LRM_langmuir_2comp_benchmark1_' + ('FV' if is_fv else 'DG'),
        setting_name='LRM_langmuir_2comp_benchmark1',
        transport_model='LRM',
        model=LANGMUIR,
        unit='001',
        model_kwargs={},
        baseline_=baseline(
            '001', abstol,
            bulk_fv(n_elem) if is_fv
            else bulk_dg(method, n_elem, collocation=0)),
        refine_=refine('001', 'NCOL' if is_fv else 'NELEM'),
        n_levels=n_levels,
        n_comp=2,
        reference=LANGMUIR_REFERENCE,
    )


for _method in (0, 3):
    _register_sma(_method)

for _method, _n_particle_types in ((0, 2), (0, 4), (2, 2), (2, 4)):
    _register_particle_types(_method, _n_particle_types)

_register_langmuir(0, 1e-8, 32, 10)
_register_langmuir(3, 1e-10, 8, 8)


FV_BENCHMARKS = [
    'LRM_reqSMA_4comp_benchmark1_FV',
    'LRMP_reqSMA_4comp_benchmark1_FV',
    'GRM_reqSMA_4comp_benchmark1_FV',
    'GRM_4parTypeLin_4comp_benchmark1_FV',
    'LRM_langmuir_2comp_benchmark1_FV',
]

DG_BENCHMARKS = [
    'LRM_reqSMA_4comp_benchmark1_DG',
    'LRMP_reqSMA_4comp_benchmark1_DG',
    'GRM_reqSMA_4comp_benchmark1_DG',
    'GRM_4parTypeLin_4comp_benchmark1_DG',
    'LRM_langmuir_2comp_benchmark1_DG',
]


def registered_names(method, small_test=False):
    """The five benchmarks of one method, in the established order.

    The several particle type setting runs with two types in a reduced run and
    with four otherwise, which are two benchmarks of the one setting.
    """

    names = list(FV_BENCHMARKS if method == 'FV' else DG_BENCHMARKS)

    if small_test:
        names[3] = names[3].replace('_4parType', '_2parType')

    return names
