# -*- coding: utf-8 -*-
"""The linear binding 1D column benchmarks, as benchmark definitions.

One model, four particle treatments, each refined dyadically against an
analytical CASEMA reference. The baselines state the whole discretization
group, including the values nobody sweeps, so that a changed default in
CADET-Core cannot move a published convergence curve without anybody noticing.
"""

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark_models import setting_Col1D_lin_1comp_benchmark1 as setting


TOLERANCES = {'ABSTOL': 1e-12, 'RELTOL': 1e-10, 'ALGTOL': 1e-10}

BULK_DG = {
    'SPATIAL_METHOD': 'DG',
    'USE_COLLOCATION_DG': 1,
    'POLYDEG': 3,
    'RECONSTRUCTION': 'WENO',
    'weno': {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3},
    'GS_TYPE': 1,
    'MAX_KRYLOV': 0,
    'MAX_RESTARTS': 10,
    'SCHUR_SAFETY': 1.0e-8,
    'USE_ANALYTIC_JACOBIAN': 1,
}

PARTICLE_DG = {
    'SPATIAL_METHOD': 'DG',
    'PAR_POLYDEG': 3,
    'PAR_DISC_TYPE': 'EQUIDISTANT',
}


def baseline(n_elem, par_n_elem=None):
    """A complete discretization, rooted at the configuration's input group."""

    unit = {'discretization': dict(BULK_DG, NELEM=n_elem)}

    if par_n_elem is not None:
        unit['particle_type_000'] = {
            'discretization': dict(PARTICLE_DG, PAR_NELEM=par_n_elem)}

    return {
        'model': {'unit_001': unit},
        'solver': {'time_integrator': dict(TOLERANCES)},
    }


REFINE_BULK = dyadic('model/unit_001/discretization/NELEM')

REFINE_BULK_AND_PARTICLE = combine(
    REFINE_BULK,
    dyadic('model/unit_001/particle_type_*/discretization/PAR_NELEM'),
)


LRM = register(Benchmark(
    name='LRM_dynLin_1comp_benchmark1_DG',
    setting_name='LRM_dynLin_1comp_benchmark1',
    model=setting,
    model_kwargs=dict(spatial_method_bulk=3,
                      particle_type='EQUILIBRIUM_PARTICLE'),
    baseline=baseline(n_elem=1),
    refine=REFINE_BULK,
    n_levels=8,
    reference='CASEMA_reference/LRM_dynLin_1comp_benchmark1.h5',
    transport_model='LRM',
    n_comp=1,
))

LRMP = register(Benchmark(
    name='LRMP_dynLin_1comp_benchmark1_DG',
    setting_name='LRMP_dynLin_1comp_benchmark1',
    model=setting,
    model_kwargs=dict(spatial_method_bulk=3,
                      particle_type='HOMOGENEOUS_PARTICLE'),
    baseline=baseline(n_elem=1),
    refine=REFINE_BULK,
    n_levels=9,
    reference='CASEMA_reference/LRMP_dynLin_1comp_benchmark1.h5',
    transport_model='LRMP',
    n_comp=1,
))

GRM = register(Benchmark(
    name='GRM_dynLin_1comp_benchmark1_DG',
    setting_name='GRM_dynLin_1comp_benchmark1',
    model=setting,
    model_kwargs=dict(spatial_method_bulk=3, spatial_method_particle=3,
                      particle_type='GENERAL_RATE_PARTICLE'),
    baseline=baseline(n_elem=8, par_n_elem=1),
    refine=REFINE_BULK_AND_PARTICLE,
    n_levels=5,
    reference='CASEMA_reference/GRM_dynLin_1comp_benchmark1.h5',
    transport_model='GRM',
    n_comp=1,
))

GRM_SURFACE_DIFFUSION = register(Benchmark(
    name='GRMsd_dynLin_1comp_benchmark1_DG',
    setting_name='GRMsd_dynLin_1comp_benchmark1',
    model=setting,
    model_kwargs=dict(spatial_method_bulk=3, spatial_method_particle=3,
                      particle_type='GENERAL_RATE_PARTICLE',
                      surface_diffusion=5E-11),
    baseline=baseline(n_elem=8, par_n_elem=1),
    refine=REFINE_BULK_AND_PARTICLE,
    n_levels=5,
    reference='CASEMA_reference/GRMsd_dynLin_1comp_benchmark1.h5',
    transport_model='GRM',
    n_comp=1,
))
