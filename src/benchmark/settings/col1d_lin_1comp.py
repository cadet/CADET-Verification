# -*- coding: utf-8 -*-
"""The linear binding 1D column benchmarks, as benchmark definitions.

One model, four particle treatments, each refined dyadically against an
analytical CASEMA reference, in a DG and an FV variant. The baselines state the
whole discretization group, including the values nobody sweeps, so that a
changed default in CADET-Core cannot move a published convergence curve without
anybody noticing.

The two variants of a model share a setting name and therefore a convergence
json, in which each is its own group.
"""

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark_models import setting_Col1D_lin_1comp_benchmark1 as setting


TOLERANCES = {'ABSTOL': 1e-12, 'RELTOL': 1e-10, 'ALGTOL': 1e-10}

POLYDEG = 3

BULK_COMMON = {
    'RECONSTRUCTION': 'WENO',
    'GS_TYPE': 1,
    'MAX_KRYLOV': 0,
    'MAX_RESTARTS': 10,
    'SCHUR_SAFETY': 1.0e-8,
    'USE_ANALYTIC_JACOBIAN': 1,
}

WENO = {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3}


def _bulk(**method):

    return dict(BULK_COMMON, weno=dict(WENO), **method)


def baseline_dg(n_elem, par_n_elem=None):
    """A complete DG discretization, rooted at the configuration's input group."""

    unit = {'discretization': _bulk(SPATIAL_METHOD='DG',
                                    USE_COLLOCATION_DG=1,
                                    POLYDEG=POLYDEG,
                                    NELEM=n_elem)}

    if par_n_elem is not None:
        unit['particle_type_000'] = {'discretization': {
            'SPATIAL_METHOD': 'DG',
            'PAR_POLYDEG': POLYDEG,
            'PAR_DISC_TYPE': 'EQUIDISTANT',
            'PAR_NELEM': par_n_elem,
        }}

    return _rooted(unit)


def baseline_fv(n_col, par_n_cells=None):
    """A complete FV discretization, rooted at the configuration's input group."""

    unit = {'discretization': _bulk(SPATIAL_METHOD='FV', NCOL=n_col)}

    if par_n_cells is not None:
        unit['particle_type_000'] = {'discretization': {
            'SPATIAL_METHOD': 'FV',
            'FV_BOUNDARY_ORDER': 2,
            'PAR_DISC_TYPE': 'EQUIDISTANT',
            'NCELLS': par_n_cells,
        }}

    return _rooted(unit)


def _rooted(unit):

    return {
        'model': {'unit_001': unit},
        'solver': {'time_integrator': dict(TOLERANCES)},
    }


REFINE_BULK = dyadic('model/unit_001/discretization/NELEM')

REFINE_BULK_AND_PARTICLE = combine(
    REFINE_BULK,
    dyadic('model/unit_001/particle_type_*/discretization/PAR_NELEM'),
)

REFINE_BULK_FV = dyadic('model/unit_001/discretization/NCOL')

REFINE_BULK_AND_PARTICLE_FV = combine(
    REFINE_BULK_FV,
    dyadic('model/unit_001/particle_type_*/discretization/NCELLS'),
)


def _register(setting_name, method, transport_model, model_kwargs,
              baseline, refine, n_levels):
    """Registers one numerical method of one setting, under its own name."""

    return register(Benchmark(
        name=setting_name + '_' + method,
        setting_name=setting_name,
        model=setting,
        model_kwargs=model_kwargs,
        baseline=baseline,
        refine=refine,
        n_levels=n_levels,
        reference='CASEMA_reference/' + setting_name + '.h5',
        transport_model=transport_model,
        n_comp=1,
    ))


LRM = _register(
    'LRM_dynLin_1comp_benchmark1', 'DG', 'LRM',
    model_kwargs=dict(spatial_method_bulk=POLYDEG,
                      particle_type='EQUILIBRIUM_PARTICLE'),
    baseline=baseline_dg(n_elem=1), refine=REFINE_BULK, n_levels=8)

LRM_FV = _register(
    'LRM_dynLin_1comp_benchmark1', 'FV', 'LRM',
    model_kwargs=dict(spatial_method_bulk=0,
                      particle_type='EQUILIBRIUM_PARTICLE'),
    baseline=baseline_fv(n_col=8), refine=REFINE_BULK_FV, n_levels=8)

LRMP = _register(
    'LRMP_dynLin_1comp_benchmark1', 'DG', 'LRMP',
    model_kwargs=dict(spatial_method_bulk=POLYDEG,
                      particle_type='HOMOGENEOUS_PARTICLE'),
    baseline=baseline_dg(n_elem=1), refine=REFINE_BULK, n_levels=9)

LRMP_FV = _register(
    'LRMP_dynLin_1comp_benchmark1', 'FV', 'LRMP',
    model_kwargs=dict(spatial_method_bulk=0,
                      particle_type='HOMOGENEOUS_PARTICLE'),
    baseline=baseline_fv(n_col=8), refine=REFINE_BULK_FV, n_levels=8)

GRM = _register(
    'GRM_dynLin_1comp_benchmark1', 'DG', 'GRM',
    model_kwargs=dict(spatial_method_bulk=POLYDEG,
                      spatial_method_particle=POLYDEG,
                      particle_type='GENERAL_RATE_PARTICLE'),
    baseline=baseline_dg(n_elem=8, par_n_elem=1),
    refine=REFINE_BULK_AND_PARTICLE, n_levels=5)

GRM_FV = _register(
    'GRM_dynLin_1comp_benchmark1', 'FV', 'GRM',
    model_kwargs=dict(spatial_method_bulk=0, spatial_method_particle=0,
                      particle_type='GENERAL_RATE_PARTICLE'),
    baseline=baseline_fv(n_col=8, par_n_cells=1),
    refine=REFINE_BULK_AND_PARTICLE_FV, n_levels=8)

GRM_SURFACE_DIFFUSION = _register(
    'GRMsd_dynLin_1comp_benchmark1', 'DG', 'GRM',
    model_kwargs=dict(spatial_method_bulk=POLYDEG,
                      spatial_method_particle=POLYDEG,
                      particle_type='GENERAL_RATE_PARTICLE',
                      surface_diffusion=5E-11),
    baseline=baseline_dg(n_elem=8, par_n_elem=1),
    refine=REFINE_BULK_AND_PARTICLE, n_levels=5)

GRM_SURFACE_DIFFUSION_FV = _register(
    'GRMsd_dynLin_1comp_benchmark1', 'FV', 'GRM',
    model_kwargs=dict(spatial_method_bulk=0, spatial_method_particle=0,
                      particle_type='GENERAL_RATE_PARTICLE',
                      surface_diffusion=5E-11),
    baseline=baseline_fv(n_col=8, par_n_cells=1),
    refine=REFINE_BULK_AND_PARTICLE_FV, n_levels=8)
