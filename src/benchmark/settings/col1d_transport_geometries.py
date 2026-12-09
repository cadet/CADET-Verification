# -*- coding: utf-8 -*-
"""The column geometry transport benchmarks, as benchmark definitions.

Pure transport through one column geometry, refined dyadically, in one
benchmark per spatial method. All methods of a setting share its name and
therefore its convergence json, and share the one reference the setting has,
which is looked up rather than named: an analytical solution where one exists,
a stored CADET solution otherwise, and nothing at all where neither is
available, upon which the finest level serves.

The baselines leave USE_COLLOCATION_DG out. It is not a value this study
sweeps but one the model derives: the collocation operator bakes a constant
coefficient into its operators, so a varying cross section or porosity has to
go to the variable coefficient operator, and the setting decides that from its
geometry rather than from the refinement.
"""

from functools import partial

from src import geometry_references
from src.benchmark.definition import Benchmark
from src.benchmark.discretization import dyadic
from src.benchmark.registry import register
from src.benchmark_models import setting_Col1D_pureTransport_1comp_benchmark1
from src.benchmark_models import setting_Col1D_lin_1comp_benchmark1


TOLERANCES = {'ABSTOL': 1e-15, 'RELTOL': 1e-13, 'ALGTOL': 1e-13}

# Solution time at which the bulk error norms are evaluated. The bulk state is
# written only at these times, so the time index the run passes refers to this
# list.
SOLUTION_TIMES = [5.0]

# The LRMP settings are slower, so their front is still in the column later.
SOLUTION_TIMES_LRMP = [12.0]

# Levels per spatial method: the finer the method, the fewer are affordable.
LEVELS = {0: 12, 1: 11, 2: 10, 3: 9, 4: 8}

LEVELS_LRMP = {0: 13, 1: 13, 2: 12, 3: 11, 4: 10}

DEFAULT_METHODS = [0, 1, 2, 3, 4]

ELEMENTS = setting_Col1D_pureTransport_1comp_benchmark1.ELEMENTS_PER_REFINEMENT

AXIAL_FV = 'model/unit_001/discretization/NCOL'
AXIAL_DG = 'model/unit_001/discretization/NELEM'


# Pure transport settings: setting name, geometry, advection, dispersion,
# spatial methods (None uses FV and the DG degrees one to four), CADET
# reference. The smoothly varying cross section is prescribed at the DG nodes
# and therefore has no FV variant, so it is restricted to the DG degrees, and
# its sine area profile is covered by no closed form, so it names a stored
# CADET reference.
TRANSPORT_SETTINGS = [
    ('radialAdvDPFR_1comp_benchmark1', 'RADIAL_FLOW_CYLINDER_SHELL', True, False, None,
     None),
    ('radialDispDPFR_1comp_benchmark1', 'RADIAL_FLOW_CYLINDER_SHELL', False, True, None,
     None),
    ('radialDPFR_1comp_benchmark1', 'RADIAL_FLOW_CYLINDER_SHELL', True, True, None,
     None),
    ('frustumAdvDPFR_1comp_benchmark1', 'AXIAL_FLOW_FRUSTUM', True, False, None,
     None),
    ('frustumDispDPFR_1comp_benchmark1', 'AXIAL_FLOW_FRUSTUM', False, True, None,
     None),
    ('frustumDPFR_1comp_benchmark1', 'AXIAL_FLOW_FRUSTUM', True, True, None,
     None),
    ('smoothlyVaryingAdvDPFR_1comp_benchmark1', 'SMOOTHLY_VARYING', True, False, [1, 2, 3, 4],
     'smoothlyVaryingAdvDPFR_1comp_benchmark1_DG_P4Z8192.h5'),
    ('smoothlyVaryingDispDPFR_1comp_benchmark1', 'SMOOTHLY_VARYING', False, True, [1, 2, 3, 4],
     'smoothlyVaryingDispDPFR_1comp_benchmark1_DG_P4Z8192.h5'),
    ('smoothlyVaryingDPFR_1comp_benchmark1', 'SMOOTHLY_VARYING', True, True, [1, 2, 3, 4],
     'smoothlyVaryingDPFR_1comp_benchmark1_DG_P4Z8192.h5'),
]

# A packing that varies along the flow path, once through GEOMETRY =
# SMOOTHLY_VARYING and once on the analytic axial flow cylinder, where it is
# passed as nodal values to COL_POROSITY. Both have to converge at the order.
VARYING_POROSITY_SETTINGS = [
    ('varyingPorositySmoothlyVaryingDPFR_1comp_benchmark1', 'SMOOTHLY_VARYING', [4],
     None),
    ('varyingPorosityCylinderDPFR_1comp_benchmark1', 'AXIAL_FLOW_CYLINDER', [4],
     None),
]

# Linear binding LRMP settings: setting name, geometry, CADET reference. No
# analytical solution exists with particles, so these have none to fall back on.
LRMP_SETTINGS = [
    ('radialLRMP_dynLin_1comp_benchmark1', 'RADIAL_FLOW_CYLINDER_SHELL', None),
    ('frustumLRMP_dynLin_1comp_benchmark1', 'AXIAL_FLOW_FRUSTUM', None),
]


def method_tag(method):
    """How a spatial method is written in a benchmark name."""

    return 'FV' if method == 0 else 'DG_P' + str(method)


SCHUR_SOLVER = {
    'GS_TYPE': 1,
    'MAX_KRYLOV': 0,
    'MAX_RESTARTS': 10,
    'SCHUR_SAFETY': 1.0e-8,
}


def baseline(method, n_elem=ELEMENTS, particles=False):
    """A complete discretization of one spatial method.

    The Schur complement settings apply to a model that resolves particles,
    and are what the finite volume operator uses in any case.
    """

    if method == 0:
        bulk = dict(
            SCHUR_SOLVER,
            SPATIAL_METHOD='FV',
            NCOL=n_elem,
            RECONSTRUCTION='WENO',
            weno={'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3},
            USE_ANALYTIC_JACOBIAN=1,
        )
    else:
        bulk = {
            'SPATIAL_METHOD': 'DG',
            # None of these geometries can use the collocation operator, which
            # bakes a constant coefficient into its operators.
            'USE_COLLOCATION_DG': 0,
            'POLYDEG': method,
            'NELEM': n_elem,
            'USE_ANALYTIC_JACOBIAN': 1,
        }

        if particles:
            bulk.update(SCHUR_SOLVER)

    return {
        'model': {'unit_001': {'discretization': bulk}},
        'solver': {'time_integrator': dict(TOLERANCES)},
    }


def refine(method):
    """Dyadic refinement of the axial resolution of one spatial method."""

    return dyadic(AXIAL_FV if method == 0 else AXIAL_DG)


def reference(setting_name, cadet_reference):
    """A resolver for the one reference every method of a setting shares."""

    return partial(geometry_references.resolve_one,
                   setting_name, cadet_reference=cadet_reference)


REGISTERED = []


def registered_names():
    """Every benchmark this module registers, in registration order."""

    return [benchmark.name for benchmark in REGISTERED]


def _register(setting_name, model, methods, levels, cadet_reference,
              transport_model, solution_times=SOLUTION_TIMES,
              n_elem=ELEMENTS, **model_kwargs):

    REGISTERED.extend(register(Benchmark(
        name=setting_name + '_' + method_tag(method),
        setting_name=setting_name,
        model=model,
        model_kwargs=dict(model_kwargs, write_solution_bulk=True,
                          user_solution_times_unit_state=solution_times),
        baseline=baseline(method, n_elem,
                          particles='particle_type' in model_kwargs),
        refine=refine(method),
        n_levels=levels[method],
        reference=reference(setting_name, cadet_reference),
        transport_model=transport_model,
        which='bulk',
        n_comp=1,
    )) for method in methods)


for _name, _geometry, _advection, _dispersion, _methods, _cadet_reference \
        in TRANSPORT_SETTINGS:
    _register(
        _name, setting_Col1D_pureTransport_1comp_benchmark1,
        DEFAULT_METHODS if _methods is None else _methods,
        LEVELS, _cadet_reference, 'DPFR',
        advection=_advection, dispersion=_dispersion,
        column_geometry=_geometry)

for _name, _geometry, _methods, _cadet_reference in VARYING_POROSITY_SETTINGS:
    _register(
        _name, setting_Col1D_pureTransport_1comp_benchmark1,
        _methods, LEVELS, _cadet_reference, 'DPFR',
        advection=True, dispersion=True, column_geometry=_geometry,
        varying_porosity=True)

for _name, _geometry, _cadet_reference in LRMP_SETTINGS:
    _register(
        _name, setting_Col1D_lin_1comp_benchmark1,
        DEFAULT_METHODS, LEVELS_LRMP, _cadet_reference, 'LRMP',
        solution_times=SOLUTION_TIMES_LRMP, n_elem=1,
        particle_type='HOMOGENEOUS_PARTICLE', column_geometry=_geometry)
