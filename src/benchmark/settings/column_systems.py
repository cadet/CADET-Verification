# -*- coding: utf-8 -*-
"""The network benchmarks: a cyclic, an acyclic and an SMB system.

A system is refined in every one of its columns at once, which is the first
thing here that a single refined unit does not describe. The refinement names
each column, so the number of them is a property of the benchmark rather than
of the runner, and the unit the error is read at is a separate one: an outlet
the network feeds, which has no discretization of its own.

The settings verify the system implementation published in Frandsen et al.,
'High-Performance C++ and Julia solvers in CADET for weakly and strongly
coupled continuous chromatography problems' (2025b).
"""

from pathlib import Path

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark_models import settings_columnSystems as setting
from src.utility import convergence


COLUMN_COMMON = {
    'SPATIAL_METHOD': 'DG',
    'USE_COLLOCATION_DG': 0,
    'PAR_DISC_TYPE': 'EQUIDISTANT',
    'USE_ANALYTIC_JACOBIAN': 1,
    'RECONSTRUCTION': 'WENO',
    'GS_TYPE': 1,
    'MAX_KRYLOV': 0,
    'MAX_RESTARTS': 10,
    'SCHUR_SAFETY': 1.0e-8,
    'weno': {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3},
}


def baseline(units, polydeg, n_elem, abstol):
    """A complete discretization, the same one in every column of a system."""

    def column():
        return dict(COLUMN_COMMON, POLYDEG=polydeg, NELEM=n_elem,
                    weno=dict(COLUMN_COMMON['weno']))

    return {
        'model': {'unit_' + unit: {'discretization': column()}
                  for unit in units},
        'solver': {'time_integrator': {
            'ABSTOL': abstol, 'RELTOL': abstol * 100, 'ALGTOL': abstol * 100}},
    }


def refine(units):
    """Every column of the system, refined together."""

    return combine(*[dyadic('model/unit_' + unit + '/discretization/NELEM')
                     for unit in units])


def cyclic_reference(data_path):
    """The analytical solution at the outlet the cycle feeds."""

    return convergence.get_solution(
        str(Path(data_path) / 'cyclicSystem1_LRMP_linBnd_1comp.h5'),
        unit='unit_003')


def acyclic_reference(data_path):
    """The analytical solution of the two columns the outlet is fed by.

    The outlet takes equal parts of both, which the reference has to be put
    together from: the analytical solution is stated per column.
    """

    path = str(Path(data_path) / 'acyclicSystem1_LRMP_linBnd_1comp.h5')

    return (0.5 * convergence.get_solution(path, unit='unit_004')
            + 0.5 * convergence.get_solution(path, unit='unit_005'))


CYCLIC_UNITS = ('001', '002')
ACYCLIC_UNITS = ('002', '003', '004', '005')
SMB_UNITS = ('004', '005', '006', '007', '008', '009', '010', '011')


CYCLIC = register(Benchmark(
    name='cyclicSystem1_LRMP_linBnd_1comp',
    model=setting,
    model_kwargs={'system': 'cyclic'},
    baseline=baseline(CYCLIC_UNITS, polydeg=2, n_elem=1, abstol=1e-12),
    refine=refine(CYCLIC_UNITS),
    # Seven levels stay in the asymptotic range: the finest is still four
    # orders above the reference, which CASEMA computed to 167 digits. The
    # cyclic case has no proven error bound though, only estimates.
    n_levels=7,
    n_levels_small=7,
    reference=cyclic_reference,
    transport_model='COLUMN_MODEL_1D',
    n_comp=1,
    unit_id=CYCLIC_UNITS[0],
    solution_unit_id='003',
))


ACYCLIC = register(Benchmark(
    name='acyclicSystem1_LRMP_linBnd_1comp',
    model=setting,
    model_kwargs={'system': 'acyclic'},
    baseline=baseline(ACYCLIC_UNITS, polydeg=3, n_elem=4, abstol=1e-12),
    refine=refine(ACYCLIC_UNITS),
    n_levels=5,
    n_levels_small=5,
    reference=acyclic_reference,
    transport_model='COLUMN_MODEL_1D',
    n_comp=1,
    unit_id=ACYCLIC_UNITS[0],
    solution_unit_id='006',
))


SMB = register(Benchmark(
    name='SMBsystem1_LRM_linBnd_2comp_',
    model=setting,
    model_kwargs={'system': 'smb'},
    baseline=baseline(SMB_UNITS, polydeg=3, n_elem=3, abstol=1e-10),
    refine=refine(SMB_UNITS),
    n_levels=6,
    n_levels_small=3,
    reference=None,
    transport_model='COLUMN_MODEL_1D',
    n_comp=2,
    unit_id=SMB_UNITS[0],
    solution_unit_id='003',
))
