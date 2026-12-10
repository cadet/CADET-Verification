# -*- coding: utf-8 -*-
"""The linear solver performance study, as a study definition.

Measures what each linear solver costs to reach a given accuracy, over the 1D
column chromatography benchmarks. Two studies, one per spatial method:

  linear_solver_dg  The generalized DG unit operations, comparing the Eigen
                    sparse LU against the block elimination of the particle
                    states.

  linear_solver_fv  The FV discretization, comparing the dedicated arrow head
                    FV unit operations against the generalized ones, the
                    latter both with the Eigen sparse LU and with the block
                    elimination.

LINEAR_SOLVER picks the solver of the generalized unit operations. Band stores
and factorizes the Jacobian as a band matrix, eliminating the particle states
into a banded Schur complement where particles are present, and is the default.
Any other value names a global sparse Eigen solver. Both series write the
field, so neither relies on that default and both keep measuring the same thing
if it ever changes, which is why they are written into a baseline that leaves
the field out.

FV_ARROW_HEAD_OPTIMIZATION selects the unit operation itself: left on, an FV
setting is computed by the dedicated arrow head FV unit operations, switched
off it is computed by the generalized ones (ColumnModel1D, or the sparse LRM
without pores for a particle without film transfer).

Note that a build only knows the numerical options that existed when it was
written. Asking an older build for a solver it does not have yields a series
that repeats its default one, since an unknown discretization field is ignored.
Restrict the series when comparing builds across such a change.
"""

from src.benchmark.discretization import override
from src.benchmark.settings import col1d_binding
from src.benchmark.settings import col1d_lin_1comp
from src.benchmark.settings import radcol1d_lin_1comp
from src.benchmark.study import Study, register


SOLVER = 'model/unit_*/discretization/LINEAR_SOLVER'

ARROW_HEAD = 'model/unit_*/discretization/FV_ARROW_HEAD_OPTIMIZATION'


DG_SERIES = {
    'eigenLU': override({SOLVER: 'SparseLU'}, create=True),
    'blockElim': override({SOLVER: 'Band'}, create=True),
}

FV_SERIES = {
    'arrowHeadFV': override({ARROW_HEAD: 1}, create=True),
    'eigenLU': override({ARROW_HEAD: 0, SOLVER: 'SparseLU'}, create=True),
    'blockElim': override({ARROW_HEAD: 0, SOLVER: 'Band'}, create=True),
}


def benchmarks(method):
    """The chromatography benchmarks of one spatial method, axial then radial."""

    def select(small_test=False):
        return (col1d_lin_1comp.registered_names(method)
                + col1d_binding.registered_names(method, small_test=small_test)
                + radcol1d_lin_1comp.registered_names(method))

    return select


DG = register(Study(
    name='linear_solver_dg',
    select=benchmarks('DG'),
    variants=DG_SERIES,
    description='Eigen sparse LU against the block elimination of the '
                'particle states, on the generalized DG unit operations',
))

FV = register(Study(
    name='linear_solver_fv',
    select=benchmarks('FV'),
    variants=FV_SERIES,
    description='The dedicated arrow head FV unit operations against the '
                'generalized ones, with either linear solver',
))
