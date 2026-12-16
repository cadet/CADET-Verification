# -*- coding: utf-8 -*-
"""The binding kinetics performance study, as a study definition.

Measures what each binding treatment costs to reach a given accuracy, over the
1D column chromatography benchmarks, in rapid equilibrium and in dynamic
binding.

IS_KINETIC picks the treatment of every binding of a setting. Set, the bound
states follow an ordinary differential equation of their own and the system
grows by them; cleared, they are in equilibrium with the liquid phase at every
instant, which states them algebraically and makes the system a differential
algebraic one of the same size. What that trades is a larger system against a
harder one, which is why it is a question of cost rather than of accuracy, and
why nothing numerical differs between the two series: the same spatial
discretizations, the same refinement and the same time integration tolerances.

Both series write the field, so neither relies on what a setting happens to
declare and both keep measuring the same thing if one of them is ever changed.
The field is written into a group the baseline does not state, since the
binding is part of the model rather than of its discretization, hence
create_groups, see src.benchmark.discretization.set_in.

The series are compared against their own finest level rather than against the
reference solutions the benchmarks name, see use_reference below.

Both spatial methods are one study, since both compare the same two series.
The methods of a setting are separate benchmarks and so separate jobs, which a
study does not decide; the benchmark selection of a run does.
"""

from src.benchmark.discretization import override
from src.benchmark.settings import col1d_binding
from src.benchmark.settings import col1d_lin_1comp
from src.benchmark.settings import radcol1d_lin_1comp
from src.benchmark.study import Study, register


# Every setting of this study has the one particle type, whose binding the
# unit it belongs to is reached through; the baselines state one column unit.
KINETIC = 'model/unit_*/particle_type_000/adsorption/IS_KINETIC'


SERIES = {
    'reqBnd': override({KINETIC: 0}, create_groups=True),
    'dynBnd': override({KINETIC: 1}, create_groups=True),
}


METHODS = ['DG', 'FV']


# The several particle type setting is deliberately left out, under either of
# the names it runs under. Its point is a mix of treatments, one bound state
# kinetic and the others in equilibrium, with one type that has no binding at
# all, so a study that puts every type on the same treatment no longer runs
# that setting.
EXCLUDED = 'parTypeLin'


def benchmarks(small_test=False):
    """The chromatography benchmarks, per method, axial then radial."""

    names = []

    for method in METHODS:
        names += (col1d_lin_1comp.registered_names(method)
                  + col1d_binding.registered_names(method, small_test=small_test)
                  + radcol1d_lin_1comp.registered_names(method))

    return [name for name in names if EXCLUDED not in name]


STUDY = register(Study(
    name='binding_kinetics',
    select=benchmarks,
    variants=SERIES,
    # A stored reference is a solution of one binding treatment, so the other
    # series measured against it would report the difference between the two
    # treatments rather than its own discretization error. Each series takes
    # its own finest level instead, which costs that level and leaves what the
    # study is about: the error of a treatment against what it converges to.
    use_reference=False,
    description='rapid equilibrium binding against dynamic binding, over the '
                'chromatography benchmarks',
))
