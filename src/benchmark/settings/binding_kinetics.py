# -*- coding: utf-8 -*-
"""The binding kinetics performance study, as a study definition.

Measures what a binding treatment costs to reach a given accuracy, over the 1D
column chromatography benchmarks, in rapid equilibrium and in dynamic binding
at a sweep of rates.

IS_KINETIC picks the treatment of every binding of a setting. Set, the bound
states follow an ordinary differential equation of their own; cleared, they are
in equilibrium with the liquid phase at every instant, which states them
algebraically and makes the system a differential algebraic one of the same
size. What that trades is a stiff system against a harder one, and the trade
only exists where the kinetics are fast: a binding that relaxes slowly against
the residence time is simply a different model from its equilibrium, and the
two are then not two ways of solving one problem but two problems.

Which is why the rate is swept rather than taken as declared. A setting's rates
are what its case study calls for, from an SMA desorption of 1000/s, fast
enough that its kinetic form already is its equilibrium, down to a linear
binding of 0.1/s, slow enough that the two have little to do with each other.
One factor therefore says nothing about all of them, and the sweep brackets the
rate at which each setting's two treatments meet instead of guessing it: the
association and the dissociation rate are scaled together, which leaves their
ratio, and so the isotherm and the equilibrium solution, untouched. Rapid
equilibrium reads nothing but that ratio, so it is one series for the whole
sweep rather than one per factor.

The series are measured against the finest level of the rapid equilibrium
series, see reference_series below. Read down a figure, each dynamic series
falls until it reaches how far its rates are from equilibrium and then flattens
out; the factor whose curve still tracks the rapid equilibrium one at the
finest grid is the one at which the two solve the same problem, and only from
there is the compute time of the two a comparison rather than a coincidence.

Nothing numerical differs between the series: the same spatial
discretizations, the same refinement and the same time integration tolerances.
Every series writes both the treatment and the rates, so neither relies on what
a setting happens to declare and both keep measuring the same thing if one of
them is ever changed. They are stated on the built configuration, since a rate
is scaled from the value the model declares and a discretization carries no
such value, see src.benchmark.discretization.on_configuration.

Both spatial methods are one study, since both compare the same series. The
methods of a setting are separate benchmarks and so separate jobs, which a
study does not decide; the benchmark selection of a run does.
"""

from src.benchmark.discretization import chain, on_configuration, override, scale
from src.benchmark.settings import col1d_binding
from src.benchmark.settings import col1d_lin_1comp
from src.benchmark.settings import radcol1d_lin_1comp
from src.benchmark.study import Study, register


ADSORPTION = 'model/unit_*/particle_type_*/adsorption/'

KINETIC = ADSORPTION + 'IS_KINETIC'

# Every binding model of these settings names its rates this way, and a
# particle type that binds nothing has no adsorption group for either path to
# reach, which is how a setting of several types keeps the one type that does
# not bind.
RATES = [ADSORPTION + '*_KA', ADSORPTION + '*_KD']


# Two decades apart and four of them, which brackets every setting of the study
# from well inside its kinetic regime to well inside its equilibrium one: the
# slowest binding here is two decades under the residence time and the fastest
# four decades over it. A run that has found where a setting's curves meet
# narrows this; a sweep that starts out narrow finds nothing to narrow.
FACTORS = {'1e2': 1e2, '1e4': 1e4, '1e6': 1e6, '1e8': 1e8, '1e10': 1e10}


def dynamic(factor):
    """Dynamic binding at @p factor times the rates the setting declares."""

    return on_configuration(
        chain(override({KINETIC: 1}, create=True),
              scale({path: factor for path in RATES})))


SERIES = dict(
    {'reqBnd': on_configuration(override({KINETIC: 0}, create=True))},
    **{'dynBnd' + name: dynamic(factor) for name, factor in FACTORS.items()}
)


METHODS = ['DG', 'FV']


# Two settings a sweep of binding rates cannot say anything with, left out
# rather than published as figures that look like a result.
#
# The radial lumped rate model is injected at a constant inlet and recorded
# over a window its breakthrough fills, so its outlet is the plateau for most
# of the run. Scaling the rates together holds the equilibrium constant, the
# plateau with it, and every series of that benchmark converges to the same
# solution to machine precision by its fifth level, kinetic or not.
#
# The several particle type setting integrates at an absolute tolerance of
# 1e-6, which is above what its dynamic series reach: their error settles at
# the time integration error rather than at how far their rates are from
# equilibrium, which is the one quantity the study is reporting. Tightening it
# is a change to a published convergence benchmark and not this study's to
# make.
EXCLUDED = ['radLRM_dynLin_1comp_benchmark1',
            'GRM_4parTypeLin_4comp_benchmark1',
            'GRM_2parTypeLin_4comp_benchmark1']


def benchmarks(small_test=False):
    """The chromatography benchmarks a rate sweep can be read on, per method."""

    names = []

    for method in METHODS:
        names += (col1d_lin_1comp.registered_names(method)
                  + col1d_binding.registered_names(method, small_test=small_test)
                  + radcol1d_lin_1comp.registered_names(method))

    return [name for name in names
            if not any(name.startswith(excluded) for excluded in EXCLUDED)]


STUDY = register(Study(
    name='binding_kinetics',
    select=benchmarks,
    variants=SERIES,
    # A stored reference solves one model at one set of rates, so every series
    # but the one it was made for would report the distance to that model
    # rather than its own discretization error.
    use_reference=False,
    # Which is what the sweep wants of the others, measured against the model
    # they are approaching rather than against the one each of them solves:
    # a series measured against itself converges beautifully to a solution the
    # study is not asking about.
    reference_series='reqBnd',
    description='rapid equilibrium binding against dynamic binding over a '
                'sweep of rates, on the chromatography benchmarks',
))
