# -*- coding: utf-8 -*-
"""The rapid equilibrium performance study, as a study definition.

Measures what rapid equilibrium binding costs against dynamic binding, over
the column models and the isotherms that distinguish them, with the kinetics
driven fast enough that the two solve the same problem.

IS_KINETIC picks the treatment of every binding of a setting. Set, the bound
states follow an ordinary differential equation of their own; cleared, they
are in equilibrium with the liquid phase at every instant, which states them
algebraically and makes the system a differential algebraic one of the same
size. Comparing the two is only a comparison where the kinetics are fast: a
binding that relaxes slowly against the residence time is a different model
from its equilibrium, and the compute times of two different models say
nothing about either. This study therefore drives the rates to where the two
agree and measures there, which is the one place the question has an answer.

How fast that is depends on the isotherm, not on the column model, because it
is the isotherm that names the rates. Scaling every setting by one factor
would leave each of them somewhere different, so each isotherm is scaled to a
common effective desorption rate of TARGET_RATE instead:

- a linear binding declares a desorption of 0.1/s and is scaled by 1e12;
- a Langmuir binding declares 1/s and is scaled by 1e11;
- steric mass action declares 1000/s, but its desorption term carries the
  salt concentration to the characteristic charge, which over this setting's
  50 to 100 mM gradient and its exponents of 3.7 to 5.29 is already a factor
  1e6 to 1e9 on top. Its stated rates are the target, so it is not scaled.

The association and the dissociation rate are scaled together, which leaves
their ratio, and so the isotherm and the equilibrium solution, untouched.
Rapid equilibrium reads nothing but that ratio, so what the two series solve
is the same problem and the figures are a comparison of cost at equal
accuracy rather than of two models.

Both series are measured against the finest level of the rapid equilibrium
series, see reference_series below. Read a figure horizontally: the two
series lie on top of each other in error, and the gap between them along the
compute time axis is what the treatment costs. A level at which the two
errors part company is one where the rates were not fast enough after all,
and is not evidence about cost.

Nothing numerical differs between the series: the same spatial
discretizations, the same refinement and the same time integration
tolerances. Both series write the treatment and the rates, so neither relies
on what a setting happens to declare and both keep measuring the same thing
if one of them is ever changed. They are stated on the built configuration,
since a rate is scaled from the value the model declares and a discretization
carries no such value, see src.benchmark.discretization.on_configuration.
"""

from src.benchmark.discretization import chain, on_configuration, override, scale
from src.benchmark.study import Study, register


ADSORPTION = 'model/unit_*/particle_type_*/adsorption/'

KINETIC = ADSORPTION + 'IS_KINETIC'

# The effective desorption rate every isotherm is driven to, far enough above
# the residence time of these settings that the bound states follow the liquid
# phase within the time integration tolerance.
TARGET_RATE = 1e11

# Per isotherm, by the prefix its rates are named with, since that prefix is
# what identifies the binding model in the configuration.
FACTORS = {'LIN': 1e12, 'MCL': 1e11, 'SMA': 1e0}


def _rate_paths(factors):
    """The association and dissociation rate of each isotherm, by factor."""

    return {ADSORPTION + prefix + rate: factor
            for prefix, factor in factors.items()
            for rate in ('_KA', '_KD')}


def fast(factors=None):
    """Dynamic binding at rates scaled to TARGET_RATE, per isotherm."""

    return on_configuration(
        chain(override({KINETIC: 1}, create=True),
              scale(_rate_paths(FACTORS if factors is None else factors))))


SERIES = {
    'reqBnd': on_configuration(override({KINETIC: 0}, create=True)),
    'dynBnd': fast(),
}


# One benchmark per column model, and the three isotherms spread over them so
# that each is measured somewhere. The general rate model appears twice: with
# surface diffusion the bound states are transported rather than local, which
# is the one setting here whose two treatments do not cost the same, and the
# plain model beside it is what identifies surface diffusion as the reason.
BENCHMARKS = [
    'LRM_dynLin_1comp_benchmark1_DG',
    'LRM_langmuir_2comp_benchmark1_DG',
    'LRM_reqSMA_4comp_benchmark1_DG',
    'LRMP_dynLin_1comp_benchmark1_DG',
    'GRM_dynLin_1comp_benchmark1_DG',
    'GRMsd_dynLin_1comp_benchmark1_DG',
]


def benchmarks(small_test=False):
    """The settings the two binding treatments are compared on."""

    return list(BENCHMARKS)


STUDY = register(Study(
    name='rapid_equilibrium',
    select=benchmarks,
    variants=SERIES,
    # A stored reference solves one model at one set of rates, and the series
    # write their own, so neither would be measured against a solution of what
    # it solves.
    use_reference=False,
    # Both series solve the same problem here, so one of them can serve as the
    # reference for both and the other needs no level of its own for it.
    reference_series='reqBnd',
    description='rapid equilibrium binding against dynamic binding at rates '
                'fast enough that the two solve the same problem',
))
