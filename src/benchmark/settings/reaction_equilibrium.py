# -*- coding: utf-8 -*-
"""The rapid equilibrium reaction performance study, as a study definition.

Measures what fast reactions cost to reach a given accuracy, in rapid
equilibrium and as kinetic reactions of increasing rate, over stirred tanks in
which slow reactions move the equilibrium, see
src/benchmark_models/setting_CSTR_fast_slow_reactions.py.

A tank has no grid. What is refined is the tolerance of the time integration,
by a factor of ten per level.

Rapid equilibrium makes the reference, so that the error of a kinetic series is
its time integration error plus the distance between the two models. The former
falls with the tolerance, the latter with the rate: every kinetic series stops
at an error of its own, and the figures show what a rate that is fast enough
for a given error costs.

Only rates that bring the system into equilibrium at the beginning are
compared. The model states the slowest ones: the kinetic solution stays within
MAX_DISTANCE of the one in rapid equilibrium from the first returned time on.
The series multiply them. Where the time integration of a series fails at the
tightest tolerances, as it does for the fastest one of the buffer, these levels
are skipped.
"""

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import update_in
from src.benchmark.registry import register
from src.benchmark.study import Study
from src.benchmark.study import register as register_study
from src.benchmark_models import setting_CSTR_fast_slow_reactions as setting


UNIT = '000'

FAST = 'model/unit_000/liquid_reaction_000/'

TIME_INTEGRATOR = 'solver/time_integrator/'

# Largest distance in mol / m^3 between the solutions of the slowest kinetic
# series and of rapid equilibrium
MAX_DISTANCE = 1e-5

COARSEST_ABSTOL = 1e-4


def baseline(system):
    """The tolerances and the fast reactions, which is what the series vary."""

    fast = setting.get_model(system).input.model.unit_000.liquid_reaction_000

    return {
        'model': {'unit_' + UNIT: {'liquid_reaction_000': {
            'IS_KINETIC': 1,
            'MAL_KFWD': fast.mal_kfwd,
            'MAL_KBWD': fast.mal_kbwd}}},
        'solver': {'time_integrator': {
            'ABSTOL': COARSEST_ABSTOL, 'RELTOL': COARSEST_ABSTOL * 100,
            'ALGTOL': COARSEST_ABSTOL * 100}},
    }


def refine_tolerances(baseline, level):
    """Tightens all tolerances by a factor of ten per level."""

    resolved = baseline

    for tolerance in ('ABSTOL', 'RELTOL', 'ALGTOL'):
        resolved = update_in(resolved, TIME_INTEGRATOR + tolerance,
                             lambda value: value / 10**level)

    return resolved


def rapid_equilibrium(discretization):
    """Puts the fast reactions into rapid equilibrium."""

    return update_in(discretization, FAST + 'IS_KINETIC', lambda _: 0)


def kinetic(factor):
    """Multiplies the rates of the fast reactions, not their equilibrium."""

    def variant(discretization):

        resolved = update_in(discretization, FAST + 'IS_KINETIC', lambda _: 1)

        for rate in ('MAL_KFWD', 'MAL_KBWD'):
            resolved = update_in(resolved, FAST + rate,
                                 lambda values: [factor * k for k in values])

        return resolved

    return variant


SERIES = {
    'reqReac': rapid_equilibrium,
    'dynReac1': kinetic(1.0),
    'dynReac1e1': kinetic(1e1),
    'dynReac1e2': kinetic(1e2),
}


BENCHMARKS = {
    system: register(Benchmark(
        name='CSTR_' + system + '_fastSlowReac_benchmark1',
        model=setting,
        model_kwargs={'system': system},
        baseline=baseline(system),
        refine=refine_tolerances,
        n_levels=9,
        n_levels_small=4,
        reference=None,
        transport_model='CSTR',
        n_comp=len(setting.SYSTEMS[system]().components),
        n_bound=0,
        unit_id=UNIT,
        skip_failed=True,
    ))
    for system in setting.SYSTEMS
}


def registered_names(small_test=False):
    """Every benchmark, or the two literature systems of a reduced run."""

    systems = ['carbonate', 'michaelisMenten'] if small_test else BENCHMARKS

    return [BENCHMARKS[system].name for system in systems]


STUDY = register_study(Study(
    name='reaction_equilibrium',
    select=registered_names,
    variants=SERIES,
    use_reference=False,
    reference_series='reqReac',
    description='Fast reactions in rapid equilibrium against kinetic ones of '
                'increasing rate, over the tolerance of the time integration',
))
