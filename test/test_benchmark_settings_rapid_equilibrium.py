# -*- coding: utf-8 -*-
"""The final binding study has to compare two treatments of one problem.

Its figures are only a comparison of cost if both series solve the same
thing, so what is pinned here is that each isotherm is driven to the rate the
study says it drives it to, that the equilibrium the rates describe does not
move with them, that every selected setting is an isotherm the study knows
how to drive, and that nothing numerical separates the two series.

That the two then agree to the time integration tolerance is a property of
the simulator rather than of the definition, and is measured by running the
study, not here.
"""

import json

import numpy as np
import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark import study
from src.benchmark.discretization import (
    applies_to_configuration,
    resolve,
    values_at,
)
from src.benchmark.model import build
from src.benchmark.naming import simulation_name
from src.benchmark.settings import binding_kinetics, rapid_equilibrium


STUDY = 'rapid_equilibrium'

ADSORPTION = 'model/unit_*/particle_type_*/adsorption/'

KINETIC = ADSORPTION + 'IS_KINETIC'
KA = ADSORPTION + '*_KA'
KD = ADSORPTION + '*_KD'

REQUIRED = {
    'LRM_langmuir_2comp_benchmark1_DG': 'MCL',
    'LRM_dynLin_1comp_benchmark1_DG': 'LIN',
    'LRM_reqSMA_4comp_benchmark1_DG': 'SMA',
    'LRMP_dynLin_1comp_benchmark1_DG': 'LIN',
    'GRM_dynLin_1comp_benchmark1_DG': 'LIN',
}


def flat(values):

    return [entry
            for value in values
            for entry in (value if isinstance(value, (list, tuple))
                          else [value])]


def configuration(benchmark, variant, level=0):

    resolved = resolve(benchmark.baseline, benchmark.refine, level, variant)
    config = build(benchmark.model, resolved, **dict(benchmark.model_kwargs))

    if applies_to_configuration(variant):
        config = dict(config, input=variant(config['input']))

    return config['input']


def dump(config):
    """@p config as text, so that arrays in it compare by value."""

    return json.dumps(
        config, sort_keys=True, default=lambda value:
        value.tolist() if isinstance(value, np.ndarray) else str(value))


def isotherms(config):
    """The prefix each adsorption group of @p config names its rates with."""

    found = set()

    for group in _adsorption_groups(config):
        for key in group:
            name = str(key).upper()
            if name.endswith('_KA'):
                found.add(name[:-len('_KA')])

    return found


def _adsorption_groups(node):

    for key, value in node.items():
        if not hasattr(value, 'items'):
            continue
        if str(key).lower() == 'adsorption':
            yield value
        else:
            yield from _adsorption_groups(value)


def test_the_study_measures_the_column_models_and_the_isotherms():

    selected = study.get(STUDY).benchmark_names()

    assert selected == [
        'LRM_dynLin_1comp_benchmark1_DG',
        'LRM_langmuir_2comp_benchmark1_DG',
        'LRM_reqSMA_4comp_benchmark1_DG',
        'LRMP_dynLin_1comp_benchmark1_DG',
        'GRM_dynLin_1comp_benchmark1_DG',
        'GRMsd_dynLin_1comp_benchmark1_DG',
    ]

    assert set(REQUIRED) <= set(selected)


def test_every_benchmark_of_the_study_is_registered():

    for name in study.get(STUDY).benchmark_names():
        assert registry.get(name).name == name


def test_the_selection_is_the_same_whatever_the_run():
    """Nothing here is dropped for a small test, only its levels are."""

    assert (study.get(STUDY).benchmark_names(small_test=True)
            == study.get(STUDY).benchmark_names())


def test_the_study_compares_two_treatments_and_no_sweep():

    assert list(study.get(STUDY).series()) == ['reqBnd', 'dynBnd']


def test_the_series_are_measured_against_rapid_equilibrium():

    selected = study.get(STUDY)

    assert selected.use_reference is False
    assert selected.reference_series == 'reqBnd'
    assert selected.producing_series(selected.series()) == 'reqBnd'


def test_rapid_equilibrium_is_the_treatment_the_sweep_study_uses():
    """One definition of the treatment, so the two studies stay comparable."""

    declared = rapid_equilibrium.SERIES['reqBnd']
    sweep = binding_kinetics.SERIES['reqBnd']

    for name in study.get(STUDY).benchmark_names():
        benchmark = registry.get(name)
        assert (dump(configuration(benchmark, declared))
                == dump(configuration(benchmark, sweep))), name


@pytest.mark.parametrize('series,expected', [('reqBnd', 0), ('dynBnd', 1)])
def test_a_series_writes_its_binding_mode_into_every_benchmark(series, expected):

    for name in study.get(STUDY).benchmark_names():

        config = configuration(registry.get(name),
                               rapid_equilibrium.SERIES[series])

        assert set(flat(values_at(config, KINETIC))) == {expected}, name


def test_every_selected_setting_is_an_isotherm_the_study_can_drive():
    """An isotherm with no factor would be compared at its declared rates."""

    for name in study.get(STUDY).benchmark_names():

        config = configuration(registry.get(name),
                               rapid_equilibrium.SERIES['reqBnd'])

        assert isotherms(config) <= set(rapid_equilibrium.FACTORS), name
        assert isotherms(config), name


def test_each_required_setting_carries_the_isotherm_it_is_here_for():

    for name, prefix in REQUIRED.items():

        config = configuration(registry.get(name),
                               rapid_equilibrium.SERIES['reqBnd'])

        assert isotherms(config) == {prefix}, name


def test_the_fast_series_scales_each_isotherm_by_its_own_factor():

    for name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(name)
        declared = configuration(benchmark, rapid_equilibrium.SERIES['reqBnd'])
        driven = configuration(benchmark, rapid_equilibrium.SERIES['dynBnd'])

        prefix, = isotherms(declared)
        factor = rapid_equilibrium.FACTORS[prefix]

        for path in (KA, KD):
            assert flat(values_at(driven, path)) == pytest.approx(
                [factor * rate for rate in flat(values_at(declared, path))]
            ), name + ', ' + path


@pytest.mark.parametrize('prefix', ['LIN', 'MCL'])
def test_a_scaled_isotherm_is_driven_to_the_target_rate(prefix):
    """Steric mass action is not here: the salt term already carries it there."""

    for name, carries in REQUIRED.items():

        if carries != prefix:
            continue

        driven = configuration(registry.get(name),
                               rapid_equilibrium.SERIES['dynBnd'])

        assert max(flat(values_at(driven, KD))) == pytest.approx(
            rapid_equilibrium.TARGET_RATE), name


def test_steric_mass_action_keeps_the_rates_it_declares():

    benchmark = registry.get('LRM_reqSMA_4comp_benchmark1_DG')
    declared = configuration(benchmark, rapid_equilibrium.SERIES['reqBnd'])
    driven = configuration(benchmark, rapid_equilibrium.SERIES['dynBnd'])

    assert rapid_equilibrium.FACTORS['SMA'] == 1

    for path in (KA, KD):
        assert (flat(values_at(driven, path))
                == pytest.approx(flat(values_at(declared, path))))


def test_driving_the_rates_leaves_the_isotherm_of_every_setting_alone():

    for name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(name)
        declared = configuration(benchmark, rapid_equilibrium.SERIES['reqBnd'])
        driven = configuration(benchmark, rapid_equilibrium.SERIES['dynBnd'])

        def equilibria(config):
            return [ka / kd
                    for ka, kd in zip(flat(values_at(config, KA)),
                                      flat(values_at(config, KD)))
                    if kd]

        assert equilibria(driven) == pytest.approx(equilibria(declared)), name


def test_the_binding_is_the_only_difference_between_the_series():
    """Same grids and same tolerances, or the compute times are not a comparison."""

    numerical = ['solver/time_integrator/ABSTOL',
                 'solver/time_integrator/RELTOL',
                 'solver/time_integrator/ALGTOL',
                 'model/unit_*/discretization/NELEM',
                 'model/unit_*/discretization/NCOL',
                 'model/unit_*/discretization/SPATIAL_METHOD']

    for name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(name)

        for level in range(benchmark.n_levels):

            baseline = configuration(
                benchmark, rapid_equilibrium.SERIES['reqBnd'], level)
            driven = configuration(
                benchmark, rapid_equilibrium.SERIES['dynBnd'], level)

            for path in numerical:
                assert values_at(driven, path) == values_at(baseline, path), (
                    name + ', level ' + str(level) + ', ' + path)


def test_the_two_series_are_written_to_different_files():

    for name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(name)

        written = {
            simulation_name(benchmark.files,
                            configuration(benchmark,
                                          rapid_equilibrium.SERIES[series]),
                            variant=series, unit_id=benchmark.unit_id)
            for series in study.get(STUDY).series()
        }

        assert len(written) == len(study.get(STUDY).series()), name
