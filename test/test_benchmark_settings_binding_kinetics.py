# -*- coding: utf-8 -*-
"""The binding kinetics study has to keep measuring one sweep of one model.

A series of this study varies the model rather than its discretization, so
what is pinned here is that the treatment and the rates reach the
configuration of every selected benchmark, that the sweep leaves the
equilibrium each setting describes alone, that nothing numerical moves with
any of it, and that the selection stays what it is.
"""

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
from src.benchmark.settings import binding_kinetics


STUDY = 'binding_kinetics'

KINETIC = 'model/unit_*/particle_type_*/adsorption/IS_KINETIC'
KA = 'model/unit_*/particle_type_*/adsorption/*_KA'
KD = 'model/unit_*/particle_type_*/adsorption/*_KD'

AXIAL = ['LRM_dynLin_1comp_benchmark1', 'LRMP_dynLin_1comp_benchmark1',
         'GRM_dynLin_1comp_benchmark1', 'GRMsd_dynLin_1comp_benchmark1',
         'LRM_reqSMA_4comp_benchmark1', 'LRMP_reqSMA_4comp_benchmark1',
         'GRM_reqSMA_4comp_benchmark1', 'GRM_4parTypeLin_4comp_benchmark1',
         'LRM_langmuir_2comp_benchmark1']

RADIAL = ['radLRM_dynLin_1comp_benchmark1', 'radLRMP_dynLin_1comp_benchmark1',
          'radGRM_dynLin_1comp_benchmark1']

DYNAMIC = ['dynBnd1e-2', 'dynBnd1e0', 'dynBnd1e2', 'dynBnd1e4']

SERIES = ['reqBnd'] + DYNAMIC


def selection():

    return [prefix + '_' + method
            for method in ['DG', 'FV']
            for prefix in AXIAL + RADIAL]


def flat(values):
    """Every rate of every binding of a configuration, in one list."""

    return [entry
            for value in values
            for entry in (value if isinstance(value, (list, tuple))
                          else [value])]


def configuration(benchmark, variant, level=0):
    """The input group a run would simulate, the way the runner builds it."""

    resolved = resolve(benchmark.baseline, benchmark.refine, level, variant)
    config = build(benchmark.model, resolved, **dict(benchmark.model_kwargs))

    if applies_to_configuration(variant):
        config = dict(config, input=variant(config['input']))

    return config['input']


def test_the_study_measures_both_methods_of_every_benchmark():

    assert study.get(STUDY).benchmark_names() == selection()


def test_the_several_particle_type_setting_is_measured_too():
    """Its many bound states are the point: it is where equilibrium can pay."""

    assert any('4parTypeLin' in entry
               for entry in study.get(STUDY).benchmark_names())
    assert any('2parTypeLin' in entry
               for entry in study.get(STUDY).benchmark_names(small_test=True))


def test_every_benchmark_of_the_study_is_registered():

    assert len(registry.select(study.get(STUDY).benchmark_names())) == 24


def test_the_series_are_rapid_equilibrium_and_a_sweep_of_rates():

    assert study.get(STUDY).variant_names() == SERIES


def test_the_series_are_stated_on_the_configuration():
    """A rate is scaled from what the model declares, which only it carries."""

    for variant in binding_kinetics.SERIES.values():
        assert applies_to_configuration(variant)


def test_the_series_are_measured_against_rapid_equilibrium():
    """A stored reference solves one model at one set of rates, not all of them."""

    assert study.get(STUDY).use_reference is False
    assert study.get(STUDY).reference_series == 'reqBnd'


@pytest.mark.parametrize('series', SERIES)
def test_a_series_writes_its_binding_mode_into_every_benchmark(series):

    expected = 0 if series == 'reqBnd' else 1

    for benchmark_name in study.get(STUDY).benchmark_names():

        config = configuration(registry.get(benchmark_name),
                               binding_kinetics.SERIES[series])
        modes = values_at(config, KINETIC)

        assert modes and set(modes) == {expected}, benchmark_name


@pytest.mark.parametrize('series', SERIES)
def test_the_binding_mode_is_written_into_every_level(series):

    benchmark = registry.get('GRM_dynLin_1comp_benchmark1_DG')
    expected = 0 if series == 'reqBnd' else 1

    for level in range(benchmark.n_levels):
        config = configuration(benchmark, binding_kinetics.SERIES[series],
                               level)
        assert values_at(config, KINETIC) == [expected]


@pytest.mark.parametrize('series', DYNAMIC)
def test_a_dynamic_series_scales_the_rates_the_setting_declares(series):

    factor = binding_kinetics.FACTORS[series[len('dynBnd'):]]

    for benchmark_name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(benchmark_name)
        declared = configuration(benchmark,
                                 binding_kinetics.SERIES['reqBnd'])
        swept = configuration(benchmark, binding_kinetics.SERIES[series])

        for path in (KA, KD):
            assert flat(values_at(swept, path)) == pytest.approx(
                [factor * rate for rate in flat(values_at(declared, path))]
            ), benchmark_name + ', ' + path


@pytest.mark.parametrize('series', DYNAMIC)
def test_the_sweep_leaves_the_isotherm_of_every_setting_alone(series):
    """Both rates scale together, so their ratio, and the equilibrium, holds."""

    for benchmark_name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(benchmark_name)
        declared = configuration(benchmark,
                                 binding_kinetics.SERIES['reqBnd'])
        swept = configuration(benchmark, binding_kinetics.SERIES[series])

        def equilibria(config):
            return [ka / kd
                    for ka, kd in zip(flat(values_at(config, KA)),
                                      flat(values_at(config, KD)))
                    if kd]

        assert equilibria(swept) == pytest.approx(equilibria(declared)), \
            benchmark_name


def test_rapid_equilibrium_runs_at_the_rates_the_setting_declares():
    """It reads their ratio alone, so it is one series for the whole sweep."""

    for benchmark_name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(benchmark_name)
        plain = build(benchmark.model,
                      resolve(benchmark.baseline, benchmark.refine, 0),
                      **dict(benchmark.model_kwargs))['input']
        series = configuration(benchmark, binding_kinetics.SERIES['reqBnd'])

        for path in (KA, KD):
            assert values_at(series, path) == values_at(plain, path), \
                benchmark_name


def test_the_binding_is_the_only_difference_between_the_series():
    """Numerics stay the same: the discretizations of the series agree."""

    for benchmark_name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(benchmark_name)

        resolved = {
            name: resolve(benchmark.baseline, benchmark.refine, 0, variant)
            for name, variant in binding_kinetics.SERIES.items()
        }

        for path in ('model/unit_*/discretization/NELEM',
                     'model/unit_*/discretization/NCOL',
                     'model/unit_*/discretization/POLYDEG',
                     'model/unit_*/particle_type_*/discretization/PAR_NELEM',
                     'model/unit_*/particle_type_*/discretization/NCELLS',
                     'solver/time_integrator/ABSTOL',
                     'solver/time_integrator/RELTOL',
                     'solver/time_integrator/ALGTOL'):
            for name in DYNAMIC:
                assert values_at(resolved['reqBnd'], path) \
                    == values_at(resolved[name], path), benchmark_name


def test_the_series_do_not_overwrite_each_other():

    benchmark = registry.get('LRM_reqSMA_4comp_benchmark1_FV')

    names = set()

    for name, variant in study.get(STUDY).series().items():
        config = configuration(benchmark, variant)
        names.add(simulation_name(benchmark.files, config, variant=name,
                                  unit_id=benchmark.unit_id))

    assert len(names) == len(SERIES)


def test_a_setting_keeps_the_one_binding_mode_field():
    """The model states it in lower case; a series has to replace that one."""

    benchmark = registry.get('LRM_langmuir_2comp_benchmark1_DG')
    config = configuration(benchmark, binding_kinetics.SERIES['dynBnd1e2'])

    adsorption = config['model']['unit_001']['particle_type_000']['adsorption']

    assert [key for key in adsorption if 'kinetic' in str(key).lower()] \
        == ['is_kinetic']
