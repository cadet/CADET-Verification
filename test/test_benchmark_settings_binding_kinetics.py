# -*- coding: utf-8 -*-
"""The binding kinetics study has to keep measuring the two binding modes.

A series of this study varies the model rather than its discretization, so
what is pinned here is that the binding mode reaches the configuration of
every selected benchmark, that nothing numerical moves with it, and that the
selection stays what it is.
"""

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark import study
from src.benchmark.discretization import resolve, values_at
from src.benchmark.model import build
from src.benchmark.naming import simulation_name
from src.benchmark.settings import binding_kinetics


STUDY = 'binding_kinetics'

KINETIC = 'model/unit_*/particle_type_000/adsorption/IS_KINETIC'

AXIAL = ['LRM_dynLin_1comp_benchmark1', 'LRMP_dynLin_1comp_benchmark1',
         'GRM_dynLin_1comp_benchmark1', 'GRMsd_dynLin_1comp_benchmark1',
         'LRM_reqSMA_4comp_benchmark1', 'LRMP_reqSMA_4comp_benchmark1',
         'GRM_reqSMA_4comp_benchmark1', 'LRM_langmuir_2comp_benchmark1']

RADIAL = ['radLRM_dynLin_1comp_benchmark1', 'radLRMP_dynLin_1comp_benchmark1',
          'radGRM_dynLin_1comp_benchmark1']

EXPECTED_KINETIC = {'reqBnd': 0, 'dynBnd': 1}


def selection():

    return [prefix + '_' + method
            for method in ['DG', 'FV']
            for prefix in AXIAL + RADIAL]


def test_the_study_measures_both_methods_of_every_benchmark():

    assert study.get(STUDY).benchmark_names() == selection()


def test_the_several_particle_type_setting_is_left_out_of_both_runs():
    """It mixes the two treatments and has a type without any binding."""

    for benchmarks in (study.get(STUDY).benchmark_names(),
                       study.get(STUDY).benchmark_names(small_test=True)):
        assert not any('parTypeLin' in entry for entry in benchmarks)
        assert len(benchmarks) == 22


def test_every_benchmark_of_the_study_is_registered():

    assert len(registry.select(study.get(STUDY).benchmark_names())) == 22


def test_the_series_are_the_two_binding_treatments():

    assert study.get(STUDY).variant_names() == ['reqBnd', 'dynBnd']


def test_a_series_is_compared_against_its_own_finest_level():
    """A stored reference solves one of the two treatments, not both."""

    assert study.get(STUDY).use_reference is False


@pytest.mark.parametrize('series', sorted(EXPECTED_KINETIC))
def test_a_series_writes_its_binding_mode_into_every_benchmark(series):

    variant = binding_kinetics.SERIES[series]

    for benchmark_name in study.get(STUDY).benchmark_names():

        benchmark = registry.get(benchmark_name)
        resolved = resolve(benchmark.baseline, benchmark.refine, 0, variant)
        config = build(benchmark.model, resolved,
                       **dict(benchmark.model_kwargs))

        assert values_at(config['input'], KINETIC) \
            == [EXPECTED_KINETIC[series]], benchmark_name


@pytest.mark.parametrize('series', sorted(EXPECTED_KINETIC))
def test_the_binding_mode_is_written_into_every_level(series):

    benchmark = registry.get('GRM_dynLin_1comp_benchmark1_DG')
    variant = binding_kinetics.SERIES[series]

    for level in range(benchmark.n_levels):
        resolved = resolve(benchmark.baseline, benchmark.refine, level, variant)
        assert values_at(resolved, KINETIC) == [EXPECTED_KINETIC[series]]


def test_the_binding_mode_is_the_only_difference_between_the_series():
    """Numerics stay the same: the discretizations of the two series agree."""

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
            assert values_at(resolved['reqBnd'], path) \
                == values_at(resolved['dynBnd'], path), benchmark_name


def test_the_series_do_not_overwrite_each_other():

    benchmark = registry.get('LRM_reqSMA_4comp_benchmark1_FV')

    names = set()

    for name, variant in study.get(STUDY).series().items():
        resolved = resolve(benchmark.baseline, benchmark.refine, 0, variant)
        config = build(benchmark.model, resolved,
                       **dict(benchmark.model_kwargs))
        names.add(simulation_name(benchmark.files, config['input'],
                                  variant=name, unit_id=benchmark.unit_id))

    assert len(names) == 2


def test_a_setting_keeps_the_one_binding_mode_field():
    """The model states it in lower case; a series has to replace that one."""

    benchmark = registry.get('LRM_langmuir_2comp_benchmark1_DG')
    resolved = resolve(benchmark.baseline, benchmark.refine, 0,
                       binding_kinetics.SERIES['dynBnd'])
    config = build(benchmark.model, resolved, **dict(benchmark.model_kwargs))

    adsorption = config['input']['model']['unit_001']['particle_type_000'][
        'adsorption']

    assert [key for key in adsorption if 'kinetic' in str(key).lower()] \
        == ['is_kinetic']
