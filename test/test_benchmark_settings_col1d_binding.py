# -*- coding: utf-8 -*-

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.model import build
from src.benchmark.runner import method_name, resolved_levels
from src.benchmark.settings import col1d_binding


# Benchmark, the levels of its axial direction, and of its particles.
EXPECTED = {
    'LRM_reqSMA_4comp_benchmark1_FV': ([8, 16, 32, 64, 128, 256], None),
    'LRMP_reqSMA_4comp_benchmark1_FV': ([8, 16, 32, 64, 128, 256], None),
    'GRM_reqSMA_4comp_benchmark1_FV': ([8, 16, 32, 64, 128, 256],
                                       [1, 2, 4, 8, 16, 32]),
    'GRM_4parTypeLin_4comp_benchmark1_FV': ([8, 16, 32, 64], [1, 2, 4, 8]),
    'GRM_2parTypeLin_4comp_benchmark1_FV': ([8, 16, 32, 64], [1, 2, 4, 8]),
    'LRM_langmuir_2comp_benchmark1_FV': (
        [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192], None),
    'LRM_reqSMA_4comp_benchmark1_DG': ([4, 8, 16, 32, 64, 128], None),
    'LRMP_reqSMA_4comp_benchmark1_DG': ([4, 8, 16, 32, 64, 128], None),
    'GRM_reqSMA_4comp_benchmark1_DG': ([4, 8, 16, 32, 64],
                                       [1, 2, 4, 8, 16]),
    'GRM_4parTypeLin_4comp_benchmark1_DG': ([2, 4, 8, 16], [1, 2, 4, 8]),
    'GRM_2parTypeLin_4comp_benchmark1_DG': ([2, 4, 8, 16], [1, 2, 4, 8]),
    'LRM_langmuir_2comp_benchmark1_DG': (
        [8, 16, 32, 64, 128, 256, 512], None),
}


def bulk_key(name):

    return 'NCOL' if name.endswith('_FV') else 'NELEM'


def particle_key(name):

    return 'NCELLS' if name.endswith('_FV') else 'PAR_NELEM'


def unit(benchmark):

    return 'model/unit_' + benchmark.unit_id + '/'


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_sweep_is_the_established_one(name):

    axial, particle = EXPECTED[name]
    benchmark = registry.get(name)
    levels = resolved_levels(benchmark)
    column = unit(benchmark)

    assert [values_at(level, column + 'discretization/' + bulk_key(name))[0]
            for level in levels] == axial

    if particle is None:
        assert values_at(levels[0], column + 'particle_type_*/'
                         'discretization/' + particle_key(name)) == []
    else:
        assert [values_at(level, column + 'particle_type_*/discretization/'
                          + particle_key(name))[0]
                for level in levels] == particle


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_a_reduced_run_is_three_levels(name):

    assert len(resolved_levels(registry.get(name), small_test=True)) == 3


def test_every_particle_type_is_refined():

    benchmark = registry.get('GRM_4parTypeLin_4comp_benchmark1_FV')
    finest = resolved_levels(benchmark)[-1]

    assert values_at(finest, 'model/unit_001/particle_type_*/'
                     'discretization/NCELLS') == [8] * 4


@pytest.mark.parametrize('name, expected', [
    ('LRM_reqSMA_4comp_benchmark1_FV', 'FVWENO3'),
    ('GRM_reqSMA_4comp_benchmark1_FV', 'FVWENO3'),
    ('LRM_reqSMA_4comp_benchmark1_DG', 'DG_P3'),
    ('GRM_reqSMA_4comp_benchmark1_DG', 'DG_P3parP3'),
    ('GRM_4parTypeLin_4comp_benchmark1_DG', 'DG_P2parP2'),
    # The Langmuir setting is the one that runs exact integration.
    ('LRM_langmuir_2comp_benchmark1_DG', 'exIntDG_P3'),
])
def test_the_convergence_group_keeps_its_name(name, expected):

    benchmark = registry.get(name)
    config = build(benchmark.model, resolved_levels(benchmark)[0],
                   **benchmark.model_kwargs)

    assert method_name(benchmark, config['input']) == expected


def test_the_particle_types_share_one_convergence_file():

    two = registry.get('GRM_2parTypeLin_4comp_benchmark1_FV')
    four = registry.get('GRM_4parTypeLin_4comp_benchmark1_FV')

    assert two.setting == four.setting == 'GRM_4parTypeLin_4comp_benchmark1'


@pytest.mark.parametrize('small_test', [True, False])
@pytest.mark.parametrize('method', ['FV', 'DG'])
def test_a_run_holds_the_five_established_settings(method, small_test):

    names = col1d_binding.registered_names(method, small_test=small_test)

    assert len(names) == 5
    assert names[3] == ('GRM_' + ('2' if small_test else '4')
                        + 'parTypeLin_4comp_benchmark1_' + method)
    assert [registry.get(name).setting for name in names] == [
        'LRM_reqSMA_4comp_benchmark1',
        'LRMP_reqSMA_4comp_benchmark1',
        'GRM_reqSMA_4comp_benchmark1',
        'GRM_4parTypeLin_4comp_benchmark1',
        'LRM_langmuir_2comp_benchmark1',
    ]


def test_only_the_langmuir_setting_has_a_reference():

    for method in ('FV', 'DG'):
        names = col1d_binding.registered_names(method)
        references = [registry.get(name).reference for name in names]

        assert references[:4] == [None] * 4
        assert references[4] == col1d_binding.LANGMUIR_REFERENCE
