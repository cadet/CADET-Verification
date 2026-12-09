# -*- coding: utf-8 -*-

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.model import build
from src.benchmark.runner import method_name, resolved_levels
from src.benchmark.settings import col1d_sensitivities


# Benchmark, the unit its column is, the levels of its axial direction, and of
# its particles.
EXPECTED = {
    'LRM_dynLin_1comp_sensbenchmark1_FV': ('001', [8, 16, 32, 64], None),
    'LRMP_dynLin_1comp_sensbenchmark1_FV': ('001', [8, 16, 32, 64], None),
    'GRM_dynLin_1comp_sensbenchmark1_FV': ('001', [8, 16, 32, 64],
                                           [2, 4, 8, 16]),
    'GRM_dynLin_1comp_sensbenchmark2_FV': ('001', [8, 16, 32, 64],
                                           [2, 4, 8, 16]),
    'LRM_reqSMA_4comp_sensbenchmark1_FV': ('000', [8, 16, 32, 64], None),
    'LRMP_reqSMA_4comp_sensbenchmark1_FV': ('000', [8, 16, 32, 64], None),
    'GRM_reqSMA_4comp_sensbenchmark1_FV': ('000', [8, 16, 32], [2, 4, 8]),
    'GRMparType2_dynLin_2comp_sensbenchmark1_FV': ('001', [4, 8, 16, 32],
                                                   [2, 4, 8, 16]),
    'LRM_dynLin_1comp_sensbenchmark1_DG': ('001', [2, 4, 8, 16], None),
    'LRMP_dynLin_1comp_sensbenchmark1_DG': ('001', [2, 4, 8, 16], None),
    'GRM_dynLin_1comp_sensbenchmark1_DG': ('001', [4, 8, 16, 32],
                                           [1, 2, 4, 8]),
    'GRM_dynLin_1comp_sensbenchmark2_DG': ('001', [4, 8, 16, 32],
                                           [1, 2, 4, 8]),
    'LRM_reqSMA_4comp_sensbenchmark1_DG': ('000', [4, 8, 16, 32], None),
    'LRMP_reqSMA_4comp_sensbenchmark1_DG': ('000', [4, 8, 16, 32], None),
    'GRM_reqSMA_4comp_sensbenchmark1_DG': ('000', [4, 8, 16], [1, 2, 4]),
    'GRMparType2_dynLin_2comp_sensbenchmark1_DG': ('001', [2, 4, 8, 16],
                                                   [1, 2, 4, 8]),
}


def paths(name, unit):

    column = 'model/unit_' + unit + '/'
    is_fv = name.endswith('_FV')

    return (column + 'discretization/' + ('NCOL' if is_fv else 'NELEM'),
            column + 'particle_type_*/discretization/'
            + ('NCELLS' if is_fv else 'PAR_NELEM'))


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_sweep_is_the_established_one(name):

    unit, axial, particle = EXPECTED[name]
    bulk_path, particle_path = paths(name, unit)
    levels = resolved_levels(registry.get(name))

    assert [values_at(level, bulk_path)[0] for level in levels] == axial

    if particle is None:
        assert values_at(levels[0], particle_path) == []
    else:
        assert [values_at(level, particle_path)[0]
                for level in levels] == particle


# A benchmark computes three sensitivities unless its setting says otherwise.
# The second general rate study drops PAR_RADIUS on a Galerkin particle, which
# does not support that sensitivity, and the two particle type study computes
# three per type.
SENSITIVITIES = {
    'GRM_dynLin_1comp_sensbenchmark2_DG': 2,
    'GRMparType2_dynLin_2comp_sensbenchmark1_FV': 6,
    'GRMparType2_dynLin_2comp_sensbenchmark1_DG': 6,
}


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_every_benchmark_computes_sensitivities(name):

    benchmark = registry.get(name)
    config = build(benchmark.model, resolved_levels(benchmark)[0],
                   **benchmark.model_kwargs)

    assert benchmark.include_sens
    assert config['input']['sensitivity']['NSENS'] == SENSITIVITIES.get(name, 3)


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_finest_level_is_the_reference(name):

    benchmark = registry.get(name)

    assert benchmark.reference is None
    assert benchmark.uses_finest_as_reference


def test_the_two_particle_types_are_both_refined():

    benchmark = registry.get('GRMparType2_dynLin_2comp_sensbenchmark1_FV')
    finest = resolved_levels(benchmark)[-1]

    assert values_at(finest, 'model/unit_001/particle_type_*/'
                     'discretization/NCELLS') == [16, 16]


@pytest.mark.parametrize('name, expected', [
    ('LRM_dynLin_1comp_sensbenchmark1_FV', 'FVWENO3'),
    ('GRM_dynLin_1comp_sensbenchmark1_FV', 'FVWENO3'),
    ('LRM_dynLin_1comp_sensbenchmark1_DG', 'DG_P3'),
    ('GRM_dynLin_1comp_sensbenchmark1_DG', 'DG_P3parP3'),
    ('GRMparType2_dynLin_2comp_sensbenchmark1_DG', 'DG_P3parP3'),
])
def test_the_convergence_group_keeps_its_name(name, expected):

    benchmark = registry.get(name)
    config = build(benchmark.model, resolved_levels(benchmark)[0],
                   **benchmark.model_kwargs)

    assert method_name(benchmark, config['input']) == expected


@pytest.mark.parametrize('method', ['FV', 'DG'])
def test_the_studies_hold_the_established_settings(method):

    first = col1d_sensitivities.registered_names(method)
    second = col1d_sensitivities.registered_names(
        method, with_particle_types=True)

    assert [registry.get(name).setting for name in first] == [
        'LRM_dynLin_1comp_sensbenchmark1',
        'LRMP_dynLin_1comp_sensbenchmark1',
        'GRM_dynLin_1comp_sensbenchmark1',
        'GRM_dynLin_1comp_sensbenchmark2',
        'LRM_reqSMA_4comp_sensbenchmark1',
        'LRMP_reqSMA_4comp_sensbenchmark1',
        'GRM_reqSMA_4comp_sensbenchmark1',
    ]
    assert [registry.get(name).setting for name in second] == [
        'GRMparType2_dynLin_2comp_sensbenchmark1']
