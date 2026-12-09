# -*- coding: utf-8 -*-

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.model import build
from src.benchmark.runner import method_name, resolved_levels
from src.benchmark.settings import radcol1d_lin_1comp


COLUMN = radcol1d_lin_1comp.COLUMN
PARTICLE = radcol1d_lin_1comp.PARTICLE

# Benchmark, the levels of its axial direction, and of its particles.
EXPECTED = {
    'radLRM_dynLin_1comp_benchmark1_FV': (
        [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192], None),
    'radLRMP_dynLin_1comp_benchmark1_FV': (
        [8, 16, 32, 64, 128, 256, 512], None),
    'radGRM_dynLin_1comp_benchmark1_FV': (
        [8, 16, 32, 64, 128], [1, 2, 4, 8, 16]),
    'radLRM_dynLin_1comp_benchmark1_DG': ([2, 4, 8, 16, 32, 64, 128], None),
    'radLRMP_dynLin_1comp_benchmark1_DG': ([2, 4, 8, 16, 32], None),
    'radGRM_dynLin_1comp_benchmark1_DG': ([8, 16, 32, 64], [1, 2, 4, 8]),
}


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_sweep_is_the_established_one(name):

    axial, particle = EXPECTED[name]
    is_fv = name.endswith('_FV')
    levels = resolved_levels(registry.get(name))

    assert [values_at(level, COLUMN + ('NCOL' if is_fv else 'NELEM'))[0]
            for level in levels] == axial

    key = 'NCELLS' if is_fv else 'PAR_NELEM'
    if particle is None:
        assert values_at(levels[0], PARTICLE + key) == []
    else:
        assert [values_at(level, PARTICLE + key)[0]
                for level in levels] == particle


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_sensitivity_variant_sweeps_the_same_way(name):

    plain = resolved_levels(registry.get(name))
    sensitivity = resolved_levels(registry.get(
        name.replace('_benchmark1_', '_sensbenchmark1_')))

    assert plain == sensitivity


def test_the_sensitivity_variant_writes_its_own_file():

    plain = registry.get('radLRM_dynLin_1comp_benchmark1_FV')
    sensitivity = registry.get('radLRM_dynLin_1comp_sensbenchmark1_FV')

    assert plain.setting == 'radLRM_dynLin_1comp_benchmark1'
    assert sensitivity.setting == 'radLRM_dynLin_1comp_sensbenchmark1'
    assert not plain.include_sens
    assert sensitivity.include_sens


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_sensitivity_variant_adds_three_sensitivities(name):

    benchmark = registry.get(name.replace('_benchmark1_', '_sensbenchmark1_'))
    config = build(benchmark.model, resolved_levels(benchmark)[0],
                   **benchmark.model_kwargs)

    assert config['input']['sensitivity']['NSENS'] == 3


@pytest.mark.parametrize('name, expected', [
    ('radLRM_dynLin_1comp_benchmark1_FV', 'FVWENO3'),
    ('radGRM_dynLin_1comp_benchmark1_FV', 'FVWENO3'),
    ('radLRM_dynLin_1comp_benchmark1_DG', 'DG_P3'),
    ('radGRM_dynLin_1comp_benchmark1_DG', 'DG_P3parP3'),
])
def test_the_convergence_group_keeps_its_name(name, expected):

    benchmark = registry.get(name)
    config = build(benchmark.model, resolved_levels(benchmark)[0],
                   **benchmark.model_kwargs)

    assert method_name(benchmark, config['input']) == expected


def test_the_galerkin_variant_replaces_the_operator_the_generator_wrote():

    # The generators only build a finite volume bulk, which is why this is
    # worth stating: the discretization has the last word.
    benchmark = registry.get('radLRM_dynLin_1comp_benchmark1_DG')
    config = build(benchmark.model, resolved_levels(benchmark)[0],
                   **benchmark.model_kwargs)
    discretization = config['input']['model']['unit_001']['discretization']

    assert discretization['SPATIAL_METHOD'] == 'DG'
    assert discretization['POLYDEG'] == 3
    assert discretization['NELEM'] == 2


@pytest.mark.parametrize('sensitivities', [False, True])
@pytest.mark.parametrize('method', ['FV', 'DG'])
def test_a_run_holds_the_three_established_settings(method, sensitivities):

    names = radcol1d_lin_1comp.registered_names(
        method, sensitivities=sensitivities)
    suffix = '_sensbenchmark1' if sensitivities else '_benchmark1'

    assert [registry.get(name).setting for name in names] == [
        'radLRM_dynLin_1comp' + suffix,
        'radLRMP_dynLin_1comp' + suffix,
        'radGRM_dynLin_1comp' + suffix,
    ]
