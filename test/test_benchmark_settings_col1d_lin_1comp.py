# -*- coding: utf-8 -*-
"""The registered benchmarks have to keep producing what bench_configs did.

The expected values are the ``ax_discs``/``par_discs`` entries of
``bench_configs.axial_flow_benchmark_dg``, written out. A changed baseline that
moves a published convergence curve fails here rather than in a release.
"""

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.naming import simulation_name
from src.benchmark.runner import method_name, resolved_levels


AXIAL = 'model/unit_001/discretization/NELEM'
PARTICLE = 'model/unit_001/particle_type_*/discretization/PAR_NELEM'

EXPECTED = {
    'LRM_dynLin_1comp_benchmark1_DG': ([1, 2, 4, 8, 16, 32, 64, 128], None),
    'LRMP_dynLin_1comp_benchmark1_DG': ([1, 2, 4, 8, 16, 32, 64, 128, 256], None),
    'GRM_dynLin_1comp_benchmark1_DG': ([8, 16, 32, 64, 128], [1, 2, 4, 8, 16]),
    'GRMsd_dynLin_1comp_benchmark1_DG': ([8, 16, 32, 64, 128], [1, 2, 4, 8, 16]),
}


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_refinement_matches_the_established_one(name):

    expected_axial, expected_particle = EXPECTED[name]
    levels = resolved_levels(registry.get(name))

    assert [values_at(d, AXIAL)[0] for d in levels] == expected_axial

    if expected_particle is None:
        assert values_at(levels[0], PARTICLE) == []
    else:
        assert [values_at(d, PARTICLE)[0] for d in levels] == expected_particle


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_setting_is_the_name_without_the_method(name):

    assert registry.get(name).setting == name[:-len('_DG')]


@pytest.mark.parametrize('name, expected', [
    ('LRM_dynLin_1comp_benchmark1_DG',
     'LRM_dynLin_1comp_benchmark1_DG_P3Z1.h5'),
    ('GRM_dynLin_1comp_benchmark1_DG',
     'GRM_dynLin_1comp_benchmark1_cDG_P3Z8_GSM_parP3parZ1.h5'),
])
def test_the_coarsest_simulation_keeps_its_name(name, expected):

    benchmark = registry.get(name)
    coarsest = resolved_levels(benchmark)[0]

    assert simulation_name(benchmark.setting, coarsest) == expected


@pytest.mark.parametrize('name, expected', [
    ('LRM_dynLin_1comp_benchmark1_DG', 'DG_P3'),
    ('LRMP_dynLin_1comp_benchmark1_DG', 'DG_P3'),
    ('GRM_dynLin_1comp_benchmark1_DG', 'DG_P3parP3nonEq'),
    ('GRMsd_dynLin_1comp_benchmark1_DG', 'DG_P3parP3nonEq'),
])
def test_the_convergence_group_keeps_its_name(name, expected):

    benchmark = registry.get(name)

    assert method_name(benchmark, resolved_levels(benchmark)[0]) == expected


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_tolerances_are_the_established_ones(name):

    baseline = registry.get(name).baseline['solver']['time_integrator']

    assert baseline['ABSTOL'] == 1e-12
    assert baseline['RELTOL'] == 1e-10
    assert baseline['ALGTOL'] == 1e-10


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_a_reference_is_named(name):

    assert registry.get(name).reference.startswith('CASEMA_reference/')
