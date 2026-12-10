# -*- coding: utf-8 -*-
"""The registered benchmarks have to keep producing the established sweeps.

The expected values are the axial and particle resolutions the axial flow
chromatography benchmarks ran before they were stated as benchmark
definitions, written out. A changed baseline that moves a published
convergence curve fails here rather than in a release.
"""

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.naming import simulation_name
from src.benchmark.runner import method_name, resolved_levels
from src.benchmark.settings import col1d_lin_1comp


AXIAL = {'DG': 'model/unit_001/discretization/NELEM',
         'FV': 'model/unit_001/discretization/NCOL'}
PARTICLE = {'DG': 'model/unit_001/particle_type_*/discretization/PAR_NELEM',
            'FV': 'model/unit_001/particle_type_*/discretization/NCELLS'}

DYADIC_8 = [8, 16, 32, 64, 128, 256, 512, 1024]

EXPECTED = {
    'LRM_dynLin_1comp_benchmark1_DG': ([1, 2, 4, 8, 16, 32, 64, 128], None),
    'LRMP_dynLin_1comp_benchmark1_DG': ([1, 2, 4, 8, 16, 32, 64, 128, 256], None),
    'GRM_dynLin_1comp_benchmark1_DG': ([8, 16, 32, 64, 128], [1, 2, 4, 8, 16]),
    'GRMsd_dynLin_1comp_benchmark1_DG': ([8, 16, 32, 64, 128], [1, 2, 4, 8, 16]),
    'LRM_dynLin_1comp_benchmark1_FV': (DYADIC_8, None),
    'LRMP_dynLin_1comp_benchmark1_FV': (DYADIC_8, None),
    'GRM_dynLin_1comp_benchmark1_FV': (DYADIC_8, [1, 2, 4, 8, 16, 32, 64, 128]),
    'GRMsd_dynLin_1comp_benchmark1_FV': (DYADIC_8, [1, 2, 4, 8, 16, 32, 64, 128]),
}


def method_of(name):

    return name[-2:]


@pytest.mark.parametrize('method', ['DG', 'FV'])
def test_a_method_lists_its_four_benchmarks_in_the_established_order(method):

    assert col1d_lin_1comp.registered_names(method) == [
        'LRM_dynLin_1comp_benchmark1_' + method,
        'LRMP_dynLin_1comp_benchmark1_' + method,
        'GRM_dynLin_1comp_benchmark1_' + method,
        'GRMsd_dynLin_1comp_benchmark1_' + method,
    ]


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_refinement_matches_the_established_one(name):

    expected_axial, expected_particle = EXPECTED[name]
    levels = resolved_levels(registry.get(name))
    axial, particle = AXIAL[method_of(name)], PARTICLE[method_of(name)]

    assert [values_at(d, axial)[0] for d in levels] == expected_axial

    if expected_particle is None:
        assert values_at(levels[0], particle) == []
    else:
        assert [values_at(d, particle)[0] for d in levels] == expected_particle


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_setting_is_the_name_without_the_method(name):

    assert registry.get(name).setting == name[:-3]


@pytest.mark.parametrize('setting_name', [
    'LRM_dynLin_1comp_benchmark1',
    'LRMP_dynLin_1comp_benchmark1',
    'GRM_dynLin_1comp_benchmark1',
    'GRMsd_dynLin_1comp_benchmark1',
])
def test_the_two_methods_of_a_model_share_one_output(setting_name):

    dg = registry.get(setting_name + '_DG')
    fv = registry.get(setting_name + '_FV')

    assert dg.setting == fv.setting == setting_name
    assert dg.reference == fv.reference
    assert method_name(dg, resolved_levels(dg)[0]) \
        != method_name(fv, resolved_levels(fv)[0])


@pytest.mark.parametrize('name, expected', [
    ('LRM_dynLin_1comp_benchmark1_DG',
     'LRM_dynLin_1comp_benchmark1_DG_P3Z1.h5'),
    ('GRM_dynLin_1comp_benchmark1_DG',
     'GRM_dynLin_1comp_benchmark1_cDG_P3Z8_GSM_parP3parZ1.h5'),
    ('LRM_dynLin_1comp_benchmark1_FV',
     'LRM_dynLin_1comp_benchmark1_FV_Z8.h5'),
    ('GRM_dynLin_1comp_benchmark1_FV',
     'GRM_dynLin_1comp_benchmark1_FV_Z8parZ1.h5'),
])
def test_the_coarsest_simulation_keeps_its_name(name, expected):

    benchmark = registry.get(name)
    coarsest = resolved_levels(benchmark)[0]

    assert simulation_name(benchmark.setting, coarsest) == expected


@pytest.mark.parametrize('name, expected', [
    ('LRM_dynLin_1comp_benchmark1_DG', 'DG_P3'),
    ('LRMP_dynLin_1comp_benchmark1_DG', 'DG_P3'),
    # The particle grids are equidistant, so no group carries a nonEq suffix.
    ('GRM_dynLin_1comp_benchmark1_DG', 'DG_P3parP3'),
    ('GRMsd_dynLin_1comp_benchmark1_DG', 'DG_P3parP3'),
    ('LRM_dynLin_1comp_benchmark1_FV', 'FVWENO3'),
    ('LRMP_dynLin_1comp_benchmark1_FV', 'FVWENO3'),
    ('GRM_dynLin_1comp_benchmark1_FV', 'FVWENO3'),
    ('GRMsd_dynLin_1comp_benchmark1_FV', 'FVWENO3'),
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
