# -*- coding: utf-8 -*-

import os

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.model import build
from src.benchmark.runner import method_name, refinement_axes, resolved_levels
from src.benchmark.settings import geometry_performance as gp


SETTINGS = [
    'radial_LRMP_reqSMA_4comp_benchmark1',
    'frustum_LRMP_reqSMA_4comp_benchmark1',
    'radial_LRM_langmuir_2comp_benchmark1',
    'frustum_LRM_langmuir_2comp_benchmark1',
]

# Setting, method, coarsest resolution, suite levels, levels of the publication.
SWEEPS = [
    ('LRMP_reqSMA_4comp_benchmark1', 0, 4, 6, 8),
    ('LRMP_reqSMA_4comp_benchmark1', 3, 2, 3, 4),
    ('LRMP_reqSMA_4comp_benchmark1', 4, 2, 3, 4),
    ('LRMP_reqSMA_4comp_benchmark1', 5, 1, 3, 4),
    ('LRM_langmuir_2comp_benchmark1', 0, 32, 10, 12),
    ('LRM_langmuir_2comp_benchmark1', 3, 8, 7, 8),
    ('LRM_langmuir_2comp_benchmark1', 4, 8, 7, 8),
    ('LRM_langmuir_2comp_benchmark1', 5, 8, 7, 8),
]


# The stored references are named after the resolution they were computed at,
# so a changed name is a sweep that silently stops finding its reference and
# falls back to self-convergence.
REFERENCE_NAMES = [
    ('langmuir', 'RADIAL_FLOW_CYLINDER_SHELL',
     'radial_LRM_langmuir_2comp_benchmark1_DG_P5Z2048.h5'),
    ('langmuir', 'AXIAL_FLOW_FRUSTUM',
     'frustum_LRM_langmuir_2comp_benchmark1_DG_P5Z2048.h5'),
    ('langmuir', 'AXIAL_FLOW_CYLINDER',
     'axial_LRM_langmuir_2comp_benchmark1_DG_P5Z2048.h5'),
    ('sma_lrmp', 'RADIAL_FLOW_CYLINDER_SHELL',
     'radial_LRMP_reqSMA_4comp_benchmark1_DG_P5Z256.h5'),
    ('sma_lrmp', 'AXIAL_FLOW_FRUSTUM',
     'frustum_LRMP_reqSMA_4comp_benchmark1_DG_P5Z256.h5'),
    ('sma_grm', 'RADIAL_FLOW_CYLINDER_SHELL',
     'radial_GRM_reqSMA_4comp_benchmark1_cDG_P5Z64_DGexInt_parP5parZ16.h5'),
    ('sma_grm', 'AXIAL_FLOW_FRUSTUM',
     'frustum_GRM_reqSMA_4comp_benchmark1_cDG_P5Z64_DGexInt_parP5parZ16.h5'),
]


def benchmarks_of(setting):
    return [registry.get(name) for name in gp.registered_names()
            if registry.get(name).setting == setting]


@pytest.mark.parametrize('setting, geometry, expected', REFERENCE_NAMES)
def test_a_reference_keeps_the_file_name_it_is_stored_under(
        setting, geometry, expected):

    path = gp.geometry_reference_path(setting, geometry, 'data')

    assert os.path.basename(path) == expected
    assert os.path.dirname(path).endswith(gp.GEOMETRY_REFERENCE_SUBDIR)


@pytest.mark.parametrize('setting, geometry', [
    ('langmuir', 'AXIAL_FLOW_FRUSTUM'),
    ('sma_lrmp', 'RADIAL_FLOW_CYLINDER_SHELL'),
])
def test_a_reference_is_left_out_without_a_data_directory(setting, geometry):

    assert gp.geometry_reference_simulation(setting, geometry, None) is None


def test_an_unknown_setting_or_geometry_is_refused():

    with pytest.raises(ValueError):
        gp.geometry_reference('sma_lrm', 'AXIAL_FLOW_FRUSTUM')

    with pytest.raises(ValueError):
        gp.geometry_reference('sma_lrmp', 'AXIAL_FLOW_CONE')


def test_both_settings_run_in_both_geometries():

    assert len(gp.registered_names()) == 16
    assert [benchmark.setting
            for benchmark in registry.select(gp.registered_names())][::4] \
        == SETTINGS


@pytest.mark.parametrize('setting', SETTINGS)
def test_every_method_of_a_setting_shares_its_convergence_file(setting):

    benchmarks = benchmarks_of(setting)

    assert len(benchmarks) == len(gp.METHODS)
    assert {benchmark.files for benchmark in benchmarks} == {setting}
    assert [benchmark.name for benchmark in benchmarks] \
        == [setting + '_' + gp.method_tag(method) for method in gp.METHODS]


@pytest.mark.parametrize('setting', SETTINGS)
def test_the_methods_of_a_setting_are_told_apart_by_their_group(setting):

    groups = []

    for benchmark in benchmarks_of(setting):
        config = build(benchmark.model, resolved_levels(benchmark)[0],
                       **benchmark.model_kwargs)
        groups.append(method_name(benchmark, config['input']))

    assert groups == ['FVWENO3', 'exIntDG_P3', 'exIntDG_P4', 'exIntDG_P5']


@pytest.mark.parametrize('setting,method,n_elem,n_levels,n_full', SWEEPS)
def test_the_sweeps_are_the_ones_of_the_publication(
        setting, method, n_elem, n_levels, n_full):

    for prefix in ('radial', 'frustum'):
        benchmark = registry.get(
            prefix + '_' + setting + '_' + gp.method_tag(method))

        assert benchmark.levels() == n_levels
        assert benchmark.levels(full_refinement=True) == n_full
        assert benchmark.levels(small_test=True) == 3

        axis, levels = refinement_axes(
            benchmark, resolved_levels(benchmark))['ax']

        assert axis == method
        assert levels == [n_elem * 2**step for step in range(n_levels)]


def test_a_sweep_runs_one_level_more_when_it_makes_its_own_reference():

    for name in gp.registered_names():
        benchmark = registry.get(name)

        assert benchmark.levels(has_reference=False) == benchmark.levels() + 1
        assert benchmark.levels(small_test=True, has_reference=False) == 4


@pytest.mark.parametrize('setting', SETTINGS)
def test_a_setting_measures_every_method_against_one_reference(setting):

    references = {id(benchmark.reference('data'))
                  for benchmark in benchmarks_of(setting)}

    assert len(references) == 1
    assert references != {id(None)}


def test_neither_geometry_takes_the_collocation_operator():

    for name in gp.registered_names():
        benchmark = registry.get(name)
        discretization = build(
            benchmark.model, resolved_levels(benchmark)[0],
            **benchmark.model_kwargs)['input']['model'][
                'unit_' + benchmark.unit_id]['discretization']

        if discretization['SPATIAL_METHOD'] == 'DG':
            assert discretization['USE_COLLOCATION_DG'] == 0
        else:
            assert 'USE_COLLOCATION_DG' not in discretization


def test_the_tolerances_follow_the_absolute_one():

    for name in gp.registered_names():
        benchmark = registry.get(name)
        tolerances = benchmark.baseline['solver']['time_integrator']
        expected = 1e-12 if 'reqSMA' in name else 1e-10

        assert tolerances['ABSTOL'] == expected
        assert tolerances['RELTOL'] == tolerances['ALGTOL'] == expected * 100
