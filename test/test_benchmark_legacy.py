# -*- coding: utf-8 -*-

import pytest

import src.bench_func as bench_func
from src.benchmark import legacy, registry, settings  # noqa: F401


ROWS = ('cadet_config_jsons', 'cadet_config_names', 'include_sens',
        'ref_files', 'unit_IDs', 'refinement_ID', 'which', 'idas_abstol',
        'ax_methods', 'ax_discs', 'par_methods', 'par_discs',
        'rad_methods', 'rad_discs', 'disc_refinement_functions')


@pytest.fixture
def config():

    return legacy.benchmark_config(
        [registry.get('LRM_dynLin_1comp_benchmark1_DG'),
         registry.get('GRM_dynLin_1comp_benchmark1_DG')])


def test_every_row_has_one_entry_per_benchmark(config):

    assert sorted(config) == sorted(ROWS)
    assert all(len(config[key]) == 2 for key in ROWS)


def test_the_names_are_the_setting_names(config):
    # The setting, not the benchmark: the methods of one model share a json.

    assert config['cadet_config_names'] == ['LRM_dynLin_1comp_benchmark1',
                                            'GRM_dynLin_1comp_benchmark1']


def test_the_axes_are_read_back_out_of_the_discretizations(config):

    assert config['ax_methods'] == [[3], [3]]
    assert config['ax_discs'] == [[[1, 2, 4, 8, 16, 32, 64, 128]],
                                  [[8, 16, 32, 64, 128]]]
    assert config['par_methods'] == [[None], [3]]
    assert config['par_discs'] == [[None], [[1, 2, 4, 8, 16]]]


def test_the_tolerance_comes_from_the_baseline(config):

    assert config['idas_abstol'] == [[1e-12], [1e-12]]


def test_every_benchmark_brings_its_own_refinement_function(config):
    # Not create_object_from_config: a benchmark builds through its model, so
    # one that has to be rebuilt per level takes the same path as one that does
    # not.

    functions = [row[0] for row in config['disc_refinement_functions']]

    assert all(callable(function) for function in functions)
    assert all(function is not bench_func.create_object_from_config
               for function in functions)
    assert functions[0] is not functions[1]


def test_a_refinement_function_names_the_level_it_builds(config, tmp_path):

    refine = config['disc_refinement_functions'][0][0]

    assert refine(disc_idx=0, output_path=str(tmp_path),
                  only_return_name=True).endswith(
        'LRM_dynLin_1comp_benchmark1_DG_P3Z1.h5')
    assert not list(tmp_path.iterdir())


def test_without_a_reference_path_no_reference_is_loaded(config):

    assert config['ref_files'] == [[None], [None]]


def test_small_test_shortens_every_series():

    config = legacy.benchmark_config(
        [registry.get('GRM_dynLin_1comp_benchmark1_DG')], small_test=True)

    assert config['ax_discs'] == [[[8, 16, 32]]]
    assert config['par_discs'] == [[[1, 2, 4]]]


def test_a_group_can_override_the_sensitivities(config):

    assert config['include_sens'] == [False, False]

    overridden = legacy.benchmark_config(
        [registry.get('LRM_dynLin_1comp_benchmark1_DG')], include_sens=True)

    assert overridden['include_sens'] == [True]


def test_extend_appends_row_by_row(config):

    addition = legacy.benchmark_config(
        [registry.get('LRMP_dynLin_1comp_benchmark1_DG')])

    extended = legacy.extend(config, addition)

    assert extended is config
    assert config['cadet_config_names'] == ['LRM_dynLin_1comp_benchmark1',
                                            'GRM_dynLin_1comp_benchmark1',
                                            'LRMP_dynLin_1comp_benchmark1']


def test_merge_joins_groups_built_apart(config):

    sensitive = legacy.benchmark_config(
        [registry.get('LRMP_dynLin_1comp_benchmark1_DG')], include_sens=True)

    merged = legacy.merge(config, sensitive)

    assert sorted(merged) == sorted(ROWS)
    assert merged['cadet_config_names'] == ['LRM_dynLin_1comp_benchmark1',
                                            'GRM_dynLin_1comp_benchmark1',
                                            'LRMP_dynLin_1comp_benchmark1']
    assert merged['include_sens'] == [False, False, True]


def test_merge_leaves_what_it_merges_alone(config):

    before = list(config['cadet_config_names'])

    legacy.merge(config, legacy.benchmark_config(
        [registry.get('LRMP_dynLin_1comp_benchmark1_DG')]))

    assert config['cadet_config_names'] == before
