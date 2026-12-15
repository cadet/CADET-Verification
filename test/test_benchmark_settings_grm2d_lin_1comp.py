# -*- coding: utf-8 -*-

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.model import build
from src.benchmark.runner import resolved_levels
from src.benchmark.settings import grm2d_lin_1comp


COLUMN = grm2d_lin_1comp.COLUMN
PARTICLE = grm2d_lin_1comp.PARTICLE


@pytest.fixture(params=[True, False])
def small_test(request):

    return request.param


def test_a_run_holds_the_six_established_settings(small_test):

    names = grm2d_lin_1comp.registered_names(small_test=small_test)

    assert len(names) == 6
    assert names[:5] == [name for name, _, _ in grm2d_lin_1comp.SETTINGS]
    assert names[5] == ('2DGRM2parType3Zone_1Comp' if small_test
                        else '2DGRM4parType3Zone_1Comp')


def test_the_two_readings_share_a_setting_and_differ_in_the_unit():

    at_outlet = registry.get('2DGRM3Zone_dynLin_1Comp')
    at_column = registry.get('2DGRM3Zone_dynLin_1Comp_radialOutlet')

    assert at_outlet.setting == at_column.setting

    assert at_outlet.unit_id == at_column.unit_id == '000'
    assert at_outlet.solution_unit == '004'
    assert at_column.solution_unit == '000'

    assert at_outlet.which == 'outlet'
    assert at_column.which == 'radial_outlet'


def test_the_three_directions_are_refined_at_once(small_test):

    benchmark = registry.get('2DGRM3Zone_noBnd_1Comp')
    levels = resolved_levels(benchmark, small_test=small_test)

    assert len(levels) == (4 if small_test else 5)

    assert [values_at(level, COLUMN + 'AXIAL_NCOL')[0] for level in levels] == \
        [4, 8, 16, 32] + ([] if small_test else [64])
    assert [values_at(level, COLUMN + 'RADIAL_NCOL')[0] for level in levels] == \
        [3, 6, 12, 24] + ([] if small_test else [48])
    assert [values_at(level, PARTICLE + 'NCELLS')[0] for level in levels] == \
        [2, 4, 8, 16] + ([] if small_test else [32])


def test_every_particle_type_is_refined():

    benchmark = registry.get('2DGRM4parType3Zone_1Comp')
    finest = resolved_levels(benchmark)[-1]

    assert values_at(finest, PARTICLE + 'NCELLS') == [32] * 4


def test_the_radial_resolution_decides_the_number_of_ports():

    benchmark = registry.get('2DGRM3Zone_noBnd_1Comp')
    levels = resolved_levels(benchmark)

    for level in levels[:2]:
        config = build(benchmark.model, level, **benchmark.model_kwargs)
        n_rad = values_at(level, COLUMN + 'RADIAL_NCOL')[0]
        units = [key for key in config['input']['model']
                 if str(key).startswith('unit_')]

        # The column, one inlet per radial zone, and one outlet per zone.
        assert len(units) == 1 + 2 * grm2d_lin_1comp.RADIAL_ZONES

        connections = config['input']['model']['connections']['switch_000'][
            'CONNECTIONS']
        assert len(connections) % 7 == 0
        assert n_rad >= grm2d_lin_1comp.RADIAL_ZONES
