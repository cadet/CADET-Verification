# -*- coding: utf-8 -*-

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.model import build
from src.benchmark.runner import method_name, refinement_axes, resolved_levels
from src.benchmark.settings import column_systems


# Benchmark, the columns it refines, the unit the error is read at, the levels
# of a full and of a small run, and the convergence group.
EXPECTED = {
    'cyclicSystem1_LRMP_linBnd_1comp': (
        ('001', '002'), '003',
        [1, 2, 4, 8, 16, 32, 64], [1, 2, 4, 8, 16, 32, 64], 'exIntDG_P2'),
    'acyclicSystem1_LRMP_linBnd_1comp': (
        ('002', '003', '004', '005'), '006',
        [4, 8, 16, 32, 64], [4, 8, 16, 32, 64], 'exIntDG_P3'),
    'SMBsystem1_LRM_linBnd_2comp_': (
        ('004', '005', '006', '007', '008', '009', '010', '011'), '003',
        [3, 6, 12, 24, 48, 96], [3, 6, 12], 'exIntDG_P3'),
}


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_sweep_is_the_established_one(name):

    _, _, full, small, _ = EXPECTED[name]
    benchmark = registry.get(name)

    assert refinement_axes(
        benchmark, resolved_levels(benchmark))['ax'] == (
            benchmark.baseline['model']['unit_' + benchmark.unit_id][
                'discretization']['POLYDEG'], full)
    assert refinement_axes(
        benchmark, resolved_levels(benchmark, small_test=True))['ax'][1] == small


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_every_column_is_refined_together(name):

    units, _, full, _, _ = EXPECTED[name]
    benchmark = registry.get(name)

    for level, expected in zip(resolved_levels(benchmark), full):
        resolved = [values_at(level, 'model/unit_' + unit
                              + '/discretization/NELEM')[0] for unit in units]
        assert resolved == [expected] * len(units)


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_error_is_read_at_a_unit_that_is_not_refined(name):

    units, solution_unit, _, _, _ = EXPECTED[name]
    benchmark = registry.get(name)

    assert benchmark.unit_id == units[0]
    assert benchmark.solution_unit == solution_unit
    assert solution_unit not in units


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_convergence_group_keeps_its_name(name):

    _, _, _, _, group = EXPECTED[name]
    benchmark = registry.get(name)
    config = build(benchmark.model, resolved_levels(benchmark)[0],
                   **benchmark.model_kwargs)

    assert method_name(benchmark, config['input']) == group


@pytest.mark.parametrize('name', sorted(EXPECTED))
def test_the_baseline_states_every_column(name):

    units, _, _, _, _ = EXPECTED[name]
    benchmark = registry.get(name)

    assert sorted(benchmark.baseline['model']) == sorted(
        'unit_' + unit for unit in units)

    for unit in units:
        discretization = benchmark.baseline['model'][
            'unit_' + unit]['discretization']
        assert discretization['SPATIAL_METHOD'] == 'DG'
        assert discretization['USE_COLLOCATION_DG'] == 0
        assert set(discretization) >= set(column_systems.COLUMN_COMMON)


def test_each_column_holds_its_own_discretization():
    """A shared dictionary would refine one column several times over."""

    benchmark = registry.get('acyclicSystem1_LRMP_linBnd_1comp')
    groups = [benchmark.baseline['model']['unit_' + unit]['discretization']
              for unit in ('002', '003', '004', '005')]

    assert len({id(group) for group in groups}) == len(groups)
    assert len({id(group['weno']) for group in groups}) == len(groups)


def test_the_networks_build_the_models_they_name():

    for name, system in (('cyclicSystem1_LRMP_linBnd_1comp', 'cyclic'),
                         ('acyclicSystem1_LRMP_linBnd_1comp', 'acyclic'),
                         ('SMBsystem1_LRM_linBnd_2comp_', 'smb')):
        benchmark = registry.get(name)
        assert benchmark.model_kwargs == {'system': system}

        config = build(benchmark.model, resolved_levels(benchmark)[0],
                       **benchmark.model_kwargs)
        units = config['input']['model']

        assert units['nunits'] == len(
            [key for key in units if key.startswith('unit_')])


def test_only_the_smb_converges_against_its_own_finest_level():

    assert registry.get('SMBsystem1_LRM_linBnd_2comp_').reference is None
    assert callable(registry.get('cyclicSystem1_LRMP_linBnd_1comp').reference)
    assert callable(registry.get('acyclicSystem1_LRMP_linBnd_1comp').reference)
