# -*- coding: utf-8 -*-

import numpy as np
import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark.discretization import values_at
from src.benchmark.model import build
from src.benchmark.runner import method_name, refinement_axes, resolved_levels
from src.benchmark.settings import transport_convdisp as tc
from src.benchmark_models import transport_grids


# Study, its setting, and the methods it sweeps in order.
STUDIES = {
    'AXIAL': ('COL1D_transport_1comp_benchmark1',
              ['WENO2', 'WENO3', 'WENO3nonEq', 'KOREN', 'DGP3']),
    'RADIAL': ('COL1D_radTransport_1comp_benchmark1',
               ['WENO2', 'WENO3', 'WENO3nonEq', 'KOREN']),
    'FRUSTUM': ('COL1D_frustumTransport_1comp_benchmark1',
                ['WENO2', 'WENO3', 'WENO3nonEq', 'KOREN']),
    'TWO_DIMENSIONAL': ('COL2D_transport_1comp_benchmark1',
                        ['WENO3', 'WENO3nonEq', 'KOREN', 'KORENnonEq']),
    'MCT': ('MCT_transport_1comp_benchmark1',
            ['WENO3', 'WENO3nonEq', 'KOREN', 'KORENnonEq']),
}

GROUPS = {
    'WENO2': 'FVWENO2', 'WENO3': 'FVWENO3', 'WENO3nonEq': 'FVWENO3nonEq',
    'KOREN': 'FVKOREN', 'KORENnonEq': 'FVKORENnonEq', 'DGP3': 'DG_P3',
}

LEVELS = {'AXIAL': 10, 'RADIAL': 10, 'FRUSTUM': 10,
          'TWO_DIMENSIONAL': 7, 'MCT': 8}


@pytest.mark.parametrize('study', sorted(STUDIES))
def test_every_method_of_a_study_writes_one_convergence_file(study):

    setting, methods = STUDIES[study]
    benchmarks = [registry.get(name) for name in getattr(tc, study)]

    assert len(benchmarks) == len(methods)
    assert {benchmark.setting for benchmark in benchmarks} == {setting}
    assert len({benchmark.files for benchmark in benchmarks}) == len(methods)


@pytest.mark.parametrize('study', sorted(STUDIES))
def test_every_method_is_its_own_group(study):

    _, methods = STUDIES[study]
    groups = []

    for name, method in zip(getattr(tc, study), methods):
        benchmark = registry.get(name)
        config = build(benchmark.model, resolved_levels(benchmark)[0],
                       **benchmark.model_kwargs)
        groups.append(method_name(benchmark, config['input']))

    assert groups == [GROUPS[method] for method in methods]


@pytest.mark.parametrize('study', sorted(STUDIES))
def test_the_sweep_doubles_from_eight(study):

    for name in getattr(tc, study):
        benchmark = registry.get(name)
        method, levels = refinement_axes(
            benchmark, resolved_levels(benchmark))['ax']

        if name.endswith('DGP3_benchmark1'):
            assert (method, levels) == (3, [2, 4, 8, 16, 32, 64])
            continue

        assert method == 0
        assert levels == [8 * 2**step for step in range(LEVELS[study])]
        assert benchmark.levels(small_test=True) == 3


def test_a_non_equidistant_benchmark_writes_the_faces_of_its_grid():

    for name in tc.AXIAL + tc.RADIAL + tc.FRUSTUM + tc.MCT:
        benchmark = registry.get(name)
        level = resolved_levels(benchmark)[0]
        discretization = build(benchmark.model, level,
                               **benchmark.model_kwargs)[
                                   'input']['model']['unit_001']['discretization']

        assert values_at(
            level, 'model/unit_001/discretization/GRID_FACES') == []

        if 'nonEq' in name:
            assert len(discretization['GRID_FACES']) == 9
            assert discretization['DISC_TYPE'] == 'USER_DEFINED'
        else:
            assert 'GRID_FACES' not in discretization


def test_the_two_dimensional_study_puts_its_faces_on_the_axial_grid():
    """A 2D column takes its axial faces under the direction they belong to."""

    for name in tc.TWO_DIMENSIONAL:
        benchmark = registry.get(name)
        discretization = build(
            benchmark.model, resolved_levels(benchmark)[0],
            **benchmark.model_kwargs)['input']['model']['unit_001'][
                'discretization']

        assert discretization['RADIAL_NCOL'] == 2
        assert ('AXIAL_GRID_FACES' in discretization) == ('nonEq' in name)
        assert 'GRID_FACES' not in discretization

        if 'nonEq' in name:
            assert discretization['AXIAL_DISC_TYPE'] == 'USER_DEFINED'
            assert len(discretization['AXIAL_GRID_FACES']) == \
                discretization['AXIAL_NCOL'] + 1


def test_the_radial_direction_of_the_two_dimensional_study_stays_coarse():

    benchmark = registry.get(tc.TWO_DIMENSIONAL[0])
    levels = resolved_levels(benchmark)

    assert refinement_axes(benchmark, levels)['rad'] == (0, [2] * len(levels))


def test_the_mixed_study_sweeps_every_pair_of_operators():

    pairs = []

    for name in tc.MIXED:
        benchmark = registry.get(name)
        axes = refinement_axes(benchmark, resolved_levels(benchmark))
        pairs.append((axes['ax'][0], axes['par'][0]))
        assert axes['ax'][1] == [8, 16, 32, 64, 128]
        assert axes['par'][1] == [1, 2, 4, 8, 16]
        assert benchmark.setting == tc.MIXED_SETTING

    assert pairs == [(0, 0), (3, 3), (3, 0), (0, 3)]


def test_the_grid_of_a_shell_is_equivolume():

    unit = {'geometry': 'CYLINDER_ANNULUS',
            'cross_section_area_outer': 2.0 * np.pi * 3.0,
            'cylinder_height': 1.0,
            'bed_length': 2.0}

    faces = transport_grids.grid_faces(
        unit, transport_grids.grid_radial_equivolume, 4)

    # The faces are normalized, the shell itself runs from r = 1 to r = 3.
    radii = 1.0 + 2.0 * faces

    assert faces[0] == pytest.approx(0.0)
    assert faces[-1] == pytest.approx(1.0)
    assert np.diff(radii**2) == pytest.approx([2.0] * 4)


def test_a_grid_needs_a_geometry_it_knows():

    with pytest.raises(Exception, match='Uknown unit geometry'):
        transport_grids.grid_faces(
            {'unit_type': 'STIRRED_TANK'}, transport_grids.grid_equidistant, 4)


def test_the_cell_count_comes_from_the_operator():

    assert transport_grids.cell_count(
        {'discretization': {'SPATIAL_METHOD': 'FV', 'NCOL': 7}}) == 7
    assert transport_grids.cell_count(
        {'discretization': {'SPATIAL_METHOD': 'DG', 'NELEM': 5}}) == 5
