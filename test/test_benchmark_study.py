# -*- coding: utf-8 -*-
"""A study names the benchmarks it measures and the series it compares.

The expected selections are the ones the linear solver benchmark ran before it
was stated as a study, so a changed selection fails here rather than in a run
that quietly measures something else.
"""

import pytest

from src.benchmark import registry, settings  # noqa: F401
from src.benchmark import study
from src.benchmark.discretization import resolve, values_at
from src.benchmark.model import build
from src.benchmark.naming import simulation_name
from src.benchmark.settings import linear_solver
from src.benchmark.study import Study


SOLVER = 'model/unit_*/discretization/LINEAR_SOLVER'
ARROW_HEAD = 'model/unit_*/discretization/FV_ARROW_HEAD_OPTIMIZATION'

AXIAL = ['LRM_dynLin_1comp_benchmark1', 'LRMP_dynLin_1comp_benchmark1',
         'GRM_dynLin_1comp_benchmark1', 'GRMsd_dynLin_1comp_benchmark1',
         'LRM_reqSMA_4comp_benchmark1', 'LRMP_reqSMA_4comp_benchmark1',
         'GRM_reqSMA_4comp_benchmark1', 'GRM_4parTypeLin_4comp_benchmark1',
         'LRM_langmuir_2comp_benchmark1']

RADIAL = ['radLRM_dynLin_1comp_benchmark1', 'radLRMP_dynLin_1comp_benchmark1',
          'radGRM_dynLin_1comp_benchmark1']


def selection(name):

    return [prefix + '_' + name[-2:].upper() for prefix in AXIAL + RADIAL]


@pytest.mark.parametrize('name', ['linear_solver_dg', 'linear_solver_fv'])
def test_a_study_measures_the_chromatography_benchmarks_of_its_method(name):

    assert study.get(name).benchmark_names() == selection(name)


@pytest.mark.parametrize('name', ['linear_solver_dg', 'linear_solver_fv'])
def test_every_benchmark_of_a_study_is_registered(name):

    assert len(registry.select(study.get(name).benchmark_names())) == 12


@pytest.mark.parametrize('name', ['linear_solver_dg', 'linear_solver_fv'])
def test_a_reduced_run_takes_the_two_particle_type_setting(name):

    reduced = study.get(name).benchmark_names(small_test=True)

    assert len(reduced) == 12
    assert any('_2parType' in entry for entry in reduced)
    assert not any('_4parType' in entry for entry in reduced)


def test_the_series_are_the_compared_solvers():

    assert study.get('linear_solver_dg').variant_names() \
        == ['eigenLU', 'blockElim']
    assert study.get('linear_solver_fv').variant_names() \
        == ['arrowHeadFV', 'eigenLU', 'blockElim']


def test_a_selection_restricts_the_series_and_a_typo_is_refused():

    selected = study.get('linear_solver_fv').series('blockElim, arrowHeadFV')

    assert list(selected) == ['blockElim', 'arrowHeadFV']

    assert list(study.get('linear_solver_fv').series('')) \
        == ['arrowHeadFV', 'eigenLU', 'blockElim']

    with pytest.raises(KeyError, match='bandElim'):
        study.get('linear_solver_fv').series('bandElim')


def test_a_study_without_series_runs_one_nameless_one():

    assert Study(name='plain', select=lambda small: []).series() == {'': None}


def test_a_study_keeps_the_stated_reference_unless_it_says_otherwise():
    """Only a study whose series change the model itself may drop it."""

    assert Study(name='plain', select=lambda small: []).use_reference is True
    assert study.get('linear_solver_dg').use_reference is True


@pytest.mark.parametrize('name, expected', [
    ('eigenLU', {'LINEAR_SOLVER': 'SparseLU'}),
    ('blockElim', {'LINEAR_SOLVER': 'Band'}),
])
def test_a_dg_series_writes_its_solver_into_every_level(name, expected):

    benchmark = registry.get('GRM_dynLin_1comp_benchmark1_DG')
    variant = linear_solver.DG_SERIES[name]

    for level in range(benchmark.n_levels):
        resolved = resolve(benchmark.baseline, benchmark.refine, level, variant)
        assert values_at(resolved, SOLVER) == [expected['LINEAR_SOLVER']]


@pytest.mark.parametrize('name, solver, arrow_head', [
    ('arrowHeadFV', [], [1]),
    ('eigenLU', ['SparseLU'], [0]),
    ('blockElim', ['Band'], [0]),
])
def test_an_fv_series_picks_the_unit_operation_and_the_solver(
        name, solver, arrow_head):

    benchmark = registry.get('LRMP_dynLin_1comp_benchmark1_FV')
    resolved = resolve(benchmark.baseline, benchmark.refine, 0,
                       linear_solver.FV_SERIES[name])

    assert values_at(resolved, SOLVER) == solver
    assert values_at(resolved, ARROW_HEAD) == arrow_head


def test_a_series_reaches_the_configuration_and_its_file_name():

    benchmark = registry.get('LRM_dynLin_1comp_benchmark1_DG')

    names = set()

    for name, variant in study.get('linear_solver_dg').series().items():
        resolved = resolve(benchmark.baseline, benchmark.refine, 0, variant)
        config = build(benchmark.model, resolved, **dict(benchmark.model_kwargs))

        assert values_at(config['input'], SOLVER) == [
            'SparseLU' if name == 'eigenLU' else 'Band']

        names.add(simulation_name(benchmark.files, config['input'], variant=name))

    assert len(names) == 2


def test_a_study_needs_a_usable_name_and_selection():

    with pytest.raises(ValueError, match='study name'):
        Study(name='linear solver', select=lambda small: [])

    with pytest.raises(ValueError, match='callable'):
        Study(name='plain', select=['a'])

    with pytest.raises(ValueError, match='file name cannot carry'):
        Study(name='plain', select=lambda small: [],
              variants={'block elim': lambda d: d})


def test_a_study_name_is_announced_once():

    with pytest.raises(ValueError, match='already registered'):
        study.register(Study(name='linear_solver_dg', select=lambda small: []))

    assert 'linear_solver_dg' in study.names()

    with pytest.raises(KeyError, match='linear_solver_xx'):
        study.get('linear_solver_xx')


def compared_study(**overrides):

    arguments = dict(name='rates', select=lambda small_test=False: [],
                     variants={'req': lambda tree: tree,
                               'dyn': lambda tree: tree})
    arguments.update(overrides)

    return Study(**arguments)


def test_a_study_can_name_the_series_that_makes_the_reference():

    selected = compared_study(reference_series='dyn')

    assert selected.producing_series(selected.series()) == 'dyn'
    assert list(selected.series()) == ['dyn', 'req']


def test_a_named_reference_series_comes_along_whatever_is_selected():
    """A run that left it out would have nothing to compare the rest to."""

    selected = compared_study(reference_series='dyn')

    assert list(selected.series('req')) == ['dyn', 'req']
    assert list(selected.series(['req'])) == ['dyn', 'req']


def test_the_first_series_of_a_run_makes_it_where_none_is_named():
    """Series that are one model discretized differently all converge to it."""

    selected = compared_study()

    assert selected.producing_series(selected.series()) == 'req'
    assert selected.producing_series(selected.series('dyn')) == 'dyn'
    assert list(selected.series('dyn')) == ['dyn']


def test_the_series_that_makes_the_reference_has_to_be_one_of_them():

    with pytest.raises(ValueError, match='not one of its'):
        compared_study(reference_series='rapid')


def test_a_series_can_state_the_reference_it_is_measured_against():

    def look_up(benchmark, data_path):
        return None

    selected = compared_study(use_reference=False,
                              references={'dyn': True, 'req': look_up})

    assert selected.reference_of('dyn') is True
    assert selected.reference_of('req') is look_up


def test_a_series_that_states_none_has_its_reference_computed():
    """A reference is something a study may have, not something it needs."""

    assert compared_study().reference_of('dyn') is None
    assert compared_study(references={'req': True}).reference_of('dyn') is None


def test_a_series_that_states_a_reference_does_not_make_one():
    """It has one, so the next series of the run makes the shared one."""

    selected = compared_study(references={'req': True})

    assert selected.producing_series(selected.series()) == 'dyn'


def test_a_stated_reference_has_to_belong_to_a_series():

    with pytest.raises(ValueError, match='not one of its series'):
        compared_study(references={'rapid': True})


def test_a_stated_reference_has_to_be_one_of_the_three_forms():

    with pytest.raises(ValueError, match='neither a path, a callable'):
        compared_study(references={'dyn': 3})


def test_the_series_that_makes_the_reference_cannot_also_state_one():

    with pytest.raises(ValueError, match='cannot be both'):
        compared_study(reference_series='req', references={'req': True})
