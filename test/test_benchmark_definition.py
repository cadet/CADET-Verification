import pytest

from src.benchmark import Benchmark


BASELINE = {
    'unit_001': {
        'discretization': {
            'SPATIAL_METHOD': 'DG', 'POLYDEG': 3, 'NELEM': 8,
            'EXACT_INTEGRATION': 0, 'LINEAR_SOLVER': 'Band',
        },
    },
}


def refine_nelem(baseline, level):
    refined = {'unit_001': {'discretization': dict(
        baseline['unit_001']['discretization'])}}
    refined['unit_001']['discretization']['NELEM'] *= 2 ** level
    return refined


def make(**overrides):

    arguments = dict(
        name='Col1D_dynLin_1comp_DG',
        model=object(),
        baseline=BASELINE,
        refine=refine_nelem,
        n_levels=8,
        reference='CASEMA_reference/LRM_dynLin_1comp_benchmark1.h5',
        transport_model='LRM',
        n_comp=1,
    )
    arguments.update(overrides)

    return Benchmark(**arguments)


def test_levels_follow_the_small_test_flag():

    benchmark = make(n_levels=8, n_levels_small=3)

    assert benchmark.levels(small_test=False) == 8
    assert benchmark.levels(small_test=True) == 3
    assert benchmark.levels() == 8


def test_a_stated_reference_keeps_every_level():

    benchmark = make()

    assert not benchmark.uses_finest_as_reference
    assert make(reference=None).uses_finest_as_reference


def test_two_levels_suffice_against_a_stated_reference():

    make(n_levels=2, n_levels_small=2)

    with pytest.raises(ValueError, match='at least 2 levels'):
        make(n_levels=1, n_levels_small=1)


def test_the_finest_level_as_reference_costs_a_level():

    # Two levels leave exactly one after the reference is taken, and an order of
    # convergence needs two
    with pytest.raises(ValueError, match='at least 3 levels'):
        make(reference=None, n_levels=2, n_levels_small=2)

    make(reference=None, n_levels=3, n_levels_small=3)


def test_a_small_run_may_not_be_longer_than_a_full_one():

    with pytest.raises(ValueError, match='longer than its full run'):
        make(n_levels=3, n_levels_small=4)


def test_the_name_has_to_survive_a_file_name_and_an_artifact_name():

    for name in ('', 'with space', 'with/separator', '.hidden', 'ümlaut'):
        with pytest.raises(ValueError, match='benchmark name'):
            make(name=name)

    for name in ('Col1D_dynLin_1comp_DG', 'radCol1D-lin.1comp', 'a'):
        make(name=name)


def test_a_benchmark_needs_a_baseline_and_a_refinement():

    with pytest.raises(ValueError, match='baseline discretization'):
        make(baseline={})

    with pytest.raises(ValueError, match='callable refinement'):
        make(refine=None)


def test_the_transport_model_and_the_components_are_stated():

    benchmark = make(transport_model='GRM', n_comp=4)

    assert benchmark.transport_model == 'GRM'
    assert benchmark.bound_states == 4
    assert make(n_comp=4, n_bound=0).bound_states == 0

    with pytest.raises(ValueError, match='state its transport model'):
        make(transport_model='')

    with pytest.raises(ValueError, match='at least one component'):
        make(n_comp=0)

    with pytest.raises(ValueError, match='non negative n_bound'):
        make(n_bound=-1)


def test_the_solution_has_to_be_named():

    # Not a closed set: the error computation interprets the name, and the
    # radial and the per port solutions of the 2D models are named there too.
    make(which='bulk')
    make(which='radial_outlet')

    with pytest.raises(ValueError, match='name the solution'):
        make(which='')


def test_the_solution_unit_defaults_to_the_refined_one():

    assert make().solution_unit == make().unit_id
    assert make(unit_id='000', solution_unit_id='004').solution_unit == '004'


def test_a_benchmark_does_not_change_after_construction():

    benchmark = make()

    with pytest.raises(Exception):
        benchmark.n_levels = 4


def test_the_setting_defaults_to_the_name():

    assert make().setting == 'Col1D_dynLin_1comp_DG'


def test_several_benchmarks_can_share_a_setting():

    dg = make(name='Col1D_dynLin_1comp_DG', setting_name='Col1D_dynLin_1comp')
    fv = make(name='Col1D_dynLin_1comp_FV', setting_name='Col1D_dynLin_1comp')

    assert dg.setting == fv.setting == 'Col1D_dynLin_1comp'


def test_the_setting_name_is_checked():

    with pytest.raises(ValueError, match='setting name'):
        make(setting_name='_leading_separator')


def test_the_files_are_named_after_the_setting():

    assert make(setting_name='Col1D_dynLin_1comp').files == 'Col1D_dynLin_1comp'


def test_a_benchmark_can_name_its_files_apart_from_its_setting():
    """Two reconstructions of one operator write the same name otherwise."""

    weno = make(name='COL1D_WENO2', setting_name='COL1D_transport',
                file_prefix='COL1D_transport_WENO2')
    koren = make(name='COL1D_KOREN', setting_name='COL1D_transport',
                 file_prefix='COL1D_transport_KOREN')

    assert weno.setting == koren.setting == 'COL1D_transport'
    assert weno.files != koren.files


def test_the_file_prefix_is_checked():

    with pytest.raises(ValueError, match='file prefix'):
        make(file_prefix='_leading_separator')


def test_a_study_can_state_more_levels_than_a_run_affords():

    benchmark = make(n_levels=6, n_levels_full=8)

    assert benchmark.levels() == 6
    assert benchmark.levels(full_refinement=True) == 8
    assert benchmark.levels(small_test=True) == 3
    assert benchmark.levels(small_test=True, full_refinement=True) == 3


def test_a_full_run_defaults_to_the_run():

    benchmark = make(n_levels=6)

    assert benchmark.n_levels_full is None
    assert benchmark.levels(full_refinement=True) == 6


def test_a_study_cannot_be_shorter_than_the_run_taken_from_it():

    with pytest.raises(ValueError, match='levels of a study of'):
        make(n_levels=6, n_levels_full=4)


def test_a_benchmark_can_spend_a_level_on_a_missing_reference():

    benchmark = make(n_levels=6, extra_level_without_reference=True)

    assert benchmark.levels() == 6
    assert benchmark.levels(has_reference=False) == 7
    assert benchmark.levels(small_test=True, has_reference=False) == 4


def test_a_missing_reference_costs_nothing_unless_a_benchmark_says_so():

    assert make(n_levels=6).levels(has_reference=False) == 6
