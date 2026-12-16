import os
import types

import pytest
from cadet import Cadet

from src.benchmark import Benchmark
from src.benchmark.discretization import (
    combine,
    dyadic,
    on_configuration,
    override,
    scale,
    values_at,
)
from src.benchmark.runner import (
    compared_simulations,
    convergence_name,
    method_name,
    reference_solution,
    refinement_axes,
    resolved_levels,
    self_reference_name,
    sensitivity_names,
    series_reference,
    spare_level,
    simulation,
)


@pytest.fixture
def cadet_path():
    """An installation to attach the written configurations to.

    CADET_INSTALL_PATH names one explicitly; otherwise the one on the PATH is
    used, and the test is skipped where there is none.
    """

    stated = os.environ.get('CADET_INSTALL_PATH')

    if stated:
        return stated

    try:
        Cadet()
    except Exception:
        pytest.skip("No CADET installation available")

    return None


def baseline():

    return {
        'model': {
            'unit_001': {
                'discretization': {
                    'SPATIAL_METHOD': 'DG', 'POLYDEG': 3, 'NELEM': 8,
                    'USE_COLLOCATION_DG': 1, 'LINEAR_SOLVER': 'Band'},
                'particle_type_000': {
                    'discretization': {
                        'SPATIAL_METHOD': 'DG', 'PAR_POLYDEG': 3,
                        'PAR_NELEM': 1, 'DISC_TYPE': 'EQUIDISTANT'}},
            },
        },
        'solver': {'time_integrator': {'ABSTOL': 1e-8}},
    }


def configuration(**kwargs):

    return {
        'input': {
            'model': {
                'nunits': 2,
                'unit_001': {
                    'UNIT_TYPE': 'GENERAL_RATE_MODEL',
                    'discretization': {'SPATIAL_METHOD': 'FV', 'NCOL': 1},
                    'particle_type_000': {'discretization': {'NCELLS': 1}},
                },
            },
            'solver': {'time_integrator': {'ABSTOL': 1e-4}},
            'sensitivity': {'NSENS': 1},
        },
    }


def with_binding(**kwargs):

    config = configuration(**kwargs)
    config['input']['model']['unit_001']['adsorption'] = {
        'is_kinetic': 1, 'LIN_KA': 3.55, 'LIN_KD': 0.5}

    return config


def make(**overrides):

    arguments = dict(
        name='GRM_dynLin_1comp_benchmark1',
        model=types.SimpleNamespace(get_model=configuration),
        baseline=baseline(),
        refine=dyadic('model/unit_001/discretization/NELEM'),
        n_levels=4,
        n_levels_small=3,
        reference='some_reference.h5',
        transport_model='GRM',
        n_comp=1,
    )
    arguments.update(overrides)

    return Benchmark(**arguments)


def test_every_level_is_resolved_from_the_baseline():

    levels = resolved_levels(make())

    assert len(levels) == 4
    assert [values_at(level, 'model/unit_001/discretization/NELEM')[0]
            for level in levels] == [8, 16, 32, 64]


def test_a_small_run_resolves_fewer_levels():

    assert len(resolved_levels(make(), small_test=True)) == 3


def test_a_variant_reaches_every_level():

    variant = override({'model/unit_*/discretization/LINEAR_SOLVER': 'SparseLU'})
    levels = resolved_levels(make(), variant=variant)

    for level in levels:
        assert values_at(
            level, 'model/unit_001/discretization/LINEAR_SOLVER') == ['SparseLU']


def test_the_methods_of_a_setting_share_a_json_and_the_series_do_not():

    benchmark = make(name='GRM_dynLin_1comp_benchmark1_DG',
                     setting_name='GRM_dynLin_1comp_benchmark1')

    assert convergence_name(benchmark) \
        == 'convergence_GRM_dynLin_1comp_benchmark1'
    assert convergence_name(benchmark, 'eigenLU') \
        == 'convergence_GRM_dynLin_1comp_benchmark1_eigenLU'
    assert convergence_name(benchmark, 'eigenLU') \
        != convergence_name(benchmark, 'blockElim')


def test_the_axes_are_read_back_out_of_what_was_resolved():

    benchmark = make(refine=combine(
        dyadic('model/unit_001/discretization/NELEM'),
        dyadic('model/unit_001/particle_type_*/discretization/PAR_NELEM'),
    ))

    axes = refinement_axes(benchmark, resolved_levels(benchmark))

    assert axes['ax'] == (3, [8, 16, 32, 64])
    assert axes['par'] == (3, [1, 2, 4, 8])
    assert axes['rad'] == (None, None)


def test_an_axis_that_is_not_refined_still_reports_its_resolution():

    benchmark = make()
    axes = refinement_axes(benchmark, resolved_levels(benchmark))

    assert axes['par'] == (3, [1, 1, 1, 1])


def test_the_json_group_follows_the_discretization():

    benchmark = make()
    levels = resolved_levels(benchmark)

    assert method_name(benchmark, levels[0]) == 'DG_P3parP3'


def test_the_json_group_distinguishes_a_variant_that_changes_the_method():

    benchmark = make()
    collocation = resolved_levels(benchmark)[0]
    exact = resolved_levels(benchmark, variant=override(
        {'model/unit_001/discretization/USE_COLLOCATION_DG': 0}))[0]

    assert method_name(benchmark, collocation) == 'DG_P3parP3'
    assert method_name(benchmark, exact) == 'exIntDG_P3parP3'


def test_a_simulation_carries_the_resolved_discretization(tmp_path, cadet_path):

    benchmark = make()
    resolved = resolved_levels(benchmark)[2]

    model = simulation(benchmark, resolved, tmp_path, save=False,
                       cadet_path=cadet_path)
    unit = model.root.input['model']['unit_001']

    assert unit['discretization']['NELEM'] == 32
    assert unit['discretization']['SPATIAL_METHOD'] == 'DG'
    assert model.root.input['solver']['time_integrator']['ABSTOL'] == 1e-8
    assert model.filename.endswith('GRM_dynLin_1comp_benchmark1_cDG_P3Z32_GSM_parP3parZ1.h5')


def test_a_variant_separates_the_simulation_files(tmp_path, cadet_path):

    benchmark = make()
    resolved = resolved_levels(benchmark)[0]

    plain = simulation(benchmark, resolved, tmp_path, save=False,
                       cadet_path=cadet_path)
    series = simulation(benchmark, resolved, tmp_path, variant_name='eigenLU',
                        save=False, cadet_path=cadet_path)

    assert plain.filename != series.filename
    assert 'eigenLU' in series.filename


def test_sensitivities_are_dropped_unless_they_are_asked_for(tmp_path, cadet_path):

    resolved = resolved_levels(make())[0]

    without = simulation(make(), resolved, tmp_path, save=False,
                         cadet_path=cadet_path)
    with_sens = simulation(make(include_sens=True), resolved, tmp_path,
                           save=False, cadet_path=cadet_path)

    assert 'sensitivity' not in without.root.input
    assert with_sens.root.input['sensitivity']['NSENS'] == 1


def test_a_run_without_a_compared_series_applies_no_variant():

    # The variant is a function and the name is a string; an empty name must
    # not be mistaken for a variant to apply
    assert len(resolved_levels(make(), variant=None)) == 4


def test_a_benchmark_without_a_reference_gives_up_its_finest_level():

    benchmark = make(reference=None, n_levels=4, n_levels_small=3)

    assert benchmark.uses_finest_as_reference
    assert len(resolved_levels(benchmark)) == 4


def test_a_simulation_is_written_where_it_is_asked_for(tmp_path, cadet_path):

    benchmark = make()
    resolved = resolved_levels(benchmark)[0]

    model = simulation(benchmark, resolved, tmp_path, save=True,
                       cadet_path=cadet_path)

    assert (tmp_path / model.filename.split('/')[-1].split('\\')[-1]).is_file()


def test_a_reference_can_be_looked_up(tmp_path):

    seen = []

    def look_up(data_path):
        seen.append(data_path)
        return 'resolved'

    benchmark = make(reference=look_up)

    assert reference_solution(benchmark, str(tmp_path)) == 'resolved'
    assert seen == [str(tmp_path)]


def test_a_benchmark_without_a_reference_resolves_to_none():

    assert reference_solution(make(reference=None)) is None


def test_a_looked_up_reference_still_affords_the_finest_level():

    assert make(reference=lambda data_path: None).uses_finest_as_reference
    assert make(reference=None).uses_finest_as_reference
    assert not make(reference='a/b.h5').uses_finest_as_reference


def test_a_full_run_resolves_the_levels_of_the_study():

    benchmark = make(n_levels=4, n_levels_full=6)

    assert len(resolved_levels(benchmark)) == 4
    assert len(resolved_levels(benchmark, full_refinement=True)) == 6
    assert len(resolved_levels(benchmark, small_test=True,
                               full_refinement=True)) == 3


def test_a_level_more_is_resolved_when_the_reference_is_missing():

    benchmark = make(n_levels=4, extra_level_without_reference=True)

    assert len(resolved_levels(benchmark)) == 4
    assert len(resolved_levels(benchmark, has_reference=False)) == 5


def test_a_reference_is_left_out_where_the_data_is_not_there():

    benchmark = make(reference='a/b.h5')

    assert reference_solution(benchmark, use_reference=False) is None


def test_the_differentiated_parameters_are_read_off_the_configuration():

    assert sensitivity_names({}) == []
    assert sensitivity_names({'sensitivity': {'NSENS': 0}}) == []
    assert sensitivity_names({'sensitivity': {
        'NSENS': 2,
        'param_000': {'SENS_NAME': 'COL_DISPERSION'},
        'param_001': {'sens_name': 'LIN_KA'},
    }}) == ['COL_DISPERSION', 'LIN_KA']


def test_a_series_that_makes_the_reference_runs_one_level_further():
    """So that the reference is beyond every level any series reports."""

    assert spare_level(make()) == 1
    assert len(resolved_levels(make())) == 4
    assert len(resolved_levels(make(), extra_levels=1)) == 5


def test_a_benchmark_that_already_affords_the_level_adds_none():

    benchmark = make(reference=None, extra_level_without_reference=True)

    assert spare_level(benchmark) == 0
    assert len(resolved_levels(benchmark, has_reference=False)) == 5


def test_a_series_names_the_level_it_makes_its_reference_out_of(
        tmp_path, cadet_path):

    benchmark = make(reference=None)

    name = self_reference_name(benchmark, tmp_path, variant_name='eigenLU',
                               cadet_path=cadet_path,
                               extra_levels=spare_level(benchmark))
    compared = compared_simulations(benchmark, tmp_path,
                                    variant_name='eigenLU',
                                    use_reference=False,
                                    cadet_path=cadet_path,
                                    extra_levels=spare_level(benchmark))

    assert 'Z128' in name
    assert name not in [os.path.basename(entry) for entry in compared]
    assert len(compared) == benchmark.n_levels


def test_a_series_on_the_configuration_reaches_what_the_model_declares(
        tmp_path, cadet_path):
    """It is applied after the build, which is the only place the rates are."""

    benchmark = make(model=types.SimpleNamespace(get_model=with_binding))
    resolved = resolved_levels(benchmark)[0]

    variant = on_configuration(scale({'model/unit_001/adsorption/LIN_KD': 100}))

    model = simulation(benchmark, resolved, tmp_path, save=False,
                       cadet_path=cadet_path, variant=variant)

    assert values_at(model.root.input, 'model/unit_001/adsorption/LIN_KD') \
        == pytest.approx([50.0])
    assert values_at(model.root.input, 'model/unit_001/adsorption/LIN_KA') \
        == [3.55]


def test_a_series_on_the_configuration_does_not_touch_the_discretization():

    variant = on_configuration(scale({'model/unit_001/adsorption/LIN_KD': 100}))

    assert resolved_levels(make(), variant=variant) == resolved_levels(make())


def test_a_series_without_a_reference_has_it_computed():

    assert series_reference(None, make()) is None


def test_a_series_can_take_the_reference_its_benchmark_names(tmp_path):

    benchmark = make(reference=lambda data_path: 'stored')

    assert series_reference(True, benchmark, str(tmp_path)) == 'stored'


def test_a_series_reference_is_looked_up_per_benchmark(tmp_path):
    """Which series a stored solution solves is a question of the setting."""

    seen = []

    def look_up(benchmark, data_path):
        seen.append((benchmark.name, data_path))
        return 'resolved' if benchmark.name.startswith('GRM') else None

    assert series_reference(look_up, make(), str(tmp_path)) == 'resolved'
    assert series_reference(look_up, make(name='LRM_x'), str(tmp_path)) is None
    assert seen == [('GRM_dynLin_1comp_benchmark1', str(tmp_path)),
                    ('LRM_x', str(tmp_path))]
