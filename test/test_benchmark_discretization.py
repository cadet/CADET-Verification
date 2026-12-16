import copy

import pytest

from src.benchmark.discretization import (
    applies_to_configuration,
    chain,
    combine,
    dyadic,
    on_configuration,
    override,
    resolve,
    scale,
    sequence,
    set_in,
    update_in,
    values_at,
)


def baseline():

    return {
        'model': {
            'unit_001': {
                'discretization': {
                    'SPATIAL_METHOD': 'DG', 'POLYDEG': 3, 'NELEM': 8,
                    'EXACT_INTEGRATION': 0, 'LINEAR_SOLVER': 'Band',
                },
                'particle_type_000': {
                    'discretization': {
                        'SPATIAL_METHOD': 'DG', 'PAR_POLYDEG': 3, 'PAR_NELEM': 1},
                },
                'particle_type_001': {
                    'discretization': {
                        'SPATIAL_METHOD': 'DG', 'PAR_POLYDEG': 3, 'PAR_NELEM': 2},
                },
            },
            'unit_002': {
                'discretization': {
                    'SPATIAL_METHOD': 'DG', 'POLYDEG': 4, 'NELEM': 4,
                    'LINEAR_SOLVER': 'Band'},
            },
        },
        'solver': {
            'time_integrator': {
                'ABSTOL': 1e-8, 'RELTOL': 1e-6, 'ALGTOL': 1e-6},
        },
    }


def test_a_path_reaches_one_value():

    assert values_at(baseline(), 'model/unit_001/discretization/NELEM') == [8]


def test_a_wildcard_reaches_every_unit_and_every_particle_type():

    assert sorted(values_at(baseline(), 'model/unit_*/discretization/LINEAR_SOLVER')) \
        == ['Band', 'Band']
    assert sorted(values_at(
        baseline(), 'model/unit_001/particle_type_*/discretization/PAR_NELEM')) == [1, 2]


def test_a_path_is_matched_case_insensitively():

    assert values_at(baseline(), 'Model/UNIT_001/Discretization/nelem') == [8]


def test_setting_a_value_leaves_the_original_alone():

    original = baseline()
    updated = set_in(original, 'model/unit_001/discretization/NELEM', 64)

    assert values_at(updated, 'model/unit_001/discretization/NELEM') == [64]
    assert values_at(original, 'model/unit_001/discretization/NELEM') == [8]


def test_setting_through_a_wildcard_reaches_every_match():

    updated = set_in(baseline(), 'model/unit_*/discretization/LINEAR_SOLVER', 'SparseLU')

    assert values_at(updated, 'model/unit_*/discretization/LINEAR_SOLVER') \
        == ['SparseLU', 'SparseLU']


def test_a_path_that_matches_nothing_is_an_error():

    with pytest.raises(KeyError, match='NELEMS'):
        set_in(baseline(), 'model/unit_001/discretization/NELEMS', 16)

    with pytest.raises(KeyError, match='unit_003'):
        set_in(baseline(), 'model/unit_003/discretization/NELEM', 16)

    # A wildcard that matches nothing is just as wrong
    with pytest.raises(KeyError, match='particle_type'):
        set_in(baseline(), 'model/unit_002/particle_type_*/discretization/PAR_NELEM', 1)

    set_in(baseline(), 'model/unit_001/discretization/NELEMS', 16, required=False)


def test_creating_writes_a_key_the_baseline_leaves_out():

    updated = set_in(baseline(), 'model/unit_001/discretization/FV_ARROW_HEAD',
                     0, create=True)

    assert values_at(updated, 'model/unit_001/discretization/FV_ARROW_HEAD') == [0]
    assert values_at(updated, 'model/unit_002/discretization/FV_ARROW_HEAD') == []


def test_creating_through_a_wildcard_reaches_every_group_of_the_path():

    updated = set_in(baseline(), 'model/unit_*/discretization/FV_ARROW_HEAD',
                     1, create=True)

    assert values_at(updated, 'model/unit_*/discretization/FV_ARROW_HEAD') == [1, 1]

    # Only the groups the path names: a particle type is a level deeper
    assert values_at(
        updated, 'model/unit_001/particle_type_*/discretization/FV_ARROW_HEAD') == []


def test_creating_overwrites_a_key_that_is_there_without_minding_its_case():

    updated = set_in(baseline(), 'model/unit_001/discretization/linear_solver',
                     'SparseLU', create=True)

    assert values_at(updated, 'model/unit_001/discretization/LINEAR_SOLVER') \
        == ['SparseLU']
    assert 'linear_solver' not in updated['model']['unit_001']['discretization']


def test_creating_needs_the_group_it_writes_into_and_a_plain_key():

    with pytest.raises(KeyError, match='unit_003'):
        set_in(baseline(), 'model/unit_003/discretization/LINEAR_SOLVER',
               'SparseLU', create=True)

    with pytest.raises(ValueError, match='cannot be a pattern'):
        set_in(baseline(), 'model/unit_001/discretization/LINEAR_*',
               'SparseLU', create=True)


def test_creating_groups_brings_the_groups_of_the_path_along():

    updated = set_in(baseline(),
                     'model/unit_*/particle_type_000/adsorption/IS_KINETIC',
                     0, create_groups=True)

    assert values_at(
        updated, 'model/unit_*/particle_type_000/adsorption/IS_KINETIC') == [0, 0]

    # The group that was there keeps what it holds
    assert values_at(
        updated, 'model/unit_001/particle_type_000/discretization/PAR_NELEM') == [1]

    # and only the groups the path names are created
    assert 'adsorption' not in updated['model']['unit_001']['particle_type_001']


def test_creating_groups_still_cannot_invent_a_name_for_a_wildcard():

    updated = set_in(baseline(), 'model/unit_003/discretization/NELEM', 2,
                     create_groups=True)

    assert values_at(updated, 'model/unit_003/discretization/NELEM') == [2]

    with pytest.raises(KeyError, match='particle_type_'):
        set_in(baseline(), 'model/unit_002/particle_type_*/adsorption/IS_KINETIC',
               0, create_groups=True)


def test_creating_groups_refuses_to_walk_through_a_value():

    with pytest.raises(ValueError, match='needs to be a group'):
        set_in(baseline(), 'model/unit_001/discretization/NELEM/IS_KINETIC',
               0, create_groups=True)


def test_a_variant_can_write_an_option_outside_the_discretization():

    variant = override(
        {'model/unit_*/particle_type_000/adsorption/IS_KINETIC': 1},
        create_groups=True)

    resolved = resolve(baseline(), variant=variant)

    assert values_at(
        resolved,
        'model/unit_*/particle_type_000/adsorption/IS_KINETIC') == [1, 1]

    # create alone insists on the group, which is what keeps a typo an error
    with pytest.raises(KeyError, match='adsorption'):
        resolve(baseline(), variant=override(
            {'model/unit_*/particle_type_000/adsorption/IS_KINETIC': 1},
            create=True))


def test_an_empty_path_is_rejected():

    with pytest.raises(ValueError, match='may not be empty'):
        values_at(baseline(), '')


def test_update_in_sees_the_current_value():

    updated = update_in(baseline(), 'model/unit_*/discretization/NELEM',
                        lambda value: value * 3)

    assert sorted(values_at(updated, 'model/unit_*/discretization/NELEM')) == [12, 24]


def test_a_dyadic_sweep_doubles_from_the_baseline():

    refine = dyadic('model/unit_001/discretization/NELEM')

    for level, expected in enumerate([8, 16, 32, 64]):
        resolved = resolve(baseline(), refine, level)
        assert values_at(resolved, 'model/unit_001/discretization/NELEM') == [expected]

    assert values_at(resolve(baseline(), dyadic('model/unit_001/discretization/NELEM', 3), 2),
                     'model/unit_001/discretization/NELEM') == [72]


def test_a_refinement_does_not_consume_the_baseline():

    original = baseline()
    untouched = copy.deepcopy(original)
    refine = dyadic('model/unit_001/discretization/NELEM')

    for level in range(4):
        resolve(original, refine, level)

    assert original == untouched


def test_a_stated_sweep_walks_its_values():

    refine = sequence('model/unit_001/discretization/POLYDEG', [2, 3, 4, 5])

    assert values_at(resolve(baseline(), refine, 2),
                     'model/unit_001/discretization/POLYDEG') == [4]

    with pytest.raises(IndexError, match='outside the 4 values'):
        resolve(baseline(), refine, 4)


def test_refinements_combine_to_move_more_than_one_axis():

    refine = combine(
        dyadic('model/unit_001/discretization/NELEM'),
        dyadic('model/unit_001/particle_type_*/discretization/PAR_NELEM'),
    )

    resolved = resolve(baseline(), refine, 2)

    assert values_at(resolved, 'model/unit_001/discretization/NELEM') == [32]
    assert sorted(values_at(
        resolved, 'model/unit_001/particle_type_*/discretization/PAR_NELEM')) == [4, 8]


def test_a_variant_is_applied_after_the_refinement():

    refine = dyadic('model/unit_001/discretization/NELEM')
    variant = override({'model/unit_*/discretization/LINEAR_SOLVER': 'SparseLU'})

    resolved = resolve(baseline(), refine, 3, variant)

    assert values_at(resolved, 'model/unit_001/discretization/NELEM') == [64]
    assert values_at(resolved, 'model/unit_*/discretization/LINEAR_SOLVER') \
        == ['SparseLU', 'SparseLU']


def test_a_variant_may_reach_a_particle_subgroup_and_several_units():

    variant = override({
        'model/unit_*/discretization/LINEAR_SOLVER': 'SparseLU',
        'model/unit_001/particle_type_*/discretization/SPATIAL_METHOD': 'FV',
        'model/unit_002/discretization/POLYDEG': 2,
    })

    resolved = resolve(baseline(), variant=variant)

    assert values_at(resolved,
                     'model/unit_001/particle_type_*/discretization/SPATIAL_METHOD') \
        == ['FV', 'FV']
    assert values_at(resolved, 'model/unit_002/discretization/POLYDEG') == [2]


def test_a_variant_can_write_an_option_the_baseline_leaves_to_the_default():

    variant = override(
        {'model/unit_*/discretization/FV_ARROW_HEAD_OPTIMIZATION': 0,
         'model/unit_*/discretization/LINEAR_SOLVER': 'SparseLU'},
        create=True)

    resolved = resolve(baseline(), variant=variant)

    assert values_at(
        resolved, 'model/unit_*/discretization/FV_ARROW_HEAD_OPTIMIZATION') == [0, 0]
    assert values_at(resolved, 'model/unit_*/discretization/LINEAR_SOLVER') \
        == ['SparseLU', 'SparseLU']

    with pytest.raises(KeyError, match='FV_ARROW_HEAD_OPTIMIZATION'):
        resolve(baseline(), variant=override(
            {'model/unit_*/discretization/FV_ARROW_HEAD_OPTIMIZATION': 0}))


def test_the_time_integration_tolerance_is_reached_the_same_way():

    # It is part of the discretization, so it needs no mechanism of its own
    refine = combine(
        dyadic('model/unit_001/discretization/NELEM'),
        dyadic('solver/time_integrator/ABSTOL', factor=0.1),
        dyadic('solver/time_integrator/RELTOL', factor=0.1),
    )

    resolved = resolve(baseline(), refine, 2)

    assert values_at(resolved, 'model/unit_001/discretization/NELEM') == [32]
    assert values_at(resolved, 'solver/time_integrator/ABSTOL') == \
        pytest.approx([1e-10])
    assert values_at(resolved, 'solver/time_integrator/ALGTOL') == [1e-6]


def test_resolving_without_a_refinement_copies_the_baseline():

    original = baseline()
    resolved = resolve(original)

    assert resolved == original
    assert resolved is not original


def test_a_series_scales_what_is_already_there():

    variant = scale({'model/unit_001/discretization/NELEM': 4})
    resolved = variant(baseline())

    assert values_at(resolved, 'model/unit_001/discretization/NELEM') == [32]


def test_scaling_reaches_every_entry_of_a_sequence():

    tree = {'adsorption': {'LIN_KA': [1.0, 2.5], 'LIN_KD': 0.5}}
    resolved = scale({'adsorption/LIN_KA': 10, 'adsorption/LIN_KD': 10})(tree)

    assert resolved['adsorption']['LIN_KA'] == pytest.approx([10.0, 25.0])
    assert resolved['adsorption']['LIN_KD'] == pytest.approx(5.0)
    assert tree['adsorption']['LIN_KA'] == [1.0, 2.5]


def test_scaling_passes_over_what_a_setting_does_not_have():
    """One sweep runs over binding models that name their rates differently."""

    tree = {'adsorption': {'LIN_KA': 2.0}}

    assert scale({'adsorption/SMA_KA': 10})(tree) == tree

    with pytest.raises(KeyError, match='SMA_KA'):
        scale({'adsorption/SMA_KA': 10}, required=True)(tree)


def test_scaling_refuses_what_is_not_a_number():

    with pytest.raises(ValueError, match='Band'):
        scale({'model/unit_001/discretization/LINEAR_SOLVER': 10})(baseline())


def test_a_series_on_the_configuration_is_left_out_of_the_discretization():
    """It reads what the model declares, which a baseline does not carry."""

    variant = on_configuration(
        override({'model/unit_*/discretization/LINEAR_SOLVER': 'SparseLU'}))

    assert applies_to_configuration(variant)
    assert resolve(baseline(), variant=variant) == baseline()
    assert values_at(variant(baseline()),
                     'model/unit_*/discretization/LINEAR_SOLVER') \
        == ['SparseLU', 'SparseLU']


def test_a_plain_series_still_reaches_the_discretization():

    variant = override({'model/unit_*/discretization/LINEAR_SOLVER': 'SparseLU'})

    assert not applies_to_configuration(variant)
    assert values_at(resolve(baseline(), variant=variant),
                     'model/unit_*/discretization/LINEAR_SOLVER') \
        == ['SparseLU', 'SparseLU']


def test_a_chain_applies_its_steps_in_order():

    variant = chain(override({'model/unit_001/discretization/NELEM': 10}),
                    scale({'model/unit_001/discretization/NELEM': 3}))

    assert values_at(variant(baseline()),
                     'model/unit_001/discretization/NELEM') == [30]


def test_a_chain_with_one_step_on_the_configuration_is_one_on_it():
    """The steps of a series are applied together or not at all."""

    variant = chain(override({'model/unit_001/discretization/NELEM': 10}),
                    on_configuration(
                        scale({'model/unit_001/discretization/NELEM': 3})))

    assert applies_to_configuration(variant)
    assert resolve(baseline(), variant=variant) == baseline()
