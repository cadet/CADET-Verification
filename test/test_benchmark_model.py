import copy
import types

import pytest

from src.benchmark.model import apply_discretization, build


DISCRETIZATION = {
    'model': {
        'unit_001': {
            'discretization': {'SPATIAL_METHOD': 'DG', 'POLYDEG': 3, 'NELEM': 16},
            'particle_type_000': {'discretization': {'PAR_NELEM': 4}},
        },
    },
    'solver': {'time_integrator': {'ABSTOL': 1e-10}},
}


def configuration():

    return {
        'input': {
            'model': {
                'nunits': 3,
                'unit_001': {
                    'UNIT_TYPE': 'GENERAL_RATE_MODEL',
                    'COL_LENGTH': 0.014,
                    'discretization': {'SPATIAL_METHOD': 'FV', 'NCOL': 8},
                    'particle_type_000': {
                        'PAR_RADIUS': 4.5e-5,
                        'discretization': {'PAR_NELEM': 1},
                    },
                },
            },
            'solver': {'time_integrator': {'ABSTOL': 1e-8}},
        },
    }


def test_the_discretization_is_written_into_the_units():

    merged = apply_discretization(configuration(), DISCRETIZATION)
    unit = merged['input']['model']['unit_001']

    assert unit['discretization']['NELEM'] == 16
    assert unit['discretization']['POLYDEG'] == 3
    assert unit['particle_type_000']['discretization']['PAR_NELEM'] == 4


def test_everything_the_discretization_does_not_mention_survives():

    merged = apply_discretization(configuration(), DISCRETIZATION)
    unit = merged['input']['model']['unit_001']

    assert unit['COL_LENGTH'] == 0.014
    assert unit['particle_type_000']['PAR_RADIUS'] == 4.5e-5
    assert merged['input']['model']['nunits'] == 3
    # The tolerance is part of the discretization and is reached by the same path
    assert merged['input']['solver']['time_integrator']['ABSTOL'] == 1e-10

    # The method is replaced rather than merged alongside the old one
    assert unit['discretization']['SPATIAL_METHOD'] == 'DG'
    assert unit['discretization']['NCOL'] == 8


def test_the_configuration_handed_in_is_left_alone():

    original = configuration()
    untouched = copy.deepcopy(original)

    apply_discretization(original, DISCRETIZATION)

    assert original == untouched


def test_keys_are_matched_case_insensitively():

    config = configuration()
    config['input']['model']['unit_001']['DISCRETIZATION'] = \
        config['input']['model']['unit_001'].pop('discretization')

    merged = apply_discretization(config, DISCRETIZATION)

    assert merged['input']['model']['unit_001']['DISCRETIZATION']['NELEM'] == 16
    assert 'discretization' not in merged['input']['model']['unit_001']


def test_a_configuration_without_an_input_group_is_rejected():

    with pytest.raises(ValueError, match='input group'):
        apply_discretization({'model': {}}, DISCRETIZATION)


def test_a_model_that_states_build_is_asked_directly():

    seen = {}

    def model_build(discretization, **kwargs):
        seen['discretization'] = discretization
        seen['kwargs'] = kwargs
        return 'rebuilt'

    model = types.SimpleNamespace(build=model_build, get_model=configuration)

    assert build(model, DISCRETIZATION, particle_type='GENERAL_RATE_PARTICLE') \
        == 'rebuilt'
    assert seen['discretization'] == DISCRETIZATION
    assert seen['kwargs'] == {'particle_type': 'GENERAL_RATE_PARTICLE'}


def test_a_fixed_model_gets_the_discretization_written_in():

    model = types.SimpleNamespace(get_model=lambda **kwargs: configuration())

    built = build(model, DISCRETIZATION)

    assert built['input']['model']['unit_001']['discretization']['NELEM'] == 16


def test_a_callable_model_is_accepted():

    built = build(lambda **kwargs: configuration(), DISCRETIZATION)

    assert built['input']['model']['unit_001']['discretization']['NELEM'] == 16


def test_anything_else_is_rejected():

    with pytest.raises(TypeError, match='build\\(discretization\\)'):
        build(object(), DISCRETIZATION)
