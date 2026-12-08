# -*- coding: utf-8 -*-

import pytest

from src.benchmark import registry
from src.benchmark.definition import Benchmark
from src.benchmark.discretization import dyadic


def a_benchmark(name):

    return Benchmark(
        name=name,
        model=lambda **kwargs: {'input': {}},
        baseline={'model': {'unit_001': {'discretization': {'NELEM': 1}}}},
        refine=dyadic('model/unit_001/discretization/NELEM'),
        n_levels=4,
        reference=None,
        transport_model='LRM',
        n_comp=1,
    )


@pytest.fixture
def empty_registry(monkeypatch):

    monkeypatch.setattr(registry, '_BENCHMARKS', {})


def test_register_returns_the_benchmark(empty_registry):

    benchmark = a_benchmark('one')

    assert registry.register(benchmark) is benchmark
    assert registry.get('one') is benchmark


def test_register_rejects_a_duplicate_name(empty_registry):

    registry.register(a_benchmark('one'))

    with pytest.raises(ValueError, match='already registered'):
        registry.register(a_benchmark('one'))


def test_register_rejects_anything_else(empty_registry):

    with pytest.raises(TypeError):
        registry.register({'name': 'one'})


def test_get_names_the_alternatives(empty_registry):

    registry.register(a_benchmark('one'))

    with pytest.raises(KeyError, match='one'):
        registry.get('two')


def test_names_are_in_registration_order(empty_registry):

    registry.register(a_benchmark('b'))
    registry.register(a_benchmark('a'))

    assert registry.names() == ['b', 'a']


def test_select_without_a_selection_takes_everything(empty_registry):

    registry.register(a_benchmark('one'))
    registry.register(a_benchmark('two'))

    for selection in (None, '', 'all'):
        assert [b.name for b in registry.select(selection)] == ['one', 'two']


def test_select_takes_a_comma_separated_string(empty_registry):

    registry.register(a_benchmark('one'))
    registry.register(a_benchmark('two'))

    assert [b.name for b in registry.select('two, one')] == ['two', 'one']


def test_select_takes_a_sequence(empty_registry):

    registry.register(a_benchmark('one'))
    registry.register(a_benchmark('two'))

    assert [b.name for b in registry.select(['one'])] == ['one']


def test_select_rejects_an_unknown_name(empty_registry):

    registry.register(a_benchmark('one'))

    with pytest.raises(KeyError, match='three'):
        registry.select('one,three')
