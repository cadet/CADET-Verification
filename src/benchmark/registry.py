# -*- coding: utf-8 -*-
"""The benchmarks a workflow can select, by name.

A verification run and a performance benchmark both take a list of benchmarks
to run. That list is currently a set of switches in the entry point and a set
of hand written dictionaries beside them, so adding a benchmark means editing
both and a workflow cannot name one that the entry point does not know.

The registry is the one place a benchmark is announced. Listing it needs no
CADET installation, which is what lets a workflow enumerate its jobs before it
has built anything.
"""

from src.benchmark.definition import Benchmark


_BENCHMARKS = {}


def register(benchmark):
    """Announces a benchmark. Returns it, so a definition can register inline."""

    if not isinstance(benchmark, Benchmark):
        raise TypeError("Only a Benchmark can be registered, got "
                        + repr(benchmark))

    if benchmark.name in _BENCHMARKS:
        raise ValueError(
            "A benchmark named " + benchmark.name + " is already registered; "
            "a name identifies a benchmark in a workflow input and in the "
            "convergence json, so it has to be unique"
        )

    _BENCHMARKS[benchmark.name] = benchmark

    return benchmark


def get(name):
    """The benchmark of that name."""

    if name not in _BENCHMARKS:
        raise KeyError(
            "No benchmark named " + str(name) + "; available: "
            + ", ".join(names())
        )

    return _BENCHMARKS[name]


def names():
    """Every registered name, in registration order."""

    return list(_BENCHMARKS)


def select(selection=None):
    """The benchmarks a selection names, or all of them.

    A selection is a comma separated string or a sequence of names. An unknown
    name is an error rather than an empty run, so that a workflow fails on a
    typo before it builds anything.
    """

    if selection is None or selection == '' or selection == 'all':
        return [_BENCHMARKS[name] for name in _BENCHMARKS]

    if isinstance(selection, str):
        selection = [part.strip() for part in selection.split(',') if part.strip()]

    unknown = [name for name in selection if name not in _BENCHMARKS]

    if unknown:
        raise KeyError(
            "Unknown benchmarks: " + ", ".join(unknown)
            + "; available: " + ", ".join(names())
        )

    return [_BENCHMARKS[name] for name in selection]
