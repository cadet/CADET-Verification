# -*- coding: utf-8 -*-
"""Resolving a baseline discretization into the one of a level and a series.

The baseline states every discretization value. A refinement says how those
values change from level to level, and a variant says how they differ between
the compared series of a benchmark. Both are functions of the discretization,
so comparing two linear solvers and refining a particle are the same mechanism
and neither needs a parameter of its own anywhere in the call chain.

A baseline is rooted at the configuration's ``input`` group, so the units and
the time integration tolerances are reached the same way. Values are addressed
by path, with ``*`` matching every key of a group:

    'model/unit_001/discretization/NELEM'
    'model/unit_*/discretization/LINEAR_SOLVER'
    'model/unit_001/particle_type_*/discretization/PAR_NELEM'
    'solver/time_integrator/ABSTOL'

A path that matches nothing is an error rather than a silent no-op, since the
baseline is meant to be complete and a typo would otherwise run a benchmark
that quietly measures something else.
"""

import copy
import fnmatch


def _segments(path):

    parts = [part for part in str(path).split('/') if part]

    if not parts:
        raise ValueError("A discretization path may not be empty")

    return parts


def _match(group, segment):
    """Keys of @p group the segment selects, case insensitive."""

    if not isinstance(group, dict):
        return []

    if '*' in segment or '?' in segment:
        pattern = segment.lower()
        return [key for key in group if fnmatch.fnmatch(str(key).lower(), pattern)]

    lowered = segment.lower()

    return [key for key in group if str(key).lower() == lowered]


def _targets(tree, segments):
    """Every ``(container, key)`` the path selects."""

    containers = [tree]

    for segment in segments[:-1]:
        containers = [group[key]
                      for group in containers
                      for key in _match(group, segment)]

    return [(group, key)
            for group in containers
            for key in _match(group, segments[-1])]


def values_at(discretization, path):
    """Every value the path selects, in no particular order."""

    return [group[key] for group, key in _targets(discretization, _segments(path))]


def update_in(discretization, path, function, required=True):
    """A copy of @p discretization with @p function applied at every match."""

    updated = copy.deepcopy(discretization)
    targets = _targets(updated, _segments(path))

    if required and not targets:
        raise KeyError(
            "The discretization has nothing at " + str(path)
            + "; a baseline states every value it is refined or varied on"
        )

    for group, key in targets:
        group[key] = function(group[key])

    return updated


def set_in(discretization, path, value, required=True):
    """A copy of @p discretization with @p value set at every match."""

    return update_in(discretization, path, lambda _: value, required=required)


def resolve(baseline, refine=None, level=0, variant=None):
    """The discretization of one level of one compared series.

    The baseline is never touched: a refinement that mutated it would make the
    second level of a sweep depend on the first.
    """

    resolved = copy.deepcopy(baseline)

    if refine is not None:
        resolved = refine(resolved, level)

    if variant is not None:
        resolved = variant(resolved)

    return resolved


# %% Refinements

def dyadic(path, factor=2):
    """Multiplies the value at @p path by @p factor per level.

    The usual sweep: level ``i`` has ``factor ** i`` times the resolution of
    the coarsest one.
    """

    def refine(baseline, level):
        return update_in(baseline, path, lambda value: value * factor ** level)

    return refine


def sequence(path, values):
    """Walks @p values, one per level.

    For a sweep whose levels are stated rather than computed, such as a list of
    polynomial degrees.
    """

    def refine(baseline, level):
        if not 0 <= level < len(values):
            raise IndexError(
                "Level " + str(level) + " is outside the " + str(len(values))
                + " values given for " + str(path)
            )
        return set_in(baseline, path, values[level])

    return refine


def combine(*steps):
    """Applies refinements in order, so a sweep can move more than one axis."""

    def refine(baseline, level):
        resolved = baseline
        for step in steps:
            resolved = step(resolved, level)
        return resolved

    return refine


# %% Variants

def override(paths, required=True):
    """A compared series stated as values, for the cases where that is enough.

    Anything larger is an ordinary function of the discretization; this is the
    short form of the same thing.
    """

    def variant(discretization):
        resolved = discretization
        for path, value in paths.items():
            resolved = set_in(resolved, path, value, required=required)
        return resolved

    return variant
