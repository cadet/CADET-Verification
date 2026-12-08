# -*- coding: utf-8 -*-
"""Turning a model and a resolved discretization into a CADET configuration.

Most models are a fixed configuration into which a discretization is written.
Some are not: a nodal initial condition is evaluated on the grid, and a radially
discretized column's connections matrix and inlet units follow the radial
resolution, so those models have to be rebuilt for every level. Both are the
same interface here, ``build(discretization)``, rather than a default path and a
hook beside it that only one of the two goes through.

A model module states it by defining ``build``. One that does not is taken to be
a fixed configuration, and the default writes the discretization into it.
"""

import copy


def _merge(target, source):
    """Writes @p source into @p target in place, matching keys case insensitively."""

    for key, value in source.items():

        existing = None
        lowered = str(key).lower()

        for candidate in target:
            if str(candidate).lower() == lowered:
                existing = candidate
                break

        if existing is None:
            target[key] = copy.deepcopy(value)
            continue

        if isinstance(value, dict) and isinstance(target[existing], dict):
            _merge(target[existing], value)
        else:
            target[existing] = copy.deepcopy(value)


def apply_discretization(config, discretization):
    """A copy of @p config with @p discretization written into its input group.

    The discretization is rooted at ``input``, so it reaches the units under
    ``model`` and the time integration tolerances under ``solver`` with the same
    paths. It is addressed the way the configuration is, which makes this a
    merge that needs to know nothing about what any value means.
    """

    merged = copy.deepcopy(config)

    if 'input' not in merged:
        raise ValueError(
            "A CADET configuration needs an input group to discretize"
        )

    _merge(merged['input'], discretization)

    return merged


def build(model, discretization, **model_kwargs):
    """The CADET configuration of one model at one resolved discretization.

    Parameters
    ----------
    model : Any
        A module or object providing ``build(discretization, **kwargs)``, or
        ``get_model(**kwargs)``, or a callable returning a configuration.
    discretization : dict
        The resolved discretization of one level of one compared series.
    model_kwargs : dict
        Passed on to the model.
    """

    if hasattr(model, 'build'):
        return model.build(discretization, **model_kwargs)

    if hasattr(model, 'get_model'):
        return apply_discretization(model.get_model(**model_kwargs), discretization)

    if callable(model):
        return apply_discretization(model(**model_kwargs), discretization)

    raise TypeError(
        "A model must provide build(discretization) or get_model(), or be "
        "callable, got " + repr(model)
    )
