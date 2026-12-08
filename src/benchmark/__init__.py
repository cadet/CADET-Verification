# -*- coding: utf-8 -*-
"""Benchmark definitions: a model, a discretization, a refinement, a reference."""

from src.benchmark.definition import (
    Benchmark,
    Discretization,
    Refinement,
    Variant,
)
from src.benchmark.discretization import (
    combine,
    dyadic,
    override,
    resolve,
    sequence,
    set_in,
    update_in,
    values_at,
)
from src.benchmark.model import apply_discretization, build
from src.benchmark.naming import (
    discretization_axes,
    discretization_digest,
    name_from_axes,
    simulation_name,
)

__all__ = [
    'Benchmark',
    'Discretization',
    'Refinement',
    'Variant',
    'apply_discretization',
    'build',
    'combine',
    'discretization_axes',
    'discretization_digest',
    'dyadic',
    'name_from_axes',
    'override',
    'resolve',
    'sequence',
    'set_in',
    'simulation_name',
    'update_in',
    'values_at',
]
