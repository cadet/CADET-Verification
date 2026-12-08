# -*- coding: utf-8 -*-
"""Benchmark definitions: a model, a discretization, a refinement, a reference."""

from src.benchmark.definition import (
    Benchmark,
    Discretization,
    Refinement,
    Variant,
)
from src.benchmark.naming import (
    discretization_axes,
    name_from_axes,
    simulation_name,
)

__all__ = [
    'Benchmark',
    'Discretization',
    'Refinement',
    'Variant',
    'discretization_axes',
    'name_from_axes',
    'simulation_name',
]
