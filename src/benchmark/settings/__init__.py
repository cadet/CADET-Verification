# -*- coding: utf-8 -*-
"""Benchmark definitions, one module per setting, and the studies over them.

Importing this package registers every benchmark and every performance study
defined under it, so that a workflow can name one without the entry point
knowing about it. A study selects benchmarks by name, so it is imported after
the modules that define them.
"""

from src.benchmark.settings import col1d_binding
from src.benchmark.settings import col1d_lin_1comp
from src.benchmark.settings import column_systems
from src.benchmark.settings import col1d_sensitivities
from src.benchmark.settings import col1d_transport_geometries
from src.benchmark.settings import geometry_performance
from src.benchmark.settings import grm2d_lin_1comp
from src.benchmark.settings import radcol1d_lin_1comp
from src.benchmark.settings import transport_convdisp

from src.benchmark.settings import binding_kinetics
from src.benchmark.settings import linear_solver
from src.benchmark.settings import rapid_equilibrium

__all__ = ['binding_kinetics', 'col1d_binding', 'col1d_lin_1comp',
           'col1d_sensitivities', 'col1d_transport_geometries',
           'column_systems', 'geometry_performance', 'grm2d_lin_1comp',
           'linear_solver', 'radcol1d_lin_1comp', 'rapid_equilibrium',
           'transport_convdisp']
