# -*- coding: utf-8 -*-
"""Benchmark definitions, one module per setting.

Importing this package registers every benchmark defined under it, so that a
workflow can name one without the entry point knowing about it.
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

__all__ = ['col1d_binding', 'col1d_lin_1comp', 'col1d_sensitivities',
           'col1d_transport_geometries', 'column_systems',
           'geometry_performance', 'grm2d_lin_1comp', 'radcol1d_lin_1comp',
           'transport_convdisp']
