# -*- coding: utf-8 -*-
"""Benchmark definitions, one module per setting.

Importing this package registers every benchmark defined under it, so that a
workflow can name one without the entry point knowing about it.
"""

from src.benchmark.settings import col1d_lin_1comp
from src.benchmark.settings import col1d_transport_geometries

__all__ = ['col1d_lin_1comp', 'col1d_transport_geometries']
