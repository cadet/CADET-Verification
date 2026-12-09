# -*- coding: utf-8 -*-
"""

This script defines EOC tests of numerical methods for sole
convection diffusion equations.

"""

# %% Include packages
import os
from pathlib import Path

from src.column_geometries import geometry_tests
from src.benchmark import registry, runner
from src.benchmark.settings import transport_convdisp

# %% Reference data paths
_reference_data_path_ = str(
    Path(__file__).resolve().parent.parent / 'data' / 'CADET-Core_reference' / 'transport'
)

_casema_reference_path_ = str(
    Path(__file__).resolve().parent.parent / 'data' / 'CASEMA_reference'
)

# %%

def transport_tests(n_jobs, small_test,
                    output_path, cadet_path):

    os.makedirs(output_path, exist_ok=True)

    def run(names, data_path=None, **kwargs):
        """One convergence analysis over the benchmarks it is given."""

        runner.run_benchmarks(
            registry.select(names),
            output_path=output_path,
            cadet_path=cadet_path,
            small_test=small_test,
            n_jobs=n_jobs,
            data_path=data_path,
            **kwargs
        )

    #%% run 1D tests

    run(transport_convdisp.AXIAL
        + transport_convdisp.RADIAL
        + transport_convdisp.FRUSTUM,
        data_path=_reference_data_path_)

    #%% Mixed bulk/particle discretization (GRM)

    run(transport_convdisp.MIXED, data_path=_casema_reference_path_)

    #%% 2DGRM (General Rate Model 2D) - axial flow transport refinement

    run(transport_convdisp.TWO_DIMENSIONAL)

    #%% MCT (Multi-Channel Transport) - axial flow transport

    run(transport_convdisp.MCT)

    #%% Column geometries

    geometry_tests(
        n_jobs=n_jobs,
        small_test=small_test,
        output_path=output_path,
        cadet_path=cadet_path,
        )
