# -*- coding: utf-8 -*-
"""

This script defines chromatography tests.

"""

# %% Include packages
import os
from pathlib import Path

from src.benchmark import registry, runner
from src.benchmark.settings import col1d_binding, radcol1d_lin_1comp
from src.bench_configs import LIN_1COMP_DG_BENCHMARKS, LIN_1COMP_FV_BENCHMARKS


# %% Reference data paths
reference_data_path = str(
    Path(__file__).resolve().parent.parent / 'data'
)


# %% Run with CADET-RDM

def chromatography_tests(n_jobs, small_test, sensitivities,
                         output_path, cadet_path):

    os.makedirs(output_path, exist_ok=True)

    # The radial benchmarks define their own sensitivity settings, where the
    # axial ones switch sensitivities on for the settings they already have.
    radial = (radcol1d_lin_1comp.registered_names(
                  'FV', sensitivities=sensitivities)
              + radcol1d_lin_1comp.registered_names(
                  'DG', sensitivities=sensitivities))

    axial = (LIN_1COMP_FV_BENCHMARKS
             + col1d_binding.registered_names('FV', small_test=small_test)
             + LIN_1COMP_DG_BENCHMARKS
             + col1d_binding.registered_names('DG', small_test=small_test))

    runner.run_benchmarks(
        registry.select(radial),
        output_path=output_path,
        cadet_path=cadet_path,
        small_test=small_test,
        n_jobs=n_jobs,
        data_path=reference_data_path,
    )

    runner.run_benchmarks(
        registry.select(axial),
        output_path=output_path,
        cadet_path=cadet_path,
        small_test=small_test,
        n_jobs=n_jobs,
        data_path=reference_data_path,
        include_sens=sensitivities,
        # For which='bulk', exactly one of the following two must be given:
        #
        # time_point: solution time index at which spatial error norms are
        # evaluated. Must hit a time at which the concentration front is still
        # inside the column (here t = 125s); at the end of the simulation the
        # column is empty again.
        # time_point=500,
        #
        # normed_coord: normalized axial coordinate z/L in [0, 1] at which
        # temporal (outlet-like) error norms are evaluated; normed_coord=1.0
        # is equivalent to the outlet solution.
        # normed_coord=1.0,
    )
