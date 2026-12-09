# -*- coding: utf-8 -*-
"""

This script defines chromatography tests.

"""

# %% Include packages
import os
from pathlib import Path

import src.bench_configs as bench_configs
import src.bench_func as bench_func
from src.benchmark import legacy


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
    config = legacy.merge(
        bench_configs.radial_flow_benchmark_fv(
            small_test=small_test, ref_filepath=reference_data_path),
        bench_configs.radial_flow_benchmark_dg(
            small_test=small_test, ref_filepath=reference_data_path),
        bench_configs.axial_flow_benchmark_fv(
            small_test=small_test, sensitivities=sensitivities,
            ref_filepath=reference_data_path),
        bench_configs.axial_flow_benchmark_dg(
            small_test=small_test, sensitivities=sensitivities,
            ref_filepath=reference_data_path),
        )

    bench_func.run_convergence_analysis(
        output_path=output_path,
        cadet_path=cadet_path,
        cadet_configs=config['cadet_config_jsons'],
        cadet_config_names=config['cadet_config_names'],
        include_sens=config['include_sens'],
        ref_files=config['ref_files'],
        unit_IDs=config['unit_IDs'],
        refinement_IDs=config['refinement_ID'],
        which=config['which'],
        ax_methods=config['ax_methods'],
        ax_discs=config['ax_discs'],
        par_methods=config['par_methods'],
        par_discs=config['par_discs'],
        idas_abstol=config['idas_abstol'],
        n_jobs=n_jobs,
        rerun_sims=True,
        disc_refinement_functions=config['disc_refinement_functions']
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
