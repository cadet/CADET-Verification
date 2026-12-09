# -*- coding: utf-8 -*-
"""

This scirpt defines chromatography system tests

"""


import os
from pathlib import Path

import src.bench_configs as bench_configs
import src.bench_func as bench_func


# %% Reference data paths
_reference_data_path_ = str(
    Path(__file__).resolve().parent.parent / 'data' / 'CASEMA_reference'
)


# %% Define chromatography system tests

def chromatography_systems_tests(n_jobs, small_test,
                                 output_path, cadet_path,
                                 use_analytical_reference=True
                                 ):

    os.makedirs(output_path, exist_ok=True)

    if use_analytical_reference and _reference_data_path_ is None:
        raise ValueError(
            "Reference data path must be provided to test convergence towards analytical solution!")

    # %% create the system benchmark configurations

    config = bench_configs.column_systems_tests(
        small_test=small_test,
        ref_filepath=_reference_data_path_ if use_analytical_reference else None
    )

    # %% run convergence analysis

    bench_func.run_convergence_analysis(
        output_path=output_path,
        cadet_path=cadet_path,
        cadet_configs=config['cadet_config_jsons'],
        cadet_config_names=config['cadet_config_names'],
        include_sens=config['include_sens'],
        ref_files=config['ref_files'],
        unit_IDs=config['unit_IDs'],
        which=config['which'],
        ax_methods=config['ax_methods'], ax_discs=config['ax_discs'],
        par_methods=config['par_methods'], par_discs=config['par_discs'],
        idas_abstol=config['idas_abstol'],
        n_jobs=n_jobs,
        rerun_sims=True,
        refinement_IDs=config['refinement_ID'],
        disc_refinement_functions=config['disc_refinement_functions'],
    )
