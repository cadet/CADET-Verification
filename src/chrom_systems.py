# -*- coding: utf-8 -*-
"""

This scirpt defines chromatography system tests

"""


import os
from pathlib import Path

from src.benchmark import registry, runner
from src.benchmark.settings import column_systems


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

    # %% run convergence analysis

    runner.run_benchmarks(
        registry.select([
            column_systems.CYCLIC.name,
            column_systems.ACYCLIC.name,
            column_systems.SMB.name,
        ]),
        output_path=output_path,
        cadet_path=cadet_path,
        small_test=small_test,
        n_jobs=n_jobs,
        data_path=_reference_data_path_,
        use_reference=use_analytical_reference,
    )
