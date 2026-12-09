# -*- coding: utf-8 -*-
"""

This script defines EOC tests of numerical methods for sole
convection diffusion equations.

"""

# %% Include packages
import os
from pathlib import Path

from src.column_geometries import geometry_tests
from src.benchmark import legacy, registry
from src.benchmark.settings import transport_convdisp
import src.bench_func as bench_func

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

    def run(names, ref_filepath=None, radial=False, **kwargs):
        """One convergence analysis over the benchmarks it is given."""

        config = legacy.benchmark_config(
            registry.select(names), small_test=small_test,
            ref_filepath=ref_filepath)

        if radial:
            kwargs.update(rad_methods=config['rad_methods'],
                          rad_discs=config['rad_discs'])

        bench_func.run_convergence_analysis(
            output_path=output_path,
            cadet_path=cadet_path,
            cadet_configs=config['cadet_config_jsons'],
            cadet_config_names=config['cadet_config_names'],
            include_sens=config['include_sens'],
            ref_files=config['ref_files'],
            unit_IDs=config['unit_IDs'],
            which=config['which'],
            ax_methods=config['ax_methods'],
            ax_discs=config['ax_discs'],
            par_methods=config['par_methods'],
            par_discs=config['par_discs'],
            idas_abstol=config['idas_abstol'],
            n_jobs=n_jobs,
            rerun_sims=True,
            disc_refinement_functions=config['disc_refinement_functions'],
            **kwargs
        )

    #%% run 1D tests

    run(transport_convdisp.AXIAL
        + transport_convdisp.RADIAL
        + transport_convdisp.FRUSTUM,
        ref_filepath=_reference_data_path_)

    #%% Mixed bulk/particle discretization (GRM)

    run(transport_convdisp.MIXED, ref_filepath=_casema_reference_path_)

    #%% 2DGRM (General Rate Model 2D) - axial flow transport refinement

    run(transport_convdisp.TWO_DIMENSIONAL, radial=True)

    #%% MCT (Multi-Channel Transport) - axial flow transport

    # Its own analysis, so that the degrees of freedom are counted for the
    # transport model this is.
    run(transport_convdisp.MCT, transport_model="MCT")

    #%% Column geometries

    geometry_tests(
        n_jobs=n_jobs,
        small_test=small_test,
        output_path=output_path,
        cadet_path=cadet_path,
        )
