# -*- coding: utf-8 -*-
"""

This file contains the software verification code for the FV implementation of
the 2DGRM. The results of this convergence analysis are published in Rao et al.
    'Two-dimensional general rate model with particle size distribution in CADET
    calibrated with high-definition CFD simulated intra-column data' (2025)

"""

# %% import packages and files
import os
import numpy as np
import json
import shutil
from pathlib import Path

import src.utility.convergence as convergence
import src.bench_configs as bench_configs
import src.bench_func as bench_func
from src.benchmark import legacy, registry
from src.benchmark.settings import grm2d_lin_1comp


# %% Reference data paths
_data_path_ = str(Path(__file__).resolve().parent.parent / 'data')
_reference_data_path_ = str(Path(_data_path_) / 'CASEMA_reference')


# The settings, covering binding modes, surface diffusion and multiple particle
# types, all on three radial zones, are stated in
# src/benchmark/settings/grm2d_lin_1comp.py, which registers one benchmark per
# setting. An analytical solution is provided and the EOC is computed for three
# radial zones; ultimately the discrete maximum norm of the zonal errors is
# considered to compute the EOC, which is what this script does below.

def GRM2D_linBnd_tests(
        n_jobs, small_test,
        output_path, cadet_path,
        use_analytical_reference=True, rerun_sims=True):

    os.makedirs(output_path, exist_ok=True)

    nRadialZones = 3

    # To test only a subset of settings, comment out the corresponding ref_file_name and the setup in `get_settings`
    
    ref_file_names = [
        '2DGRM3Zone_noBnd_1Comp.h5',
        '2DGRM3Zone_dynLin_1Comp.h5',
        '2DGRMsd3Zone_dynLin_1Comp.h5',
        '2DGRM3Zone_reqLin_1Comp.h5',
        '2DGRMsd3Zone_reqLin_1Comp.h5',
        '2DGRM2parType3Zone_1Comp.h5' if small_test else '2DGRM4parType3Zone_1Comp.h5'
        ]


    # %% Define benchmarks

    benchmarks = registry.select(grm2d_lin_1comp.registered_names(
        small_test=small_test, at_outlet_units=use_analytical_reference))

    n_settings = len(benchmarks)

    cadet_configs = []
    config_names = []
    include_sens = []
    ref_files = []
    unit_IDs = []
    which = []
    idas_abstol = []
    ax_methods = []
    ax_discs = []
    rad_methods = []
    rad_discs = []
    par_methods = []
    par_discs = []
    refinement_IDs = []

    # %% create benchmark configurations

    bench_configs.add_benchmark(
        cadet_configs, include_sens, ref_files, unit_IDs, which,
        ax_methods, ax_discs, rad_methods=rad_methods, rad_discs=rad_discs,
        par_methods=par_methods, par_discs=par_discs,
        idas_abstol=idas_abstol,
        refinement_IDs=refinement_IDs,
        addition=legacy.benchmark_config(
            benchmarks, small_test=small_test, ref_filepath=_data_path_))

    config_names.extend(benchmark.setting for benchmark in benchmarks)

    # %% Run convergence analysis

    bench_func.run_convergence_analysis(
        output_path=output_path,
        cadet_path=cadet_path,
        cadet_configs=cadet_configs,
        cadet_config_names=config_names,
        include_sens=include_sens,
        ref_files=ref_files,
        unit_IDs=unit_IDs,
        which=which,
        ax_methods=ax_methods, ax_discs=ax_discs,
        rad_methods=rad_methods, rad_discs=rad_discs,
        par_methods=par_methods, par_discs=par_discs,
        idas_abstol=idas_abstol,
        n_jobs=n_jobs,
        rad_inlet_profile=None,
        rerun_sims=rerun_sims,
        refinement_IDs=refinement_IDs,
        analytical_reference=use_analytical_reference
    )

    # For the analytical solution, we compute the discrete norm of the errors from each zone
    if use_analytical_reference:

        def copy_json_file(source_file, destination_file):
            try:
                shutil.copy(source_file, destination_file)
            except FileNotFoundError:
                print(f"File {source_file} not found!")
            except Exception as e:
                print(f"An error occurred: {e}")

        def rename_json_file(original_file, new_file):
            try:
                os.replace(original_file, new_file)
            except FileNotFoundError:
                print(f"File {original_file} not found!")
            except Exception as e:
                print(f"An error occurred: {e}")

        # save old results under new name for corresponding port
        for idx in range(n_settings):

            old_name = str(output_path) + '/convergence_' + \
                config_names[idx] + '.json'
            new_name = str(output_path) + '/convergence_' + 'port' + \
                str(0).zfill(3) + '_' + config_names[idx] + '.json'
            rename_json_file(old_name, new_name)

        for target_zone in range(1, nRadialZones):

            references = []

            for idx in range(len(ref_file_names)):

                # get the references at the other ports
                references.extend(
                    [convergence.get_solution(
                        _reference_data_path_ + '/' + ref_file_names[idx], unit='unit_000', which='outlet_port_' + str(target_zone).zfill(3)
                    )]
                )

            unit_IDs = [str(4 + target_zone).zfill(3)] * \
                n_settings  # 4 + target_zone

            ref_files = [[ref] for ref in references]

            bench_func.run_convergence_analysis(
                output_path=output_path,
                cadet_path=cadet_path,
                cadet_configs=cadet_configs,
                cadet_config_names=config_names,
                include_sens=include_sens,
                ref_files=ref_files,
                unit_IDs=unit_IDs,
                which=which,
                ax_methods=ax_methods, ax_discs=ax_discs,
                rad_methods=rad_methods, rad_discs=rad_discs,
                par_methods=par_methods, par_discs=par_discs,
                idas_abstol=idas_abstol,
                n_jobs=n_jobs,
                rad_inlet_profile=None,
                rerun_sims=False,
                refinement_IDs=refinement_IDs,
                analytical_reference=use_analytical_reference
            )

            # save new results under new name for corresponding port

            for idx in range(n_settings):

                old_name = str(output_path) + '/convergence_' + \
                    config_names[idx] + '.json'
                new_name = str(output_path) + '/convergence_' + 'port' + \
                    str(target_zone).zfill(3) + '_' + \
                    config_names[idx] + '.json'
                rename_json_file(old_name, new_name)

        # Calculate Discrete Maximum Norm over all radial zones

        for idx in range(n_settings):

            # create target file based off the first file
            target_name = str(output_path) + '/convergence_' + \
                config_names[idx] + '.json'
            copy_name = str(output_path) + '/convergence_' + \
                'port000_' + config_names[idx] + '.json'
            copy_json_file(copy_name, target_name)

            for target_zone in range(nRadialZones):

                file_name = str(output_path) + '/convergence_' + 'port' + \
                    str(target_zone).zfill(3) + '_' + \
                    config_names[idx] + '.json'

                with open(file_name, "r") as file:
                    data = json.load(file)

                if target_zone == 0:
                    disc = data['convergence']['FV']['outlet']['$N_e^z$']
                    maxError = np.array(
                        data['convergence']['FV']['outlet']['Max. error'])
                    L1Error = np.array(
                        data['convergence']['FV']['outlet']['$L^1$ error'])
                    L2Error = np.array(
                        data['convergence']['FV']['outlet']['$L^2$ error'])
                else:  # maximum norm
                    maxError = np.maximum(maxError, np.array(
                        data['convergence']['FV']['outlet']['Max. error']))
                    L1Error = np.maximum(L1Error, np.array(
                        data['convergence']['FV']['outlet']['$L^1$ error']))
                    L2Error = np.maximum(L2Error, np.array(
                        data['convergence']['FV']['outlet']['$L^2$ error']))

            maxEOC = np.insert(
                convergence.calculate_eoc(disc, maxError), 0, 0.0)
            L1EOC = np.insert(convergence.calculate_eoc(disc, L1Error), 0, 0.0)
            L2EOC = np.insert(convergence.calculate_eoc(disc, L2Error), 0, 0.0)

            with open(target_name, "r") as file:
                target_data = json.load(file)

            target_data['convergence']['FV']['outlet']['Max. error'] = maxError.tolist()
            target_data['convergence']['FV']['outlet']['Max. EOC'] = maxEOC.tolist()
            target_data['convergence']['FV']['outlet']['$L^1$ error'] = L1Error.tolist()
            target_data['convergence']['FV']['outlet']['$L^1$ EOC'] = L1EOC.tolist()
            target_data['convergence']['FV']['outlet']['$L^2$ error'] = L2Error.tolist()
            target_data['convergence']['FV']['outlet']['$L^2$ EOC'] = L2EOC.tolist()

            print("2D chromatography convergence for setting no. ", idx)
            print(target_data)
            with open(target_name, "w") as file:
                # Write with pretty formatting
                json.dump(target_data, file, indent=4)
                new_name = str(output_path) + '/convergence_portsMaxNorm_' + \
                    config_names[idx] + '.json'
                rename_json_file(target_name, new_name)

