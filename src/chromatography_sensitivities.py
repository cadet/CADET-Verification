# -*- coding: utf-8 -*-
"""

This script defines chromatography sensitivity tests.

"""

# %% Include packages
import os
import re
import matplotlib.pyplot as plt

import src.utility.convergence as convergence
import src.bench_configs as bench_configs
import src.bench_func as bench_func
from src.benchmark import legacy

# %% Run with CADET-RDM


def sensitivity_benchmarks(small_test):
    """The settings this script runs, and afterwards plots.

    The radial benchmarks define their own sensitivity settings and always run
    the short sweep: what is assessed here is the sensitivity itself, not its
    order of convergence.
    """

    return legacy.merge(
        bench_configs.radial_flow_benchmark_fv(
            small_test=True, sensitivities=True),
        bench_configs.sensitivity_benchmark1(
            spatial_method="FV", small_test=small_test),
        bench_configs.sensitivity_benchmark1(
            spatial_method="DG", small_test=small_test),
        bench_configs.sensitivity_benchmark2(
            spatial_method="FV", small_test=small_test),
        bench_configs.sensitivity_benchmark2(
            spatial_method="DG", small_test=small_test),
        )


def chromatography_sensitivity_tests(
        n_jobs, small_test, output_path, cadet_path):

    os.makedirs(output_path, exist_ok=True)

    config = sensitivity_benchmarks(small_test)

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
    )

    #%% Plot the sensitivities for easy assessment

    cadet_config_names = config['cadet_config_names']
    ax_methods = config['ax_methods']
    ax_discs = config['ax_discs']
    par_methods = config['par_methods']
    par_discs = config['par_discs']

    for modelIdx in range(len(cadet_config_names)):
    
        if par_methods[modelIdx][-1] is None:
            
            settingName = convergence.generate_1D_name(
                cadet_config_names[modelIdx],
                ax_methods[modelIdx][-1], ax_discs[modelIdx][0][-1]
                )
            
        else:
            
            settingName = convergence.generate_GRM_name(cadet_config_names[modelIdx],
            ax_methods[modelIdx][-1], ax_discs[modelIdx][0][-1],
            par_methods[modelIdx][-1], par_discs[modelIdx][0][-1])
            
        
        name = str(output_path) + '/' + settingName
        sensDict = convergence.get_simulation(name).root.input.sensitivity
        nSens = sensDict['nsens']
        
        for sensIdx in range(nSens):
            
            sensIdxStr = str(sensIdx).zfill(3)
            sensName = str(sensDict[f'param_{sensIdxStr}']['sens_name'].decode('UTF-8'))
            sensUnit = str(sensDict[f'param_{sensIdxStr}']['sens_unit']).zfill(3)
            
            sensitivity = convergence.get_solution(
                name, unit=f'unit_{sensUnit}', which='sens_outlet', **{'sensIdx': sensIdx})
            
            plt.figure()
            
            if sensitivity.ndim == 2: # multi component systems
                for i in range(sensitivity.shape[1]):
                    if not (re.search('reqSMA_4comp_sensbenchmark1', name) and i == 0): # Do not plot salt for that setting
                        plt.plot(convergence.get_solution_times(name), sensitivity[:, i], label=f'comp {i}')
            elif sensitivity.ndim == 1:
                plt.plot(convergence.get_solution_times(name), sensitivity, label='comp 0')
            else:
                raise Exception(f"Cannot plot parameter sensitivities with more than one dependence")
                
            plt.legend()
            plt.title(f'SENS{sensIdx}_' + sensName + '_' + re.sub(r'_sensbenchmark\d+\s*(.*)', '', settingName))
            plt.savefig(str(output_path) + '/' + f'SENS{sensIdx}_' + sensName + '_' + re.sub(r'.h5', '', settingName) + '.png')
            plt.close()
            