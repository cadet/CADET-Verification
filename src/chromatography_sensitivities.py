# -*- coding: utf-8 -*-
"""

This script defines chromatography sensitivity tests.

"""

# %% Include packages
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt

import src.utility.convergence as convergence
from src.benchmark import registry, runner
from src.benchmark.settings import col1d_sensitivities, radcol1d_lin_1comp

# %% Run with CADET-RDM


RADIAL = radcol1d_lin_1comp.registered_names('FV', sensitivities=True)

AXIAL = [
    name
    for with_particle_types in (False, True)
    for method in ('FV', 'DG')
    for name in col1d_sensitivities.registered_names(
        method, with_particle_types=with_particle_types)
]


def chromatography_sensitivity_tests(
        n_jobs, small_test, output_path, cadet_path):

    os.makedirs(output_path, exist_ok=True)

    # The radial benchmarks define their own sensitivity settings and always
    # run the short sweep: what is assessed here is the sensitivity itself,
    # not its order of convergence.
    radial = registry.select(RADIAL)
    axial = registry.select(AXIAL)

    # Every setting here is compared against its own finest level: what the
    # stored references cover is the solution, not its sensitivities.
    runner.run_benchmarks(
        radial, output_path=output_path, cadet_path=cadet_path,
        small_test=True, n_jobs=n_jobs, use_reference=False)

    runner.run_benchmarks(
        axial, output_path=output_path, cadet_path=cadet_path,
        small_test=small_test, n_jobs=n_jobs, use_reference=False)

    #%% Plot the sensitivities for easy assessment

    plotted = (
        [(benchmark, True) for benchmark in radial]
        + [(benchmark, small_test) for benchmark in axial]
    )

    for benchmark, reduced in plotted:

        # The finest of the levels that were compared, which is the one the
        # sensitivity is read off.
        name = runner.compared_simulations(
            benchmark, output_path, small_test=reduced, use_reference=False)[-1]

        settingName = Path(name).name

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
            