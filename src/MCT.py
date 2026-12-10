# -*- coding: utf-8 -*-
"""

This script creates reference data for the MCT tests in CADET-Core.

""" 

#%% Include packages
import os
from pathlib import Path
import matplotlib.pyplot as plt
import re
import json

from cadet import Cadet

import src.utility.convergence as convergence


def create_simulation(config, setting_name, output_path):
    """A saved Cadet object of a configuration that is simulated as given.

    These settings prescribe their own discretization and are not refined, so
    the file is named after the setting alone.
    """

    model = Cadet()
    model.root.input = config['input']
    model.filename = str(output_path) + '/' + setting_name + '.h5'
    model.save()

    return model


def MCT_tests(n_jobs, small_test,
              output_path, cadet_path):

    os.makedirs(output_path, exist_ok=True)
    
    Cadet.cadet_path = cadet_path
    
    #%% test MCT with 2 channels and linear exchange vs LRM with linear adsorption
    json_path = Path(__file__).resolve().parent / "benchmark_models" / "configuration_MCT2ch_twoWayExc_noReac_benchmark1.json"
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f) 
    
    model = create_simulation(
        config, 'MCT2ch_twoWayExc_noReac_benchmark1', output_path)

    data = model.run_simulation()
    model.load_from_file()
    if not data.return_code == 0:
        print(data.error_message)
        raise Exception(f"simulation failed")
    model.save()
    
    sol_name = model.filename
    time = convergence.get_solution_times(sol_name)
    channel1 = convergence.get_solution(sol_name, unit='unit_001', which='outlet_port_000')
    sensChannel1 = convergence.get_solution(sol_name, unit='unit_001', which='sens_outlet_port_000')
   
    reference_solution_file = str(Path(__file__).resolve().parent.parent / 'data' / 'CADET-Core_reference' / 'mct' / 'ref_LRM_dynLin_1comp_benchmark2_FV_Z357.h5')
    model = Cadet()
    model.filename = reference_solution_file
    model.load_from_file()
    lrmLinBndRef = convergence.get_solution(model.filename, unit='unit_001', which='outlet_port_000')
    lrmLinBndSensRef = convergence.get_solution(model.filename, unit='unit_001', which='sens_outlet_port_000', )
    
    plt.figure()
    plt.title("MCT with 2 channels and lin. exchange vs linear LRM")
    plt.plot(time, channel1, label='MCT channel 1')
    plt.plot(time, lrmLinBndRef, label='LRM reference', linestyle='dashed')
    plt.legend(fontsize=20)
    plt.show()
    plt.savefig(re.sub(".h5", ".png", sol_name), dpi=100, bbox_inches='tight')
    plt.close()
    
    # To compare the sensitivities, we need to add the factor
    # Ka = (1 - epsT) / epsT * exchange
    epsT = model.root.input.model.unit_001.total_porosity
    sensFactor = (1.0 - epsT) / epsT
    sensChannel1 = sensFactor * sensChannel1
    
    plt.figure()
    plt.title("Sensitivity: MCT with 2 channels and lin. exchange vs linear LRM")
    plt.plot(time, sensChannel1, label='MCT channel 1')
    plt.plot(time, lrmLinBndSensRef, label='LRM reference', linestyle='dashed')
    plt.legend(fontsize=20)
    plt.show()
    plt.savefig(re.sub(".h5", ".png", sol_name), dpi=100, bbox_inches='tight')
    plt.close()
    
    #%% test MCT with 1 channel and no exchange vs LRM without adsorption
    json_path = Path(__file__).resolve().parent / "benchmark_models" / "configuration_LRM_noBnd_1comp_MCTbenchmark.json"
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f) 
    
    model = create_simulation(
        config, 'LRM_noBnd_1comp_MCTbenchmark', output_path)
    data = model.run_simulation()
    model.load_from_file()
    if not data.return_code == 0:
        print(data.error_message)
        raise Exception(f"simulation failed")
    model.save()
    lrmNoBndRef = convergence.get_solution(model.filename, unit='unit_001', which='outlet')
    
    json_path = Path(__file__).resolve().parent / "benchmark_models" / "configuration_MCT1ch_noEx_noReac_benchmark1.json"
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f) 
    
    model = create_simulation(
        config, 'MCT1ch_noEx_noReac_benchmark1', output_path)
    data = model.run_simulation()
    model.load_from_file()
    if not data.return_code == 0:
        print(data.error_message)
        raise Exception(f"simulation failed")
    
    sol_name = model.filename
    time = convergence.get_solution_times(sol_name)
    channel1 = convergence.get_solution(sol_name, unit='unit_001', which='outlet')

    plt.figure()
    plt.plot(time, channel1, label='MCT channel 1')
    plt.plot(time, lrmNoBndRef, label='LRM reference', linestyle='dashed')
    plt.legend(fontsize=20)
    plt.show()
    plt.savefig(re.sub(".h5", ".png", sol_name), dpi=100, bbox_inches='tight')
    plt.close()
    
    model.save()
    
    #%% 
    json_path = Path(__file__).resolve().parent / "benchmark_models" / "configuration_MCT1ch_noEx_reac_benchmark1.json"
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f) 
    
    model = create_simulation(
        config, 'MCT1ch_noEx_reac_benchmark1', output_path)
    data = model.run_simulation()
    model.load_from_file()
    if not data.return_code == 0:
        print(data.error_message)
        raise Exception(f"simulation failed")
    
    sol_name = model.filename
    time = convergence.get_solution_times(sol_name)
    channel1 = convergence.get_solution(sol_name, unit='unit_001', which='outlet')

    plt.figure()
    plt.plot(time, channel1, label='channel 1')
    plt.legend(fontsize=20)
    plt.savefig(re.sub(".h5", ".png", sol_name), dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()
    
    model.save()
    
    json_path = Path(__file__).resolve().parent / "benchmark_models" / "configuration_MCT2ch_oneWayEx_reac_benchmark1.json"
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f) 
    
    model = create_simulation(
        config, 'MCT2ch_oneWayEx_reac_benchmark1', output_path)
    data = model.run_simulation()
    model.load_from_file()
    if not data.return_code == 0:
        print(data.error_message)
        raise Exception(f"simulation failed")
    
    sol_name = model.filename
    time = convergence.get_solution_times(sol_name)
    channel1 = convergence.get_solution(sol_name, unit='unit_001', which='outlet_port_000')
    channel2 = convergence.get_solution(sol_name, unit='unit_001', which='outlet_port_001')

    plt.figure()
    plt.plot(time, channel1, label='channel 1')
    plt.plot(time, channel2, label='channel 2')
    plt.legend(fontsize=20)
    plt.savefig(re.sub(".h5", ".png", sol_name), dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()
    
    model.save()
    
    json_path = Path(__file__).resolve().parent / "benchmark_models" / "configuration_MCT3ch_twoWayExc_reac_benchmark1.json"
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f) 
    
    model = create_simulation(
        config, 'MCT3ch_twoWayExc_reac_benchmark1', output_path)
    data = model.run_simulation()
    model.load_from_file()
    if not data.return_code == 0:
        print(data.error_message)
        raise Exception(f"simulation failed")
    
    sol_name = model.filename
    time = convergence.get_solution_times(sol_name)
    channel1 = convergence.get_solution(sol_name, unit='unit_001', which='outlet_port_000')
    channel2 = convergence.get_solution(sol_name, unit='unit_001', which='outlet_port_001')
    channel3 = convergence.get_solution(sol_name, unit='unit_001', which='outlet_port_002')

    plt.figure()
    plt.plot(time, channel1, label='channel 1')
    plt.plot(time, channel2, label='channel 2')
    plt.plot(time, channel3, label='channel 3')
    plt.legend(fontsize=20)
    plt.savefig(re.sub(".h5", ".png", sol_name), dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()
    
    model.save()
    
