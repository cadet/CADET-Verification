"""

This script implement helper functions to create benchmarks.

"""

import json
import re
import numpy as np
from cadet import Cadet
import os
import copy

from src.benchmark import naming
from src.benchmark_models import settings_2Dchromatography


# %% Import packages and define helper functions


def write_result_json(path_and_name, group, table_, sub_group=None, is_dict=True):
    try:
        with open(path_and_name, 'r') as json_file:
            existing_data = json.load(json_file)
    except FileNotFoundError:
        existing_data = {}

    if not is_dict:
        table_dict = {header: column for header,
                      column in zip(table_[0], zip(*table_[1]))}
    else:
        table_dict = table_

    # Check if 'convergence' exists, if not, create it
    if 'convergence' not in existing_data:
        existing_data['convergence'] = {}

    existing_data['convergence'].setdefault(group, {})

    if sub_group is not None:
        existing_data['convergence'][group].setdefault(sub_group, {})
        # Update the subgroup with new table entries
        for header, column in table_dict.items():
            existing_data['convergence'][group][sub_group][header] = column
    else:
        # Update the group with new table entries
        for header, column in table_dict.items():
            existing_data['convergence'][group][header] = column

    # Write the updated dictionary to the JSON file
    with open(path_and_name, 'w') as json_file:
        json.dump(existing_data, json_file, indent=4)


def write_meta_json(path_and_name, meta):
    if os.path.exists(path_and_name):
        with open(path_and_name, 'r') as json_file:
            existing_data = json.load(json_file)
    else:
        existing_data = {}

    existing_data['meta'] = meta

    with open(path_and_name, 'w') as json_file:
        json.dump(existing_data, json_file, indent=4)


def run_simulation_in_verification(model, cadet_path):
    if cadet_path is not None:
        model[0].install_path = cadet_path
    model[0].save()
    data = model[0].run_simulation()
    if not data.return_code == 0:
        sim_name = model[0].filename
        raise Exception(f"simulation failed for {sim_name}\n with {data.error_message} \n and LOG: {data.log}")


def create_object_from_config(
        config_data, setting_name,
        unit_id=None,
        ax_method=None, ax_cells=None, par_method=None, par_cells=None,
        rad_method=None, rad_cells=None,
        output_path=None,
        idas_abstol=None, include_sens=True,
        only_return_name=False,
        **kwargs):
    """ Takes a CADET-configuration as dictionary, adjusts it and returns the
        Cadet-Object. Optionally saves the corresponding h5 config file.

    Parameters
    ----------
    config_data : Dictionary
        Dictionary with CADET configuration data
    setting_name : String
        Name of setting, will be sued to create the CADET filename
    unit_id : String
        Three character string for the unit ID to be discretized. Optional,
        unit discretization will not be changed.
    ax_methods : Int
        Specifies the axial discretization method.
    ax_cells : Int
        Specifies the number of axial cells/elements
    par_methods : Int
        Specifies the particle discretization method.
    par_cells : Int
        Specifies the number of particle cells/elements
    rad_methods : Int
        Specifies the particle discretization method.
    rad_cells : Int
        Specifies the number of radial cells/elements
    output_path : String
        Path to output folder. Optional, h5 file will not be created/saved.
    include_sens : Bool
        Specifies whether or not sensitivities should be configered if existent
        in configuration source file.
    Returns
    -------
    Cadet-Object
        Cadet object.
    """

    # Create configuration name
    config_name = naming.name_from_axes(
        setting_name,
        axial=None if ax_method is None else (ax_method, ax_cells),
        par=None if par_method is None else (par_method, par_cells),
        radial=None if rad_method is None else (rad_method, rad_cells),
    )

    # Optionally exclude sensitivities (which influence the approximation)
    if 'sensitivity' in config_data['input']:
        if include_sens:
            sensitivity = config_data['input']['sensitivity']
            # config_data['input']['solver']['time_integrator']['SENS_ABSTOL'] = idas_abstol * 1000
        else:
            config_data['input'].pop('sensitivity')
            sensitivity = {'NSENS': 0}
            config_name = re.sub('sens|sensitivity', '', config_name)
    else:
        sensitivity = {'NSENS': 0}

    if only_return_name: # return name, dont create object
        if output_path is not None:
            if 'filename_prefix' not in kwargs.keys():
                return str(output_path) + '/' + config_name
            else:
                return str(output_path) + '/' + \
                    kwargs['filename_prefix'] + config_name

    # Adjust configuration to desired numerical refinement
    if idas_abstol is not None:
        config_data['input']['solver']['time_integrator']['ABSTOL'] = idas_abstol
        config_data['input']['solver']['time_integrator']['RELTOL'] = idas_abstol*100
        config_data['input']['solver']['time_integrator']['ALGTOL'] = idas_abstol*100
    if 'USE_MODIFIED_NEWTON' in kwargs:
        config_data['input']['solver']['time_integrator']['USE_MODIFIED_NEWTON'] = kwargs['USE_MODIFIED_NEWTON']

    if kwargs.get('system_refinement_IDs', None) is not None:
        refinement_IDs = kwargs['system_refinement_IDs']
    else:
        refinement_IDs = [unit_id]

    for tmpID in refinement_IDs:
        if tmpID is not None:
            if ax_method is not None:
                if ax_method == 0:
                    config_data['input']['model']['unit_' +
                                                  tmpID]['discretization']['SPATIAL_METHOD'] = "FV"
                    config_data['input']['model']['unit_' +
                                                  tmpID]['discretization']['NCOL'] = ax_cells
                    if 'WENO_ORDER' in kwargs.keys():
                        config_data['input']['model']['unit_' +
                                                      tmpID]['discretization']['weno']['WENO_ORDER'] = kwargs['WENO_ORDER']
                else:
                    config_data['input']['model']['unit_' +
                                                  tmpID]['discretization']['SPATIAL_METHOD'] = "DG"
                    if 'USE_COLLOCATION_DG' in kwargs:
                        config_data['input']['model']['unit_' +
                                                      tmpID]['discretization']['USE_COLLOCATION_DG'] = kwargs['USE_COLLOCATION_DG']
                    if rad_method is None:
                        config_data['input']['model']['unit_' +
                                                      tmpID]['discretization']['POLYDEG'] = ax_method
                        config_data['input']['model']['unit_' +
                                                      tmpID]['discretization']['NELEM'] = ax_cells
                    else:
                        config_data['input']['model']['unit_' +
                                                      tmpID]['discretization']['AX_POLYDEG'] = ax_method
                        config_data['input']['model']['unit_' +
                                                      tmpID]['discretization']['AX_NELEM'] = ax_cells

            if par_method is not None:

                if 'NPARTYPE' in config_data['input']['model']['unit_' + tmpID].keys():
                    nParType = config_data['input']['model']['unit_' + tmpID]['NPARTYPE']
                elif 'npartype' in config_data['input']['model']['unit_' + tmpID].keys():
                    nParType = config_data['input']['model']['unit_' + tmpID]['npartype']
                else:
                    raise Exception("Refinement of particle discretization was asked, but NPARTYPE does not exist in model")

                for par_type in range(nParType):

                    typeID = str(par_type).zfill(3)

                    if par_method > 0:
                        config_data['input']['model']['unit_' +
                                                      tmpID]['particle_type_'+typeID]['discretization']['SPATIAL_METHOD'] = 'DG'
                        config_data['input']['model']['unit_' +
                                                      tmpID]['particle_type_'+typeID]['discretization']['PAR_POLYDEG'] = par_method
                        config_data['input']['model']['unit_' +
                                                      tmpID]['particle_type_'+typeID]['discretization']['PAR_NELEM'] = par_cells
                    else:
                        config_data['input']['model']['unit_' +
                                                      tmpID]['particle_type_'+typeID]['discretization']['SPATIAL_METHOD'] = 'FV'
                        config_data['input']['model']['unit_' +
                                                      tmpID]['particle_type_'+typeID]['discretization']['NCELLS'] = par_cells
                        config_data['input']['model']['unit_' +
                                                      tmpID]['particle_type_'+typeID]['discretization']['FV_BOUNDARY_ORDER'] = 2
            if rad_method is not None:

                config_data['input']['model']['unit_'+tmpID].PORTS = (rad_method + 1 ) * rad_cells

                if rad_method == 0:
                    config_data['input']['model']['unit_' +
                                                  tmpID]['discretization']['NRAD'] = rad_cells
                else:
                    config_data['input']['model']['unit_' +
                                                  tmpID]['discretization']['RAD_POLYDEG'] = rad_method
                    config_data['input']['model']['unit_' +
                                                  tmpID]['discretization']['RAD_NELEM'] = rad_cells

                if kwargs.get('rad_inlet_profile', None) is None:
                    # if we have more than 1 inlet, there are radial zones defined
                    n_units = config_data['input']['model']['nunits']
                    nInlets = n_units - 2 if kwargs.get('analytical_reference', 0) else n_units - 1
                    add_inlet_per_port = nInlets if nInlets > 2 else False
                else:
                    add_inlet_per_port = kwargs.get('rad_inlet_profile')
                    nOutlets = 1 if kwargs.get('analytical_reference', 0) else 0
                    n_units = (rad_method + 1 ) * rad_cells + 1 + nOutlets
                config_data['input']['model'].nunits = n_units

                connections, rad_coords = settings_2Dchromatography.generate_connections_matrix(
                    rad_method=rad_method, rad_cells=rad_cells,
                    velocity=config_data['input']['model']['unit_' +
                                                           tmpID].VELOCITY,
                    porosity=config_data['input']['model']['unit_' +
                                                           tmpID].COL_POROSITY,
                    col_radius=config_data['input']['model']['unit_' +
                                                             tmpID].COL_RADIUS,
                    add_inlet_per_port=add_inlet_per_port, add_outlet=int(kwargs.get('analytical_reference', 0))
                )

                if add_inlet_per_port is True:
                    for rad in range(rad_cells * (rad_method + 1)):

                        config_data['input']['model']['unit_' +
                                                      str(rad + 1).zfill(3)] = copy.deepcopy(config_data['input']['model']['unit_001'])

                        if kwargs.get('rad_inlet_profile', None) is not None:
                            config_data['input']['model']['unit_001'].sec_000.CONST_COEFF = kwargs['rad_inlet_profile'](
                                rad_coords[rad], config_data['input']['model']['unit_000'].COL_RADIUS)

                config_data['input'].model.connections.switch_000.connections = connections

                if 'radial_init_conc' in kwargs:
                    config_data['input']['model']['unit_'+tmpID].init_c = kwargs['radial_init_conc'](np.array(rad_coords))

            if 'LINEAR_SOLVER' in kwargs:
                config_data['input']['model']['unit_' +
                                          tmpID]['discretization']['LINEAR_SOLVER'] = kwargs['LINEAR_SOLVER']

    model = Cadet()
    model.root.input = copy.deepcopy(config_data['input'])
    if output_path is not None:
        if 'filename_prefix' not in kwargs.keys():
            model.filename = str(output_path) + '/' + config_name
        else:
            model.filename = str(output_path) + '/' + \
                kwargs['filename_prefix'] + config_name
        model.save()
    return model
