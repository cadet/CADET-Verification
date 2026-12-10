"""

This script implement helper functions to create benchmarks.

"""

import json
import os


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
