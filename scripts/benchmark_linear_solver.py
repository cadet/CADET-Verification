# -*- coding: utf-8 -*-
"""

Performance benchmark of the linear solver of the 1D column models.

Measures what each linear solver costs to reach a given accuracy, over all
chromatography benchmarks. Two studies are defined, selected by
--benchmark-method:

  dg  The generalized DG unit operations, comparing the Eigen sparse LU
      against the block elimination of the particle states.

  fv  The FV discretization, comparing the dedicated arrow head FV unit
      operations against the generalized ones, the latter both with the Eigen
      sparse LU and with the block elimination.

Several CADET-Core builds can be measured in one go, given as --cadet-paths, which
is how one commit is compared against another. Compute time is not comparable
across machines, so every series of a figure, over both builds and solvers, is
measured in the same job. Jobs split by setting instead, selected by
--benchmark-settings.

Note that a build only knows the numerical options that existed when it was
written. Asking an older build for a solver it does not have yields a series that
repeats its default one, since an unknown discretization field is ignored. Restrict
--variants when comparing builds across such a change.

"""

# %% Include packages
import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pytest

from cadetrdm import ProjectRepo

import src.bench_configs as bench_configs
import src.bench_func as bench_func
import src.utility.convergence as convergence
import src.utility.plotting as plotting


# %% Reference data paths
reference_data_path = str(
    Path(__file__).resolve().parent.parent / 'data'
)


# %% Compared series
#
# LINEAR_SOLVER picks the solver of the generalized unit operations. Band stores and
# factorizes the Jacobian as a band matrix, eliminating the particle states into a banded
# Schur complement where particles are present, and is the default. Any other value names
# a global sparse Eigen solver. Both variants write the field, so neither relies on that
# default and both keep measuring the same thing if it ever changes.
#
# FV_ARROW_HEAD_OPTIMIZATION selects the unit operation itself: left on, a FV setting
# is computed by the dedicated arrow head FV unit operations, switched off it is
# computed by the generalized ones (ColumnModel1D, or the sparse LRM without pores for
# a particle without film transfer).

DG_VARIANTS = {
    'eigenLU': {'LINEAR_SOLVER': 'SparseLU'},
    'blockElim': {'LINEAR_SOLVER': 'Band'},
}

FV_VARIANTS = {
    'arrowHeadFV': {'FV_ARROW_HEAD_OPTIMIZATION': 1},
    'eigenLU': {'FV_ARROW_HEAD_OPTIMIZATION': 0, 'LINEAR_SOLVER': 'SparseLU'},
    'blockElim': {'FV_ARROW_HEAD_OPTIMIZATION': 0, 'LINEAR_SOLVER': 'Band'},
}


# %% Figure matrix

AXES = [
    ("Sim. time", "compute", "Compute time in seconds"),
    ("DoF", "dof", "Degrees of freedom"),
    ("idas n_timesteps", "timesteps", "IDAS time steps"),
]

NORMS = [
    ("Max. error", "Linf", r"$L^\infty$ error in mol $/m^3$"),
    ("$L^2$ error", "L2", r"$L^2$ error in mol $/m^3$"),
]


# %% Benchmark definition

def benchmark_groups(method, small_test=False, ref_filepath=reference_data_path):
    """Benchmark configurations of one spatial method, by column geometry."""

    if method == 'dg':
        return [
            bench_configs.axial_flow_benchmark_dg(
                small_test=small_test, ref_filepath=ref_filepath),
            bench_configs.radial_flow_benchmark_dg(
                small_test=small_test, ref_filepath=ref_filepath),
        ]

    if method == 'fv':
        return [
            bench_configs.axial_flow_benchmark_fv(
                small_test=small_test, ref_filepath=ref_filepath),
            bench_configs.radial_flow_benchmark_fv(
                small_test=small_test, ref_filepath=ref_filepath),
        ]

    raise ValueError("Unknown benchmark method " + str(method))


def setting_names(method):
    """Names of every setting of one spatial method, in benchmark order.

    Used to enumerate the jobs of the workflow, so it must not need a CADET
    installation and is called without reference solutions.
    """

    names = []

    for config in benchmark_groups(method, ref_filepath=None):
        names.extend(config['cadet_config_names'])

    return names


def variant_names(method):
    """Names of every compared series of one spatial method."""

    return list(DG_VARIANTS if method == 'dg' else FV_VARIANTS)


def select_variants(method, selection):
    """The compared series, optionally restricted to a selection."""

    available = DG_VARIANTS if method == 'dg' else FV_VARIANTS

    selected = [name.strip() for name in (selection or '').split(',')
                if name.strip()]

    if not selected:
        return dict(available)

    unknown = [name for name in selected if name not in available]
    if unknown:
        raise ValueError(
            "Unknown variants " + ", ".join(unknown)
            + ", available: " + ", ".join(available))

    return {name: available[name] for name in selected}


def parse_builds(selection):
    """CADET installations to measure, as a list of (label, path).

    A build is given as label=path, or as a bare path whose directory name is then
    its label. An empty selection takes the installation on the PATH.
    """

    entries = [entry.strip() for entry in (selection or '').split(',')
               if entry.strip()]

    if not entries:
        return [('local', str(convergence.get_cadet_path()))]

    builds = []

    for entry in entries:

        if '=' in entry:
            label, path = entry.split('=', 1)
        else:
            label, path = Path(entry).name, entry

        builds.append((label.strip(), path.strip()))

    labels = [label for label, _ in builds]
    if len(set(labels)) != len(labels):
        raise ValueError("Build labels must be unique, got " + ", ".join(labels))

    return builds


def select_setting(method, name, small_test):
    """One setting of one spatial method, as a benchmark configuration."""

    for config in benchmark_groups(method, small_test=small_test):

        if name not in config['cadet_config_names']:
            continue

        index = config['cadet_config_names'].index(name)

        return {key: [copy.deepcopy(value[index])] for key, value in config.items()}

    raise ValueError(
        "Unknown setting " + str(name) + " for method " + str(method)
        + ", available: " + ", ".join(setting_names(method))
    )


def apply_variant(config, variant, options):
    """Writes the numerical options of one series into a benchmark configuration.

    The options do not reach the method group name of the convergence json, so
    each series also gets its own setting name. That separates both the h5 file
    names and the convergence json, which are overlaid again when plotting.
    """

    config['cadet_config_names'] = [
        name + '_' + variant for name in config['cadet_config_names']
    ]

    for model, unit_id in zip(config['cadet_config_jsons'], config['unit_IDs']):

        unit = model['input']['model']['unit_' + unit_id]

        if 'discretization' not in unit:
            raise ValueError(
                "Unit " + str(unit_id) + " has no discretization group to configure"
            )

        for key, value in options.items():
            unit['discretization'][key] = value

    return config


# %% Run

def run_build(method, name, output_path, cadet_path, n_reruns, small_test,
              variants, n_jobs=1):
    """Measures every series of one setting with one build.

    The simulations run serially unless asked otherwise, because simulations
    that share a machine do not have comparable compute times.
    """

    Path(output_path).mkdir(parents=True, exist_ok=True)

    # Each series keeps its own configuration objects, because
    # run_convergence_analysis resolves a missing reference into ref_files and drops
    # the corresponding level from ax_discs in place. Handing the same objects back
    # for the rebuild is what makes the second pass agree with the first; rebuilding
    # the configuration in between would drop a further level.
    configs = {
        variant: apply_variant(
            select_setting(method, name, small_test), variant, options)
        for variant, options in variants.items()
    }

    def analyze(config, rerun_sims):
        return bench_func.run_convergence_analysis(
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
            rerun_sims=rerun_sims,
            disc_refinement_functions=config['disc_refinement_functions'],
        )

    json_paths = {}

    for variant, config in configs.items():

        print("\n=== " + name + ", " + variant + " ===\n")

        json_paths[variant] = Path(output_path) / analyze(config, True)[0]

    if n_reruns > 1:

        print("\n=== " + name + ", keeping the fastest of "
              + str(n_reruns) + " runs ===\n")

        convergence.mult_sim_rerun(str(output_path), cadet_path, n_reruns)

        for config in configs.values():
            analyze(config, False)

    return configs, json_paths


def run_setting(method, name, output_path, builds, versions, n_reruns, small_test,
                variants, delete_h5_files=True, n_jobs=1):
    """Measures every series of one setting with every build.

    Each build writes into its own directory, so that builds do not overwrite each
    other's simulation files and each one is rerun with the binary that produced it.

    The simulation files of a build are no longer read once it has been analyzed,
    so they are dropped right there unless they are asked for. A benchmark writes
    one set per build and series, which is where the disk goes.
    """

    json_paths = {}
    configs = {}

    for label, cadet_path in builds:

        print("\n########## " + name + ", build " + label + " ##########\n")

        build_configs, build_jsons = run_build(
            method=method,
            name=name,
            output_path=Path(output_path) / label,
            cadet_path=cadet_path,
            n_reruns=n_reruns,
            small_test=small_test,
            variants=variants,
            n_jobs=n_jobs,
        )

        for variant, path in build_jsons.items():
            json_paths[(label, variant)] = path
            configs[(label, variant)] = build_configs[variant]

        if delete_h5_files:
            convergence.delete_h5_files(str(Path(output_path) / label))

    write_metadata(name, versions, configs, json_paths, output_path, n_reruns,
                   n_jobs)

    return json_paths


def describe_builds(builds):
    """Version, commit and build recipe of each measured build, by label.

    Reads them through the install path of each build rather than through the
    installation on the PATH, so that it also works when the builds are given
    explicitly and nothing is installed in the environment.

    A compute time is only comparable against another one produced by the same
    recipe, so whatever BENCHMARK_BUILD.json the installation carries is taken
    along. A build that was not produced by the workflow has none, which is not
    an error but is worth seeing in the metadata.
    """

    from cadet import Cadet

    versions = {}

    for label, cadet_path in builds:

        cadet = Cadet(install_path=cadet_path)

        versions[label] = {
            'cadet_path': str(cadet_path),
            'cadet_version': cadet.version,
            'cadet_commit_hash': cadet.commit_hash,
        }

        recipe_path = Path(cadet_path) / 'BENCHMARK_BUILD.json'
        if recipe_path.is_file():
            with open(recipe_path) as handle:
                versions[label]['build'] = json.load(handle)
        else:
            versions[label]['build'] = None

        print("::notice::build " + label + ": CADET-Core " + str(cadet.version)
              + ", commit " + str(cadet.commit_hash))

    return versions


def write_metadata(name, versions, configs, json_paths, output_path, n_reruns,
                   n_jobs):
    """Records what a figure of this setting may not be read without."""

    metadata = {
        'setting': name,
        'n_reruns': n_reruns,
        'n_jobs': n_jobs,
        'builds': versions,
        'series': {
            label + ', ' + variant: {
                'build': label,
                'variant': variant,
                'convergence_file': str(
                    Path(json_paths[(label, variant)]).relative_to(output_path)),
                'idas_abstol': config['idas_abstol'][0],
                'reference': str(config['ref_files'][0]),
                'ax_methods': config['ax_methods'][0],
                'ax_discs': config['ax_discs'][0],
                'par_methods': config['par_methods'][0],
                'par_discs': config['par_discs'][0],
            }
            for (label, variant), config in configs.items()
        },
    }

    with open(Path(output_path) / ('benchmark_' + name + '.json'), 'w') as handle:
        json.dump(metadata, handle, indent=2, default=str)


# %% Plot

def plot_setting(name, json_paths, output_path, section='outlet'):
    """Draws the figure matrix of one setting, one line per compared series."""

    many_builds = len({label for label, _ in json_paths}) > 1

    loaded = {}

    for (label, variant), path in json_paths.items():

        if not Path(path).exists():
            print("Missing convergence file " + str(path) + ", skipping "
                  + label + ", " + variant)
            continue

        with open(path) as handle:
            loaded[(label, variant)] = json.load(handle)['convergence']

    written = []

    for x_key, x_tag, xlabel in AXES:

        for y_key, y_tag, ylabel in NORMS:

            series = {}

            for (label, variant), methods in loaded.items():

                for method_name, method in methods.items():

                    if not isinstance(method, dict) or section not in method:
                        continue

                    data = method[section]
                    if x_key not in data or y_key not in data:
                        continue

                    name_parts = ([label] if many_builds else []) + [
                        variant, plotting.method_label(method_name)]
                    series[', '.join(name_parts)] = method

            if not series:
                continue

            fig, ax = plotting.plot_metric(
                series, x_key, y_key, section=section,
                xscale='log', yscale='log',
                xlabel=xlabel, ylabel=ylabel, title=name,
            )

            figure_path = Path(output_path) / (
                name + '_performance_' + x_tag + '_' + y_tag + '.png')
            fig.savefig(figure_path, dpi=200, bbox_inches='tight')
            plt.close(fig)

            written.append(figure_path)

    return written


# %% Fixtures

@pytest.fixture
def benchmark_method(request):
    return request.config.getoption("--benchmark-method")


@pytest.fixture
def benchmark_settings(request):
    return request.config.getoption("--benchmark-settings")


@pytest.fixture
def benchmark_variants(request):
    return request.config.getoption("--benchmark-variants")


@pytest.fixture
def cadet_paths(request):
    return request.config.getoption("--cadet-paths")


@pytest.fixture
def n_reruns(request):
    return request.config.getoption("--n-reruns")


@pytest.fixture
def benchmark_n_jobs(request):
    return request.config.getoption("--benchmark-n-jobs")


@pytest.fixture
def small_test(request):
    return request.config.getoption("--small-test")


@pytest.fixture
def delete_h5_files(request):
    return request.config.getoption("--delete-h5-files")


@pytest.fixture
def commit_message(request):
    return request.config.getoption("--commit-message")


@pytest.fixture
def rdm_debug_mode(request):
    return request.config.getoption("--rdm-debug-mode")


@pytest.fixture
def rdm_push(request):
    return request.config.getoption("--rdm-push")


@pytest.fixture
def branch_name(request):
    return request.config.getoption("--branch-name")


# %% Run with CADET-RDM

def test_linear_solver_benchmark(
    benchmark_method, benchmark_settings, benchmark_variants, cadet_paths,
    n_reruns, benchmark_n_jobs, small_test, delete_h5_files, commit_message,
    rdm_debug_mode, branch_name, rdm_push
):

    sys.path.append(str(Path(".")))

    if benchmark_method not in ('dg', 'fv'):
        raise ValueError(
            "--benchmark-method must be dg or fv, got " + str(benchmark_method))

    available = setting_names(benchmark_method)

    if benchmark_settings in (None, '', 'all'):
        selected = available
    else:
        selected = [name.strip() for name in benchmark_settings.split(',')
                    if name.strip()]

    unknown = [name for name in selected if name not in available]
    if unknown:
        raise ValueError(
            "Unknown settings " + ", ".join(unknown)
            + ", available: " + ", ".join(available))

    variants = select_variants(benchmark_method, benchmark_variants)
    builds = parse_builds(cadet_paths)

    project_repo = ProjectRepo(branch=branch_name)
    base_path = project_repo.output_path / "benchmark_linear_solver" / benchmark_method

    with project_repo.track_results(results_commit_message=commit_message,
                                    debug=rdm_debug_mode):

        versions = describe_builds(builds)

        for name in selected:

            output_path = base_path / name

            json_paths = run_setting(
                method=benchmark_method,
                name=name,
                output_path=output_path,
                builds=builds,
                versions=versions,
                n_reruns=n_reruns,
                small_test=small_test,
                variants=variants,
                delete_h5_files=delete_h5_files,
                n_jobs=benchmark_n_jobs,
            )

            plot_setting(name, json_paths, output_path)

    if rdm_push:
        project_repo.push()
