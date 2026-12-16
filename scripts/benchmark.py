# -*- coding: utf-8 -*-
"""

Runs one performance study and draws its figures.

A performance study measures what a numerical choice costs to reach a given
accuracy, rather than what it converges to: the same registered benchmarks a
verification run uses, run once per compared series, with the error read over
compute time. Which benchmarks and which series is stated in
src/benchmark/settings, not here, so a new study is a new module there and not
a new script. --study names one, see src.benchmark.study.names().

Several CADET-Core builds can be measured in one go, given as --cadet-paths,
which is how one commit is compared against another. Compute time is not
comparable across machines, so every series of a figure, over both builds and
numerical choices, is measured in the same job. Jobs split by benchmark
instead, selected by --benchmarks.

"""

# %% Include packages
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pytest

from cadetrdm import ProjectRepo

from src.benchmark import registry, runner, settings, study  # noqa: F401
from src.benchmark.discretization import values_at
import src.utility.convergence as convergence
import src.utility.plotting as plotting


# %% Reference data paths
reference_data_path = str(
    Path(__file__).resolve().parent.parent / 'data'
)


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

TOLERANCE_PATH = 'solver/time_integrator/ABSTOL'


# %% Selection

def select_benchmarks(selected_study, selection, small_test):
    """The benchmarks to measure, optionally restricted to a selection."""

    available = selected_study.benchmark_names(small_test)

    if selection in (None, '', 'all'):
        return available

    selected = [name.strip() for name in selection.split(',') if name.strip()]

    unknown = [name for name in selected if name not in available]
    if unknown:
        raise ValueError(
            "Unknown benchmarks " + ", ".join(unknown) + " for study "
            + selected_study.name + ", available: " + ", ".join(available))

    return selected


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


# %% Run

def shared_reference(benchmark, output_path, series, producing, small_test,
                     cadet_path=None, data_path=None, use_reference=True):
    """The file every series of this benchmark measures itself against, by name.

    None where the benchmark names a reference that applies, which no series
    has to make and which is already finer than anything the run resolves.
    Where it does not, one series makes it out of a level beyond the ones it
    reports, so that the series of a benchmark are comparable to each other
    rather than each to a reference of its own.
    """

    if producing is None or producing not in series:
        return None

    if runner.reference_solution(benchmark, data_path, use_reference) is not None:
        return None

    return runner.self_reference_name(
        benchmark, output_path, series[producing], producing, small_test,
        cadet_path=cadet_path, extra_levels=runner.spare_level(benchmark))


def run_build(benchmark, output_path, cadet_path, n_reruns, small_test, series,
              n_jobs=1, data_path=None, use_reference=True,
              producing=None, references=None):
    """Measures every series of one benchmark with one build.

    The simulations run serially unless asked otherwise, because simulations
    that share a machine do not have comparable compute times.

    The series share a directory and are told apart by their name, which
    reaches both the simulation files and the convergence json, so that the
    repetitions of all of them are one pass over that directory.

    Where no reference applies, the series that makes one is measured first,
    since the level it makes it out of has to exist by the time the others are
    analyzed. That series runs one level further than it reports and takes
    that level as its own reference, the way any series without a stated one
    does.

    A series that states a reference of its own is measured against that one
    instead, which is what a series solving a model a stored solution covers
    should be measured against.
    """

    Path(output_path).mkdir(parents=True, exist_ok=True)

    made = shared_reference(benchmark, output_path, series, producing,
                            small_test, cadet_path, data_path, use_reference)

    def makes_the_reference(variant_name):
        return made is not None and variant_name == producing

    def reference_for(variant_name):

        stated = runner.series_reference(
            (references or {}).get(variant_name), benchmark, data_path)

        if stated is not None:
            return stated

        return None if makes_the_reference(variant_name) else made

    def analyze(variant_name, variant, rerun_sims):
        return runner.run_benchmark(
            benchmark,
            output_path=output_path,
            cadet_path=cadet_path,
            variant=variant,
            variant_name=variant_name,
            small_test=small_test,
            n_jobs=n_jobs,
            rerun_sims=rerun_sims,
            data_path=data_path,
            use_reference=use_reference,
            reference=reference_for(variant_name),
            extra_levels=(runner.spare_level(benchmark)
                          if makes_the_reference(variant_name) else 0),
        )

    json_paths = {}

    for variant_name, variant in series.items():

        print("\n=== " + benchmark.name + ", " + (variant_name or 'single')
              + " ===\n")

        json_paths[variant_name] = analyze(variant_name, variant, True)

    if n_reruns > 1:

        print("\n=== " + benchmark.name + ", keeping the fastest of "
              + str(n_reruns) + " runs ===\n")

        convergence.mult_sim_rerun(str(output_path), cadet_path, n_reruns)

        for variant_name, variant in series.items():
            analyze(variant_name, variant, False)

    return json_paths


def run_benchmark(benchmark, output_path, builds, versions, n_reruns,
                  small_test, series, delete_h5_files=True, n_jobs=1,
                  data_path=None, use_reference=True, producing=None,
                  references=None):
    """Measures every series of one benchmark with every build.

    Each build writes into its own directory, so that builds do not overwrite each
    other's simulation files and each one is rerun with the binary that produced it.

    The simulation files of a build are no longer read once it has been analyzed,
    so they are dropped right there unless they are asked for. A benchmark writes
    one set per build and series, which is where the disk goes.
    """

    json_paths = {}

    for label, cadet_path in builds:

        print("\n########## " + benchmark.name + ", build " + label
              + " ##########\n")

        for variant_name, path in run_build(
                benchmark=benchmark,
                output_path=Path(output_path) / label,
                cadet_path=cadet_path,
                n_reruns=n_reruns,
                small_test=small_test,
                series=series,
                n_jobs=n_jobs,
                data_path=data_path,
                use_reference=use_reference,
                producing=producing,
                references=references,
        ).items():
            json_paths[(label, variant_name)] = path

        if delete_h5_files:
            convergence.delete_h5_files(str(Path(output_path) / label))

    write_metadata(benchmark, versions, json_paths, output_path, n_reruns,
                   small_test, series, n_jobs, data_path, use_reference,
                   producing, references)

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


def write_metadata(benchmark, versions, json_paths, output_path, n_reruns,
                   small_test, series, n_jobs, data_path, use_reference=True,
                   producing=None, references=None):
    """Records what a figure of this benchmark may not be read without.

    The refinement is read back out of the resolved discretizations rather
    than restated, so that the metadata cannot disagree with what was run.
    """

    named = runner.reference_solution(benchmark, data_path, use_reference)

    makes_it = named is None and producing is not None and producing in series

    tolerance = values_at(benchmark.baseline, TOLERANCE_PATH)

    stated = {
        name: runner.series_reference((references or {}).get(name), benchmark,
                                      data_path)
        for name in series
    }

    def has_reference(variant_name):
        if stated[variant_name] is not None:
            return True
        if makes_it:
            return variant_name != producing
        return named is not None

    def describe_reference(variant_name):
        if stated[variant_name] is not None:
            declared = (references or {})[variant_name]
            if declared is True:
                return str(benchmark.reference)
            if callable(declared):
                return ('stated by this series: '
                        + getattr(declared, '__name__', 'a lookup'))
            return str(declared)
        if makes_it:
            beyond = ', one level beyond the compared ones'
            return ('its own level beyond the compared ones'
                    if variant_name == producing
                    else 'finest level of series ' + producing + beyond)
        return (str(benchmark.reference) if use_reference
                else 'finest level of this series')

    def axes_of(variant_name, variant):
        return runner.refinement_axes(benchmark, runner.resolved_levels(
            benchmark, small_test, variant,
            has_reference=has_reference(variant_name),
            extra_levels=(runner.spare_level(benchmark)
                          if makes_it and variant_name == producing else 0)))

    resolved = {name: axes_of(name, variant)
                for name, variant in series.items()}

    metadata = {
        'benchmark': benchmark.name,
        'setting': benchmark.setting,
        'n_reruns': n_reruns,
        'n_jobs': n_jobs,
        'builds': versions,
        'series': {
            label + ', ' + (variant_name or 'single'): {
                'build': label,
                'variant': variant_name,
                'convergence_file': str(
                    Path(path).relative_to(output_path)),
                'idas_abstol': tolerance[0] if tolerance else None,
                'reference': describe_reference(variant_name),
                'ax_methods': resolved[variant_name]['ax'][0],
                'ax_discs': resolved[variant_name]['ax'][1],
                'par_methods': resolved[variant_name]['par'][0],
                'par_discs': resolved[variant_name]['par'][1],
                'rad_methods': resolved[variant_name]['rad'][0],
                'rad_discs': resolved[variant_name]['rad'][1],
            }
            for (label, variant_name), path in json_paths.items()
        },
    }

    with open(Path(output_path) / ('benchmark_' + benchmark.name + '.json'),
              'w') as handle:
        json.dump(metadata, handle, indent=2, default=str)


# %% Plot

def plot_benchmark(name, json_paths, output_path, section='outlet'):
    """Draws the figure matrix of one benchmark, one line per compared series."""

    many_builds = len({label for label, _ in json_paths}) > 1

    loaded = {}

    for (label, variant), path in json_paths.items():

        if not Path(path).exists():
            print("Missing convergence file " + str(path) + ", skipping "
                  + label + ", " + (variant or 'single'))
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

                    name_parts = (([label] if many_builds else [])
                                  + ([variant] if variant else [])
                                  + [plotting.method_label(method_name)])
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
def benchmark_study(request):
    return request.config.getoption("--study")


@pytest.fixture
def benchmark_names(request):
    return request.config.getoption("--benchmarks")


@pytest.fixture
def benchmark_series(request):
    return request.config.getoption("--series")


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

def test_performance_benchmark(
    benchmark_study, benchmark_names, benchmark_series, cadet_paths,
    n_reruns, benchmark_n_jobs, small_test, delete_h5_files, commit_message,
    rdm_debug_mode, branch_name, rdm_push
):

    sys.path.append(str(Path(".")))

    selected_study = study.get(benchmark_study)

    selected = select_benchmarks(selected_study, benchmark_names, small_test)
    series = selected_study.series(benchmark_series)
    builds = parse_builds(cadet_paths)

    project_repo = ProjectRepo(branch=branch_name)
    base_path = project_repo.output_path / selected_study.name

    with project_repo.track_results(results_commit_message=commit_message,
                                    debug=rdm_debug_mode):

        versions = describe_builds(builds)

        for benchmark in registry.select(selected):

            output_path = base_path / benchmark.name

            json_paths = run_benchmark(
                benchmark=benchmark,
                output_path=output_path,
                builds=builds,
                versions=versions,
                n_reruns=n_reruns,
                small_test=small_test,
                series=series,
                delete_h5_files=delete_h5_files,
                n_jobs=benchmark_n_jobs,
                data_path=reference_data_path,
                use_reference=selected_study.use_reference,
                producing=selected_study.producing_series(series),
                references=selected_study.references,
            )

            plot_benchmark(benchmark.name, json_paths, output_path)

    if rdm_push:
        project_repo.push()
