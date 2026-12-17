# -*- coding: utf-8 -*-
"""Running one compared series of a benchmark and writing its convergence data.

The discretization of every level is resolved from the baseline, and the
refinement axes that post-processing still asks for are read back out of those
resolved discretizations. That is the inversion this package is for: the lists
of methods and cells are derived from the discretization rather than being the
place a refinement is stated, so a benchmark that refines something no list
covers needs nothing added here.

The error computation, the order of convergence and the output format are the
established ones and are not touched.
"""

import copy
from pathlib import Path

from cadet import Cadet
from joblib import Parallel, delayed
import pandas as pd

import src.bench_func as bench_func
import src.utility.convergence as convergence
from src.benchmark.discretization import resolve, values_at
from src.benchmark.model import build
from src.benchmark.naming import (
    discretization_axes,
    simulation_name,
    unit_discretization,
)


ABSTOL = 'solver/time_integrator/ABSTOL'

DATA_PATH = str(Path(__file__).resolve().parent.parent.parent / 'data')


def spare_level(benchmark):
    """Levels a series adds to keep the reference it makes finer than its own.

    A series that makes a reference out of its finest level hands the series it
    serves a reference no finer than their finest level, where a discretization
    error and the distance between two models cannot be told apart. One level
    more puts it beyond every level any of them reports. A benchmark that
    already affords that level when it references itself needs none.
    """

    return 0 if benchmark.extra_level_without_reference else 1


def resolved_levels(benchmark, small_test=False, variant=None,
                    full_refinement=False, has_reference=True,
                    extra_levels=0):
    """The discretization of every level of one compared series, coarsest first."""

    return [
        resolve(benchmark.baseline, benchmark.refine, level, variant)
        for level in range(
            benchmark.levels(small_test, full_refinement, has_reference)
            + extra_levels)
    ]


def simulation(benchmark, discretization, output_path, variant_name='',
               disambiguate=False, save=True, cadet_path=None,
               include_sens=None):
    """The Cadet object of one level, saved under its own name.

    The installation is named here rather than left to be found on the PATH,
    since a benchmark measures particular builds and the one that writes a file
    should be the one that runs it. ``include_sens`` of None takes what the
    benchmark declares; a run that switches the sensitivities of all of its
    settings on at once states it instead.
    """

    config = build(benchmark.model, discretization, **dict(benchmark.model_kwargs))

    if include_sens is None:
        include_sens = benchmark.include_sens

    if not include_sens and 'sensitivity' in config['input']:
        config = copy.deepcopy(config)
        config['input'].pop('sensitivity')

    # Named after the configuration rather than after the discretization it was
    # resolved from: a model that derives discretization values, such as the
    # operator variant a geometry needs, settles them only here.
    name = simulation_name(
        benchmark.files, config['input'], variant=variant_name,
        unit_id=benchmark.unit_id, disambiguate=disambiguate)

    if name is None:
        raise ValueError(
            "Benchmark " + benchmark.name + " resolved to a discretization "
            "that has no name"
        )

    model = Cadet() if cadet_path is None else Cadet(install_path=cadet_path)
    model.root.input = copy.deepcopy(config['input'])
    model.filename = str(Path(output_path) / name)

    if save:
        model.save()

    return model


def refinement_axes(benchmark, discretizations):
    """The method and the per level resolution of each axis, read back out.

    Post-processing takes the axes as a method and a list of resolutions. They
    are derived here rather than stated, so that they cannot disagree with what
    was actually simulated.
    """

    axes = [discretization_axes(resolved, benchmark.unit_id)
            for resolved in discretizations]

    def axis(key):
        if axes[0][key] is None:
            return None, None
        return axes[0][key][0], [entry[key][1] for entry in axes]

    return {'ax': axis('ax'), 'par': axis('par'), 'rad': axis('rad')}


def has_grid(axes):
    """Whether the refined unit has a grid, given its :func:`refinement_axes`.

    A stirred tank has none, so that the time integration tolerance is all there
    is to refine.
    """

    return any(cells is not None and cells[0] is not None
               for _, cells in axes.values())


def tolerance_table(discretizations, names, reference, unit, which):
    """The errors and the cost of a unit that is refined in time only.

    Takes the columns of the convergence table that do not depend on a grid, so
    without degrees of freedom and without an order of convergence.
    """

    errors = convergence.calculate_all_abs_errors(
        names, reference, unit=unit, which=which).astype(float)

    return pd.DataFrame({
        'ABSTOL': [values_at(resolved, ABSTOL)[0]
                   for resolved in discretizations],
        'Max. error': [convergence.calculate_Linf_error(e) for e in errors],
        '$L^1$ error': [convergence.calculate_L1_error(e) for e in errors],
        '$L^2$ error': [convergence.calculate_L2_error(e) for e in errors],
        'Min. value': convergence.calculate_all_min_vals(
            names, unit=unit, which=which),
        'Sim. time': convergence.get_compute_times(names),
        'idas n_timesteps': convergence.get_all_idas_timesteps(names),
    })


def method_name(benchmark, discretization):
    """The key a series is written under in the convergence json.

    Read off what was simulated: the operator variant and the grid faces that
    decide the key are settled by the model, not by the refinement. A unit
    without a grid has no method.
    """

    if not has_grid(refinement_axes(benchmark, [discretization])):
        return 'CSTR'

    bulk, particle = unit_discretization(discretization, benchmark.unit_id)
    name = convergence.generate_bulkDisc_name(bulk)

    if particle is not None:
        name = name + convergence.generate_parDisc_name(particle, name)

    return name


def convergence_name(benchmark, variant_name=''):
    """The convergence data of one setting, of one compared series of it.

    The numerical methods of a setting share one json, each as its own group,
    which is what lets them be plotted against one another. A compared series
    is not a method and does not reach that group name, so it gets a json of
    its own, overlaid again when plotting.
    """

    return ('convergence_' + benchmark.setting
            + ('_' + variant_name if variant_name else ''))


def reference_solution(benchmark, data_path=None, use_reference=True):
    """The reference a benchmark is compared against, loaded.

    A benchmark names its reference by path so that it can be defined and
    listed without a CADET installation; the solution itself is only needed
    once there is something to compare. ``use_reference`` of False compares
    against the finest level instead, which is how a run without the reference
    data still reports an order of convergence.
    """

    if benchmark.reference is None or not use_reference:
        return None

    data_path = data_path or DATA_PATH

    if callable(benchmark.reference):
        return benchmark.reference(data_path)

    return convergence.get_solution(str(Path(data_path) / benchmark.reference))


def run_or_remove(model, cadet_path):
    """Runs a simulation and removes its file if it fails.

    A missing file is what tells a later analysis of the same directory that
    the level failed.
    """

    try:
        bench_func.run_simulation_in_verification(model, cadet_path)
    except Exception as error:
        print("::warning::skipping " + Path(model[0].filename).name + ": "
              + str(error))
        Path(model[0].filename).unlink(missing_ok=True)


def run_benchmark(benchmark, output_path, cadet_path=None, variant=None,
                  variant_name='', small_test=False, disambiguate=False,
                  n_jobs=-1, rerun_sims=True, data_path=None,
                  full_refinement=False, use_reference=True,
                  include_sens=None, reference=None, solution_unit=None,
                  extra_levels=0, **kwargs):
    """Runs one compared series of @p benchmark and writes its convergence data.

    Parameters
    ----------
    benchmark : Benchmark
        What to run.
    output_path : str or Path
        Directory the simulation files and the convergence json are written to.
    cadet_path : str or None
        Installation to measure. None uses the one of the environment.
    variant : Variant or None
        The compared series, applied after the refinement.
    variant_name : str
        Name of that series, which separates its simulation files and its
        convergence json.
    small_test : bool
        Run the reduced number of levels.
    disambiguate : bool
        Put a digest of the discretization into the simulation names.
    n_jobs : int
        Workers for the simulations.
    rerun_sims : bool
        Run the simulations, as opposed to only reading files a previous run
        left behind.
    full_refinement : bool
        Run the levels of the study the benchmark is taken from.
    use_reference : bool
        Compare against the reference the benchmark states. False compares
        against the finest level, for a run without the reference data.
    include_sens : bool or None
        Compute the sensitivities a setting defines. None takes what the
        benchmark declares.
    reference : np.ndarray or None
        A loaded solution to compare against instead of the one the benchmark
        names, for a second analysis of the same simulations.
    solution_unit : str or None
        The unit the solution is read at, where that is not the one the
        benchmark names.
    extra_levels : int
        Levels to run beyond the ones of the benchmark, for the series that
        makes the reference the others are measured against, see
        :func:`spare_level`.

    Returns
    -------
    Path
        The convergence json.
    """

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Resolved first: a benchmark that has to make its own reference spends a
    # level on it and states that it runs one more.
    if reference is None:
        reference = reference_solution(benchmark, data_path, use_reference)

    if solution_unit is None:
        solution_unit = benchmark.solution_unit

    discretizations = resolved_levels(
        benchmark, small_test, variant, full_refinement,
        has_reference=reference is not None, extra_levels=extra_levels)

    models = [simulation(benchmark, resolved, output_path, variant_name,
                         disambiguate, save=rerun_sims, cadet_path=cadet_path,
                         include_sens=include_sens)
              for resolved in discretizations]

    names = [model.filename for model in models]

    if rerun_sims:
        run = (run_or_remove if benchmark.skip_failed
               else bench_func.run_simulation_in_verification)
        Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(run)(model, cadet_path) for model in zip(models))

    skipped = []

    if benchmark.skip_failed:
        finished = [Path(name).exists() for name in names]

        if not any(finished) or (reference is None and not finished[-1]):
            raise RuntimeError(
                "Benchmark " + benchmark.name + " has no finished simulation "
                "to report or to take as the reference")

        skipped = [Path(name).name
                   for name, done in zip(names, finished) if not done]
        discretizations, models, names = (
            [entry for entry, done in zip(entries, finished) if done]
            for entries in (discretizations, models, names))

    commit_hash = convergence.get_simulation(names[0]).commit_hash

    if reference is None:
        # The finest level is the reference and leaves the convergence table,
        # which is why a benchmark without a stated reference needs one more
        reference = Path(names.pop()).name
        discretizations.pop()
        models.pop()

    axes = refinement_axes(benchmark, discretizations)

    kwargs.setdefault('refinement_ID', benchmark.unit_id)

    if has_grid(axes):
        table = convergence.recalculate_results(
            file_path=str(output_path) + '/',
            model=benchmark.setting,
            ax_method=axes['ax'][0], ax_cells=axes['ax'][1],
            par_method=axes['par'][0], par_cells=axes['par'][1],
            rad_method=axes['rad'][0], rad_cells=axes['rad'][1],
            exact_name=reference,
            unit=solution_unit,
            which=benchmark.which,
            incl_min_val=True,
            transport_model=benchmark.transport_model,
            ncomp=benchmark.n_comp,
            nbound=benchmark.bound_states,
            save_path_=None,
            simulation_names=names,
            save_names=None,
            export_results=False,
            **kwargs
        )
    else:
        table = tolerance_table(
            discretizations, names,
            str(output_path / reference) if isinstance(reference, str)
            else reference,
            solution_unit, benchmark.which)

    group = method_name(benchmark, models[0].root['input'])
    result_name = convergence_name(benchmark, variant_name)
    result_path = output_path / (result_name + '.json')

    meta = {
        'name': result_name,
        'cadet_commit_last_run': commit_hash,
    }

    if skipped:
        meta['skipped_simulations'] = skipped

    bench_func.write_meta_json(str(result_path), meta)

    if benchmark.which == 'bulk':
        prefix = ('bulk' if kwargs.get('time_point') is not None
                  else 'bulk_slice_z' + str(kwargs.get('normed_coord')))
        for component, component_table in table.items():
            bench_func.write_result_json(
                str(result_path), group, component_table.to_dict(orient='list'),
                sub_group=prefix + '_component_%03d' % component, is_dict=True)
    else:
        bench_func.write_result_json(
            str(result_path), group, table.to_dict(orient='list'),
            sub_group='outlet', is_dict=True)

    write_sensitivity_data(
        benchmark, models[0].root['input'], output_path, result_path, group,
        names, reference, axes, commit_hash, solution_unit, **kwargs)

    return result_path


def sensitivity_names(config):
    """The parameters a configuration differentiates, in their order."""

    sensitivity = config.get('sensitivity')

    if not sensitivity:
        return []

    count = sensitivity.get('nsens') or sensitivity.get('NSENS') or 0

    def name(index):
        parameter = sensitivity['param_%03d' % index]
        stated = parameter.get('sens_name') or parameter.get('SENS_NAME')

        return (stated.decode() if isinstance(stated, bytes) else str(stated))

    return [name(index) for index in range(count)]


def write_sensitivity_data(benchmark, config, output_path, result_path, group,
                           names, reference, axes, commit_hash, solution_unit,
                           **kwargs):
    """One convergence table per differentiated parameter.

    The sensitivities are a second series computed from the same simulations,
    each written under the parameter it belongs to.
    """

    for index, sens_name in enumerate(sensitivity_names(config)):

        table = convergence.recalculate_results(
            file_path=str(output_path) + '/',
            model=benchmark.setting,
            ax_method=axes['ax'][0], ax_cells=axes['ax'][1],
            par_method=axes['par'][0], par_cells=axes['par'][1],
            rad_method=axes['rad'][0], rad_cells=axes['rad'][1],
            exact_name=reference,
            unit=solution_unit,
            which='sens_' + benchmark.which,
            incl_min_val=True,
            transport_model=None, ncomp=None, nbound=None,
            save_path_=None,
            simulation_names=names,
            save_names=None,
            export_results=False,
            sensIdx=index,
            **kwargs
        ).to_dict(orient='list')

        if commit_hash is not None:
            table['cadet_commit'] = commit_hash

        bench_func.write_result_json(
            str(result_path), group, table,
            sub_group='sens_' + sens_name, is_dict=True)


def compared_simulations(benchmark, output_path, small_test=False,
                         variant=None, variant_name='', disambiguate=False,
                         data_path=None, use_reference=True,
                         full_refinement=False, cadet_path=None,
                         extra_levels=0):
    """The simulation files of the levels a run compares, coarsest first.

    Without running anything, for a script that goes back to the solutions a
    run has written. A series that makes its own reference spends its finest
    level on it, which is not one of the compared ones, and ``extra_levels``
    is the level it ran beyond the ones it reports, see :func:`spare_level`.
    """

    reference = reference_solution(benchmark, data_path, use_reference)

    names = [
        simulation(benchmark, resolved, output_path, variant_name,
                   disambiguate, save=False, cadet_path=cadet_path).filename
        for resolved in resolved_levels(
            benchmark, small_test, variant, full_refinement,
            has_reference=reference is not None, extra_levels=extra_levels)
    ]

    return names if reference is not None else names[:-1]


def self_reference_name(benchmark, output_path, variant=None, variant_name='',
                        small_test=False, disambiguate=False,
                        full_refinement=False, cadet_path=None,
                        extra_levels=0):
    """The simulation file a series makes its reference out of, by name.

    The finest level of a series, which a run without a stored reference spends
    on the reference instead of reporting. Named without running anything, so
    that the series of one benchmark can be told which file to measure
    themselves against before any of them has run, which is what keeps them
    comparable to each other rather than each to itself.
    """

    levels = resolved_levels(benchmark, small_test, variant, full_refinement,
                             has_reference=False, extra_levels=extra_levels)

    return Path(simulation(benchmark, levels[-1], output_path, variant_name,
                           disambiguate, save=False,
                           cadet_path=cadet_path).filename).name


def run_benchmarks(benchmarks, output_path, **kwargs):
    """Runs every benchmark of @p benchmarks and returns its convergence json.

    The simulations of one benchmark are what is run in parallel, so the
    benchmarks themselves are run one after the other.
    """

    return [run_benchmark(benchmark, output_path, **kwargs)
            for benchmark in benchmarks]
