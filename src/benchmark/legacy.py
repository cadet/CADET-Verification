# -*- coding: utf-8 -*-
"""Bridging a benchmark definition into the configuration dictionaries.

``bench_configs`` states a benchmark as a row across a dozen parallel lists and
``run_convergence_analysis`` consumes it that way. A migrated setting is stated
once, as a :class:`~src.benchmark.definition.Benchmark`, and spread back out
here, so that both the verification run and the performance benchmark keep
working while the entry points are migrated one at a time.

This module exists only for that transition and goes away with the last caller
of ``run_convergence_analysis``.
"""

from src.benchmark.discretization import values_at
from src.benchmark.model import build
from src.benchmark.runner import (
    refinement_axes,
    reference_solution,
    resolved_levels,
    simulation,
)


TOLERANCE_PATH = 'solver/time_integrator/ABSTOL'


def _tolerance(benchmark):

    values = values_at(benchmark.baseline, TOLERANCE_PATH)

    if not values:
        raise KeyError(
            "Benchmark " + benchmark.name + " has no " + TOLERANCE_PATH
            + " in its baseline, which the configuration lists ask for"
        )

    return values[0]


def refinement_function(benchmark, levels):
    """A ``disc_refinement_functions`` entry that builds one level.

    Every benchmark goes through its model's ``build``, so a model that has to
    be rebuilt for every level and one that only has its element count written
    over take the same path here.
    """

    def refine(disc_idx=0, output_path=None, only_return_name=False, **kwargs):

        model = simulation(benchmark, levels[disc_idx], output_path,
                           save=not only_return_name)

        return model.filename if only_return_name else model

    return refine


def benchmark_config(benchmarks, small_test=False, ref_filepath=None,
                     include_sens=None, full_refinement=False):
    """The configuration dictionary of a list of benchmarks.

    ``ref_filepath`` of ``None`` leaves the references out, which is what lets
    a workflow enumerate the settings without a CADET installation.
    ``include_sens`` of ``None`` takes what each benchmark declares; a group
    that switches sensitivities on for all of its settings at once overrides it.
    ``full_refinement`` runs the levels of the study a benchmark is taken from,
    where it states more than a verification run affords.

    The reference is resolved before the levels are, since a benchmark that
    has to make its own reference spends a level on it.
    """

    config = {key: [] for key in (
        'cadet_config_jsons', 'cadet_config_names', 'include_sens',
        'ref_files', 'unit_IDs', 'refinement_ID', 'which', 'idas_abstol',
        'ax_methods', 'ax_discs', 'par_methods', 'par_discs',
        'rad_methods', 'rad_discs', 'disc_refinement_functions',
    )}

    for benchmark in benchmarks:
        reference = (None if ref_filepath is None
                     else reference_solution(benchmark, ref_filepath))

        levels = resolved_levels(benchmark, small_test,
                                 full_refinement=full_refinement,
                                 has_reference=reference is not None)
        axes = refinement_axes(benchmark, levels)

        config['cadet_config_jsons'].append(
            build(benchmark.model, benchmark.baseline, **benchmark.model_kwargs))
        config['cadet_config_names'].append(benchmark.setting)
        config['include_sens'].append(
            benchmark.include_sens if include_sens is None else include_sens)
        config['ref_files'].append([reference])
        config['unit_IDs'].append(benchmark.solution_unit)
        config['refinement_ID'].append(benchmark.unit_id)
        config['rad_methods'].append([axes['rad'][0]])
        config['rad_discs'].append([axes['rad'][1]])
        config['which'].append(benchmark.which)
        config['idas_abstol'].append([_tolerance(benchmark)])
        config['ax_methods'].append([axes['ax'][0]])
        config['ax_discs'].append([axes['ax'][1]])
        config['par_methods'].append([axes['par'][0]])
        config['par_discs'].append([axes['par'][1]])
        config['disc_refinement_functions'].append(
            [refinement_function(benchmark, levels)])

    return config


def extend(config, addition):
    """Appends every row of @p addition to @p config, in place."""

    for key, rows in addition.items():
        config[key].extend(rows)

    return config


def merge(*configs):
    """One configuration dictionary holding the rows of all of @p configs.

    Groups that differ in more than the benchmarks they select, such as one
    that switches sensitivities on, are built separately and merged here.
    """

    merged = {key: [] for key in configs[0]}

    for config in configs:
        extend(merged, config)

    return merged
