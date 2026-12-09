"""

This script defines the performance benchmarks of the column geometries, i.e. of
the radial flow cylinder shell and the frustum.

Two chromatography settings are run in both geometries with the WENO finite
volume scheme and DG of polynomial degrees three to five: the four component
steric mass action load-wash-elute setting of a lumped rate model with pores, see
src/benchmark_models/setting_Col1D_SMA_4comp_LWE_benchmark1.py, and the two
component Langmuir setting of a lumped rate model without pores, see
src/benchmark_models/setting_Col1D_langLRM_2comp_benchmark1.py. Both settings and
their refinement steps are the ones of Breuer et al. (2023),
doi:10.1016/j.compchemeng.2023.108340, here on the geometries of the column
geometry publication.

What these studies measure is not the order of convergence, which the EOC studies
of src/column_geometries.py report, but what each method costs to reach a given
approximation error. Every method of a setting is therefore measured against the
same stored reference solution, which is finer than every level of its sweep, see
src/bench_configs.py and data/CADET-Core_reference/chromatography: runtimes of
different methods can only be compared at errors measured against the same
solution. A setting whose reference is missing falls back to the self-convergence
of the convergence analysis, in which case its methods are no longer comparable
to one another.

The sweeps of the publication run for days, which is more than a verification run
can spend, so they are shortened here by their most expensive levels, and a small
test runs the same three levels as the axial chromatography benchmarks;
full_refinement restores the sweeps of the publication.

"""

import os
from pathlib import Path

import src.bench_func as bench_func
from src.benchmark import legacy, registry
from src.benchmark.settings import geometry_performance


# Root of the reference data; the reference solutions live in the chromatography
# subdirectory of the CADET-Core references.
_reference_data_path_ = str(Path(__file__).resolve().parent.parent / 'data')


def geometry_performance_tests(n_jobs, small_test, output_path, cadet_path,
                               full_refinement=False):
    """Run the performance benchmarks of the column geometries.

    Parameters
    ----------
    n_jobs : int
        Number of parallel jobs of the convergence analysis, -1 uses all cores.
    small_test : bool
        Run strongly shortened refinement sweeps.
    output_path : string or Path
        Output folder of the simulations and the convergence data.
    cadet_path : string
        CADET installation path.
    full_refinement : bool
        Carry the sweeps as far as the publication does. This takes days and
        belongs on a machine that can spend them.
    """

    output_path = str(output_path)

    os.makedirs(output_path, exist_ok=True)

    config = legacy.benchmark_config(
        registry.select(geometry_performance.registered_names()),
        small_test=small_test, ref_filepath=_reference_data_path_,
        full_refinement=full_refinement)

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
        disc_refinement_functions=config['disc_refinement_functions'],
    )
