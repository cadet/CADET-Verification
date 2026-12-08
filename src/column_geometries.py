"""

This script defines the EOC studies of the column geometries, i.e. of the radial
flow cylinder shell, the frustum, and the smoothly varying cross section, and of an
axially varying bulk porosity on top of them.

Every physical setting is compared against exactly one reference, which all spatial
methods of that setting share: the analytical solution of the initial value problem
where one exists (advection only and dispersion only, see src/analytical.py), and
otherwise a stored CADET solution (combined advection and dispersion, and the
settings with particles). Both kinds live under data/, see src/geometry_references.py.

The studies are defined by geometry_tests, which src/transport_convDisp.py calls, so
that all transport EOC studies are run from one place. src/column_geometries.py
runs the geometry studies on their own.

"""

from pathlib import Path
import os

import src.utility.convergence as convergence
from src import analytical
from src import bench_configs
from src import bench_func
from src.benchmark import legacy, registry
from src.benchmark.settings import col1d_transport_geometries


# The settings themselves, and the reference and the spatial methods of each,
# are stated in src/benchmark/settings/col1d_transport_geometries.py, which
# registers one benchmark per setting and method. This script selects them and
# runs them.


def geometry_tests(n_jobs, small_test, output_path, cadet_path,
                   regenerate_references=False, delete_h5_files=False):
    """Run the EOC studies of the column geometries.

    Parameters
    ----------
    n_jobs : int
        Number of parallel jobs of the convergence analysis, -1 uses all cores.
    small_test : bool
        Run strongly shortened refinement sweeps.
    output_path : string or Path
        Output folder; the simulations are written to its chromatography subfolder.
    cadet_path : string
        CADET installation path.
    regenerate_references : bool
        Rewrite the analytical references from the model settings before running.
        The references are fixed inputs of the study: running it compares against the
        stored ones and never recomputes them, so that a result cannot silently change
        together with the reference it is measured against. Rebuilding them is an act
        of maintenance rather than part of running the study, and its result belongs
        in a commit of its own. The CADET references are never computed here at all;
        each setting names the stored file it uses, see
        src/benchmark/settings/col1d_transport_geometries.py.
    delete_h5_files : bool
        Delete the simulation files after the analysis.
    """

    output_path = Path(output_path)

    # The convergence analysis writes into the chromatography subdirectory, which has
    # to exist before the first simulation is saved.
    os.makedirs(output_path / "transport", exist_ok=True)

    # Root of the reference data; the analytical and the CADET references live in
    # their respective subdirectories, see src/geometry_references.py.
    reference_data_path = str(Path(__file__).resolve().parent.parent / 'data')

    if regenerate_references:
        analytical.generate_geometry_references(
            output_dir=str(Path(reference_data_path) / 'CADET-Verification_reference'),
            user_solution_times_unit_state=col1d_transport_geometries.SOLUTION_TIMES,
        )

    cadet_configs = []
    cadet_config_names = []
    include_sens = []
    ref_files = []
    unit_IDs = []
    which = []
    idas_abstol = []
    ax_methods = []
    ax_discs = []
    par_methods = []
    par_discs = []
    disc_refinement_functions = []

    def add(addition):
        bench_configs.add_benchmark(
            cadet_configs, include_sens, ref_files, unit_IDs, which,
            ax_methods, ax_discs, par_methods, par_discs, idas_abstol=idas_abstol,
            cadet_config_names=cadet_config_names, addition=addition,
            disc_refinement_functions=disc_refinement_functions,
            )

    add(legacy.benchmark_config(
        registry.select(col1d_transport_geometries.registered_names()),
        small_test=small_test, ref_filepath=reference_data_path))

    bench_func.run_convergence_analysis(
        output_path=output_path / "transport",
        cadet_path=cadet_path,
        cadet_configs=cadet_configs,
        cadet_config_names=cadet_config_names,
        include_sens=include_sens,
        ref_files=ref_files,
        unit_IDs=unit_IDs,
        which=which,
        ax_methods=ax_methods,
        ax_discs=ax_discs,
        par_methods=par_methods,
        par_discs=par_discs,
        idas_abstol=idas_abstol,
        n_jobs=n_jobs,
        rerun_sims=1,
        disc_refinement_functions=disc_refinement_functions,
        # For which='bulk', exactly one of the following two must be given:

        # time_point: solution time index at which spatial error norms are
        # evaluated. Must hit a time at which the concentration front is still
        # inside the column; at the end of the simulation the column is empty again.
        # The bulk state is written only at _USER_SOLUTION_TIMES_UNIT_STATE_, so
        # index 0 is the single time of that list.
        time_point=0,

        # normed_coord: normalized axial coordinate z/L in [0, 1] at which
        # temporal (outlet-like) error norms are evaluated; normed_coord=1.0
        # is equivalent to the outlet solution.
        # normed_coord=0.98,
    )

    if delete_h5_files:
        convergence.delete_h5_files(str(output_path) + "/transport")
