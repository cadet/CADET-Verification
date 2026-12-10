# -*- coding: utf-8 -*-
"""The column geometry performance benchmarks, as benchmark definitions.

Two chromatography settings of Breuer et al. (2023),
doi:10.1016/j.compchemeng.2023.108340, run in the radial flow cylinder shell
and in the frustum with the WENO finite volume scheme and DG of polynomial
degrees three to five. What they measure is not the order of convergence but
what a method costs to reach a given approximation error, which is why every
method of a setting is measured against the same stored reference: run times
compare only at errors against one solution. A setting whose reference is
missing falls back to self-convergence, and then runs a level more, since the
finest level becomes the reference instead of a measurement.

The sweeps of the publication take days. ``n_levels`` is what a verification
run affords and ``n_levels_full`` is what the publication reports; the levels
in between come off the fine end, where the cost sits, which is why the finite
volume sweeps give up one more than the DG ones.

The baselines leave USE_COLLOCATION_DG out, as the geometry transport
benchmarks do: a collocation operator bakes a constant coefficient into its
operators, so neither of these geometries can use one, and the model derives
that from its geometry rather than from the refinement.

The resolution each reference was computed at is stated here as well, since it
is what names the stored file and therefore what decides whether a sweep finds
its reference at all.
"""

import os

import src.bench_func as bench_func
import src.utility.convergence as convergence
from src.benchmark.definition import Benchmark
from src.benchmark.discretization import dyadic
from src.benchmark.registry import register
from src.benchmark_models import setting_Col1D_SMA_4comp_LWE_benchmark1
from src.benchmark_models import setting_Col1D_langLRM_2comp_benchmark1


GEOMETRIES = {'RADIAL_FLOW_CYLINDER_SHELL': 'radial',
              'AXIAL_FLOW_FRUSTUM': 'frustum'}

# Every geometry a reference can be computed on, mapped to the prefix of its
# file names, so that the geometries do not write over one another. The axial
# cylinder is not registered as a benchmark here, since the axial
# chromatography benchmarks already cover it, but its reference is named the
# same way.
GEOMETRY_NAMES = {
    'AXIAL_FLOW_CYLINDER': 'axial',
    'RADIAL_FLOW_CYLINDER_SHELL': 'radial',
    'AXIAL_FLOW_FRUSTUM': 'frustum',
    }

METHODS = [0, 3, 4, 5]

SMALL_TEST_LEVELS = 3

FV_SOLVER = {
    'RECONSTRUCTION': 'WENO',
    'weno': {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3},
    'GS_TYPE': 1,
    'MAX_KRYLOV': 0,
    'MAX_RESTARTS': 10,
    'SCHUR_SAFETY': 1.0e-8,
    'USE_ANALYTIC_JACOBIAN': 1,
}

AXIAL_FV = 'NCOL'
AXIAL_DG = 'NELEM'


# Setting: the model, its unit, the transport model, the number of components,
# the absolute tolerance, the name the geometry prefix is put in front of, and
# the model keyword arguments. The general rate model of the publication is
# left out,
# since its sweeps refine the bulk and the particle grid at once and cost
# accordingly, and so is the axial cylinder, whose settings the axial
# chromatography benchmarks already cover.
SETTINGS = {
    'sma_lrmp': (
        setting_Col1D_SMA_4comp_LWE_benchmark1, '000', 'LRMP', 4, 1e-12,
        'LRMP_reqSMA_4comp_benchmark1',
        dict(particle_type='HOMOGENEOUS_PARTICLE'),
    ),
    'langmuir': (
        setting_Col1D_langLRM_2comp_benchmark1, '001', 'LRM', 2, 1e-10,
        'LRM_langmuir_2comp_benchmark1',
        dict(col_dispersion=1e-7),
    ),
}

# Per method, the resolution of the coarsest level, the levels a verification
# run affords and the levels of the publication. Table S5 and the left panel of
# Fig. 7 list the Langmuir sweeps, Fig. 5 the SMA ones.
SWEEPS = {
    'sma_lrmp': {0: (4, 6, 8), 3: (2, 3, 4), 4: (2, 3, 4), 5: (1, 3, 4)},
    'langmuir': {0: (32, 10, 12), 3: (8, 7, 8), 4: (8, 7, 8), 5: (8, 7, 8)},
}


def method_tag(method):
    """How a spatial method is written in a benchmark name."""

    return 'FV' if method == 0 else 'DG_P' + str(method)


def path(unit_id, key):
    """A discretization path of the column of a setting."""

    return 'model/unit_' + unit_id + '/discretization/' + key


def baseline(method, n_elem, unit_id, abstol):
    """A complete discretization of one spatial method."""

    if method == 0:
        bulk = dict(FV_SOLVER, SPATIAL_METHOD='FV', NCOL=n_elem)
    else:
        bulk = {'SPATIAL_METHOD': 'DG',
                # Neither geometry can use the collocation operator, which
                # bakes a constant coefficient into its operators.
                'USE_COLLOCATION_DG': 0,
                'POLYDEG': method, 'NELEM': n_elem,
                'USE_ANALYTIC_JACOBIAN': 1}

    return {
        'model': {'unit_' + unit_id: {'discretization': bulk}},
        'solver': {'time_integrator': {
            'ABSTOL': abstol, 'RELTOL': abstol * 100, 'ALGTOL': abstol * 100}},
    }


# Discretization and time integration tolerance of the reference solution of
# each setting, one per setting and geometry, shared by all spatial methods of
# that sweep, which is what makes the methods comparable to one another.
#
# Every resolution is beyond the finest level of the sweep it serves, at degree
# five, where the DG scheme has long left the oscillatory regime of the Langmuir
# setting. The Langmuir sweep already refines DG to 1024 elements, so its
# reference is one level beyond that; the two SMA sweeps are much coarser and
# their references sit several levels beyond their finest level.
#
# The tolerance is the one of Breuer et al. (2023),
# doi:10.1016/j.compchemeng.2023.108340, chosen there so that the spatial error
# dominates. create_object_from_config derives RELTOL and ALGTOL from ABSTOL as
# ABSTOL * 100, so 1e-12 gives the relative tolerance 1e-10 of the publication.
# At a looser tolerance every spatial method of a setting stops at the same
# error, which for the Langmuir setting on the radial geometry is an L1 error of
# about 2e-2, well above the range the benchmark is about.
GEOMETRY_REFERENCES = {
    'langmuir': {
        'polydeg': 5,
        'n_elements': 2048,
        'n_par_elements': None,
        'idas_abstol': 1e-10,
        'use_collocation_dg': 0,
        },
    'sma_lrmp': {
        'polydeg': 5,
        'n_elements': 256,
        'n_par_elements': None,
        'idas_abstol': 1e-12,
        'use_collocation_dg': 0,
        },
    'sma_grm': {
        'polydeg': 5,
        'n_elements': 64,
        'n_par_elements': 16,
        'idas_abstol': 1e-10,
        'use_collocation_dg': 0,
        },
    }


def geometry_reference(setting, column_geometry):
    """The reference solution of one column geometry performance benchmark.

    Returns everything needed to simulate the reference of the given setting on
    the given geometry: the model, the name the sweep expects the file under and
    the discretization and tolerance it is to be run with, which are the entry
    of GEOMETRY_REFERENCES.

    Parameters
    ----------
    setting : string
        One of the keys of GEOMETRY_REFERENCES.
    column_geometry : string
        One of the keys of GEOMETRY_NAMES.

    Returns
    -------
    dict
    """
    if setting not in GEOMETRY_REFERENCES:
        raise ValueError(
            'setting must be one of ' + str(sorted(GEOMETRY_REFERENCES))
            + ', got ' + str(setting) + '.'
            )

    if column_geometry not in GEOMETRY_NAMES:
        raise ValueError(
            'column_geometry must be one of ' + str(sorted(GEOMETRY_NAMES))
            + ', got ' + str(column_geometry) + '.'
            )

    reference = GEOMETRY_REFERENCES[setting]

    prefix = GEOMETRY_NAMES[column_geometry]

    if setting == 'langmuir':

        cadet_config_json = setting_Col1D_langLRM_2comp_benchmark1.get_model(
            column_geometry=column_geometry
            )
        setting_name = prefix + '_LRM_langmuir_2comp_benchmark1'
        unit_id = '001'
        par_method = None
        par_cells = None

    else:

        resolves_particle = setting == 'sma_grm'
        particle_type = (
            'GENERAL_RATE_PARTICLE' if resolves_particle
            else 'HOMOGENEOUS_PARTICLE'
            )

        cadet_config_json = setting_Col1D_SMA_4comp_LWE_benchmark1.get_model(
            column_geometry=column_geometry, particle_type=particle_type
            )
        setting_name = (
            prefix + '_' + ('GRM' if resolves_particle else 'LRMP')
            + '_reqSMA_4comp_benchmark1'
            )
        unit_id = '000'
        par_method = reference['polydeg'] if resolves_particle else None
        par_cells = reference['n_par_elements'] if resolves_particle else None

        if resolves_particle and par_cells is None:
            raise ValueError(
                'the general rate particle of the SMA setting is resolved in '
                'space and so needs a number of particle elements.'
                )

    return {
        'cadet_config_json': cadet_config_json,
        'setting_name': setting_name,
        'unit_id': unit_id,
        'ax_method': reference['polydeg'],
        'ax_cells': reference['n_elements'],
        'par_method': par_method,
        'par_cells': par_cells,
        'idas_abstol': reference['idas_abstol'],
        'use_collocation_dg': reference['use_collocation_dg'],
        }


# Subdirectory of the data directory holding the reference solutions of the
# performance benchmarks, next to the transport references of the EOC studies,
# see src/geometry_references.py.
GEOMETRY_REFERENCE_SUBDIR = os.path.join('CADET-Core_reference', 'chromatography')


def geometry_reference_path(setting, column_geometry, data_dir):
    """Path of the stored reference solution of a performance benchmark.

    The file is named as the sweep names its own simulations, so that it is
    recognisable as the resolution it was computed at.

    Parameters
    ----------
    setting : string
        One of the keys of GEOMETRY_REFERENCES.
    column_geometry : string
        One of the keys of GEOMETRY_NAMES.
    data_dir : string
        Path of the data directory.

    Returns
    -------
    string
    """
    reference = geometry_reference(setting, column_geometry)

    return bench_func.create_object_from_config(
        config_data=reference['cadet_config_json'],
        setting_name=reference['setting_name'],
        unit_id=reference['unit_id'],
        ax_method=reference['ax_method'],
        ax_cells=reference['ax_cells'],
        par_method=reference['par_method'],
        par_cells=reference['par_cells'],
        output_path=os.path.join(data_dir, GEOMETRY_REFERENCE_SUBDIR),
        only_return_name=True,
        include_sens=False,
        )


def geometry_reference_simulation(setting, column_geometry, data_dir,
                                  verbose=True):
    """The stored reference solution of a performance benchmark, or None.

    Handed to the benchmark as its reference, which makes all of its spatial
    methods comparable to one another. A setting whose reference has not been
    computed yet is reported as None, upon which the run falls back to
    self-convergence, i.e. every method computes one level beyond its sweep and
    takes that as its own reference.

    Parameters
    ----------
    setting : string
        One of the keys of GEOMETRY_REFERENCES.
    column_geometry : string
        One of the keys of GEOMETRY_NAMES.
    data_dir : string
        Path of the data directory. None disables the references.
    verbose : bool
        Report which reference is used.

    Returns
    -------
    Cadet object or None
    """
    if data_dir is None:
        return None

    path = geometry_reference_path(setting, column_geometry, data_dir)
    name = os.path.basename(path)

    if os.path.exists(path):
        if verbose:
            print(f"{setting} on {GEOMETRY_NAMES[column_geometry]}: "
                  f"reference {name} for all methods")
        return convergence.get_simulation(path)

    if verbose:
        print(f"WARNING {setting} on {GEOMETRY_NAMES[column_geometry]}: the "
              f"reference {name} is not in the reference data directory, "
              "falling back to self-convergence")

    return None


_RESOLVED = {}


def reference(setting, geometry):
    """A resolver for the one reference every method of a setting shares.

    Resolved once per setting, so that the methods compare against one loaded
    solution and the lookup reports itself once.
    """

    def resolve(data_path):
        key = (setting, geometry, str(data_path))

        if key not in _RESOLVED:
            _RESOLVED[key] = geometry_reference_simulation(
                setting, geometry, data_path)

        return _RESOLVED[key]

    return resolve


REGISTERED = []


def registered_names():
    """Every benchmark this module registers, in registration order."""

    return [benchmark.name for benchmark in REGISTERED]


for _setting, (_model, _unit, _transport, _n_comp, _abstol, _name, _kwargs) \
        in SETTINGS.items():

    for _geometry, _prefix in GEOMETRIES.items():

        for _method in METHODS:

            _n_elem, _n_levels, _n_levels_full = SWEEPS[_setting][_method]

            REGISTERED.append(register(Benchmark(
                name=_prefix + '_' + _name + '_' + method_tag(_method),
                setting_name=_prefix + '_' + _name,
                model=_model,
                model_kwargs=dict(_kwargs, column_geometry=_geometry),
                baseline=baseline(_method, _n_elem, _unit, _abstol),
                refine=dyadic(
                    path(_unit, AXIAL_FV if _method == 0 else AXIAL_DG)),
                n_levels=_n_levels,
                n_levels_small=SMALL_TEST_LEVELS,
                n_levels_full=_n_levels_full,
                extra_level_without_reference=True,
                reference=reference(_setting, _geometry),
                transport_model=_transport,
                which='outlet',
                n_comp=_n_comp,
                unit_id=_unit,
            )))
