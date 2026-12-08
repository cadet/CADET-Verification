# -*- coding: utf-8 -*-
"""The 2D general rate model benchmarks, as benchmark definitions.

Six settings covering the binding modes, surface diffusion and multiple
particle types, all on three radial zones, refined dyadically in the axial, the
radial and the particle direction at once, against the analytical CASEMA
references of Rao et al. (2025).

The radial resolution decides how many ports the column has, and with them the
inlet units and the connections matrix, so the configuration is rebuilt for
every level by the setting's ``build``. A benchmark is refined in the column
unit and read at one of the outlet units the radial resolution brings along,
which is why the two unit ids part ways here.
"""

from pathlib import Path

from src.benchmark.definition import Benchmark
from src.benchmark.discretization import combine, dyadic
from src.benchmark.registry import register
from src.benchmark_models import settings_2Dchromatography
from src.utility import convergence


TOLERANCES = {'ABSTOL': 1e-10, 'RELTOL': 1e-8, 'ALGTOL': 1e-8}

RADIAL_ZONES = 3

COLUMN = 'model/unit_000/discretization/'
PARTICLE = 'model/unit_000/particle_type_*/discretization/'

REFINE = combine(
    dyadic(COLUMN + 'NCOL'),
    dyadic(COLUMN + 'NRAD'),
    dyadic(PARTICLE + 'NCELLS'),
)

# The analysed unit is the outlet of radial zone zero, which follows the one
# column unit and the one inlet unit per zone.
SOLUTION_UNIT = str(RADIAL_ZONES + 1).zfill(3)

REFERENCE_SUBDIR = 'CASEMA_reference/'


# Setting name, number of particle types, and the keyword arguments that make
# the setting what it is. Taken from src/twoDimChromatography.py, where these
# were a list of dictionaries read by one builder.
SETTINGS = [
    # Pure column transport, no binding.
    ('2DGRM3Zone_noBnd_1Comp', 1, dict(
        film_diffusion=0.0, adsorption_model='NONE', surface_diffusion=0.0)),
    # One particle type, dynamic binding, no surface diffusion.
    ('2DGRM3Zone_dynLin_1Comp', 1, dict(
        adsorption_model='LINEAR', surface_diffusion=0.0,
        **{'adsorption.is_kinetic': 1})),
    # One particle type, dynamic binding, with surface diffusion.
    ('2DGRMsd3Zone_dynLin_1Comp', 1, dict(
        adsorption_model='LINEAR', surface_diffusion=1e-11,
        **{'adsorption.is_kinetic': 1})),
    # One particle type, rapid equilibrium, no surface diffusion.
    ('2DGRM3Zone_reqLin_1Comp', 1, dict(
        adsorption_model='LINEAR', surface_diffusion=0.0,
        init_cp=[0.0], init_cs=[0.0], **{'adsorption.is_kinetic': 0})),
    # One particle type, rapid equilibrium, with surface diffusion.
    ('2DGRMsd3Zone_reqLin_1Comp', 1, dict(
        adsorption_model='LINEAR', surface_diffusion=1e-11,
        init_cp=[0.0], init_cs=[0.0], **{'adsorption.is_kinetic': 0})),
]

# The multiple particle type setting runs with two types in a reduced run and
# four otherwise, so it is a different model and a different reference.
PARTICLE_TYPE_SETTINGS = [
    ('2DGRM2parType3Zone_1Comp', 2, dict(
        par_type_volfrac=[0.5, 0.5],
        par_radius=[45E-6, 75E-6],
        par_porosity=[0.75, 0.7],
        nbound=[1, 1],
        init_cp=[0.0, 0.0],
        init_cs=[0.0, 0.0],
        film_diffusion=[6.9E-6, 6E-6],
        pore_diffusion=[5E-11, 3E-11],
        surface_diffusion=[5E-11, 0.0],
        adsorption_model=['LINEAR', 'LINEAR'],
        **{'adsorption.is_kinetic': [0, 1],
           'adsorption.lin_ka': [35.5, 4.5],
           'adsorption.lin_kd': [1.0, 0.15]})),
    ('2DGRM4parType3Zone_1Comp', 4, dict(
        par_type_volfrac=[0.3, 0.35, 0.15, 0.2],
        par_radius=[45E-6, 75E-6, 25E-6, 60E-6],
        par_porosity=[0.75, 0.7, 0.8, 0.65],
        nbound=[1, 1, 0, 1],
        init_cp=[0.0, 0.0, 0.0, 0.0],
        init_cs=[0.0, 0.0, 0.0, 0.0],
        film_diffusion=[6.9E-6, 6E-6, 6.5E-6, 6.7E-6],
        pore_diffusion=[6.07E-11, 5E-11, 3E-11, 4E-11],
        surface_diffusion=[1E-11, 5E-11, 0.0, 0.0],
        adsorption_model=['LINEAR', 'LINEAR', 'NONE', 'LINEAR'],
        **{'adsorption.is_kinetic': [0, 1, 0, 0],
           'adsorption.lin_ka': [35.5, 4.5, 0, 0.25],
           'adsorption.lin_kd': [1.0, 0.15, 0, 1.0]})),
]


def baseline(n_particle_types, n_col=4, n_rad=RADIAL_ZONES, n_cells=None):
    """A complete FV discretization, rooted at the configuration's input group.

    Every particle type carries its own group, so that refining the particle
    direction reaches all of them rather than only the first.
    """

    n_cells = max(1, RADIAL_ZONES - 1) if n_cells is None else n_cells

    unit = {'discretization': {
        'SPATIAL_METHOD': 'FV',
        'NCOL': n_col,
        'NRAD': n_rad,
        'RADIAL_DISC_TYPE': 'EQUIDISTANT',
        'weno': {'BOUNDARY_MODEL': 0, 'WENO_EPS': 1e-10, 'WENO_ORDER': 3},
        'GS_TYPE': 1,
        'MAX_KRYLOV': 0,
        'MAX_RESTARTS': 10,
        'SCHUR_SAFETY': 1.0e-8,
        'USE_ANALYTIC_JACOBIAN': True,
    }}

    for particle_type in range(n_particle_types):
        unit['particle_type_' + str(particle_type).zfill(3)] = {
            'discretization': {
                'SPATIAL_METHOD': 'FV',
                'NCELLS': n_cells,
                'FV_BOUNDARY_ORDER': 2,
                'PAR_DISC_TYPE': 'EQUIDISTANT_PAR',
            }}

    return {
        'model': {'unit_000': unit},
        'solver': {'time_integrator': dict(TOLERANCES)},
    }


def reference(setting_name):
    """A resolver for the analytical reference at the first radial port."""

    def resolve(data_path):
        return convergence.get_solution(
            str(Path(data_path) / REFERENCE_SUBDIR / (setting_name + '.h5')),
            unit='unit_000', which='outlet_port_' + str(0).zfill(3))

    return resolve


# Reading the solution at an outlet unit of its own per radial zone asks the
# model for those units; reading the column's radial outlet directly does not,
# so the two are different simulations and therefore different benchmarks.
AT_OUTLET_UNITS = dict(suffix='', analytical_reference=1,
                       which='outlet', solution_unit_id=SOLUTION_UNIT)

AT_RADIAL_OUTLET = dict(suffix='_radialOutlet', analytical_reference=0,
                        which='radial_outlet', solution_unit_id=None)

def registered_names(small_test=False, at_outlet_units=True):
    """The six benchmarks of one run, in the established order.

    The multiple particle type setting runs with two types in a reduced run and
    with four otherwise, which are two settings rather than two sizes of one.
    """

    suffix = (AT_OUTLET_UNITS if at_outlet_units else AT_RADIAL_OUTLET)['suffix']

    particle_types = ('2DGRM2parType3Zone_1Comp' if small_test
                      else '2DGRM4parType3Zone_1Comp')

    return [name + suffix for name, _, _ in SETTINGS] + [
        particle_types + suffix]


def _register(setting_name, n_particle_types, model_kwargs, reading,
              n_levels=5, n_levels_small=4):

    return register(Benchmark(
        name=setting_name + reading['suffix'],
        setting_name=setting_name,
        model=settings_2Dchromatography,
        model_kwargs=dict(model_kwargs,
                          npartype=n_particle_types,
                          nRadialZones=RADIAL_ZONES,
                          rad_inlet_profile=None,
                          analytical_reference=reading['analytical_reference'],
                          USE_MODIFIED_NEWTON=0),
        baseline=baseline(n_particle_types),
        refine=REFINE,
        n_levels=n_levels,
        n_levels_small=n_levels_small,
        reference=reference(setting_name),
        transport_model='2DGRM',
        n_comp=1,
        which=reading['which'],
        unit_id='000',
        solution_unit_id=reading['solution_unit_id'],
    ))


for _reading in (AT_OUTLET_UNITS, AT_RADIAL_OUTLET):
    for _name, _n_particle_types, _kwargs in SETTINGS + PARTICLE_TYPE_SETTINGS:
        _register(_name, _n_particle_types, _kwargs, _reading)
