"""

This script defines Langmuir adsorption case studies
used for numerical benchmarks in
https://doi.org/10.1016/j.compchemeng.2023.108340,
case-study originally published in https://doi.org/10.1016/j.chroma.2008.07.069

"""

from addict import Dict
import numpy as np

from src.benchmark.model import apply_discretization


def get_column_geometry_configuration(
    geometry,
    bed_length=0.1,
    axial_inlet_radius=0.02,
    frustum_ratio=0.75,
):

    A = np.pi * axial_inlet_radius**2

    if geometry == "AXIAL_FLOW_CYLINDER":

        return {
            'geometry': geometry,
            "inlet_cross_section_area": A,
            "cross_section_area": A,
            "bed_length": bed_length,
        }

    elif geometry == "AXIAL_FLOW_FRUSTUM":

        return {
            'geometry': geometry,
            "inlet_cross_section_area": A,
            "cross_section_area_large_end": A,
            "cross_section_area_small_end": A * frustum_ratio,
            "bed_length": bed_length,
        }

    elif geometry == "RADIAL_FLOW_CYLINDER_SHELL":

        r_inner = 0.05
        r_outer = r_inner + bed_length
        # choose height so inlet area equals axial inlet area
        height = A / (2 * np.pi * r_outer)

        return {
            'geometry': geometry,
            "inlet_cross_section_area": A,
            "cross_section_area_outer": A,
            "cross_section_area_inner": 2.0 * np.pi * height * r_inner,
            "cylinder_height": height,
            "bed_length": bed_length,
        }

    else:
        raise ValueError(f"Unknown column geometry: {geometry}")


def get_model(
        column_geometry='AXIAL_FLOW_CYLINDER',
        **kwargs
        ):
    """The physical setting, without a spatial discretization.

    What the column is resolved with is stated by the benchmark that runs it,
    see src/benchmark/settings.
    """

    model = Dict()
    
    model.input.model.nunits = 3

    model.input.model.connections.connections_include_ports = 0
    model.input.model.connections.nswitches = 1

    #%% Column unit
    column = Dict()
    if column_geometry not in ['AXIAL_FLOW_CYLINDER', 'RADIAL_FLOW_CYLINDER_SHELL', 'AXIAL_FLOW_FRUSTUM']:
        raise ValueError(f"Unknown column geometry: {column_geometry}")
    column.unit_type = "COLUMN_MODEL_1D"
    column.update(get_column_geometry_configuration(column_geometry))
    column.forward_flow = 1
    
    column.ncomp = 2
    column.npartype = 1
    column.col_dispersion = kwargs.get("col_dispersion", 1e-07)
    column.total_porosity = 0.4

    # Flow sheet
    velocity = 0.01
    Q = velocity * column.inlet_cross_section_area * column.total_porosity
    model.input.model.connections.switch_000.connections = [
        0.e+00, 1.e+00,-1.e+00,-1.e+00, Q, 
        1.e+00, 2.e+00,-1.e+00,-1.e+00, Q
        ]
    model.input.model.connections.switch_000.section = 0
    
    column.init_c = [ 0.0 , 0.0]

    # Particle Model
    column.particle_type_000.has_film_diffusion = False
    
    column.particle_type_000.nbound = [1, 1]
    column.particle_type_000.init_cs = [0.0, 0.0]
    
    # Adsorption - LANGMUIR for 2 components
    column.particle_type_000.adsorption_model = 'MULTI_COMPONENT_LANGMUIR'
    column.particle_type_000.adsorption.is_kinetic = kwargs.get('is_kinetic', 0)
    
    # Langmuir parameters for 2 components
    column.particle_type_000.adsorption.mcl_ka = kwargs.get('mcl_ka', [0.1, 0.05])
    column.particle_type_000.adsorption.mcl_kd = kwargs.get('mcl_kd', [1.0, 1.0])                 
    column.particle_type_000.adsorption.mcl_qmax = kwargs.get('mcl_qmax', [10.0, 10.0])

    model.input.model.unit_001 = column
    
    #%% time integration parameters
    # non-linear solver
    model.input.model.solver.gs_type = 1
    model.input.model.solver.max_krylov = 0
    model.input.model.solver.max_restarts = 10
    model.input.model.solver.schur_safety = 1e-08
    # time integration / solver specifics
    model.input.solver.consistent_init_mode = 1
    model.input.solver.consistent_init_mode_sens = 3
    model.input.solver.nthreads = 1

    model.input.solver.sections.nsec = 2
    model.input.solver.sections.section_continuity = [ 0 ]
    model.input.solver.sections.section_times = [ 0.0, 12.0, 40.0 ]
    model.input.solver.time_integrator.ABSTOL = kwargs.get('idas_reftol', 1e-10)
    model.input.solver.time_integrator.ALGTOL = kwargs['idas_reftol'] * 100 if 'idas_reftol' in kwargs else 1e-8
    model.input.solver.time_integrator.INIT_STEP_SIZE = 1e-10
    model.input.solver.time_integrator.MAX_STEPS = 1000000
    model.input.solver.time_integrator.RELTOL = kwargs['idas_reftol'] * 100 if 'idas_reftol' in kwargs else 1e-8
    model.input.solver.user_solution_times = np.linspace(0.0, 40.0, 40*10 + 1)
    
    #%% auxiliary units: inlet and outlet
    model.input.model.unit_000.inlet_type = 'PIECEWISE_CUBIC_POLY'
    model.input.model.unit_000.ncomp = 2
    #Feed concentration section 1
    model.input.model.unit_000.sec_000.const_coeff = [10.0, 10.0]
    model.input.model.unit_000.sec_000.cube_coeff = [0., 0.]
    model.input.model.unit_000.sec_000.lin_coeff = [0., 0.]
    model.input.model.unit_000.sec_000.quad_coeff = [0., 0.]
    #Feed concentration section 2
    model.input.model.unit_000.sec_001.const_coeff = [0.0, 0.0]
    model.input.model.unit_000.sec_001.cube_coeff = [0., 0.]
    model.input.model.unit_000.sec_001.lin_coeff = [0., 0.]
    model.input.model.unit_000.sec_001.quad_coeff = [0., 0.]
    model.input.model.unit_000.UNIT_TYPE = 'INLET'
    
    model.input.model.unit_002.ncomp = 2
    model.input.model.unit_002.UNIT_TYPE = 'OUTLET'
    
    
    #%% return data
    model.input['return'].split_components_data = 0
    model.input['return'].split_ports_data = 0
    model.input['return'].unit_000.write_solution_bulk = 0
    model.input['return'].unit_000.write_solution_inlet = 0
    model.input['return'].unit_000.write_solution_outlet = 0

    model.input['return'].unit_001.write_coordinates = kwargs.get('write_solution_bulk', 0) or kwargs.get('write_solution_particle', 0)
    model.input['return'].unit_001.write_solution_bulk = kwargs.get('write_solution_bulk', 0) or kwargs.get('write_solution_particle', 0)
    model.input['return'].unit_001.write_solution_solid = kwargs.get('write_solution_particle', 0)
    model.input['return'].unit_001.write_solution_particle = kwargs.get('write_solution_particle', 0)
    model.input['return'].unit_001.write_solution_inlet = 0
    model.input['return'].unit_001.write_solution_outlet = 1

    model.input['return'].unit_002.write_solution_bulk = 0
    model.input['return'].unit_002.write_solution_inlet = 0
    model.input['return'].unit_002.write_solution_outlet = 0
    
    return model

def build(discretization, **model_kwargs):
    """Create the configuration of one resolved discretization."""

    return apply_discretization(get_model(**model_kwargs), discretization)
