# -*- coding: utf-8 -*-
"""

This script defines a pure transport (no particles) 1D column case study for
numerical benchmarks, in particular (super-)convergence studies of the bulk
solution.

The setting is an initial value problem: the inlet concentration is constant
zero and the concentration is initialized with a smooth profile, which is
evaluated on the spatial discretization grid (DG: LGL nodes per element,
FV: cell centers). Advection and dispersion can be switched on/off
independently.

Note that the nodal initial condition (INIT_STATE), the grid faces and the
prescribed area and porosity profiles all depend on the spatial grid, i.e. the
model must be rebuilt for every refinement level; writing a new element count
over an existing configuration would leave a stale initial condition.

This module therefore implements ``build(discretization)`` itself, reading the
resolution back out of the discretization it is given and calling get_model
with it, see src/benchmark/model.py. The grid is resolved in multiples of
ELEMENTS_PER_REFINEMENT elements, which is what a benchmark's baseline and
refinement have to state.

"""

from addict import Dict
import numpy as np

from src.utility.convergence import LGL_NodesWeights
from src.benchmark.discretization import values_at
from src.benchmark.model import apply_discretization
from src.benchmark_models.setting_Col1D_lin_1comp_benchmark1 import (
    get_column_geometry_configuration
)


def get_initial_profile(**kwargs):
    """Return the smooth initial concentration profile c0(z/L).

    Defaults to a Gaussian bump

        c0(z*) = init_amplitude * exp(-(z* - init_center)^2 / (2 init_stddev^2))

    in normalized coordinates z* = z/L, whose default parameters decay below
    machine precision at the boundaries and are thus compatible with the
    constant zero inlet.

    Parameters
    ----------
    init_profile : callable, optional
        Custom profile: takes normalized coordinates z/L in [0, 1] as np.array
        and returns the concentration values. Overrides the Gaussian.
    init_center : float
        Center of the Gaussian in normalized coordinates, defaults to 0.5.
    init_stddev : float
        Standard deviation of the Gaussian in normalized coordinates,
        defaults to 0.05.
    init_amplitude : float
        Amplitude of the Gaussian, defaults to 1.0.

    Returns
    -------
    callable
        Profile function z/L in [0, 1] (np.array) -> concentration (np.array).
    """
    if 'init_profile' in kwargs:
        return kwargs['init_profile']

    center = kwargs.get('init_center', 0.5)
    stddev = kwargs.get('init_stddev', 0.05)
    amplitude = kwargs.get('init_amplitude', 1.0)

    def gaussian_bump(normed_coords):
        return amplitude * np.exp(
            -(np.asarray(normed_coords) - center) ** 2 / (2.0 * stddev ** 2)
        )

    return gaussian_bump

from scipy.special import erf


def get_normalized_grid_faces(
        n_elem,
        geometry,
        grid_type='equidistant',
        radial_inner_radius=None,
        radial_outer_radius=None):
    """Return the normalized cell face coordinates xi in [0, 1].

    Parameters
    ----------
    n_elem : int
        Number of FV cells.
    geometry : str
        'CYLINDER', 'CYLINDER_ANNULUS' or
        'CONICAL_FRUSTUM'.
    grid_type : str
        'equidistant': uniform cells in the transport coordinate.
        'equivolume': cells of equal geometric volume; reduces to
        'equidistant' for the axial cylinder (and for a degenerate frustum
        with equal end radii). Equivolume grids nest under dyadic refinement,
        so fine-grid reference solutions can be restricted exactly.
    radial_inner_radius, radial_outer_radius : float
        End radii, required for the radial shell and frustum geometries.

    Returns
    -------
    np.ndarray
        Normalized face coordinates, shape (n_elem + 1,), with exact
        endpoints 0 and 1.
    """
    if grid_type not in ('equidistant', 'equivolume'):
        raise ValueError(f"Unknown grid_type: {grid_type}")

    xi = np.arange(n_elem + 1, dtype=float) / n_elem

    if grid_type == 'equidistant' or geometry == 'CYLINDER':
        return xi

    r_in = radial_inner_radius
    r_out = radial_outer_radius
    if r_in is None or r_out is None:
        raise ValueError(
            "radial_inner_radius and radial_outer_radius are required for "
            f"equivolume grids in geometry {geometry}."
        )
    delta_r = r_out - r_in
    if delta_r == 0.0:
        # Degenerate frustum = cylinder: equal volumes = equal widths.
        return xi

    if geometry == 'CYLINDER_ANNULUS':
        # Cell volume ~ rho^2 difference: rho_j = sqrt(rho_in^2 + xi_j*(rho_out^2 - rho_in^2))
        rho = np.sqrt(r_in**2 + xi * (r_out**2 - r_in**2))
        faces = (rho - r_in) / delta_r
    else:
        # Frustum: volume ~ sigma^3 difference in the apex coordinate
        # sigma = z + r_in/slope with slope = delta_r / L; in normalized
        # coordinates s = xi + r_in/delta_r:
        s_in = r_in / delta_r
        s_out = s_in + 1.0
        s = np.cbrt(s_in**3 + xi * (s_out**3 - s_in**3))
        faces = s - s_in

    faces[0] = 0.0
    faces[-1] = 1.0
    return faces


def get_initial_cell_averages(
        n_elem,
        geometry,
        radial_inner_radius=None,
        radial_outer_radius=None,
        xi_faces=None,
        **kwargs):
    """Return exact FV cell averages of the initial profile.

    The FV state is defined as the geometry-weighted cell average

        cbar_i = integral_{cell} A(x) c(x) dx
                / integral_{cell} A(x) dx.

    The coordinate used by the initial profile is the normalized
    computational coordinate xi in [0, 1].

    Geometry conventions
    --------------------
    CYLINDER:
        A(xi) = const

    CYLINDER_ANNULUS:
        A(xi) proportional to r(xi)

    CONICAL_FRUSTUM:
        A(xi) proportional to r(xi)^2

    where

        r(xi) = r_inner + (r_outer - r_inner) * xi.

    For the default Gaussian initial profile, the integrals are
    evaluated analytically. For a custom ``init_profile``, sufficiently
    high-order Gauss-Legendre quadrature is used.

    Parameters
    ----------
    n_elem : int
        Number of FV cells.
    geometry : str
        One of:
            'CYLINDER',
            'CYLINDER_ANNULUS',
            'CONICAL_FRUSTUM'.
    radial_inner_radius : float, optional
        Inner radius for radial/frustum geometries.
    radial_outer_radius : float, optional
        Outer radius for radial/frustum geometries.
    xi_faces : np.ndarray, optional
        Normalized cell face coordinates in [0, 1], shape (n_elem + 1,).
        Defaults to the equidistant grid; pass the result of
        get_normalized_grid_faces for non-equidistant (e.g. equivolume)
        grids so that the initial condition is the exact geometry-weighted
        average on the actual cells.
    kwargs : dict
        Initial profile parameters.

    Returns
    -------
    np.ndarray
        Geometry-weighted FV cell averages.
    """

    if geometry not in (
            'CYLINDER',
            'CYLINDER_ANNULUS',
            'CONICAL_FRUSTUM'):
        raise ValueError(
            f"Unknown geometry: {geometry}"
        )

    # Computational cells in xi in [0, 1] (equidistant unless faces are given).
    if xi_faces is None:
        xi_left = np.arange(n_elem, dtype=float) / n_elem
        xi_right = (np.arange(n_elem, dtype=float) + 1.0) / n_elem
    else:
        xi_faces = np.asarray(xi_faces, dtype=float)
        if xi_faces.shape != (n_elem + 1,):
            raise ValueError(
                "xi_faces must have shape (n_elem + 1,)"
            )
        xi_left = xi_faces[:-1]
        xi_right = xi_faces[1:]

    # ------------------------------------------------------------------
    # Geometry weight A(xi), up to an irrelevant constant factor.
    #
    # Axial cylinder:
    #     A = const
    #
    # Radial cylinder shell:
    #     A ~ r
    #
    # Axial frustum:
    #     A ~ r^2
    # ------------------------------------------------------------------

    if geometry == 'CYLINDER':
        geometry_power = 0

    elif geometry in (
            'CYLINDER_ANNULUS',
            'CONICAL_FRUSTUM'):

        if radial_inner_radius is None:
            raise ValueError(
                "radial_inner_radius is required for "
                f"{geometry}."
            )

        if radial_outer_radius is None:
            raise ValueError(
                "radial_outer_radius is required for "
                f"{geometry}."
            )

        delta_r = (
            radial_outer_radius
            - radial_inner_radius
        )

        geometry_power = (
            1
            if geometry == 'CYLINDER_ANNULUS'
            else 2
        )

    # ------------------------------------------------------------------
    # Custom profile: use high-order quadrature.
    # ------------------------------------------------------------------

    if 'init_profile' in kwargs:

        profile = get_initial_profile(**kwargs)
        quadrature_order = kwargs.get(
            'init_quadrature_order',
            32
        )

        nodes, weights = np.polynomial.legendre.leggauss(
            quadrature_order
        )

        centers = 0.5 * (xi_left + xi_right)
        half_widths = 0.5 * (
            xi_right - xi_left
        )

        xi = (
            centers[:, None]
            + half_widths[:, None] * nodes[None, :]
        )

        c = profile(xi)

        if geometry_power == 0:
            area = np.ones_like(xi)

        elif geometry_power == 1:
            r = (
                radial_inner_radius
                + delta_r * xi
            )
            area = r

        else:
            r = (
                radial_inner_radius
                + delta_r * xi
            )
            area = r ** 2

        numerator = half_widths * np.sum(
            weights[None, :] * area * c,
            axis=1
        )

        denominator = half_widths * np.sum(
            weights[None, :] * area,
            axis=1
        )

        return numerator / denominator

    # ------------------------------------------------------------------
    # Default Gaussian profile.
    #
    # c(xi) =
    #     amplitude * exp(-(xi-center)^2/(2 sigma^2))
    #
    # We analytically integrate
    #
    #     int A(xi) c(xi) dxi
    #
    # for A = 1, r, or r^2.
    # ------------------------------------------------------------------

    center = kwargs.get('init_center', 0.5)
    stddev = kwargs.get('init_stddev', 0.05)
    amplitude = kwargs.get('init_amplitude', 1.0)

    sqrt_2_sigma = np.sqrt(2.0) * stddev

    def I0(xi):
        """Integral of c(xi)."""
        return (
            amplitude
            * stddev
            * np.sqrt(np.pi / 2.0)
            * erf(
                (xi - center) / sqrt_2_sigma
            )
        )

    def I1(xi):
        """Integral of xi*c(xi)."""
        gaussian = np.exp(
            -(xi - center) ** 2
            / (2.0 * stddev ** 2)
        )

        return amplitude * (
            center
            * stddev
            * np.sqrt(np.pi / 2.0)
            * erf(
                (xi - center) / sqrt_2_sigma
            )
            - stddev ** 2 * gaussian
        )

    def I2(xi):
        """Integral of xi^2*c(xi)."""
        gaussian = np.exp(
            -(xi - center) ** 2
            / (2.0 * stddev ** 2)
        )

        erf_term = erf(
            (xi - center) / sqrt_2_sigma
        )

        return amplitude * (
            (
                center ** 2
                + stddev ** 2
            )
            * stddev
            * np.sqrt(np.pi / 2.0)
            * erf_term
            - stddev ** 2
            * (
                xi + center
            )
            * gaussian
        )

    # Differences of the Gaussian moments over each cell.
    C0 = I0(xi_right) - I0(xi_left)

    if geometry_power >= 1:
        C1 = I1(xi_right) - I1(xi_left)

    if geometry_power >= 2:
        C2 = I2(xi_right) - I2(xi_left)

    # ------------------------------------------------------------------
    # Geometry = constant:
    #
    #     A = const
    #
    # integral A*c dxi / integral A dxi
    # ------------------------------------------------------------------

    if geometry_power == 0:

        denominator = (
            xi_right - xi_left
        )

        numerator = C0

    # ------------------------------------------------------------------
    # Radial cylindrical shell:
    #
    #     A ~ r
    #       = r_inner + delta_r*xi
    #
    # integral A*c dxi
    # =
    # r_inner * I0
    # + delta_r * I1
    # ------------------------------------------------------------------

    elif geometry_power == 1:

        denominator = (
            radial_inner_radius
            * (xi_right - xi_left)
            + 0.5
            * delta_r
            * (
                xi_right ** 2
                - xi_left ** 2
            )
        )

        numerator = (
            radial_inner_radius * C0
            + delta_r * C1
        )

    # ------------------------------------------------------------------
    # Axial frustum:
    #
    #     A ~ r^2
    #       = (r_inner + delta_r*xi)^2
    #
    #     = r_inner^2
    #       + 2*r_inner*delta_r*xi
    #       + delta_r^2*xi^2
    # ------------------------------------------------------------------

    else:

        denominator = (
            radial_inner_radius ** 2
            * (
                xi_right - xi_left
            )
            + radial_inner_radius
            * delta_r
            * (
                xi_right ** 2
                - xi_left ** 2
            )
            + delta_r ** 2 / 3.0
            * (
                xi_right ** 3
                - xi_left ** 3
            )
        )

        numerator = (
            radial_inner_radius ** 2 * C0
            + 2.0
            * radial_inner_radius
            * delta_r
            * C1
            + delta_r ** 2 * C2
        )

    return numerator / denominator


def get_grid_coordinates(spatial_method_bulk, n_elem):
    """Return the normalized spatial discretization grid on [0, 1].

    Parameters
    ----------
    spatial_method_bulk : int
        Polynomial degree (DG) or 0 (FV).
    n_elem : int
        Number of DG elements or FV cells.

    Returns
    -------
    np.array
        DG: LGL nodes of all elements (n_elem * (polyDeg + 1) points, element
        interfaces are duplicated as in the CADET-Core DG state vector);
        FV: cell centers (n_elem points).
    """
    h = 1.0 / n_elem

    if spatial_method_bulk == 0:
        return (np.arange(n_elem) + 0.5) * h

    nodes, _ = LGL_NodesWeights(spatial_method_bulk)
    element_offsets = np.arange(n_elem)[:, None] * h
    return (element_offsets + 0.5 * (nodes[None, :] + 1.0) * h).reshape(-1)


def get_cross_sectional_area_profile(**kwargs):
    """Return the cross section area profile A(z/L) of the USER_DEFINED geometry.

    Defaults to the sine hump

        A(z*) = A_inlet * (1 + area_amplitude * sin(pi z*))

    in normalized coordinates z* = z/L, which starts at the large-end area of the
    frustum setting, rises, falls and returns to that same value at the outlet. It
    is smooth and, for area_amplitude > -1, strictly positive everywhere.

    Parameters
    ----------
    area_profile : callable, optional
        Custom profile: takes normalized coordinates z/L in [0, 1] as np.array
        and returns the cross section areas. Overrides the sine hump.
    inlet_cross_section_area : float
        Area at z = 0 and z = L, defaults to the large-end cross section area of
        the frustum setting.
    area_amplitude : float
        Relative amplitude of the hump, defaults to 0.5.

    Returns
    -------
    callable
        Profile function z/L in [0, 1] (np.array) -> cross section area (np.array).
    """
    if 'area_profile' in kwargs:
        return kwargs['area_profile']

    inlet_area = kwargs.get(
        'inlet_cross_section_area',
        get_column_geometry_configuration(
            'CONICAL_FRUSTUM')['cross_section_area_large_end']
    )
    amplitude = kwargs.get('area_amplitude', 0.5)

    def sine_hump(normed_coords):
        return inlet_area * (
            1.0 + amplitude * np.sin(np.pi * np.asarray(normed_coords))
        )

    return sine_hump


def get_porosity_profile(**kwargs):
    """Return the bulk porosity profile eps_c(z/L) of an axially varying packing.

    Defaults to the sine hump

        eps_c(z*) = porosity * (1 + porosity_amplitude * sin(pi z*))

    in normalized coordinates z* = z/L, which starts at the constant porosity of the
    setting, rises, falls and returns to it at the outlet. It is smooth, and for
    0 < porosity * (1 + porosity_amplitude) <= 1 it is a valid porosity everywhere.

    The profile is deliberately independent of the column geometry. CADET-Core
    multiplies it with the geometric cross section area of whichever geometry is
    selected, so the very same packing can be carried by a user prescribed cross
    section and by an analytic one.

    Parameters
    ----------
    porosity_profile : callable, optional
        Custom profile: takes normalized coordinates z/L in [0, 1] as np.array and
        returns the bulk porosities. Overrides the sine hump.
    porosity : float
        Porosity at z = 0 and z = L, defaults to 0.37 as in the constant case.
    porosity_amplitude : float
        Relative amplitude of the hump, defaults to 0.5.

    Returns
    -------
    callable
        Profile function z/L in [0, 1] (np.array) -> bulk porosity (np.array).
    """
    if 'porosity_profile' in kwargs:
        return kwargs['porosity_profile']

    base_porosity = kwargs.get('porosity', 0.37)
    amplitude = kwargs.get('porosity_amplitude', 0.5)

    if not 0.0 < base_porosity * (1.0 + amplitude) <= 1.0:
        raise ValueError(
            "The porosity hump leaves (0, 1]: porosity * (1 + porosity_amplitude) = "
            + str(base_porosity * (1.0 + amplitude))
        )

    def sine_hump(normed_coords):
        return base_porosity * (
            1.0 + amplitude * np.sin(np.pi * np.asarray(normed_coords))
        )

    return sine_hump


def get_model(
        spatial_method_bulk,
        refinement=1,
        **kwargs):
    """Create the pure transport initial value problem configuration.

    Parameters
    ----------
    spatial_method_bulk : int
        Polynomial degree (DG) or 0 (FV).
    refinement : int
        Spatial refinement factor, the number of elements/cells is
        8 * refinement.
    column_geometry : string
        'CYLINDER', 'CYLINDER_ANNULUS',
        'CONICAL_FRUSTUM' or 'USER_DEFINED' (DG only, the area profile
        is set via get_cross_sectional_area_profile).
    advection : bool
        Switches advection on/off (off sets the flow rate to zero, i.e. pure
        diffusion with vanishing Danckwerts boundary fluxes).
    dispersion : bool
        Switches axial dispersion on/off.
    kwargs : dict
        col_dispersion (5.75e-8), porosity (0.37), t_end (30.0),
        n_solution_times (601), idas_reftol (1e-12),
        write_solution_bulk (1), initial profile parameters
        (see get_initial_profile) and axRefinement, weno_order,
        USE_COLLOCATION_DG  as in setting_Col1D_lin_1comp_benchmark1.
        varying_porosity (False) carries the packing of get_porosity_profile in
        the cross section area prescribed at the DG nodes, for any
        column_geometry. A column without particles has a porosity of one, so a
        packing that varies along the flow path belongs into that area.

    Returns
    -------
    addict.Dict
        CADET configuration.
    """

    column_geometry = kwargs.get('column_geometry', 'CYLINDER')
    advection = kwargs.get('advection', True)
    dispersion = kwargs.get('dispersion', True)
    grid_type = kwargs.get('grid_type', 'equidistant')

    axNElem = int(8 * kwargs.get('axRefinement', refinement))

    # The column holds no particles, so its porosity is one, and the flow rate carries what
    # the porosity used to. This keeps the interstitial velocity Q / (eps A) of the setting,
    # whose cross section areas are built around a packing of packing_porosity.
    #
    # residence time L / v = 0.014 / 0.000575 ~ 24.3s for the default t_end
    packing_porosity = kwargs.get('porosity', 0.37)
    flow_rate = 6.e-05 / packing_porosity if advection else 0.0
    col_dispersion = kwargs.get('col_dispersion', 5.75e-08) if dispersion else 0.0
    if not (advection or dispersion):
        raise ValueError(
            "At least one of advection and dispersion must be switched on."
        )

    t_end = kwargs.get('t_end', 30.0)

    model = Dict()

    model.input.model.nunits = 3

    # Flow sheet
    model.input.model.connections.connections_include_ports = 0
    model.input.model.connections.nswitches = 1
    model.input.model.connections.switch_000.connections = [
        0.e+00, 1.e+00, -1.e+00, -1.e+00, flow_rate,
        1.e+00, 2.e+00, -1.e+00, -1.e+00, flow_rate
        ]
    model.input.model.connections.switch_000.section = 0

    #%% Column unit
    column = Dict()
    column.UNIT_TYPE = 'COLUMN'
    column.update(get_column_geometry_configuration(column_geometry))
    column.flow_direction = 1

    column.ncomp = 1
    column.col_dispersion = col_dispersion
    column.col_porosity = 1.0
    column.total_porosity = 1.0

    # pure bulk transport, no particles
    column.npartype = 0

    if spatial_method_bulk > 0:
        if grid_type != 'equidistant':
            raise ValueError(
                "grid_type='" + grid_type + "' is only supported for the FV "
                "spatial method (spatial_method_bulk=0)."
            )
        column.discretization.SPATIAL_METHOD = "DG"
        # collocation DG is only implemented for the axial cylinder; the other
        # geometries use the (exact integration) variable cross section DG
        column.discretization.USE_COLLOCATION_DG = kwargs.get(
            'USE_COLLOCATION_DG', 1 if column_geometry == 'CYLINDER' else 0)
        column.discretization.POLYDEG = spatial_method_bulk
        column.discretization.NELEM = axNElem
    elif spatial_method_bulk == 0:
        column.discretization.SPATIAL_METHOD = "FV"
        column.discretization.NCOL = axNElem
        column.discretization.RECONSTRUCTION = 'WENO'
        column.discretization.weno.BOUNDARY_MODEL = 0
        column.discretization.weno.WENO_EPS = 1e-10
        column.discretization.weno.WENO_ORDER = kwargs.get('weno_order', 3)
        column.discretization.GS_TYPE = 1
        column.discretization.MAX_KRYLOV = 0
        column.discretization.MAX_RESTARTS = 10
        column.discretization.SCHUR_SAFETY = 1.0e-8
    if spatial_method_bulk >= 0:
        column.discretization.USE_ANALYTIC_JACOBIAN = 1

    # The prescribed cross section area is given at every DG node, so it depends on the
    # discretization and is set here rather than in get_column_geometry_configuration.
    #
    # A packing that varies along the flow path is carried by that same area: the transport
    # operator weights with the flow through area eps(x) A(x), and a column without particles
    # has a porosity of one, so the packing belongs into the area. The profile enters as a
    # shape factor around 1, the constant part of the packing being in the flow rate above.
    varying_porosity = kwargs.get('varying_porosity', False)

    if column_geometry == 'USER_DEFINED' or varying_porosity:
        if spatial_method_bulk == 0:
            raise ValueError(
                "A prescribed cross section area, and therefore an axially varying "
                "packing, is only available for the DG spatial method "
                "(spatial_method_bulk > 0)."
            )

        grid = get_grid_coordinates(spatial_method_bulk, axNElem)

        if column_geometry == 'USER_DEFINED':
            area = np.asarray(
                get_cross_sectional_area_profile(**kwargs)(grid), dtype=float)
        else:
            area = np.full(np.shape(grid), float(column.cross_section_area))

        if varying_porosity:
            area = area * (
                np.asarray(get_porosity_profile(**kwargs)(grid), dtype=float)
                / packing_porosity
            )

            # The geometry is the one the area states, whatever analytic shape the
            # packing is carried by; the collocation operator bakes a constant
            # coefficient into its operators and has no place to put a profile.
            column.geometry = 'USER_DEFINED'
            column.pop('cross_section_area', None)
            column.discretization.USE_COLLOCATION_DG = kwargs.get(
                'USE_COLLOCATION_DG', 0)

        column.cross_sectional_area_at_nodes = area.tolist()

    # Initial condition.
    #
    # DG DOFs are point values at the LGL nodes, whereas FV DOFs represent
    # cell averages. Using cell-center point values for FV would therefore
    # introduce an O(h^2) initialization error and can mask the higher-order
    # convergence of WENO.
    if spatial_method_bulk == 0:

        radial_inner_radius = None
        radial_outer_radius = None
        if column_geometry == 'CYLINDER_ANNULUS':
            # r(xi=0) = inner radius, r(xi=1) = outer radius, derived from the mandatory
            # cross_section_area_outer/cylinder_height/bed_length (cross_section_area_inner is only
            # an optional double-check field and may not be present).
            radial_outer_radius = column.cross_section_area_outer / (2.0 * np.pi * column.cylinder_height)
            radial_inner_radius = radial_outer_radius - column.bed_length
        elif column_geometry == 'CONICAL_FRUSTUM':
            # r(xi=0) = large-end radius, r(xi=1) = small-end radius (CADET-Core places the large end
            # at the start of the bed and the small end at x = bed_length).
            radial_inner_radius = np.sqrt(column.cross_section_area_large_end / np.pi)
            radial_outer_radius = np.sqrt(column.cross_section_area_small_end / np.pi)

        # Normalized cell faces; non-equidistant (equivolume) grids are passed
        # to CADET-Core via GRID_FACES, which takes them in the normalized
        # interval [0, 1], and used consistently for the initial
        # geometry-weighted cell averages below.
        xi_faces = get_normalized_grid_faces(
            axNElem,
            geometry=column_geometry,
            grid_type=grid_type,
            radial_inner_radius=radial_inner_radius,
            radial_outer_radius=radial_outer_radius,
        )

        if np.max(np.abs(np.diff(xi_faces) - 1.0 / axNElem)) > 1e-15:
            faces = np.asarray(xi_faces, dtype=float).copy()
            faces[0] = 0.0
            faces[-1] = 1.0
            column.discretization.DISC_TYPE = 'USER_DEFINED'
            column.discretization.GRID_FACES = faces.tolist()

        column.INIT_STATE = get_initial_cell_averages(
            axNElem,
            geometry=column_geometry,
            radial_inner_radius=radial_inner_radius,
            radial_outer_radius=radial_outer_radius,
            xi_faces=xi_faces,
            **kwargs
        ).tolist()
    else:
        initial_profile = get_initial_profile(**kwargs)
        grid = get_grid_coordinates(spatial_method_bulk, axNElem)
        column.INIT_STATE = np.asarray(
            initial_profile(grid),
            dtype=float
        ).tolist()

    model.input.model.unit_001 = column
    # model.input.model.unit_001.init_c = [0.0]

    #%% time integration parameters
    if spatial_method_bulk >= 0:
        # non-linear solver
        model.input.model.solver.gs_type = 1
        model.input.model.solver.max_krylov = 0
        model.input.model.solver.max_restarts = 10
        model.input.model.solver.schur_safety = 1e-08
        # time integration / solver specifics
        model.input.solver.consistent_init_mode = 1
        model.input.solver.consistent_init_mode_sens = 3
        model.input.solver.nthreads = 1
        model.input.solver.time_integrator.ABSTOL = kwargs.get('idas_reftol', 1e-12)
        model.input.solver.time_integrator.ALGTOL = kwargs['idas_reftol'] * 100 if 'idas_reftol' in kwargs else 1e-10
        model.input.solver.time_integrator.INIT_STEP_SIZE = 1e-10
        model.input.solver.time_integrator.MAX_STEPS = 10000
        model.input.solver.time_integrator.RELTOL = kwargs['idas_reftol'] * 100 if 'idas_reftol' in kwargs else 1e-10

    model.input.solver.sections.nsec = 1
    model.input.solver.sections.section_times = [0.0, t_end]
    model.input.solver.user_solution_times = np.linspace(0.0, t_end, 601)
    if 'user_solution_times_unit_state' in kwargs:
        if kwargs['user_solution_times_unit_state'] is not None:
            model.input.solver.user_solution_times_unit_state = kwargs['user_solution_times_unit_state']

    #%% auxiliary units: inlet (constant zero) and outlet
    model.input.model.unit_000.inlet_type = 'PIECEWISE_CUBIC_POLY'
    model.input.model.unit_000.ncomp = 1
    model.input.model.unit_000.sec_000.const_coeff = [0.0]
    model.input.model.unit_000.sec_000.cube_coeff = [0.]
    model.input.model.unit_000.sec_000.lin_coeff = [0.]
    model.input.model.unit_000.sec_000.quad_coeff = [0.]
    model.input.model.unit_000.UNIT_TYPE = 'INLET'

    model.input.model.unit_002.ncomp = 1
    model.input.model.unit_002.UNIT_TYPE = 'OUTLET'

    #%% return data
    model.input['return'].split_components_data = 0
    model.input['return'].split_ports_data = 0
    model.input['return'].unit_000.write_solution_inlet = 0
    model.input['return'].unit_000.write_solution_outlet = 0
    model.input['return'].unit_001.write_coordinates = kwargs.get('write_solution_bulk', 1)
    model.input['return'].unit_001.write_solution_inlet = 0
    model.input['return'].unit_001.write_solution_outlet = 1
    model.input['return'].unit_001.write_solution_bulk = kwargs.get('write_solution_bulk', 1)
    model.input['return'].unit_002.write_solution_inlet = 0
    model.input['return'].unit_002.write_solution_outlet = 0

    return model


ELEMENTS_PER_REFINEMENT = 8

BULK = 'model/unit_001/discretization/'


def build(discretization, **model_kwargs):
    """Create the configuration of one resolved discretization.

    The initial condition, the grid faces and the prescribed area and porosity
    profiles are all evaluated on the grid, so the configuration is rebuilt
    from scratch for every level rather than having its element count written
    over. This is what the ``build(discretization)`` interface exists for; a
    model whose structure does not follow the refinement needs none of it.
    """

    def value(key, default=None):
        found = values_at(discretization, BULK + key)
        return found[0] if found else default

    if str(value('SPATIAL_METHOD', 'DG')).upper() == 'FV':
        spatial_method_bulk = 0
        n_elem = value('NCOL')
    else:
        spatial_method_bulk = value('POLYDEG')
        n_elem = value('NELEM')

    if n_elem is None or int(n_elem) % ELEMENTS_PER_REFINEMENT:
        raise ValueError(
            "This setting resolves its grid in multiples of "
            + str(ELEMENTS_PER_REFINEMENT) + " elements, got " + repr(n_elem)
        )

    model_kwargs = dict(model_kwargs)
    tolerance = values_at(discretization, 'solver/time_integrator/ABSTOL')

    if tolerance:
        model_kwargs.setdefault('idas_reftol', tolerance[0])

    config = get_model(
        spatial_method_bulk=spatial_method_bulk,
        refinement=int(n_elem) // ELEMENTS_PER_REFINEMENT,
        **model_kwargs
    )

    return apply_discretization(config, discretization)
