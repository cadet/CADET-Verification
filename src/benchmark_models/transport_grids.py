# -*- coding: utf-8 -*-
"""Non-equidistant grids for the transport benchmarks.

A convergence study of a non-equidistant grid refines the number of cells and
regenerates the faces for every level, so the faces follow the discretization
while the interval they cover follows the model. Both meet here: a grid is a
function of the interval and the cell count, and :func:`write_grid_faces`
reads the interval off the configuration a model built.

Which interval that is depends on the geometry. An axial cylinder, a multi
channel transport unit and a two dimensional column are discretized along
their bed length, a radial shell between its two radii, and a frustum along
its bed length with the two end radii at hand, so that a grid can be made
equivolume.
"""

import numpy as np

from src.benchmark.model import apply_discretization


def grid_equidistant(x0, x1, n):
    return np.linspace(x0, x1, n + 1)


def grid_square(x0, x1, n):

    x = np.zeros(n + 1)

    for i in range(0, n + 1):

        x[i] = (i / (n + 1))**2 * (x1 - x0)

    return x


def grid_sinusoidal_perturbation(x0, x1, n, alpha=0.3):
    """
    Generate grid faces on [x0, x1] with a sinusoidal perturbation
    applied to interior nodes.

    Parameters
    ----------
    x0, x1 : float
        Domain boundaries.
    n : int
        Number of cells (n+1 faces returned).
    alpha : float, optional
        Perturbation strength relative to uniform spacing.

    Returns
    -------
    faces : ndarray
        Array of length n+1 containing face locations.
    """
    faces = np.linspace(x0, x1, n + 1)
    h = (x1 - x0) / n

    i = np.arange(1, n)
    faces[i] += alpha * h * np.sin(2.0 * np.pi * i / n)

    return faces


def grid_tanh_mapping(x0, x1, n, alpha=3.0):
    """
    Generate smoothly stretched grid faces using a tanh mapping.

    Clusters nodes symmetrically near the boundaries.

    Parameters
    ----------
    x0, x1 : float
        Domain boundaries.
    n : int
        Number of cells (n+1 faces returned).
    alpha : float, optional
        Stretching strength (alpha=0 -> uniform grid).

    Returns
    -------
    faces : ndarray
        Array of length n+1 containing face locations.
    """
    xi = np.linspace(0.0, 1.0, n + 1)

    stretched = (
        np.tanh(alpha * (xi - 0.5)) + np.tanh(alpha / 2.0)
    ) / (2.0 * np.tanh(alpha / 2.0))

    faces = x0 + (x1 - x0) * stretched
    return faces


def grid_left_cos_cluster(x0, x1, N, p=1.0):
    """
    Generate grid faces clustered toward the left boundary using
    a cosine-based stretching with tunable clustering.

    Parameters
    ----------
    x0, x1 : float
        Domain boundaries.
    N : int
        Number of cells (N+1 faces returned).
    p : float, optional
        Clustering exponent (>1 for stronger left clustering).

    Returns
    -------
    faces : ndarray
        Array of length N+1 containing face locations.
    """
    xi = np.linspace(0.0, 1.0, N + 1)
    stretched = 1.0 - np.cos(0.5 * np.pi * xi**p)
    faces = x0 + (x1 - x0) * stretched
    return faces


def grid_radial_equivolume(r0, r1, n):
    """
    Returns radial faces of a cylindrical shell such that each annular cell has the same volume.
    """
    # Compute equally spaced points in r^2
    r2_faces = np.linspace(r0**2, r1**2, n + 1)
    # Convert back to r
    return np.sqrt(r2_faces)


def grid_frustum_equivolume(x0, x1, r0, r1, n):
    """
    Returns axial faces of a frustum such that each cell has the same volume.

    Parameters
    ----------
    x0, x1 : float
        Axial boundaries.
    r0, r1 : float
        Radius at x0 and x1, respectively.

    Returns
    -------
    faces : ndarray
        Array of length n+1 containing face locations.
    """
    if abs(r1 - r0) < 1e-15:
        return np.linspace(x0, x1, n + 1)

    r_faces = (r0**3 + np.linspace(0.0, 1.0, n + 1) * (r1**3 - r0**3))**(1.0 / 3.0)
    faces = x0 + (x1 - x0) * (r_faces - r0) / (r1 - r0)

    return faces


def cell_count(unit):
    """The number of cells the unit's discretization states."""

    discretization = unit['discretization']

    # A 2D unit names the direction of each of its counts, a 1D unit has one
    if str(discretization['SPATIAL_METHOD']).upper() == 'FV':
        return discretization.get('AXIAL_NCOL') or discretization['NCOL']

    return discretization.get('AXIAL_NELEM') or discretization['NELEM']


def grid_faces(unit, grid, n_cells):
    """The faces @p grid puts on the interval @p unit is discretized over.

    Returned in the normalized interval [0, 1], which is how CADET-Core takes
    them: they say how the interval is divided, not how far it reaches. For a
    cylinder annulus 0 is the inner and 1 the outer radius.
    """

    geometry = unit.get('geometry')
    unit_type = unit.get('unit_type')
    two_dimensional = unit.get('spatial_resolution_bulk') == '2D'

    if geometry == 'CYLINDER' or unit_type == 'MULTICHANNEL' or two_dimensional:
        start, end = 0.0, unit['bed_length']
        faces = grid(start, end, n_cells)

    elif geometry == 'CYLINDER_ANNULUS':
        # r1 (outer) from the mandatory cross_section_area_outer/cylinder_height,
        # r0 (inner) from the mandatory bed_length (cross_section_area_inner is
        # only an optional double-check field and may not be present).
        r1 = unit['cross_section_area_outer'] / (
            2.0 * np.pi * unit['cylinder_height'])
        start, end = r1 - unit['bed_length'], r1
        faces = grid(start, end, n_cells)

    elif geometry == 'CONICAL_FRUSTUM':
        start, end = 0.0, unit['bed_length']

        if getattr(grid, '__name__', None) == 'grid_frustum_equivolume':
            faces = grid(
                start, end,
                np.sqrt(unit['cross_section_area_small_end'] / np.pi),
                np.sqrt(unit['cross_section_area_large_end'] / np.pi),
                n_cells)
        else:
            faces = grid(start, end, n_cells)

    else:
        raise Exception(
            f"Uknown unit geometry: {geometry} or unit type: {unit_type}. "
            "Cannot set non-equidistant grid.")

    normalized = (np.asarray(faces, dtype=float) - start) / (end - start)

    # The ends are exact by construction, whatever the arithmetic says
    normalized[0] = 0.0
    normalized[-1] = 1.0

    return normalized


def write_grid_faces(config, grid, unit_id='001', key='GRID_FACES'):
    """Writes the faces of @p grid into the unit of @p config, in place."""

    unit = config['input']['model']['unit_' + unit_id]
    unit['discretization'][key] = grid_faces(unit, grid, cell_count(unit))
    unit['discretization'][key.replace('GRID_FACES', 'DISC_TYPE')] = 'USER_DEFINED'

    return config


class _OnGrid:
    """A transport model whose grid faces follow its refinement."""

    def __init__(self, model, grid, unit_id, key):
        self.model = model
        self.grid = grid
        self.unit_id = unit_id
        self.key = key

    def build(self, discretization, **model_kwargs):

        config = apply_discretization(
            self.model.get_model(**model_kwargs), discretization)

        return write_grid_faces(config, self.grid, self.unit_id, self.key)


def on_grid(model, grid, unit_id='001', key='GRID_FACES'):
    """@p model, discretized on the faces @p grid puts on it.

    A model that keeps the equidistant grid CADET-Core builds for itself needs
    none of this and is handed to a benchmark as it is.
    """

    return _OnGrid(model, grid, unit_id, key)
