# -*- coding: utf-8 -*-
"""Simulation file names, derived from the resolved discretization.

A name is written in one place and parsed back in another: the configuration is
saved under a name built from the discretization, and post-processing rebuilds
the same name to find the file again. Those two directions are currently four
pairs of functions, picked apart by which of six discretization arguments is not
None, so a model topology that does not fit one of them needs a fifth pair.

Here both directions start from the resolved discretization itself. What the
name looks like does not change: the encoding is still the one of
``convergence.generate_*_name``, which this reads the arguments for.
"""

from src.utility import convergence


def _get(group, *names):
    """First of @p names present in @p group, case insensitive."""

    if group is None:
        return None

    for name in names:
        value = convergence.get_case_insensitive(group, name)
        if value is not None:
            return value

    return None


def unit_discretization(discretization, unit_id='001', particle_type='000'):
    """The discretization groups of one unit, by role.

    Returns the unit's own discretization group and that of one particle type,
    either of which may be absent.
    """

    unit = _get(discretization, 'unit_' + unit_id)

    if unit is None:
        raise KeyError(
            "The discretization has no unit_" + unit_id
            + ", it has " + ", ".join(sorted(discretization))
        )

    particle = _get(unit, 'particle_type_' + particle_type)

    return _get(unit, 'discretization'), _get(particle, 'discretization')


def discretization_axes(discretization, unit_id='001', particle_type='000'):
    """Method and resolution per axis, in the encoding the names use.

    The method is the polynomial degree for DG and zero for FV, which is how
    ``convergence.generate_*_name`` tells the two apart. An axis the unit does
    not have is None.
    """

    bulk, particle = unit_discretization(discretization, unit_id, particle_type)

    if bulk is None:
        return {'ax': None, 'par': None, 'rad': None}

    radial_cells = _get(bulk, 'RAD_NELEM', 'NRAD')
    is_fv = _get(bulk, 'SPATIAL_METHOD') == 'FV'

    if is_fv:
        axial = (0, _get(bulk, 'NCOL', 'AX_NELEM', 'NELEM'))
        radial = None if radial_cells is None else (0, radial_cells)
    elif radial_cells is None:
        axial = (_get(bulk, 'POLYDEG', 'AX_POLYDEG'), _get(bulk, 'NELEM'))
        radial = None
    else:
        axial = (_get(bulk, 'AX_POLYDEG', 'POLYDEG'), _get(bulk, 'AX_NELEM', 'NELEM'))
        radial = (_get(bulk, 'RAD_POLYDEG'), radial_cells)

    if particle is None:
        par = None
    elif _get(particle, 'SPATIAL_METHOD') == 'FV':
        par = (0, _get(particle, 'NCELLS', 'PAR_NELEM'))
    else:
        par = (_get(particle, 'PAR_POLYDEG'), _get(particle, 'PAR_NELEM', 'NCELLS'))

    return {'ax': axial, 'par': par, 'rad': radial}


def simulation_name(benchmark_name, discretization, variant='', unit_id='001',
                    particle_type='000', suffix='.h5'):
    """Name of the simulation file of one resolved discretization.

    Deterministic, so that a rerun finds the file a previous run wrote, and
    distinct per compared series, so that two series do not overwrite each
    other.

    Parameters
    ----------
    benchmark_name : str
        Name of the benchmark, which prefixes the file name.
    discretization : dict
        The resolved discretization of one level, as the baseline is shaped.
    variant : str
        Name of the compared series, appended to the prefix. Empty for a run
        that compares nothing.
    unit_id : str
        Unit the name is derived from.
    particle_type : str
        Particle type the name is derived from.
    suffix : str
        File name suffix, including the file type.

    Returns
    -------
    str or None
        The file name, or None if the discretization names no axis at all.
    """

    prefix = benchmark_name + '_' + variant if variant else benchmark_name

    axes = discretization_axes(discretization, unit_id, particle_type)
    axial, par, radial = axes['ax'], axes['par'], axes['rad']

    if axial is None or axial[1] is None:
        return None

    if radial is not None:
        if par is not None:
            return convergence.generate_2DGRM_name(
                prefix, axial[0], axial[1], radial[0], radial[1],
                par[0], par[1], suffix=suffix)

        return convergence.generate_2D_name(
            prefix, axial[0], axial[1], radial[0], radial[1], suffix=suffix)

    if par is not None:
        return convergence.generate_GRM_name(
            prefix, axial[0], axial[1], par[0], par[1], suffix=suffix)

    return convergence.generate_1D_name(prefix, axial[0], axial[1], suffix=suffix)
