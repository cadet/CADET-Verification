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

import hashlib
import json
import re


def discretization_digest(discretization, length=8):
    """A short, stable digest of a complete discretization.

    The encoded part of a name shows the axes that are refined and nothing else,
    so two levels that differ only in a value the encoding does not carry, such
    as a time integration tolerance or an integration rule, are written to the
    same file. The digest separates them without putting every key in the name.

    Stable across runs and across key order, so that a rerun finds the file a
    previous run wrote.
    """

    canonical = json.dumps(discretization, sort_keys=True, default=repr)

    return hashlib.sha1(canonical.encode('utf-8')).hexdigest()[:length]


def _convergence():
    """The encoders, imported on use.

    convergence imports this module to generate its names through the dispatch
    below, so importing it back at module level would close a cycle. By the time
    any of this runs, it is loaded.
    """

    from src.utility import convergence

    return convergence


def _get(group, *names):
    """First of @p names present in @p group, case insensitive."""

    if group is None:
        return None

    for name in names:
        value = _convergence().get_case_insensitive(group, name)
        if value is not None:
            return value

    return None


def unit_discretization(discretization, unit_id='001', particle_type='000'):
    """The discretization groups of one unit, by role.

    Returns the unit's own discretization group and that of one particle type,
    either of which may be absent.
    """

    model = _get(discretization, 'model')
    unit = _get(model, 'unit_' + unit_id)

    if unit is None:
        raise KeyError(
            "The discretization has no model/unit_" + unit_id
            + ", it has " + ", ".join(sorted(model or discretization))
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

    radial_cells = _get(bulk, 'RADIAL_NELEM', 'RADIAL_NCOL')
    is_fv = _get(bulk, 'SPATIAL_METHOD') == 'FV'

    if is_fv:
        axial = (0, _get(bulk, 'AXIAL_NCOL', 'NCOL', 'AXIAL_NELEM', 'NELEM'))
        radial = None if radial_cells is None else (0, radial_cells)
    elif radial_cells is None:
        axial = (_get(bulk, 'POLYDEG', 'AXIAL_POLYDEG'), _get(bulk, 'NELEM'))
        radial = None
    else:
        axial = (_get(bulk, 'AXIAL_POLYDEG', 'POLYDEG'), _get(bulk, 'AXIAL_NELEM', 'NELEM'))
        radial = (_get(bulk, 'RADIAL_POLYDEG'), radial_cells)

    if particle is None:
        par = None
    elif _get(particle, 'SPATIAL_METHOD') == 'FV':
        par = (0, _get(particle, 'NCELLS', 'PAR_NELEM'))
    else:
        par = (_get(particle, 'PAR_POLYDEG'), _get(particle, 'PAR_NELEM', 'NCELLS'))

    return {'ax': axial, 'par': par, 'rad': radial}


def name_from_axes(prefix, axial=None, par=None, radial=None, suffix='.h5'):
    """Name of a simulation from the axes it discretizes.

    The single place that decides which encoding a set of axes uses. Each axis
    is a ``(method, resolution)`` pair or None, where the method is the
    polynomial degree for DG and zero for FV.

    Returns
    -------
    str or None
        The file name, or None where the encoding rejects the resolution.
    """

    encode = _convergence()

    if radial is not None:

        if par is not None:
            return encode.generate_2DGRM_name(
                prefix, axial[0], axial[1], radial[0], radial[1],
                par[0], par[1], suffix=suffix)

        if axial is not None:
            return encode.generate_2D_name(
                prefix, axial[0], axial[1], radial[0], radial[1], suffix=suffix)

        raise ValueError(
            "A radially discretized simulation needs an axial axis, "
            "got none for " + prefix
        )

    if par is not None:
        return encode.generate_GRM_name(
            prefix, axial[0], axial[1], par[0], par[1], suffix=suffix)

    if axial is not None:
        return encode.generate_1D_name(
            prefix, axial[0], axial[1], suffix=suffix)

    return re.sub(r'\.json', '', prefix) + suffix


def simulation_name(benchmark_name, discretization, variant='', unit_id='001',
                    particle_type='000', suffix='.h5', disambiguate=False):
    """Name of the simulation file of one resolved discretization.

    Deterministic, so that a rerun finds the file a previous run wrote, and
    distinct per compared series, so that two series do not overwrite each
    other. A unit without a grid, such as a stirred tank, can only be refined in
    time, so its name carries the absolute tolerance instead of a resolution.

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
    disambiguate : bool
        Append a digest of the whole discretization, so that two levels which
        differ only in a value the encoding does not carry do not collide.

    Returns
    -------
    str or None
        The file name, or None where the encoding rejects the resolution.
    """

    prefix = benchmark_name + '_' + variant if variant else benchmark_name

    if disambiguate:
        prefix = prefix + '_' + discretization_digest(discretization)

    axes = discretization_axes(discretization, unit_id, particle_type)
    axial = axes['ax']

    if axial is not None and axial[1] is None:
        axial = None

    if axial is None and axes['par'] is None and axes['rad'] is None:
        tolerance = _get(_get(_get(discretization, 'solver'),
                              'time_integrator'), 'ABSTOL')
        if tolerance is not None:
            prefix = prefix + '_abstol%g' % tolerance

    return name_from_axes(prefix, axial, axes['par'], axes['rad'], suffix)
