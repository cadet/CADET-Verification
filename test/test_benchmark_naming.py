import pytest

from src.benchmark.naming import (
    discretization_axes,
    discretization_digest,
    name_from_axes,
    simulation_name,
)
from src.utility import convergence


def discretization(ax_method, ax_cells,
                   par_method=None, par_cells=None,
                   rad_method=None, rad_cells=None):
    """Builds a discretization the way a benchmark baseline states one."""

    bulk = {}

    if ax_method == 0:
        bulk['SPATIAL_METHOD'] = 'FV'
        bulk['NCOL'] = ax_cells
    else:
        bulk['SPATIAL_METHOD'] = 'DG'
        if rad_method is None:
            bulk['POLYDEG'] = ax_method
            bulk['NELEM'] = ax_cells
        else:
            bulk['AXIAL_POLYDEG'] = ax_method
            bulk['AXIAL_NELEM'] = ax_cells

    if rad_method is not None:
        if rad_method == 0:
            bulk['RADIAL_NCOL'] = rad_cells
        else:
            bulk['RADIAL_POLYDEG'] = rad_method
            bulk['RADIAL_NELEM'] = rad_cells

    unit = {'discretization': bulk}

    if par_method is not None:
        if par_method > 0:
            unit['particle_type_000'] = {'discretization': {
                'SPATIAL_METHOD': 'DG',
                'PAR_POLYDEG': par_method,
                'PAR_NELEM': par_cells,
            }}
        else:
            unit['particle_type_000'] = {'discretization': {
                'SPATIAL_METHOD': 'FV',
                'NCELLS': par_cells,
                'FV_BOUNDARY_ORDER': 2,
            }}

    return {'model': {'unit_001': unit}}


BULK = [(0, 8), (0, 32), (3, 8), (4, 16), (5, 1)]
PARTICLE = [(0, 1), (0, 4), (3, 1), (3, 2), (4, 8)]
RADIAL = [(0, 3), (3, 2)]


@pytest.mark.parametrize('ax_method, ax_cells', BULK)
def test_bulk_names_match_the_established_encoding(ax_method, ax_cells):

    assert simulation_name('Col1D', discretization(ax_method, ax_cells)) \
        == convergence.generate_1D_name('Col1D', ax_method, ax_cells)


@pytest.mark.parametrize('ax_method, ax_cells', BULK)
@pytest.mark.parametrize('par_method, par_cells', PARTICLE)
def test_particle_names_match_the_established_encoding(
        ax_method, ax_cells, par_method, par_cells):

    resolved = discretization(ax_method, ax_cells, par_method, par_cells)

    assert simulation_name('GRM', resolved) \
        == convergence.generate_GRM_name(
            'GRM', ax_method, ax_cells, par_method, par_cells)


@pytest.mark.parametrize('rad_method, rad_cells', RADIAL)
def test_two_dimensional_names_match_the_established_encoding(
        rad_method, rad_cells):

    # The axial and the radial axis of a 2D unit share one SPATIAL_METHOD
    ax_method = rad_method
    resolved = discretization(ax_method, 8, rad_method=rad_method,
                              rad_cells=rad_cells)

    assert simulation_name('Col2D', resolved) \
        == convergence.generate_2D_name(
            'Col2D', ax_method, 8, rad_method, rad_cells)


@pytest.mark.parametrize('rad_method, rad_cells', RADIAL)
@pytest.mark.parametrize('par_method, par_cells', PARTICLE)
def test_two_dimensional_particle_names_match_the_established_encoding(
        rad_method, rad_cells, par_method, par_cells):

    ax_method = rad_method
    resolved = discretization(ax_method, 8, par_method, par_cells,
                              rad_method, rad_cells)

    assert simulation_name('GRM2D', resolved) \
        == convergence.generate_2DGRM_name(
            'GRM2D', ax_method, 8, rad_method, rad_cells, par_method, par_cells)


def test_axes_are_read_back_out_of_the_discretization():

    axes = discretization_axes(discretization(3, 8, 4, 2, None, None))

    assert axes['ax'] == (3, 8)
    assert axes['par'] == (4, 2)
    assert axes['rad'] is None

    axes = discretization_axes(discretization(0, 32, 0, 4))

    assert axes['ax'] == (0, 32)
    assert axes['par'] == (0, 4)


def test_a_variant_separates_the_series():

    resolved = discretization(3, 8)

    assert simulation_name('Col1D', resolved) == 'Col1D_DG_P3Z8.h5'
    assert simulation_name('Col1D', resolved, variant='blockElim') \
        == 'Col1D_blockElim_DG_P3Z8.h5'
    assert simulation_name('Col1D', resolved, variant='eigenLU') \
        != simulation_name('Col1D', resolved, variant='blockElim')


def test_a_unit_that_is_not_there_is_an_error():

    with pytest.raises(KeyError, match='unit_002'):
        simulation_name('Col1D', discretization(3, 8), unit_id='002')


def test_a_discretization_without_axes_keeps_the_plain_name():

    assert simulation_name('Col1D', {'model': {'unit_001': {'discretization': {}}}}) \
        == 'Col1D.h5'
    assert name_from_axes('configuration_MCT1ch.json') \
        == 'configuration_MCT1ch.h5'


def test_a_unit_without_a_grid_is_named_after_its_tolerance():

    tank = {'model': {'unit_000': {}},
            'solver': {'time_integrator': {'ABSTOL': 1e-4 / 10}}}

    assert simulation_name('CSTR', tank, variant='req', unit_id='000') \
        == 'CSTR_req_abstol1e-05.h5'

    column = dict(discretization(3, 8), solver=tank['solver'])

    assert simulation_name('Col1D', column) == 'Col1D_DG_P3Z8.h5'


def test_a_radial_axis_without_an_axial_one_is_rejected():

    with pytest.raises(ValueError, match='needs an axial axis'):
        name_from_axes('Col2D', axial=None, radial=(3, 2))


def test_the_digest_is_off_unless_it_is_asked_for():

    resolved = discretization(3, 8)

    assert simulation_name('Col1D', resolved) == 'Col1D_DG_P3Z8.h5'
    assert simulation_name('Col1D', resolved, disambiguate=True) \
        != 'Col1D_DG_P3Z8.h5'


def test_the_digest_separates_what_the_encoding_does_not_carry():

    coarse = discretization(3, 8)
    fine = discretization(3, 8)
    fine['model']['unit_001']['discretization']['EXACT_INTEGRATION'] = 1

    assert simulation_name('Col1D', coarse) == simulation_name('Col1D', fine)
    assert simulation_name('Col1D', coarse, disambiguate=True) \
        != simulation_name('Col1D', fine, disambiguate=True)


def test_the_digest_does_not_depend_on_key_order_or_on_the_run():

    one = {'model': {'unit_001': {'discretization': {
        'SPATIAL_METHOD': 'DG', 'POLYDEG': 3, 'NELEM': 8}}}}
    other = {'model': {'unit_001': {'discretization': {
        'NELEM': 8, 'SPATIAL_METHOD': 'DG', 'POLYDEG': 3}}}}

    assert discretization_digest(one) == discretization_digest(other)
    assert discretization_digest(one) == discretization_digest(one)
    # Pinned, so that a rerun of an earlier run still finds its files
    assert discretization_digest(one) == '7f75cd06'


def test_the_digest_survives_a_value_json_cannot_hold():

    resolved = discretization(0, 8)
    resolved['model']['unit_001']['discretization']['GRID_FACES'] = \
        __import__('numpy').linspace(0.0, 1.0, 9)

    assert len(discretization_digest(resolved)) == 8
