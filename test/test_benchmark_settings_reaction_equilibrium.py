# -*- coding: utf-8 -*-

from dataclasses import replace
import json
import os

from cadet import Cadet
import numpy as np
import pytest

from src.benchmark import registry, runner, study
from src.benchmark.discretization import values_at
from src.benchmark.settings import reaction_equilibrium
from src.benchmark_models import setting_CSTR_fast_slow_reactions as setting
from src.benchmark_models import setting_CSTR_reaction_equilibrium as tank


FAST = reaction_equilibrium.FAST
STUDY = study.get('reaction_equilibrium')
NAMES = STUDY.benchmark_names()


@pytest.fixture
def cadet_path():
    """CADET_INSTALL_PATH or the installation on the PATH, if there is one."""

    stated = os.environ.get('CADET_INSTALL_PATH')

    if stated:
        return stated

    try:
        Cadet()
    except Exception:
        pytest.skip("No CADET installation available")

    return None


def solution(benchmark, output_path, series, level, cadet_path):
    """The solution of one level of one series of a benchmark."""

    resolved = runner.resolved_levels(benchmark, variant=STUDY.variants[series])
    model = runner.simulation(benchmark, resolved[level], output_path, series,
                              cadet_path=cadet_path)
    result = model.run_simulation()
    assert result.return_code == 0, result.error_message

    return model.root.output.solution.unit_000.solution_outlet


def test_rapid_equilibrium_leads_the_study_and_makes_its_reference():

    assert list(STUDY.series('dynReac1')) == ['reqReac', 'dynReac1']
    assert not STUDY.use_reference
    assert len(NAMES) == len(setting.SYSTEMS)
    assert set(STUDY.benchmark_names(small_test=True)) < set(NAMES)


@pytest.mark.parametrize('name', NAMES)
def test_every_level_tightens_all_tolerances(name):

    benchmark = registry.get(name)
    levels = runner.resolved_levels(benchmark)

    for tolerance, coarsest in (('ABSTOL', 1e-4), ('RELTOL', 1e-2),
                                ('ALGTOL', 1e-2)):
        np.testing.assert_allclose(
            [values_at(level, 'solver/time_integrator/' + tolerance)[0]
             for level in levels],
            [coarsest * 0.1**i for i in range(benchmark.n_levels)])


@pytest.mark.parametrize('name', NAMES)
def test_the_series_differ_in_the_fast_reactions_only(name):

    benchmark = registry.get(name)

    def resolved(series):
        level = runner.resolved_levels(
            benchmark, variant=STUDY.variants[series])[0]
        return [np.array(values_at(level, FAST + key)[0])
                for key in ('IS_KINETIC', 'MAL_KFWD', 'MAL_KBWD')]

    declared = setting.SYSTEMS[benchmark.model_kwargs['system']]().fast

    assert resolved('reqReac')[0] == 0

    for series, factor in (('dynReac1', 1.0), ('dynReac1e1', 10.0),
                           ('dynReac1e2', 100.0)):
        is_kinetic, k_fwd, k_bwd = resolved(series)
        assert is_kinetic == 1
        np.testing.assert_allclose(k_fwd, factor * declared.k_fwd)
        np.testing.assert_allclose(k_bwd, factor * declared.k_bwd)


@pytest.mark.parametrize('name', setting.SYSTEMS)
def test_a_system_is_moved_by_its_slow_reactions(name):
    # CADET-Core rejects redundant reactions in rapid equilibrium. The slow
    # reactions must not be a combination of the fast ones, which would leave
    # the solution constant.

    system = setting.SYSTEMS[name]()
    n_fast = len(system.fast.k_fwd)

    assert len(system.components) == len(system.initial)
    assert (system.initial >= 0.0).all()
    assert np.linalg.matrix_rank(system.fast.stoichiometry) == n_fast
    assert np.linalg.matrix_rank(np.hstack(
        [system.fast.stoichiometry, system.slow.stoichiometry])) > n_fast


def test_the_carbonate_system_is_in_equilibrium_before_the_acid():
    # The equilibrium of Zeebe & Wolf-Gladrow (2001) has to hold for the fast
    # and the slow reactions, whose constants are given independently

    system = setting.carbonate()
    equilibrium = system.initial.copy()
    equilibrium[system.components.index('H+')] -= setting.CARBONATE_ACID

    for group in (system.fast, system.slow):
        forward = group.k_fwd * np.prod(
            equilibrium[:, None]**group.exponents_fwd, axis=0)
        backward = group.k_bwd * np.prod(
            equilibrium[:, None]**group.exponents_bwd, axis=0)
        np.testing.assert_allclose(forward, backward, rtol=1e-6)


def test_a_constant_rate_is_written_in_the_solvent():

    group = setting.reactions(['A', 'W'], [((), ('A',), 2.0, 1.0)],
                              solvent='W')

    np.testing.assert_array_equal(group.stoichiometry, [[1.0], [0.0]])
    np.testing.assert_array_equal(group.exponents_fwd, [[0.0], [1.0]])
    np.testing.assert_array_equal(group.exponents_bwd, [[1.0], [0.0]])


@pytest.mark.parametrize('feed', [tank.BUFFER_FEED_A, tank.BUFFER_FEED_B])
def test_the_buffer_feeds_are_in_equilibrium(feed):
    # The feeds are given with two to three digits

    for acid, base, constant in tank.BUFFER_REACTIONS:
        if feed[acid] > 0.0:
            assert (feed[base] * feed['H+'] / feed[acid]
                    == pytest.approx(constant, rel=0.1))


def test_every_buffer_reaction_releases_one_proton():

    stoichiometry = tank.buffer_stoichiometry()

    assert (stoichiometry[0] == 1.0).all()
    assert (stoichiometry[1:].sum(axis=0) == 0.0).all()

    # Every species but H+ takes part in a reaction
    assert stoichiometry.any(axis=1).all()


def test_the_buffer_constants_are_in_mol_per_cubic_meter():
    # The pKa of tris is 8.07, that of acetate 4.76

    pka = {acid: 3.0 - np.log10(constant)
           for acid, _, constant in tank.BUFFER_REACTIONS}

    assert pka['Trs+'] == pytest.approx(8.07, abs=0.01)
    assert pka['Ace'] == pytest.approx(4.76, abs=0.01)


def test_the_metabolism_conserves_carbon():

    carbon = {'A': 2, 'B': 4, 'C': 3, 'D': 2, 'E': 1, 'D_ex': 2, 'E_ex': 1}
    atoms = np.array([carbon[name] for name in tank.METABOLISM_COMPONENTS])

    assert (atoms @ tank.metabolism_stoichiometry() == 0.0).all()


@pytest.mark.parametrize('size', ['medium', 'large'])
def test_the_systems_of_one_size_differ_in_density_only(size):
    # Counts the component pairs that the conserved moieties couple, which are
    # the nonzeros of the projection onto the null space of the reactions

    def coupled_pairs(stoichiometry):
        basis, _ = np.linalg.qr(stoichiometry)
        projection = np.eye(len(basis)) - basis @ basis.T
        return np.count_nonzero(np.abs(projection) > 1e-12)

    sparse, dense = (setting.SYSTEMS[size + density]().fast.stoichiometry
                     for density in ('Sparse', 'Dense'))

    assert sparse.shape == dense.shape
    assert coupled_pairs(sparse) < 0.5 * coupled_pairs(dense)


@pytest.mark.parametrize('name', NAMES)
def test_the_slowest_rate_reaches_the_equilibrium(name, tmp_path, cadet_path):

    benchmark = registry.get(name)
    rapid = solution(benchmark, tmp_path, 'reqReac', -1, cadet_path)
    kinetic = solution(benchmark, tmp_path, 'dynReac1', -1, cadet_path)

    assert np.abs(rapid[-1] - rapid[0]).max() > 1e-3
    assert (np.abs(kinetic - rapid).max()
            < reaction_equilibrium.MAX_DISTANCE)


def test_the_error_is_reported_per_tolerance(tmp_path, cadet_path):

    benchmark = registry.get('CSTR_carbonate_fastSlowReac_benchmark1')
    path = runner.run_benchmark(
        benchmark, tmp_path, cadet_path=cadet_path, n_jobs=1, small_test=True,
        variant=STUDY.variants['reqReac'], variant_name='reqReac',
        extra_levels=runner.spare_level(benchmark))
    table = json.loads(path.read_text())['convergence']['CSTR']['outlet']

    np.testing.assert_allclose(table['ABSTOL'], [1e-4, 1e-5, 1e-6, 1e-7])
    assert table['Max. error'][-1] < 1e-2 * table['Max. error'][0]
    assert table['idas n_timesteps'][-1] > table['idas n_timesteps'][0]


def run_with_a_failing_level(failing, skip_failed, output_path, cadet_path,
                             **kwargs):
    """A run of which one level gets a single time step and so fails."""

    benchmark = registry.get('CSTR_small_fastSlowReac_benchmark1')

    def refine(baseline, level):
        resolved = reaction_equilibrium.refine_tolerances(baseline, level)
        resolved['solver']['time_integrator']['MAX_STEPS'] = (
            1 if level == failing else 1000000)
        return resolved

    return runner.run_benchmark(
        replace(benchmark, refine=refine, skip_failed=skip_failed),
        output_path, cadet_path=cadet_path, n_jobs=1, small_test=True,
        variant=STUDY.variants['dynReac1'], variant_name='dynReac1', **kwargs)


def test_a_failed_level_is_skipped(tmp_path, cadet_path):

    for rerun_sims in (True, False):
        path = run_with_a_failing_level(1, True, tmp_path, cadet_path,
                                        rerun_sims=rerun_sims)
        result = json.loads(path.read_text())

        np.testing.assert_allclose(
            result['convergence']['CSTR']['outlet']['ABSTOL'], [1e-4, 1e-6])
        assert result['meta']['skipped_simulations'] == [
            'CSTR_small_fastSlowReac_benchmark1_dynReac1_abstol1e-05.h5']


def test_a_failed_reference_is_not_skipped(tmp_path, cadet_path):

    with pytest.raises(RuntimeError, match='reference'):
        run_with_a_failing_level(3, True, tmp_path, cadet_path)


def test_a_failed_level_fails_a_run_that_does_not_skip(tmp_path, cadet_path):

    with pytest.raises(Exception, match='simulation failed'):
        run_with_a_failing_level(1, False, tmp_path, cadet_path)

    assert not registry.get('LRM_dynLin_1comp_benchmark1_DG').skip_failed
