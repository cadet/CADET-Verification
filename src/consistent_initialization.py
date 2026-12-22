# -*- coding: utf-8 -*-
"""

Benchmark of the nonlinear solvers of the consistent initialization of
CADET-Core. Run it whenever the consistent initialization changes, and compare
its result against the previous run, see docs/consistent_initialization.md.

Background
----------

Whenever a unit operation holds algebraic equations, i.e. a quasi-stationary
binding model or a rapid-equilibrium reaction, the configured initial values are
in general inconsistent with those equations and CADET-Core has to project them
onto the solution manifold before the time integration can start. That
projection is a nonlinear equation system and is solved by one of the solvers
under ``/input/model/unit_XXX/discretization/consistency_solver``, see
:ref:`non_consistency_solver_parameters` in the CADET-Core documentation:

- ``ATRN_RES``: adaptive trust-region Newton, NLEQ-RES
- ``ATRN_ERR``: robust adaptive trust-region Newton, NLEQ-ERR
- ``LEVMAR``: Levenberg-Marquardt
- ``PTC``: pseudo-transient continuation
- ``COMPOSITE``: applies several solvers in sequence

Failures of this projection are a recurring topic of the CADET forum, usually
reported as a simulation that does not start or that stalls at a section
transition, see for instance
https://forum.cadet-web.de/t/failing-simulation-for-non-integer-nu-in-sma/354,
https://forum.cadet-web.de/t/bisma-model-error/942,
https://forum.cadet-web.de/t/error-when-using-quasi-stationary-binding/703 and
https://forum.cadet-web.de/t/issue-with-rapid-equilibrium/252.

What the benchmark does
-----------------------

Every case is run once per solver configuration of ``CONFIGURATIONS`` and per
initialization tolerance ``ALGTOL`` of ``ALGTOLS``. Each run is one simulation of
a short time section, because only the initialization is of interest, and ends
in one of the outcomes of ``OUTCOMES``:

``solved``
    CADET-Core completed the simulation and its initial state is a solution of
    the algebraic equations to ``STATE_TOLERANCE``.
``wrong_initial_state_unnoticed``
    CADET-Core completed the simulation, but from an initial state that is not a
    solution: the solver returned a wrong point and nothing noticed. This is the
    most harmful outcome, because a user gets a result without any warning.
``solver_failed``
    The nonlinear solver reported that it did not converge.
``inaccurate_initial_state``
    The solver reported success, but the initial state is not a solution of the
    algebraic equations to ``STATE_TOLERANCE``.
``inconsistent_initial_state``
    The time integration fails at its very first step, even when it only has to
    reach ``PROBE_END_TIME``. The initial state is unusable, but CADET-Core does
    not say whether the solver gave up or reported a wrong success.
``integration_failed``
    The initial state is accurate, yet the time integration failed later.
``nan``
    The residual became NaN or infinite, typically because an iterate left the
    physical range and a fractional power of a negative concentration was taken.

A failed run is classified from the CADET-Core log and, where the log does not
tell, by a probe: the same run is repeated with the end time set to
``PROBE_END_TIME``, which writes the initial state at :math:`t = 0` as soon as
the time integration survives a micro step. That state is then judged against
the analytic equilibrium (reactions) or the residual of the algebraic equations
(binding).

Each case also runs a control simulation that does not depend on the solvers,
which establishes that a failure belongs to the initialization and not to the
rest of the setting, see ``_control_result()``.

Two tolerances are run because the stopping criterion of the solvers is an
absolute residual norm: ``1e-10`` is a common setting that is too coarse for
equations whose terms are small, ``1e-14`` is the smallest decade safely above
the rounding floor of the cases. The difference between both shows how much of a
failure is owed to the tolerance rather than to the solver.

Case families
-------------

``rapid_equilibrium_reaction``
    Protonation equilibria as a rapid-equilibrium mass action law reaction in
    the bulk liquid phase, see
    src/benchmark_models/setting_COL1D_rapidEqMAL_initialization.py. These are
    the CADET-Core counterpart of the experiments of Matthias Bur's bachelor
    thesis on the pseudo-transient continuation method, including its pH buffer
    model of 19 species in 10 reactions. Their exact equilibrium is computed
    analytically. The difficulty is controlled by the equilibrium constant: the
    smaller it is, the further the equilibrium lies from the configured initial
    state and the larger the dynamic range that the solver has to cross.

``quasi_stationary_binding``
    Preloaded columns with a quasi-stationary steric mass action isotherm, see
    src/benchmark_models/setting_COL1D_SMA_preloaded_initialization.py, built
    around the two preloaded cases reported on the forum. The difficulty is
    controlled by the initial salt concentration and by whether the
    characteristic charges are integers.

Output
------

Written to ``output_path``:

- ``compare-nonlinear-solvers.png``: solved cases per configuration, split by
  equation type and tolerance, with the outcomes of the failed runs
- ``summary.txt``: the same counts, every failed run with its outcome and
  CADET-Core message, the control simulations and the full outcome table
- ``results.json``: all results, the input of a later comparison
- ``changes.txt``: only with a baseline, the runs whose outcome changed

Adding a case or a configuration
--------------------------------

A configuration is one more entry of ``CONFIGURATIONS``. A case is a dictionary
with a ``build`` callable that takes a ``consistency_solver`` configuration and
an ``ALGTOL`` and returns a CADET-Core configuration, an ``evaluate`` callable
that turns a simulation into the measures of its initial state, and a
``control`` callable that takes an ``ALGTOL`` and returns a configuration whose
success does not depend on the initialization. See ``_rapid_equilibrium_cases()``
and ``_binding_cases()``.

Known limitations
-----------------

- One initial state per case, so the benchmark reports which cases a
  configuration solves, not a convergence rate over initial guesses.
- Some CADET-Core versions do not report a failed nonlinear solve of the binding
  models. Such failures then appear as ``inconsistent_initial_state`` instead of
  ``solver_failed``.

"""

import argparse
import json
import os
import time
from pathlib import Path

import h5py
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from joblib import Parallel, delayed
from cadet import Cadet

import src.utility.convergence as convergence
from src.benchmark_models import setting_COL1D_rapidEqMAL_initialization as mal
from src.benchmark_models import setting_COL1D_SMA_preloaded_initialization as sma


# Solver configurations under discretization/consistency_solver. ``None`` sets
# nothing, so the row follows whatever CADET-Core uses by default. Single solvers
# run with their CADET-Core default parameters; the composite is the most robust
# combination found in the solver study that led to this benchmark.
CONFIGURATIONS = {
    'DEFAULT': {
        'label': 'CADET-Core default',
        'consistency_solver': None,
        },
    'ATRN_RES_LEVMAR_PTC': {
        'label': 'ATRN_RES \u2192 LEVMAR \u2192 PTC (\u03c4\u2080 = 1e4)',
        'consistency_solver': {
            'SOLVER_NAME': 'COMPOSITE',
            'SUBSOLVERS': ['ATRN_RES', 'LEVMAR', 'PTC'],
            'INIT_PSEUDOTIMESTEP': 1e4,
            },
        },
    'ATRN_RES': {
        'label': 'ATRN_RES',
        'consistency_solver': {'SOLVER_NAME': 'ATRN_RES'},
        },
    'ATRN_ERR': {
        'label': 'ATRN_ERR',
        'consistency_solver': {'SOLVER_NAME': 'ATRN_ERR'},
        },
    'LEVMAR': {
        'label': 'LEVMAR',
        'consistency_solver': {'SOLVER_NAME': 'LEVMAR'},
        },
    'PTC': {
        'label': 'PTC',
        'consistency_solver': {'SOLVER_NAME': 'PTC'},
        },
    }

# Tolerances of the consistent initialization, solver/time_integrator/ALGTOL.
ALGTOLS = (1e-10, 1e-14)

# Largest relative deviation from the analytic equilibrium (reactions) or
# relative residual of the algebraic equations (binding) of an initial state that
# counts as accurate. Loose enough that a solution to ALGTOL of a species of
# small concentration counts, tight enough to catch a solver that returned a
# point that is not a solution.
STATE_TOLERANCE = 1e-6

# End time of the probe that recovers the initial state of a failed run.
PROBE_END_TIME = 1e-25

GROUPS = {
    'rapid_equilibrium_reaction': 'Reaction equilibria',
    'quasi_stationary_binding': 'Binding equilibria (SMA)',
    }

# Outcome key, legend text, fill colour, text colour on the fill; ordered from
# good to bad, which is also the order of the bar segments.
SOLVED = 'solved'
WRONG_UNNOTICED = 'wrong_initial_state_unnoticed'
INTEGRATION_FAILED = 'integration_failed'
INACCURATE = 'inaccurate_initial_state'
INCONSISTENT = 'inconsistent_initial_state'
SOLVER_FAILED = 'solver_failed'
NAN = 'nan'
OUTCOMES = [
    (SOLVED, 'Solved', '#0aac23', '#ffffff'),
    (WRONG_UNNOTICED, 'Simulation completes, but initial state is wrong',
     '#2f6db3', '#ffffff'),
    (INTEGRATION_FAILED,
     'Accurate initial state, time integration fails later', '#f18a59',
     '#ffffff'),
    (INACCURATE, 'Solver reports success, initial state inaccurate', '#fbb315',
     '#0b0b0b'),
    (INCONSISTENT,
     'Unusable initial state, time integration fails at once', '#9b6fc3',
     '#ffffff'),
    (SOLVER_FAILED, 'Solver reports failure', '#dc3c3d', '#ffffff'),
    (NAN, 'Residual became NaN', '#666666', '#ffffff'),
    ]
_SHORT_ = {SOLVED: 'ok', WRONG_UNNOTICED: 'WR', INTEGRATION_FAILED: 'TI', INACCURATE: 'IQ',
           INCONSISTENT: 'IC', SOLVER_FAILED: 'SF', NAN: 'NaN'}

# Equilibrium constants of the single protonation ladder. The first is a
# balanced equilibrium, the last two are those of acetic and diaminopropane
# protonation in the pH buffer model of the thesis.
_SINGLE_PROTONATION_CONSTANTS_ = [1.0, 1.75e-02, 1.31e-06, 2.4e-08]

# Initial salt concentrations of the preloaded column family, from the loading
# conditions of the load-wash-elute benchmark down to a rinsed column.
_PRELOADED_SALT_ = [500.0, 100.0, 50.0, 1.0]


def algtol_label(algtol):
    """Short label of a tolerance, also the key of a run in the results."""

    return f'{algtol:.0e}'.replace('e-0', 'e-')


# %% Simulation and classification

def _run(model, file_path, cadet_path):
    """Run one simulation.

    Returns whether it completed, its log and error message, the wall clock
    time and the simulation, loaded from file if it completed.
    """

    simulation = Cadet(install_path=cadet_path)
    simulation.root = model
    simulation.filename = str(file_path)
    simulation.save()

    start = time.perf_counter()
    information = simulation.run_simulation()
    elapsed = time.perf_counter() - start

    message = '\n'.join(
        part.strip() for part in
        [getattr(information, 'log', '') or '', information.error_message or '']
        if part and part.strip()
        )
    completed = information.return_code == 0
    if completed:
        simulation.load_from_file()
    return completed, message, elapsed, simulation if completed else None


def _first_error(message):
    """The first CADET-Core error line of a log, for the summary."""

    for line in message.splitlines():
        if ('[Error' in line or 'ERROR' in line) and 'idasErrorHandler' not in line:
            return line.strip()[:200]
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    return lines[-1][:200] if lines else ''


def _probe(case, consistency_solver, algtol, file_path, cadet_path):
    """Initial state of a run whose simulation failed, or None.

    Reruns the case up to ``PROBE_END_TIME``, which needs no more than a micro
    step of the time integration and writes the initial state at t = 0.
    """

    model = case['build'](consistency_solver, algtol)
    model.input.solver.sections.section_times = [0.0, PROBE_END_TIME]
    model.input.solver.user_solution_times = [0.0, PROBE_END_TIME]
    model.input.solver.time_integrator.INIT_STEP_SIZE = PROBE_END_TIME * 1e-2
    completed, _, _, simulation = _run(model, file_path, cadet_path)
    return simulation if completed else None


def _measure(case, simulation):
    """Measures of an initial state; never raises."""

    try:
        return case['evaluate'](simulation)
    except Exception as error:  # noqa: BLE001 - reported, not raised
        return {'evaluation_error': str(error)}


def classify_completed(state_measures):
    """Outcome of a run whose simulation completed.

    A completed simulation only counts as solved if its initial state is a
    solution: a solver can return a point that is not one without CADET-Core
    noticing, and the time integration then simply starts from it.
    """

    error = state_measures.get('state_error')
    if error is None:
        # The initial state could not be evaluated; the simulation counts.
        return SOLVED
    if not np.isfinite(error) or error > STATE_TOLERANCE:
        return WRONG_UNNOTICED
    return SOLVED


def classify_failure(message, state_measures):
    """Outcome of a run whose simulation did not complete.

    Parameters
    ----------
    message : str
        Log and error message of the failed run.
    state_measures : dict or None
        Measures of the initial state recovered by the probe, ``None`` if the
        probe failed as well.
    """

    lowered = message.lower()
    if 'initialization failed' in lowered:
        return SOLVER_FAILED
    if 'nan or infinite' in lowered:
        return NAN
    if state_measures is None:
        return INCONSISTENT
    error = state_measures.get('state_error')
    if error is None or not np.isfinite(error):
        return NAN if error is not None else INCONSISTENT
    return INACCURATE if error > STATE_TOLERANCE else INTEGRATION_FAILED


def _run_configuration(case, key, algtol, output_path, cadet_path):
    """One run of one case with one configuration and tolerance."""

    consistency_solver = CONFIGURATIONS[key]['consistency_solver']
    stem = f"{case['name']}_algtol{algtol_label(algtol)}_{key}"
    completed, message, elapsed, simulation = _run(
        case['build'](consistency_solver, algtol),
        Path(output_path) / f'{stem}.h5', cadet_path,
        )

    entry = {
        'case': case['name'],
        'group': case['group'],
        'algtol': algtol_label(algtol),
        'configuration': key,
        'runtime': elapsed,
        'message': '',
        'state_source': None,
        }
    if completed:
        measures = _measure(case, simulation)
        entry.update(measures)
        entry['outcome'] = classify_completed(measures)
        return entry

    entry['message'] = _first_error(message)
    lowered = message.lower()
    measures = None
    if 'initialization failed' not in lowered \
            and 'nan or infinite' not in lowered:
        probe = _probe(case, consistency_solver, algtol,
                       Path(output_path) / f'{stem}_probe.h5', cadet_path)
        if probe is not None:
            measures = _measure(case, probe)
            entry.update(measures)
            entry['state_source'] = 'probe'
    entry['outcome'] = classify_failure(message, measures)
    return entry


def _control_result(case, algtol, output_path, cadet_path):
    """Run the solver independent control simulation of a case."""

    completed, message, _, _ = _run(
        case['control'](algtol),
        Path(output_path)
        / f"{case['name']}_algtol{algtol_label(algtol)}_control.h5",
        cadet_path,
        )
    return {
        'case': case['name'],
        'algtol': algtol_label(algtol),
        'completed': completed,
        'description': case['control_description'],
        'message': '' if completed else _first_error(message),
        }


def _run_case(case, algtol, configurations, output_path, cadet_path):
    """All configurations of one case at one tolerance, plus its control."""

    print(f"  consistent initialization: {case['name']}, "
          f"ALGTOL {algtol_label(algtol)}", flush=True)
    runs = [_run_configuration(case, key, algtol, output_path, cadet_path)
            for key in configurations]
    return runs, _control_result(case, algtol, output_path, cadet_path)


# %% Cases

def _initial_bulk(simulation, n_comp):
    """Bulk concentrations of all axial nodes at the first solution time."""

    solution = np.asarray(
        convergence.get_simulation(simulation).root.output.solution.unit_000
        .solution_bulk
        )
    return solution[0].reshape(-1, n_comp)


def _initial_particle(simulation, n_comp):
    """Particle liquid and bound concentrations at the first solution time."""

    root = convergence.get_simulation(simulation).root.output.solution.unit_000
    particle = np.asarray(root.solution_particle)[0].reshape(-1, n_comp)
    solid = np.asarray(root.solution_solid)[0].reshape(-1, n_comp)
    return particle, solid


def _evaluate_rapid_equilibrium(simulation, network):
    """Measures of the initial state of a rapid-equilibrium reaction case.

    ``state_error`` is the largest deviation from the analytic equilibrium,
    relative to the equilibrium concentration of each species.
    """

    n_comp = len(network['names'])
    concentrations = _initial_bulk(simulation, n_comp)
    reference = mal.equilibrium_concentrations(network)
    conservation = mal.conservation_matrix(network)
    moieties = conservation @ network['init_c']
    tiny = np.finfo(float).tiny

    residual = 0.0
    reference_error = 0.0
    state_error = 0.0
    moiety_error = 0.0
    for state in concentrations:
        forward, backward = mal.equilibrium_rate_terms(network, state)
        # The net rate is compared to the size of the terms it cancels, so that
        # a reaction of small turnover does not look solved by default.
        scale = np.maximum(np.maximum(np.abs(forward), np.abs(backward)), tiny)
        residual = max(residual,
                       float(np.max(np.abs(forward - backward) / scale)))
        reference_error = max(reference_error,
                              float(np.max(np.abs(state - reference))))
        state_error = max(state_error, float(np.max(
            np.abs(state - reference) / np.maximum(np.abs(reference), tiny))))
        moiety_error = max(
            moiety_error,
            float(np.max(np.abs(conservation @ state - moieties)
                         / np.maximum(np.abs(moieties), tiny))),
            )

    return {
        'state_error': state_error,
        'residual': residual,
        'reference_error': reference_error,
        'moiety_error': moiety_error,
        'min_value': float(np.min(concentrations)),
        }


def _evaluate_binding(simulation, binding, par_porosity, init_particle,
                      init_solid):
    """Measures of the initial state of a quasi-stationary binding case.

    There is no analytic solution, so ``state_error`` is the largest relative
    residual of the equilibrium and electroneutrality equations.
    """

    n_comp = len(init_particle)
    particle, solid = _initial_particle(simulation, n_comp)

    residual = 0.0
    moiety_error = 0.0
    for shell in range(particle.shape[0]):
        measures = sma.equilibrium_residual(
            particle[shell], solid[shell], binding, par_porosity,
            init_particle, init_solid,
            )
        residual = max(residual, measures['equilibrium'],
                       measures['electroneutrality'])
        moiety_error = max(moiety_error, measures['moiety'])

    return {
        'state_error': residual,
        'residual': residual,
        'reference_error': None,
        'moiety_error': moiety_error,
        'min_value': float(min(np.min(particle), np.min(solid))),
        }


def _rapid_equilibrium_cases(small_test, use_analytic_jacobian):
    """Cases of the rapid-equilibrium reaction family."""

    cases = []

    constants = _SINGLE_PROTONATION_CONSTANTS_
    if small_test:
        constants = [constants[0], constants[-1]]

    for constant in constants:
        network = mal.single_protonation_network(constant)
        cases.append({
            'name': f'protonation_K{constant:.2e}',
            'group': 'rapid_equilibrium_reaction',
            'source': 'thesis experiment 1, reduced to one reaction',
            'network': network,
            })

    network = mal.ph_buffer_network()
    cases.append({
        'name': 'ph_buffer_19comp',
        'group': 'rapid_equilibrium_reaction',
        'source': 'thesis section 4.3, pH buffer model',
        'network': network,
        })

    for case in cases:
        network = case['network']
        case['build'] = (
            lambda consistency_solver, algtol, network=network: mal.get_model(
                network, consistency_solver=consistency_solver,
                idas_algtol=algtol,
                use_analytic_jacobian=use_analytic_jacobian,
                )
            )
        # Control: start the column at the analytic equilibrium, so that the
        # initialization has nothing left to do. If this succeeds, the setting
        # and its time integration are sound and every failure of the same case
        # belongs to the initialization.
        case['control'] = (
            lambda algtol, network=network: mal.get_model(
                network, init_c=mal.equilibrium_concentrations(network),
                idas_algtol=algtol,
                use_analytic_jacobian=use_analytic_jacobian,
                )
            )
        case['control_description'] = 'initialized at the analytic equilibrium'
        case['evaluate'] = (
            lambda simulation, network=network:
            _evaluate_rapid_equilibrium(simulation, network)
            )

    return cases


def _binding_cases(small_test, use_analytic_jacobian):
    """Cases of the quasi-stationary binding family."""

    cases = []

    salts = _PRELOADED_SALT_ if not small_test else [_PRELOADED_SALT_[0],
                                                     _PRELOADED_SALT_[-1]]

    variants = [('nu_benchmark', sma.NU_BENCHMARK,
                 'load-wash-elute benchmark charges, preloaded column'),
                ('nu_fractional', sma.NU_FRACTIONAL,
                 'forum topic 354, fitted fractional characteristic charges'),
                ('nu_integer', sma.NU_INTEGER,
                 'forum topic 354, the same charges rounded to integers')]
    if small_test:
        variants = [variants[0], variants[1]]

    for label, nu, source in variants:
        for salt in salts:
            cases.append({
                'name': f'sma_preloaded_{label}_salt{salt:g}',
                'group': 'quasi_stationary_binding',
                'source': source,
                'init_salt': salt,
                'nu': nu,
                })

    for case in cases:
        settings = dict(init_salt=case['init_salt'], nu=case['nu'],
                        use_analytic_jacobian=use_analytic_jacobian)
        binding = sma.get_binding_configuration(nu=case['nu'])
        init_particle = np.array([case['init_salt'], 1.0, 1.0, 1.0])
        init_solid = np.array([binding['sma_lambda'], 0.0, 0.0, 0.0])

        case['build'] = (
            lambda consistency_solver, algtol, settings=settings: sma.get_model(
                consistency_solver=consistency_solver, idas_algtol=algtol,
                **settings
                )
            )
        # Control: the same setting on an empty column. The initialization
        # problem is then solved by the configured initial state itself, because
        # every protein concentration and every protein loading is zero, so a
        # control that converges establishes that geometry, transport, flow and
        # isotherm are sound and that only the preloading makes the case hard.
        case['control'] = (
            lambda algtol, settings=settings: sma.get_model(
                init_protein=(0.0, 0.0, 0.0),
                init_bound=[sma.get_binding_configuration()['sma_lambda'],
                            0.0, 0.0, 0.0],
                idas_algtol=algtol,
                **settings
                )
            )
        case['control_description'] = 'the same setting on an empty column'
        case['evaluate'] = (
            lambda simulation, binding=binding, init_particle=init_particle,
            init_solid=init_solid: _evaluate_binding(
                simulation, binding, 0.75, init_particle, init_solid
                )
            )

    return cases


def build_cases(small_test=False, use_analytic_jacobian=True,
                include_reactions=True, include_binding=True):
    """Assemble the cases of the benchmark."""

    cases = []
    if include_reactions:
        cases.extend(_rapid_equilibrium_cases(small_test,
                                              use_analytic_jacobian))
    if include_binding:
        cases.extend(_binding_cases(small_test, use_analytic_jacobian))
    return cases


def check_rapid_equilibrium_support(cadet_path, output_path):
    """Check whether CADET-Core honours ``IS_KINETIC = 0`` for reactions.

    Builds the smallest possible rapid-equilibrium case, a single reaction
    ``A <-> B`` with equilibrium constant 2 started at ``[1, 0]``, whose
    equilibrium is ``[1/3, 2/3]``. A build that ignores ``IS_KINETIC = 0``
    integrates the reaction kinetically and reports the configured initial state
    instead, which this detects.

    Returns
    -------
    bool
        True if the conserved moiety reformulation is in effect.
    """

    network = {
        'names': ['A', 'B'],
        'stoichiometry': np.array([[-1.0], [1.0]]),
        'k_fwd': [2.0],
        'k_bwd': [1.0],
        'init_c': np.array([1.0, 0.0]),
        'families': [],
        }
    # Two components without a proton, so the network has no analytic
    # equilibrium routine and the inlet, which carries the equilibrium, is
    # given explicitly.
    model = mal.get_model(network, inlet_c=[1.0 / 3.0, 2.0 / 3.0])

    completed, message, _, simulation = _run(
        model, Path(output_path) / 'support_check_rapid_equilibrium.h5',
        cadet_path,
        )
    if not completed:
        print('Rapid-equilibrium support check could not be run: ' + message)
        return False

    initial = _initial_bulk(simulation, 2)[0]
    supported = bool(np.max(np.abs(initial - np.array([1.0 / 3.0, 2.0 / 3.0])))
                     < 1e-6)
    if not supported:
        print('CADET-Core reports ' + np.array2string(initial, precision=6)
              + ' as the initial state of a rapid-equilibrium reaction whose '
              'equilibrium is [0.333333, 0.666667]. This build ignores '
              'IS_KINETIC = 0 for reaction models; the rapid-equilibrium cases '
              'are skipped.')
    return supported


def _cadet_version(output_path):
    """CADET-Core version and commit of the support check simulation."""

    file_path = Path(output_path) / 'support_check_rapid_equilibrium.h5'
    try:
        with h5py.File(file_path, 'r') as handle:
            version = handle['meta/CADET_VERSION'][()].decode()
            commit = handle['meta/CADET_COMMIT'][()].decode()
            branch = handle['meta/CADET_BRANCH'][()].decode()
        return f'{version} ({branch}, {commit[:10]})'
    except Exception:  # noqa: BLE001 - the version is informational only
        return 'unknown'


# %% Evaluation

def _lookup(results):
    """Runs of a results dictionary by (case, ALGTOL, configuration)."""

    return {(run['case'], run['algtol'], run['configuration']): run
            for run in results['runs']}


def _cases_of(results, group):
    return [case['name'] for case in results['cases']
            if case['group'] == group]


def _count(results, group, algtol, key):
    """Outcome counts of one configuration over one group and tolerance."""

    runs = _lookup(results)
    counts = {outcome[0]: 0 for outcome in OUTCOMES}
    for name in _cases_of(results, group):
        run = runs.get((name, algtol, key))
        if run is not None:
            counts[run['outcome']] += 1
    return counts


def compare_results(results, baseline):
    """Runs whose outcome differs from a previous run of the benchmark.

    Only runs present in both are compared; runs of cases, tolerances or
    configurations that only one of them has are counted, not compared.
    """

    current, previous = _lookup(results), _lookup(baseline)
    changes = []
    for key in sorted(current.keys() & previous.keys()):
        before, after = previous[key]['outcome'], current[key]['outcome']
        if before == after:
            continue
        kind = ('newly_solved' if after == SOLVED
                else 'newly_failed' if before == SOLVED
                else 'other_failure')
        changes.append({
            'case': key[0], 'group': current[key]['group'], 'algtol': key[1],
            'configuration': key[2], 'before': before, 'after': after,
            'kind': kind, 'message': current[key]['message'],
            })
    return {
        'baseline_cadet_version': baseline.get('cadet_version', 'unknown'),
        'compared_runs': len(current.keys() & previous.keys()),
        'runs_only_in_current': len(current.keys() - previous.keys()),
        'runs_only_in_baseline': len(previous.keys() - current.keys()),
        'changes': changes,
        }


def _delta(comparison, key, algtol, group=None):
    """Newly solved and newly failed runs of one configuration."""

    if comparison is None:
        return None
    gained = lost = 0
    for change in comparison['changes']:
        if change['configuration'] != key or change['algtol'] != algtol:
            continue
        if group is not None and change['group'] != group:
            continue
        gained += change['kind'] == 'newly_solved'
        lost += change['kind'] == 'newly_failed'
    return gained, lost


def _outcome_text(outcome):
    return dict((o[0], o[1]) for o in OUTCOMES)[outcome]


def format_summary(results):
    """Readable summary of the benchmark, returned as a string."""

    configurations = results['configurations']
    algtols = results['algtols']
    groups = [g for g in GROUPS if _cases_of(results, g)]
    runs = _lookup(results)
    comparison = results.get('comparison')

    lines = [
        'Consistent initialization benchmark: nonlinear solvers',
        '=' * 54,
        f"CADET-Core: {results['cadet_version']}",
        f"Cases: {len(results['cases'])}"
        + (' (small test)' if results['small_test'] else ''),
        'A case is solved when CADET-Core completes the simulation from an '
        'initial state that solves',
        'the algebraic equations to a relative accuracy of '
        f"{results['state_tolerance']:.0e}.",
        '',
        'Solved cases per configuration',
        '------------------------------',
        ]

    columns = [(g, t) for g in groups for t in algtols]
    head = 'configuration'.ljust(42) + ''.join(
        f'{GROUPS[g].split(" ")[0]} {t}'.rjust(20) for g, t in columns) \
        + 'total'.rjust(14)
    lines.append(head)
    for key in configurations:
        row = configurations[key]['label'].ljust(42)
        total = solved = 0
        for g, t in columns:
            counts = _count(results, g, t, key)
            n = sum(counts.values())
            row += f'{counts[SOLVED]}/{n}'.rjust(20)
            total += n
            solved += counts[SOLVED]
        row += f'{solved}/{total}'.rjust(14)
        lines.append(row)

    lines += ['', 'Outcomes:']
    for key, text, _, _ in OUTCOMES:
        lines.append(f'  {_SHORT_[key]:>3}  {text}')

    lines += ['', 'Failed runs per configuration', '-----------------------------']
    for key in configurations:
        failed = [runs[(c['name'], t, key)] for t in algtols
                  for c in results['cases']
                  if (c['name'], t, key) in runs
                  and runs[(c['name'], t, key)]['outcome'] != SOLVED]
        lines.append(f"{configurations[key]['label']}: "
                     f'{len(failed)} failed run(s)')
        for run in failed:
            error = run.get('state_error')
            error_text = f', state error {error:.1e}' if error is not None \
                and np.isfinite(error) else ''
            lines.append(f"    ALGTOL {run['algtol']:<6} {run['case']:<36} "
                         f"{_outcome_text(run['outcome'])}{error_text}")
            if run['message']:
                lines.append(f"        {run['message']}")
        lines.append('')

    controls = results['controls']
    failing = [c for c in controls if not c['completed']]
    lines += ['Control simulations', '-------------------']
    lines.append('Controls do not depend on the nonlinear solver; a control '
                 'that completes shows that every')
    lines.append('failure of its case belongs to the consistent initialization.')
    if failing:
        for control in failing:
            lines.append(f"  FAILED: {control['case']} ALGTOL "
                         f"{control['algtol']} ({control['description']}): "
                         f"{control['message']}")
    else:
        lines.append(f'  all {len(controls)} control simulations completed')

    lines += ['', 'Outcome of every run', '--------------------']
    width = max(len(c['name']) for c in results['cases']) + 2
    column = max(len(k) for k in configurations) + 2
    for t in algtols:
        lines.append(f'ALGTOL {t}')
        lines.append('case'.ljust(width)
                     + ''.join(k.rjust(column) for k in configurations))
        for case in results['cases']:
            row = case['name'].ljust(width)
            for key in configurations:
                run = runs.get((case['name'], t, key))
                row += (_SHORT_[run['outcome']] if run else '-').rjust(column)
            lines.append(row)
        lines.append('')

    if comparison is not None:
        lines += ['Comparison with the baseline', '----------------------------',
                  f"Baseline CADET-Core: {comparison['baseline_cadet_version']}"]
        lines.extend(_format_changes(comparison, configurations)[3:])

    return '\n'.join(lines) + '\n'


def _format_changes(comparison, configurations):
    """Text of the comparison with a baseline."""

    lines = ['Changes against the baseline', '=' * 28,
             f"Baseline CADET-Core: {comparison['baseline_cadet_version']}",
             f"Compared runs: {comparison['compared_runs']}"]
    if comparison['runs_only_in_current'] or comparison['runs_only_in_baseline']:
        lines.append(f"Not compared: {comparison['runs_only_in_current']} new "
                     f"run(s), {comparison['runs_only_in_baseline']} run(s) "
                     'only in the baseline')
    for kind, title in [('newly_solved', 'Newly solved'),
                        ('newly_failed', 'Newly failing'),
                        ('other_failure', 'Still failing, other outcome')]:
        changes = [c for c in comparison['changes'] if c['kind'] == kind]
        lines += ['', f'{title}: {len(changes)}']
        for c in changes:
            label = configurations.get(c['configuration'], {}).get(
                'label', c['configuration'])
            lines.append(f"  {label:<40} ALGTOL {c['algtol']:<6} "
                         f"{c['case']:<36} {_SHORT_.get(c['before'], c['before'])}"
                         f" -> {_SHORT_.get(c['after'], c['after'])}")
    if not comparison['changes']:
        lines += ['', 'No outcome changed.']
    return lines


def plot_results(results, file_path):
    """Overview: solved cases per configuration, equation type and tolerance."""

    configurations = results['configurations']
    algtols = results['algtols']
    groups = [g for g in GROUPS if _cases_of(results, g)]
    comparison = results.get('comparison')
    ink, ink2, base = '#191919', '#666666', '#c2c2c2'

    # One block per configuration, one bar per tolerance within it.
    rows, ticks = [], []
    y = 0.0
    for key in configurations:
        ys = []
        for t in algtols:
            rows.append((y, key, t))
            ys.append(y)
            y += 1.0
        ticks.append(sum(ys) / len(ys))
        y += 0.8

    widths = [max(len(_cases_of(results, g)), 4) for g in groups] + [5]
    figure, axes = plt.subplots(
        1, len(groups) + 1, sharey=True,
        figsize=(4.0 + 0.55 * sum(widths), 1.2 + 0.36 * y + 2.2),
        gridspec_kw={'width_ratios': widths},
        )
    plt.rcParams.update({'font.size': 9})

    for ax, group in zip(axes, groups):
        n = len(_cases_of(results, group))
        for yy, key, t in rows:
            counts = _count(results, group, t, key)
            left = 0
            for outcome, _, colour, label_ink in OUTCOMES:
                k = counts[outcome]
                if not k:
                    continue
                ax.barh(yy, k, left=left, height=0.8, color=colour,
                        edgecolor='white', linewidth=1.5)
                ax.text(left + k / 2, yy, str(k), ha='center', va='center',
                        fontsize=8, color=label_ink)
                left += k
        ax.set_xlim(0, n)
        ax.set_xticks(range(0, n + 1, 1 if n <= 6 else 2))
        ax.tick_params(colors=ink2, length=0)
        ax.set_title(f'{GROUPS[group]}\n{n} cases', loc='left', fontsize=10,
                     color=ink)
        ax.set_xlabel('number of cases', color=ink2)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color(base)

    # Last column: tolerance of each bar and the solved total.
    text_ax = axes[-1]
    total_cases = sum(len(_cases_of(results, g)) for g in groups)
    for yy, key, t in rows:
        solved = sum(_count(results, g, t, key)[SOLVED] for g in groups)
        text_ax.text(0.0, yy, f'ALGTOL {t}', va='center', ha='left',
                     fontsize=8, color=ink2)
        text_ax.text(0.62, yy, f'{solved}/{total_cases}', va='center',
                     ha='right', fontsize=9, color=ink, fontweight='bold')
        delta = _delta(comparison, key, t)
        if delta is not None and any(delta):
            gained, lost = delta
            text = ' '.join(p for p in [f'+{gained}' if gained else '',
                                        f'\u2212{lost}' if lost else ''] if p)
            text_ax.text(0.66, yy, text, va='center', ha='left', fontsize=8,
                         color='#0a7a1a' if not lost else '#b02020')
    text_ax.set_xlim(0, 1)
    text_ax.axis('off')
    title = 'solved' if comparison is None else 'solved  (change)'
    text_ax.set_title(f'\n{title}', loc='left', fontsize=10, color=ink)

    axes[0].set_yticks(ticks, [configurations[k]['label'] for k in configurations],
                       fontsize=10, color=ink)
    axes[0].invert_yaxis()

    figure.legend(
        handles=[Patch(color=colour, label=text)
                 for _, text, colour, _ in OUTCOMES],
        loc="lower left", bbox_to_anchor=(0.01, 0.065), ncol=4, frameon=False,
        fontsize=9,
        )
    notes = (
        'Each case is a column simulation whose configured initial state does '
        'not satisfy its algebraic equations (rapid-equilibrium reactions or '
        'quasi-stationary SMA binding).\n'
        'A case is solved when CADET-Core completes the simulation from an '
        'initial state that solves the algebraic equations (relative accuracy '
        f'{STATE_TOLERANCE:.0e}). Single solvers run with their default '
        'parameters; one initial state per case.\n'
        'ALGTOL is the tolerance of the consistent initialization. Some '
        'CADET-Core versions do not report solver failures for binding models; '
        'those appear as "unusable initial state".'
        )
    if comparison is not None:
        notes += ('\nChange: runs newly solved (+) or newly failing (\u2212) '
                  'against the baseline, CADET-Core '
                  f"{comparison['baseline_cadet_version']}; details in "
                  'changes.txt.')
    figure.text(0.01, 0.01, notes, fontsize=7.5, color=ink2, va='bottom',
                ha='left')
    figure.suptitle(
        'Consistent initialization: which nonlinear solver configuration solves '
        f"which cases\nCADET-Core {results['cadet_version']}",
        x=0.01, ha='left', fontsize=12, color=ink,
        )
    figure.tight_layout(rect=(0, 0.17 if comparison is None else 0.19, 1, 0.93))
    figure.savefig(file_path, dpi=150)
    plt.close(figure)


# %% Entry points

def consistent_initialization_tests(n_jobs, small_test, output_path,
                                    cadet_path, baseline_path=None,
                                    configurations=None, algtols=ALGTOLS,
                                    use_analytic_jacobian=True):
    """Run the consistent initialization benchmark.

    Parameters
    ----------
    n_jobs : int
        Number of parallel jobs, as for joblib; -1 uses every core.
    small_test : bool
        Run a reduced set of cases.
    output_path : string or Path
        Output folder of the simulations, the summary and the figure.
    cadet_path : string
        CADET installation path.
    baseline_path : string, Path or None
        ``results.json`` of a previous run to compare against.
    configurations : list of string or None
        Keys of ``CONFIGURATIONS`` to run, ``None`` runs all.
    algtols : sequence of float
        Tolerances of the consistent initialization.
    use_analytic_jacobian : bool
        Use the analytic Jacobian. Automatic differentiation of the conserved
        moiety reformulation is not supported by every CADET-Core version.

    Returns
    -------
    dict
        The results that are also written to ``results.json``.
    """

    output_path = Path(output_path)
    os.makedirs(output_path, exist_ok=True)

    keys = list(CONFIGURATIONS) if configurations is None \
        else list(configurations)
    unknown = [key for key in keys if key not in CONFIGURATIONS]
    if unknown:
        raise ValueError(f'Unknown solver configurations: {unknown}')

    baseline = None
    if baseline_path:
        with open(baseline_path, encoding='utf-8') as handle:
            baseline = json.load(handle)

    include_reactions = check_rapid_equilibrium_support(cadet_path, output_path)
    cases = build_cases(small_test=small_test,
                        use_analytic_jacobian=use_analytic_jacobian,
                        include_reactions=include_reactions)

    outputs = Parallel(n_jobs=n_jobs)(
        delayed(_run_case)(case, algtol, keys, output_path, cadet_path)
        for case in cases for algtol in algtols
        )

    results = {
        'benchmark': 'consistent_initialization',
        'format_version': 1,
        'cadet_version': _cadet_version(output_path),
        'cadet_path': str(cadet_path),
        'small_test': bool(small_test),
        'rapid_equilibrium_supported': include_reactions,
        'state_tolerance': STATE_TOLERANCE,
        'algtols': [algtol_label(t) for t in algtols],
        'configurations': {key: CONFIGURATIONS[key] for key in keys},
        'cases': [{'name': c['name'], 'group': c['group'],
                   'source': c['source']} for c in cases],
        'runs': [run for runs, _ in outputs for run in runs],
        'controls': [control for _, control in outputs],
        }
    if baseline is not None:
        results['comparison'] = compare_results(results, baseline)

    with open(output_path / 'results.json', 'w', encoding='utf-8') as handle:
        json.dump(results, handle, indent=1, default=float)

    summary = format_summary(results)
    (output_path / 'summary.txt').write_text(summary, encoding='utf-8')
    print(summary)

    if baseline is not None:
        changes = _format_changes(results['comparison'],
                                  results['configurations'])
        (output_path / 'changes.txt').write_text('\n'.join(changes) + '\n',
                                                 encoding='utf-8')

    plot_results(results, output_path / 'compare-nonlinear-solvers.png')
    return results


def main(argv=None):
    """Command line entry point, see docs/consistent_initialization.md."""

    parser = argparse.ArgumentParser(
        prog='python -m src.consistent_initialization',
        description='Benchmark of the nonlinear solvers of the consistent '
                    'initialization of CADET-Core. Run from the repository '
                    'root.',
        )
    parser.add_argument('--cadet-path', default=None,
                        help='CADET-Core installation, the folder that holds '
                             'bin/cadet-cli. Default: the cadet-cli on PATH.')
    parser.add_argument('--output-path',
                        default=str(Path('output') / 'test_cadet-core'
                                    / 'consistent_init'),
                        help='Output folder (default: %(default)s).')
    parser.add_argument('--baseline', default=None,
                        help='results.json of a previous run to compare with.')
    parser.add_argument('--small-test', action='store_true',
                        help='Run the reduced set of cases.')
    parser.add_argument('--n-jobs', type=int, default=-1,
                        help='Parallel jobs, -1 uses every core.')
    parser.add_argument('--keep-h5-files', action='store_true',
                        help='Keep the simulation files for diagnosis.')
    arguments = parser.parse_args(argv)

    matplotlib.use('Agg')
    cadet_path = arguments.cadet_path or convergence.get_cadet_path()
    consistent_initialization_tests(
        n_jobs=arguments.n_jobs, small_test=arguments.small_test,
        output_path=arguments.output_path, cadet_path=cadet_path,
        baseline_path=arguments.baseline,
        )
    if not arguments.keep_h5_files:
        convergence.delete_h5_files(arguments.output_path)


if __name__ == '__main__':
    main()
