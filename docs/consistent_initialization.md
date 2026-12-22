# Consistent initialization benchmark

Before the time integration can start, CADET-Core has to bring the configured
initial state into agreement with the algebraic equations of a model, for
instance quasi-stationary binding or rapid-equilibrium reactions. This
*consistent initialization* solves a nonlinear equation system with one of the
nonlinear solvers configured under
`/input/model/unit_XXX/discretization/consistency_solver`.

This benchmark measures which solver configuration manages that on a set of
deliberately hard cases. **Run it whenever the consistent initialization or the
nonlinear solvers of CADET-Core change**, and compare the result against the
previous run. The code is in `src/consistent_initialization.py`.

## What is measured

**Cases.** 17 column simulations whose configured initial state does not
satisfy their algebraic equations:

| Group | Cases | What makes them hard |
|---|---|---|
| Reaction equilibria | 5: single protonation reactions with equilibrium constants from 1 down to 2.4e-8, and a pH buffer of 19 species in 10 reactions | small equilibrium constants put the solution far from the initial state and span many orders of magnitude |
| Binding equilibria (SMA) | 12: preloaded columns with a quasi-stationary steric mass action isotherm, three sets of characteristic charges, four initial salt concentrations | low salt and fractional characteristic charges |

The reaction cases have an analytic solution. Every case also runs a control
simulation that does not depend on the solver, which shows that a failure belongs
to the initialization and not to the rest of the setting.

**Solver configurations.**

| Row in the figure | `consistency_solver` |
|---|---|
| CADET-Core default | nothing set, whatever CADET-Core uses by default |
| ATRN_RES → LEVMAR → PTC (τ₀ = 1e4) | `COMPOSITE` with `SUBSOLVERS = [ATRN_RES, LEVMAR, PTC]`, `INIT_PSEUDOTIMESTEP = 1e4` |
| ATRN_RES, ATRN_ERR, LEVMAR, PTC | the single solver with its default parameters |

**Tolerances.** Every run is done twice, with `ALGTOL = 1e-10` and
`ALGTOL = 1e-14`. The stopping criterion of the solvers is an absolute residual
norm: 1e-10 is a common setting but too coarse for equations whose terms are
small, 1e-14 is the smallest decade safely above the rounding floor of the cases.
A case that is solved at 1e-14 but not at 1e-10 fails because of the tolerance,
not because of the solver.

**Outcome of a run.** A run counts as **solved** when CADET-Core completes the
simulation *and* its initial state solves the algebraic equations to a relative
accuracy of 1e-6, measured against the analytic equilibrium (reactions) or as the
residual of the equilibrium equations (binding). Every other run gets the first
of these outcomes that applies:

| Outcome | Meaning |
|---|---|
| Simulation completes, but initial state is wrong | the solver returned a point that is not a solution and nothing noticed; the most harmful outcome, a user gets a result without a warning |
| Solver reports failure | the nonlinear solver says it did not converge |
| Residual became NaN | an iterate left the physical range, e.g. a negative concentration under a fractional power |
| Solver reports success, initial state inaccurate | the time integration fails, and the initial state misses the solution |
| Unusable initial state, time integration fails at once | the time integration cannot even take a micro step; CADET-Core does not say whether the solver gave up or reported a wrong success |
| Accurate initial state, time integration fails later | the initialization did its job, the time integration failed anyway |

The initial state of a failed run is recovered by repeating the run up to
t = 1e-25, which writes the state at t = 0 as soon as the time integration
survives a micro step.

## Output

Written to `output/test_cadet-core/consistent_init/`:

| File | Content |
|---|---|
| `compare-nonlinear-solvers.png` | the overview: per configuration and tolerance, how many cases of each group are solved, and what happened to the others |
| `summary.txt` | the same counts as a table, every failed run with its outcome and the CADET-Core error message, the control simulations, and the outcome of every run |
| `results.json` | all results, including the CADET-Core version; the input of a later comparison |
| `changes.txt` | only when a baseline is given: which runs are newly solved, newly failing, or fail differently |

The figure answers *how many*; `summary.txt` and `changes.txt` answer *which*.

## Running it

The benchmark needs a CADET-Core build with the unit interface of December 2026
or later (`UNIT_TYPE = COLUMN`).

### On its own, while working on CADET-Core

From the repository root:

```
python -m src.consistent_initialization --cadet-path <CADET-Core install> --baseline <previous results.json>
```

| Option | Default | Meaning |
|---|---|---|
| `--cadet-path` | the `cadet-cli` on `PATH` | CADET-Core installation, the folder that holds `bin/cadet-cli` |
| `--output-path` | `output/test_cadet-core/consistent_init` | output folder |
| `--baseline` | none | `results.json` of a previous run to compare with |
| `--small-test` | off | the reduced set of 7 cases |
| `--n-jobs` | -1 | parallel jobs, -1 uses every core |
| `--keep-h5-files` | off | keep the simulation files, e.g. to rerun a failed case with a debug build |

The full benchmark is about 200 simulations and takes well under a minute on a
desktop machine.

A typical workflow: run the benchmark once on the CADET-Core build before your
change, copy its `results.json` somewhere else (the next run overwrites the
output folder), then run it on your build with `--baseline` pointing at the
copy.

### As part of the verification suite

`scripts/verify_cadet-core.py` runs the benchmark like every other test group,
controlled by two options (see `conftest.py`):

| Option | Default | Meaning |
|---|---|---|
| `--run-consistent-init-tests` | `true` | run the benchmark |
| `--consistent-init-baseline` | empty | `results.json` of a previous run to compare with |

The CI of this repository runs it with `--small-test=true` on every pull request.
Release and on-demand runs with `--small-test=false` publish `results.json`
together with the figure to
[CADET-Verification-Output](https://github.com/cadet/CADET-Verification-Output),
under `test_cadet-core/consistent_init/`; that file is the baseline for the next
comparison.

To run only this group locally, switch the others off:

```
pytest scripts/verify_cadet-core.py --small-test=false --run-transport-tests=false --run-binding-tests=false --run-chromatography-tests=false --run-chromatography-sensitivity-tests=false --run-chromatography-system-tests=false --run-geometry-performance-tests=false --run-crystallization-tests=false --run-mct-tests=false --run-2dmodels-tests=false --consistent-init-baseline=<previous results.json>
```

## Reading a comparison

With a baseline, the figure shows next to each total how many runs are newly
solved (`+`) and newly failing (`−`) for that configuration and tolerance, and
`changes.txt` lists them by case. Only runs present in both results are
compared, so adding a case or a configuration does not show up as a change.

A change of the consistent initialization should not make any run of the
CADET-Core default newly fail. Newly failing runs of other configurations are
worth a look as well, since they are what a user gets who configured that
solver.

## Extending it

- A solver configuration is one more entry of `CONFIGURATIONS` in
  `src/consistent_initialization.py`.
- A case needs a settings module in `src/benchmark_models` and a builder like
  `_rapid_equilibrium_cases()` or `_binding_cases()`; the module docstring
  describes the dictionary a case consists of.

## Limitations

- One initial state per case: the benchmark reports which cases a configuration
  solves, not a convergence rate over initial guesses.
- Some CADET-Core versions do not report a failed nonlinear solve of the binding
  models. There, such failures appear as *unusable initial state* instead of
  *solver reports failure*.
