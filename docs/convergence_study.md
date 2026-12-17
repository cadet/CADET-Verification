# Adding a convergence study to CADET-Verification

## Defining a model

The benchmark model must be defined under `src/benchmark_models/setting_<name>.py` and provides

- `get_model()`, which defines the physical model without any discretization, and
- `build(discretization)`, which builds the complete configuration for a given discretization.

Most settings get `build` for free from `src/benchmark/model.py`, which merges the discretization into the configuration. A model whose *structure* follows the refinement but needs specialized set-up (e.g. a nodal initial condition, grid faces, a connections matrix that follows the radial discretization) implements `build` itself and reads the resolution back out of the discretization it is handed.

## The utility code under `src/benchmark`

| module | holds |
|---|---|
| `definition.py` | the `Benchmark` dataclass: model, baseline, refinement, levels, reference, transport model |
| `discretization.py` | the discretization tree, its path language and the refinement combinators |
| `model.py` | `build(model, discretization)` — a configuration from a model and a discretization |
| `naming.py` | simulation file names, derived from the discretization that was run |
| `registry.py` | `register` / `get` / `names` / `select` — benchmarks by name |
| `runner.py` | resolves the levels, runs them, writes the convergence json |
| `study.py` | performance studies: a selection of benchmarks plus the series compared on them |
| `settings/` | the benchmark definitions, one module per setting |

### Defining a new benchmark

Add a module under `src/benchmark/settings/`, import it in that package's `__init__.py`, and register one `Benchmark` per numerical method:

```python
REFINE_BULK = dyadic('model/unit_001/discretization/NELEM')

register(Benchmark(
    name='LRM_dynLin_1comp_benchmark1_DG',
    setting_name='LRM_dynLin_1comp_benchmark1',
    model=setting,
    baseline=baseline_dg(n_elem=1),
    refine=REFINE_BULK,
    n_levels=8,
    reference='CASEMA_reference/LRM_dynLin_1comp_benchmark1.h5',
    transport_model='LRM',
    n_comp=1,
))
```

- The baseline states every discretization value the benchmark runs on, as a nested dict rooted at the configuration's input group. Nothing is left to a default, so a benchmark does not change meaning when a simulator default moves.
- The refinement is a function of the baseline and the level. The combinators dyadic, sequence, combine and override cover the usual cases; paths are slash separated and may use wildcards (particle_type_*).
- setting_name is the physical model: benchmarks sharing it write into one convergence json, each method as its own group, which is what lets them be plotted against one another.
- reference is a path, resolved on demand, rather than a loaded solution.

Registering makes a benchmark addressable by name. It does not put it into a run — see *Adding a benchmark to a run* below.

### Reduced runs

Every run takes a `small_test` flag, and it is what the CI runs, so a new benchmark has to say what it does when the flag is set. There are two mechanisms.

**Fewer levels.** The levels come off the fine end, where the cost sits.

| field | meaning |
|---|---|
| `n_levels` | levels of a full verification run |
| `n_levels_small` | levels of a reduced run, 3 by default; must not exceed `n_levels` |
| `n_levels_full` | levels of the study the benchmark is taken from, where a verification run cannot afford all of them; reached with `full_refinement`, not by default |
| `extra_level_without_reference` | run one level more when no reference is available, since the finest level then becomes the reference and leaves the convergence table |

Every count needs at least two levels, or three where the benchmark has no reference and takes its own finest level as one. Stating `n_levels` is enough for most benchmarks; state `n_levels_small` when three levels are too few to show the order, or too many to afford.

**A cheaper benchmark.** Where a reduced run should not simply be a shorter sweep, the selection function swaps the benchmark itself. `col1d_binding.registered_names(method, small_test=...)` runs the two particle type setting instead of the four particle type one:

```python
def registered_names(method, small_test=False):

    names = list(FV_BENCHMARKS if method == 'FV' else DG_BENCHMARKS)

    if small_test:
        names[3] = names[3].replace('_4parType', '_2parType')

    return names
```

Both are registered benchmarks of the same setting, so either way the run writes into one convergence json.

### Adding a benchmark to a verification run

The verification run is a list of benchmark names per topic, in the entry point of that topic under `src/` — `src/chromatography.py`, `src/transport_convDisp.py`, `src/chrom_systems.py` and so on. A benchmark runs in the CD pipeline once it is named there:

```python
axial = (col1d_lin_1comp.registered_names('FV')
         + col1d_binding.registered_names('FV', small_test=small_test)
         + col1d_lin_1comp.registered_names('DG')
         + col1d_binding.registered_names('DG', small_test=small_test))
```

This step is deliberate, and separate from registering: a benchmark can be defined, listed and dispatched by name long before it is cheap or stable enough to run on every pull request.

### Testing a new settings module

Each module under `src/benchmark/settings/` has a test module beside it, `test/test_benchmark_settings_<name>.py`, which pins what the definitions resolve to — file names, level counts, the discretization values of the baseline — without needing a CADET installation. A new settings module brings one. There is no test that sweeps the whole registry, so an untested module is only checked for importing cleanly.

## Performance studies

`src/benchmark/study.py` adds the second half needed for a performance study. A performance study is a selection of registered benchmarks plus the named *compared series* to measure them in, for instance each linear solver of a model.

```python
register(Study(
    name='linear_solver_dg',
    select=lambda small_test=False: col1d_lin_1comp.registered_names('DG'),
    variants={'eigenLU':   override({SOLVER: 'SparseLU'}, create=True),
              'blockElim': override({SOLVER: 'Band'},     create=True)},
))
```

`scripts/benchmark.py` and `.github/workflows/benchmark.yml` run any study by name, so a second performance study is a module, not a new script and not a workflow change.

`select` takes the same `small_test` flag, so a study reduces the way the verification does.

A series writes its choice with `create=True` even where the baseline leaves it to the simulator's default, so that it keeps measuring the same thing if that default ever moves. A series that varies something outside the discretization — the binding mode of a setting, say, which lives in the model and so is not in the baseline — writes it with `create_groups=True` instead, which brings the groups it is written into along. Prefer `create`: a missing group is otherwise an error, which is what keeps a mistyped unit from quietly running a benchmark that measures something else.

A series that has to *read* what the model declares, rather than only write it, is stated on the built configuration with `on_configuration`, which the runner applies once the model has been built instead of in the resolved discretization. That is what a sweep over a rate constant needs: `scale` multiplies the value a setting declares, so an association and a dissociation rate scaled together leave their ratio, and so the isotherm, alone — no study has to restate the constants of the settings it runs over. `chain` composes the steps of one such series, and is on the configuration as soon as one of its steps is.

Such a study also has to say what it is compared against. The default, `use_reference=True`, measures every series against the reference solution the benchmark names, which is what makes series comparable when they are one model discretized differently. A series that changes the model itself cannot use it: against a solution of the other model it would report the difference between the two models rather than its own discretization error. It sets `use_reference=False`, upon which the reference is made by the run itself.

Where a reference has to be made — a benchmark that names none, or a study whose series the one it names does not solve — **one** series makes it and all of them are measured against it. That series runs one level beyond the ones it reports and takes that level as the reference, so it is finer than every level any series reports and the series of a benchmark stay comparable to each other rather than each to a reference of its own. `reference_series` names it and then leads every run of the study; left unset the first series of the run makes it, which is what a study whose series are one model discretized differently wants, since all of them converge to the same solution.

A series may also state a reference of its own, in `references`. A study whose series vary the model is a study of several models, and a stored solution solves one of them — and *which* series it solves is a question of the setting, not of the study: in `binding_kinetics` the CASEMA solution of a linear setting is its dynamic series at the declared rates, while the stored Langmuir solution is its rapid equilibrium series. A reference is therefore stated as `True`, taking the one the benchmark names, as a path under `data/`, or as a callable of the benchmark and that directory, which returns `None` where the setting hands its reference to another series. Stating none, which is the default, has the reference computed from the run itself.

Mind what that mixes. A series measured against an exact solution of its own model reports its discretization error; one measured against another series' finest level reports its distance to that model. Both are useful and they are not the same quantity, so a figure should be one or the other.

A study whose series are models of one another names the `reference_series` its figure is about. Its own curve is then its discretization error and every other curve is a distance to the model that series solves, which stops falling once the two solve the same problem — which is what tells you whether comparing their compute times means anything.

The two binding studies are one question asked in two steps. `binding_kinetics` sweeps the rates a case study might declare and reports, per setting, the rate at which the dynamic and the rapid equilibrium model start solving the same problem. `rapid_equilibrium` then measures at that rate, which is the only regime in which the compute times of the two compare: the two treatments of one problem, over one benchmark per column model and the three isotherms spread across them. How fast that is belongs to the isotherm rather than to the column, so each is scaled to a common effective desorption rate instead of all of them by one factor — and steric mass action is not scaled at all, since its desorption carries the salt concentration to the characteristic charge and already sits there. That the two series then agree is the study's premise rather than something its definition can guarantee, so it is measured: at the time of writing they agree to between 1e-13 and 1e-7 relative, far under the discretization error at every level.

A setting is dropped from a study when the study cannot be read on it, and why is worth writing down where it is dropped: `binding_kinetics.EXCLUDED` holds a benchmark whose outlet is a plateau every series resolves exactly, and one whose time integration tolerance is above the distances the study reports. A figure that cannot answer the question is worse than a missing one, because it looks like an answer.

A study is never run by the CI. `benchmark.yml` is dispatch only and a study costs hours; registering one makes it dispatchable and nothing more.

## Running it locally

**A verification topic**, without pytest and without CADET-RDM: `scripts/test_debug.py`. Set `small_test`, the `run_*_tests` flags and `cadet_path` at the top of the file and run it. This is the usual way to work on a new benchmark.

**The whole verification**, the way the CI runs it:

```bash
pytest -s scripts/verify_cadet-core.py --small-test=true
```

**A performance study** — `test_debug.py` does not cover these:

```bash
pytest scripts/benchmark.py --study=linear_solver_dg --benchmarks=all --series= \
       --small-test=true --cadet-paths=
```

`--benchmarks` and `--series` take comma separated names, empty or `all` for everything. `--cadet-paths` takes `label=path` entries; left empty it measures the installation on the `PATH`. For numbers worth reporting, add `--small-test=false --delete-h5-files=false --n-reruns=3` and leave `--benchmark-n-jobs` at its default of 1, since simulations that share a machine have no comparable compute time.

## What the continuous integration runs

`.github/workflows/ci.yml` runs on every pull request, in the `cadet-suite` container:

```bash
pytest test/
pytest -s scripts/verify_cadet-core.py --branch-name=<branch>
```

It passes no `--small-test`, so the default from `conftest.py` applies and the verification runs reduced. Keep it that way: this runs on every push to a pull request.

So a contribution is checked at two levels. `pytest test/` imports `src.benchmark.settings`, which registers every benchmark and study, so a malformed definition or a duplicate name fails the CI whether or not anything runs it. Whether the refinement actually addresses the baseline is only found out when the levels are resolved, which is what the settings test module does — another reason to write one. The second command simulates, but only the benchmarks named in a topic's entry point, at their `small_test` level count.