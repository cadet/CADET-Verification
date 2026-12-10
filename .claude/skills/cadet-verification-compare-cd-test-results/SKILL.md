---
name: cadet-verification-compare-cd-test-results
description: Compare two CADET-Verification test suite runs (output of scripts/verify_cadet-core.py) to decide whether a difference is a CADET-Core regression, an intended CADET-Verification change, or environment noise. Use in a CADET-Verification checkout whenever two output trees (convergence JSONs, single simulations, plots) must be judged against each other, or when asked "did this run change anything / is this a regression".
---

# Compare test suite results

Goal: decide whether a new run of the CADET-Verification suite differs from a baseline run in ways that indicate a **CADET-Core regression**, as opposed to an **intended change of CADET-Verification** (new/removed/modified tests) or **environment noise** (different machine, build type, date).

Never report "all good" from the summary counts alone — every non-OK finding must be explained as regression, intended change, or noise.

---

## Step 0 — Identify the two runs

Each run is a directory tree like `output/test_cadet-core/` (subfolders `transport/`, `chromatography/`, `crystallization/`, `mct/`, `2Dchromatography/`) containing `convergence_*.json`, single-simulation JSONs, `.h5` and `.png`.

- `A` = baseline (older), `B` = new run. Order matters: the report prints signed differences `B - A`.
- Baselines live in `output/run_history/<timestamp>_<branch>_<hash>/`; `output/log.tsv` lists commit message, branch and commit hash per run.
- If the baseline is ambiguous, ask the user which run to compare against before doing anything else.
- Record the CADET-Core commit of each run from any JSON's `meta.cadet_commit_last_run`, and the CADET-Verification commits of both runs. These two commit ranges are the only possible causes of any difference — use them in Step 2 and Step 3.
- **Then check what the verification repo changed between those two commits**, before looking at any number:
  `git diff --stat <A>..<B> -- data/ src/benchmark_models/`. A regenerated reference solution or a reworked setting means **absolute errors are not comparable between the runs and only EOC is** — say so up front, because it decides how every later finding is read.

---

## Step 1 — Run compareConvergenceData.py twice

`src/utility/compareConvergenceData.py` has no `__main__` guard and ends with a hardcoded usage example, so **do not execute or import the file directly** (it would run the example). Invoke it like this from the repo root:

```bash
python -I -c "
import pathlib, sys, types
src = pathlib.Path('src/utility/compareConvergenceData.py').read_text().split('#%% Usage Example')[0]
m = types.ModuleType('ccd'); sys.modules['ccd'] = m
exec(compile(src, 'ccd', 'exec'), m.__dict__)
sys.exit(m.compare_convergence_data(sys.argv[1:]))
" <dir_A> <dir_B> --output-dir <report_dir> --abs-tol <a> --rel-tol <r>
```

Write the reports **into a scratch directory, not into the project**: they are intermediate, and Step 6 assembles the one file that stays. Run two passes into **separate** output dirs (each pass overwrites `convergence_comparison_report.{md,json}`):

1. **Strict** (defaults `--abs-tol 1e-12 --rel-tol 1e-9`): shows everything that changed at all. Clean strict pass ⇒ bit-identical results ⇒ done, report that.
2. **Loose** (`--abs-tol 1e-8 --rel-tol 1e-1`): separates numerically meaningful changes from last-digit noise. Loose MAJOR/ERROR/MISSING findings are the ones that need an explanation.

Exit code is 0 only if no MAJOR, MISSING or ERROR finding exists. Triage from the **JSON** report (`files[].highest_severity`, `.methods[].solutions[].comparisons[]`, `missing_files`, `summary`) — the Markdown report is for the user and is far too long to read in full. Severities: `OK`, `MINOR` (within `minor_multiplier` × tolerance), `MAJOR`, `MISSING` (file/method/key absent on one side), `ERROR` (parse/schema/type problem, most often a list-length mismatch).

Severities are triage, never a verdict: at `--rel-tol 1e-1 --minor-multiplier 10` the `MINOR` class spans deviations up to 100 %.

The report also carries three aggregate sections, in Markdown and under the JSON keys `method_inventory`, `eoc_findings` and `sim_time_analysis`. Read them before the per-file findings — they are what Steps 2 to 4 start from.

---

## Step 2 — Structural differences first (usually not regressions)

Check the **method inventory**, `missing_files.only_in_a`, `missing_files.only_in_b`, `structural_differences` and every `ERROR` entry before looking at numbers.

**Make sure the method labels mean the same thing in both runs.** The inventory shows a rename as one name losing files while another gains them — in the per-file results the same rename appears only as a method missing on both sides. A label can also silently invert when CADET-Core renames a flag to its opposite (`POLYNOMIAL_INTEGRATION_TYPE` → `USE_COLLOCATION_DG`): then both runs use the same name for different schemes, which no comparison can detect. If an inventory entry moved, confirm in the verification repo what the label is derived from before comparing those numbers.

| Finding | Usual meaning | Action |
|---|---|---|
| Files only in B | New test added to CADET-Verification | Confirm in the verification repo git log between the two runs; report as *new*, not as a problem |
| Files only in A | Test removed, renamed, or **not executed** in B | Check git log; if neither rename nor removal is found, flag it — a silently skipped test is a real finding |
| Missing method (e.g. `DG_P2parP2` only in one) | Discretization added/dropped in the test setup | Same check as above |
| `ERROR: Length mismatch for numeric list` | Refinement levels changed (e.g. `--small-test` on one side, or extra refinement level added) | Verify `$N_e^z$`/`$N_e^p$`/`$N_e^x$` on both sides; if the shared levels agree, it is a setup change, not a regression. **A `--small-test` run must never be compared to a full run** — say so and stop |
| Missing key (`Min. value`, `DoF`, …) | New metric added to the suite | Report as *new information* |

Only after each structural difference has a cause should numeric findings be judged.

---

## Step 3 — Numeric findings (errors and EOC)

Compared keys: exact `$N_e^z$`, `$N_e^p$`, `$N_e^r$`, `$N_e^x$`; numeric `Max./L^1/L^2 error` and the corresponding `EOC`.

Start from the **convergence screen** (`eoc_findings`): the norms that lost order of convergence *and* became less accurate, with saturated levels already excluded. It is advisory and does not move the exit code, but every entry needs an explanation.

Beyond that, a numeric difference is a **regression candidate** only when the discretization keys are OK (identical refinement) and the loose pass still reports MAJOR. Then:

- **Judge the EOC against theory, not only against the baseline**: DG should approach ≈ `p+1` (and ≈ `2p+1` for the achievable error reduction in some setups), FV/WENO its nominal order. An EOC that *dropped below the expected order* in B is a regression; an EOC that changed within the pre-asymptotic coarse levels while the finest levels keep the expected order is usually harmless.
- **Errors changed, EOC preserved** ⇒ a shifted but still converging method: typically a changed solver tolerance, reference solution, or default setting. Attribute it to a specific CADET-Core commit or flag it as unexplained.
- **Errors identical, EOC different** ⇒ almost always a changed number of refinement levels — re-check Step 2.
- `Min. value` becoming noticeably more negative ⇒ new oscillations/positivity problem, worth flagging even though it is not scored.
- Single-simulation JSONs (e.g. `crystallization/CSTR_PBM_growth.json`) have the same schema with one method/one solution — same rules apply.

Group findings by model family (transport / chromatography / binding / sensitivity / systems / crystallization / MCT / 2D). A regression confined to one family points at a specific CADET-Core change; one spread over all families points at a shared core component or the build.

---

## Step 4 — Compute times (`Sim. time`)

`Sim. time` is **excluded from severity**. The `sim_time_analysis` section gives the ratios `B/A` over the whole run: median, p10/p90, and the files whose own median deviates from the run median by more than 2×, already normalized. Runs are often months apart and on different machines, so single entries say nothing — judge the distribution:

- A roughly **uniform** shift (median clearly ≠ 1, few outliers) = different machine, build type (Release vs. Debug/RelWithDebInfo), compiler/BLAS, or parallel load ⇒ not a regression. State it as such and give the median factor.
- The **outliers** are the candidates: an isolated slowdown in one model family while everything else follows the median. A speed-up outlier usually belongs to a fix found in Step 3 — match it to one.
- Also check that both runs used comparable `n_jobs`, `--small-test` and build type before drawing any conclusion.
- Before reporting a timing regression, confirm it by re-running only the suspicious cases on **one machine against both CADET-Core builds**. Without that, report it as "suspected, unconfirmed".

---

## Step 5 — Plots and simulation profiles

The convergence JSONs do not cover everything the suite produces.

- Diff the file lists of `.png` (and `.h5`, if kept — runs with `--delete-h5-files` have none) between the two trees. New/removed plots are CADET-Verification development; match them to the git log as in Step 2.
- For each case flagged in Steps 2–4, and for cases that have plots but no convergence JSON, read the corresponding `.png` from both runs and compare the concentration profiles visually (peak position, peak height, baseline, oscillations).
- If `.h5` files exist on both sides, compare outlets numerically instead of visually using `src/utility/convergence.py` (`get_outlet`, `get_solution`, `calculate_max_error`); this is the only way to catch profile changes in single simulations without an EOC table.

---

## Step 6 — Report

Deliver **exactly one Markdown file**, named after the two runs (e.g. `comparison_v6a4_vs_v6a5.md`), in the project directory. It holds the judgement first and the generated detail after, so that nothing else has to be opened or kept:

1. **Verdict line**: no regression / suspected regression / confirmed regression, with the two CADET-Core commits compared, and whether absolute errors are comparable at all (Step 0).
2. **Table** of findings grouped by model family, each classified as `regression`, `intended change (CADET-Verification)`, `environment/noise`, `new`, `removed`, or `unexplained`, with the file/method/key and the deciding number.
3. **Compute times**: median ratio B/A and the outliers only.
4. **Open points for the user**: everything unexplained, plus anything needing their decision (ambiguous baseline, unexplained removal, suspected timing regression awaiting a same-machine re-run).
5. **The generated report appended in full**, under one `## Generated comparison report` heading, with every heading of the generated Markdown demoted by one level so it nests. Take it from the loose pass in the scratch directory.

Keep the JSON report next to it for machine-readable detail, and leave no second Markdown file behind — in particular never write the verdict into `convergence_comparison_report.md`, which the script overwrites on the next run.

Ask the user rather than guessing when: the baseline run is ambiguous, a test disappeared without a matching commit, or the runs are not comparable at all (`--small-test` vs. full run, different test selection flags).
