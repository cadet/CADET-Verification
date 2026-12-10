# -*- coding: utf-8 -*-
"""Publish benchmark results that were measured elsewhere.

A performance benchmark runs one job per benchmark case, each on its own
runner, and every job uploads what it produced as an artifact. This commits
those artifacts to the output repository as one result of the whole study,
rather than one result per case.

Every given directory is taken to hold what a job wrote under the study, so
its content is copied into the study directory of the output path. That is
what the workflow downloads, and also what an artifact downloaded by hand
unpacks to:

    python scripts/publish_benchmark.py --study linear_solver_fv \
        --branch-name main --artifacts ~/Downloads/benchmark-linear_solver_fv-*

The call must be made in a working copy that CADET-RDM has linked to the
output repository, which is what rdm clone leaves behind.
"""

import argparse
import shutil
from pathlib import Path

from cadetrdm import ProjectRepo


def copy_into(sources, destination):
    """Everything the given directories hold, under one destination."""

    destination.mkdir(parents=True, exist_ok=True)

    for source in sources:
        if not source.is_dir():
            raise SystemExit("Not a directory: " + str(source))

        for entry in source.iterdir():
            target = destination / entry.name

            if entry.is_dir():
                shutil.copytree(entry, target, dirs_exist_ok=True)
            else:
                shutil.copy2(entry, target)


def parse_args(argv=None):
    """The command line of the publication."""

    parser = argparse.ArgumentParser(
        description="Commit benchmark results to the output repository")

    parser.add_argument(
        "--artifacts", nargs="+", type=Path, required=True,
        help="directories holding what the benchmark jobs produced")
    parser.add_argument(
        "--study", required=True,
        help="the study the results belong to, naming their directory")
    parser.add_argument(
        "--branch-name", required=True,
        help="the CADET-Verification branch the results are tracked on")
    parser.add_argument(
        "--commit-message", default=None,
        help="the message of the results commit")
    parser.add_argument(
        "--push", action="store_true",
        help="push the output repository once the results are committed")

    return parser.parse_args(argv)


def main(argv=None):
    """Commits the given directories as one result of a study."""

    args = parse_args(argv)

    message = args.commit_message or "Performance benchmark, " + args.study

    project_repo = ProjectRepo(branch=args.branch_name)

    with project_repo.track_results(results_commit_message=message, debug=False):
        copy_into(args.artifacts, project_repo.output_path / args.study)

    if args.push:
        project_repo.push()


if __name__ == "__main__":
    main()
