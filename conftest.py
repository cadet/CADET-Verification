def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected (true/false).")

def pytest_addoption(parser):
    parser.addoption("--small-test", type=str2bool, default=True)
    parser.addoption("--n-jobs", type=int, default=-1)
    parser.addoption("--delete-h5-files", type=str2bool, default=True)

    parser.addoption("--run-transport-tests", type=str2bool, default=True)
    parser.addoption("--run-binding-tests", type=str2bool, default=True)
    parser.addoption("--run-chromatography-tests", type=str2bool, default=True)
    parser.addoption("--run-chromatography-sensitivity-tests", type=str2bool, default=True)
    parser.addoption("--run-chromatography-system-tests", type=str2bool, default=True)
    parser.addoption("--run-geometry-performance-tests", type=str2bool, default=True)
    parser.addoption("--run-crystallization-tests", type=str2bool, default=True)
    parser.addoption("--run-mct-tests", type=str2bool, default=True)
    parser.addoption("--run-2dmodels-tests", type=str2bool, default=True)
    parser.addoption("--run-consistent-init-tests", type=str2bool, default=True)
    # results.json of a previous consistent initialization run to compare
    # against, see docs/consistent_initialization.md; empty compares nothing.
    parser.addoption("--consistent-init-baseline", type=str, default="")

    parser.addoption("--study", type=str, default="linear_solver_dg")
    parser.addoption("--benchmarks", type=str, default="all")
    parser.addoption("--series", type=str, default="")
    parser.addoption("--cadet-paths", type=str, default="")
    parser.addoption("--n-reruns", type=int, default=3)
    # Serial by default, unlike --n-jobs: simulations that share a machine do
    # not have comparable compute times.
    parser.addoption("--benchmark-n-jobs", type=int, default=1)

    parser.addoption("--commit-message", type=str, default="CADET model test run")
    parser.addoption("--rdm-debug-mode", type=str2bool, default=True)
    parser.addoption("--rdm-push", type=str2bool, default=False)
    parser.addoption("--branch-name", type=str, default="main")
