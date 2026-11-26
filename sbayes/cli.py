from __future__ import annotations

import argparse
import numpyro
import os
import warnings

from copy import deepcopy
from pathlib import Path

from sbayes.experiment_setup import Experiment
from sbayes.util import PathLike, update_recursive, default_experiment_name
from sbayes.load_data import Data
from sbayes.mcmc_setup import MCMCSetup
from typing import NamedTuple


class RunTask(NamedTuple):
    i_run: int
    n_clusters: int
    config: PathLike
    experiment_name: str
    custom_settings: dict | None
    resume: bool
    use_gpu: bool
    num_cpus: int


def positive_int(value: str) -> int:
    """Argparse type for an integer > 0."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def non_negative_int(value: str) -> int:
    """Argparse type for an integer >= 0."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer, got {value}")
    return number


def set_numpyro_platform(use_gpu: bool, num_cpus: int) -> None:
    """Set the NumPyro compute platform for the current process.

    Must be called before any JAX or NumPyro operation, since the platform
    cannot be changed once JAX has initialised. On GPU, JAX falls back to CPU
    if no GPU is available. On CPU, the host device count is set so NumPyro can
    run that many chains in parallel.

    Args:
        use_gpu: If True, run inference on a GPU (falling back to CPU if none
            is available). If False, run on CPU.
        num_cpus: Number of CPU devices to make available for parallel chains.
            Only applied when running on CPU.
    """
    if use_gpu:
        os.environ["JAX_PLATFORMS"] = "cuda,cpu"
        numpyro.set_platform("gpu")
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
        numpyro.set_platform("cpu")
        numpyro.set_host_device_count(num_cpus)

    enable_jax_compilation_cache()


def enable_jax_compilation_cache() -> None:
    """Persist compiled JAX programs on disk, so that later runs skip recompilation.

    Uses `~/.cache/sbayes/jax`, unless `JAX_COMPILATION_CACHE_DIR` is set. Programs
    that compile quickly are kept too: tracing the model compiles many of them, and
    together they take longer than the few large ones.
    """
    import jax

    if not os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        cache_dir = Path.home() / ".cache" / "sbayes" / "jax"
        jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def run_experiment(
        config: PathLike,
        experiment_name: str,
        custom_settings: dict | None = None,
        resume: bool = False,
        i_run: int = 0,
) -> None:
    """Set up and run a single sBayes analysis from a configuration file.

    Loads the experiment configuration and data, sets up the MCMC, and runs
    the sampler for one run. This is the core execution path called once per
    (run, cluster-count) combination.

    Args:
        config: Path to the YAML (or JSON) configuration file.
        experiment_name: Name used for logging and as the results directory name.
        custom_settings: Optional dict of config overrides applied on top of the
            configuration file (e.g. cluster count, number of runs).
        resume: If True, resume a previous run. Requires the experiment name,
            run ID and cluster count to match the previous run.
        i_run: Index of this run, distinguishing runs with the same cluster count
            and experiment name. Default is 0.
    """
    # Initialise the experiment

    with Experiment(config_file=config, experiment_name=experiment_name,
                    custom_settings=custom_settings, log=True, i_run=i_run,
                    append_log=resume) as experiment:
        data = Data.from_experiment(experiment)
        mcmc = MCMCSetup(data=data, experiment=experiment)
        mcmc.log_setup()
        mcmc.sample(run=i_run, resume=resume)

def runner(task: RunTask) -> None:
    """Execute a single analysis from a run task.

    Wraps `run_experiment` so it can be called with a single argument, e.g. as
    the target of a worker process. Sets the NumPyro compute platform
    in the worker process (which must happen before any JAX/NumPyro operation),
    forces the run to a single cluster count and a single run, then delegates
    to `run_experiment`.

    Args:
        task: The run configuration to execute, as produced by `main`.
    """
    # Platform must be set in the worker process, before any JAX/NumPyro operation
    set_numpyro_platform(task.use_gpu, task.num_cpus)

    # Override the config for this specific run: one cluster count, one run
    run_settings = deepcopy(task.custom_settings) if task.custom_settings else {}
    update_recursive(
        run_settings,
        new_cfg={
            "model": {"clusters": task.n_clusters},
            "mcmc": {"runs": 1},
        },
    )

    run_experiment(
        config=task.config,
        experiment_name=task.experiment_name,
        custom_settings=run_settings,
        resume=task.resume,
        i_run=task.i_run,
    )


def main(
        config: PathLike,
        experiment_name: str | None = None,
        custom_settings: dict | None = None,
        processes: int = 1,
        resume: bool = False,
        n_clusters: int | list[int] | None = None,
        i_run: int | None = None,
        use_gpu: bool = False,
        num_cpus: int = 1,
) -> None:
    """Fan out an sBayes analysis into individual runs and execute them.

    Reads the run count and cluster counts from the configuration file (unless
    overridden by arguments), builds one `RunTask` per (run, cluster-count)
    combination, and executes them either sequentially or in parallel.

    Args:
        config: Path to the YAML (or JSON) configuration file.
        experiment_name: Name for logging and the results directory. Defaults
            to a date/time stamp if not given.
        custom_settings: Optional config overrides applied on top of the file.
        processes: Number of parallel worker processes. 1 (default) runs the
            tasks sequentially.
        resume: If True, resume previous runs.
        n_clusters: Cluster count(s) to run. Overrides the config value if given;
            a single int is wrapped in a list. Defaults to the config value.
        i_run: Index of a single run to execute. If None, all runs in
            range(config.mcmc.runs) are executed.
        use_gpu: If True, run inference on a GPU.
        num_cpus: Number of CPU devices for parallel chains.
    """
    # Read run and cluster settings from the config (logging off — this is planning only)

    if experiment_name is None:
        if resume:
            raise ValueError(
                "Resuming requires the name of the experiment to resume (--name)."
            )
        experiment_name = default_experiment_name()

    experiment = Experiment(
        config_file=config,
        experiment_name=experiment_name,
        custom_settings=custom_settings,
        log=False,
        create_experiment_folder=False,
        copy_config=False
    )

    # Run IDs: a single run via argument, or range(runs) from the config
    n_runs = experiment.config.mcmc.runs
    if i_run is None:
        i_run_range = list(range(n_runs))
    else:
        i_run_range = [i_run]

    # Cluster counts: from arguments (overriding config) or from the config
    if n_clusters is None:
        n_clusters = experiment.config.model.clusters
    else:
        warnings.warn(
            f"The number of clusters was set as a command-line argument, so the "
            f"config file entry `clusters={experiment.config.model.clusters}` will be ignored."
        )
    if isinstance(n_clusters, int):
        n_clusters = [n_clusters]

    # One task per (run, cluster-count) combination
    tasks = [
        RunTask(
            i_run=i,
            n_clusters=k,
            config=config,
            experiment_name=experiment.experiment_name,
            custom_settings=custom_settings,
            resume=resume,
            use_gpu=use_gpu,
            num_cpus=num_cpus,
        )
        for i in i_run_range
        for k in n_clusters
    ]

    # Execute sequentially or in parallel
    if processes <= 1:
        for task in tasks:
            runner(task)
    else:
        run_in_parallel(tasks, processes)


def run_in_parallel(tasks: list[RunTask], processes: int) -> None:
    """Run the tasks in separate processes, at most `processes` at a time.

    Each task gets its own process, so a run that crashes or is killed (e.g. by the
    out-of-memory killer) does not take the other runs down or block the job. Failed
    runs are reported at the end.

    Args:
        tasks: the runs to execute
        processes: the maximum number of runs at the same time

    Raises:
        RuntimeError: if any of the runs failed.
    """
    import multiprocessing
    from multiprocessing.connection import wait

    pending = list(reversed(tasks))
    running: dict[int, tuple[multiprocessing.Process, RunTask]] = {}
    failed: list[tuple[RunTask, int]] = []

    while pending or running:
        while pending and len(running) < processes:
            task = pending.pop()
            process = multiprocessing.Process(target=runner, args=(task,))
            process.start()
            running[process.sentinel] = (process, task)

        for sentinel in wait(list(running)):
            process, task = running.pop(sentinel)
            process.join()
            if process.exitcode != 0:
                failed.append((task, process.exitcode))
                print(
                    f"Run {task.i_run} with K={task.n_clusters} failed "
                    f"(exit code {process.exitcode})."
                )

    if failed:
        lines = [
            f"  K={task.n_clusters}, run {task.i_run}: exit code {code}"
            + (" (killed, possibly out of memory)" if code < 0 else "")
            for task, code in failed
        ]
        raise RuntimeError(
            f"{len(failed)} of {len(tasks)} runs failed:\n" + "\n".join(lines)
            + "\nResume them with `--resume -K <K> -i <run>`."
        )


def cli() -> None:
    """Parse command-line arguments and launch an sBayes analysis."""
    parser = argparse.ArgumentParser(
        description="Bayesian inference of clusters in the presence of confounders."
    )

    # The only required (positional) argument is the path to the config file:
    parser.add_argument(
        "config",
        type=Path,
        help="The YAML (or JSON) configuration file.",
    )

    # Optional named arguments:
    parser.add_argument(
        "-n", "--name",
        nargs="?", type=str,
        help="Experiment name, used for logging and as the results directory name "
             "(default: the current date/time).",
    )
    parser.add_argument(
        "-t", "--threads",
        nargs="?", type=positive_int, default=1,
        help="Number of parallel runs. Default 1 (all runs executed sequentially).",
    )
    parser.add_argument(
        "-r", "--resume",
        action="store_true",
        help="Resume a previous run (requires experiment name, run ID and cluster "
             "count to match).",
    )
    parser.add_argument(
        "-g", "--gpu",
        action="store_true",
        help="Run NumPyro inference on a GPU.",
    )
    parser.add_argument(
        "-c", "--numCPUs",
        nargs="?", type=int, default=1,
        help="Number of CPUs to use for parallel NumPyro chains.",
    )
    parser.add_argument(
        "-K", "--numClusters",
        nargs="*", type=positive_int,
        help="[DEVELOPER OPTION] Number of clusters (overrides the config value). "
             "Multiple values result in multiple runs.",
    )
    parser.add_argument(
        "-i", "--runID",
        nargs="?", type=non_negative_int,
        help="[DEVELOPER OPTION] Index of this run, to distinguish runs with the "
             "same cluster count and experiment name.",
    )

    args = parser.parse_args()

    # Set the NumPyro platform before any JAX/NumPyro operation
    set_numpyro_platform(args.gpu, args.numCPUs)

    main(
        config=args.config,
        experiment_name=args.name,
        processes=args.threads,
        resume=args.resume,
        n_clusters=args.numClusters,
        i_run=args.runID,
        use_gpu=args.gpu,
        num_cpus=args.numCPUs,
    )


if __name__ == "__main__":
    cli()

