"""The full experiment: run the models on every Group 1 dataset and upsert the rows into results.csv.

Two blocks:
  A. noise robustness + interpolation vs extrapolation: every dataset x noise (0, 1, 5, 10%), full training split
  B. sample efficiency (how much data is needed): every dataset at 5% noise, small training subsets (n = 25, 50, 100)
Both blocks use seeds 0-4 (the model's randomness; for n below the full split the seed also picks the subset). Five seeds give a mean and a spread.

Run: python -m experiments.run_grid --quick        (one seed, block A only: 28 runs)
     python -m experiments.run_grid --laws all     (the whole grid; add --plugin models.gp_plugin --models GP for GP)
"""

import argparse  # CLI argument
import time  # timing

from evaluation.data_io import NOISE_LEVELS, display_path, law_names  # Group 1's dataset names and noise levels
from models.base import MODELS, load_plugins  # registry and plug-in loading
from models.baselines import add_common_arguments, run_dataset  # the one-dataset runner (same for every model)

DEFAULT_N = [25, 50, 100]  # block B training sizes (the full split is already in block A)
DEFAULT_N_NOISE = 0.05  # block B noise level
DEFAULT_SEEDS = [0, 1, 2, 3, 4]  # five seeds, to get mean ± std


def _clock(seconds: float) -> str:
    """Seconds as m:ss (for the progress line)."""
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"  # e.g. 3:07


def build_jobs(laws, noises, sizes, n_noise, seeds) -> list:
    """List of runs: block A (every noise, full training split) + block B (every small n at n_noise)."""
    jobs = [(law, noise, None, seed) for law in laws for noise in noises for seed in seeds]  # block A; n = None means the whole training split
    jobs += [(law, n_noise, n, seed) for law in laws for n in sizes for seed in seeds]  # block B
    return jobs  # list of (law, noise, n, seed)


def main(argv=None) -> dict:
    """Run every model on every dataset of the grid; print progress and the total time."""
    parser = argparse.ArgumentParser(description="Run the baseline experiment grid on Group 1's datasets.")  # CLI parser
    parser.add_argument("--laws", nargs="+", default=["all"], help="dataset names, or 'all'")  # which datasets
    parser.add_argument("--noise", nargs="+", type=float, default=list(NOISE_LEVELS),
                        help="noise levels for block A (default: 0 0.01 0.05 0.10)")  # block A noise levels
    parser.add_argument("--n", nargs="*", type=int, default=DEFAULT_N,
                        help="small training sizes for block B (default: 25 50 100; give no value to skip block B)")  # block B sizes
    parser.add_argument("--n-noise", type=float, default=DEFAULT_N_NOISE, help="noise level of block B")  # block B noise
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS, help="seeds")
    parser.add_argument("--quick", action="store_true", help="seed 0 only and no block B")  # small, fast grid
    add_common_arguments(parser)  # --models, --metric-target, --results, --data-dir, --plugin
    args = parser.parse_args(argv)
    load_plugins(args.plugin)  # registers plug-ins such as GP, if given
    available = law_names(args.data_dir)  # every dataset in ground_truth.json
    laws = available if "all" in args.laws else args.laws  # "all" means every dataset
    unknown = [law for law in laws if law not in available]  # misspelt dataset names
    if unknown:  # stop early on an unknown name
        parser.error(f"unknown law(s) {unknown}; choose from {available} or 'all'")  # argparse prints the error and stops
    seeds, sizes = ([0], []) if args.quick else (args.seeds, args.n)  # --quick: one seed, no block B
    model_names = args.models or list(MODELS)  # default: every registered model
    jobs = build_jobs(laws, args.noise, sizes, args.n_noise, seeds)  # the full list of runs
    print(f"grid: {len(laws)} datasets; block A: {len(args.noise)} noise levels x full train; "
          f"block B: n = {sizes or 'none'} at noise {args.n_noise:g}; seeds {seeds}; "
          f"{len(jobs)} runs; models: {', '.join(model_names)}")  # announce the size of the job first
    start = time.perf_counter()
    total_rows, results_path = 0, None
    width = len(str(len(jobs)))  # width of the progress counter
    for index, (law, noise, n, seed) in enumerate(jobs, start=1):  # one run = one dataset at one (noise, n, seed)
        run = run_dataset(law, noise, n, seed, model_names=model_names, metric_target=args.metric_target,
                          data_dir=args.data_dir, results_path=args.results)  # fit + metric + upsert
        total_rows += len(run.rows)
        results_path = run.results_path
        times = " ".join(f"{name} {seconds:.1f}s" for name, seconds in run.seconds.items())  # fit time of each model
        print(f"[{index:>{width}}/{len(jobs)}] {law:<21} noise={noise:<4g} n={run.n:<4} seed={seed} | "
              f"{times} | elapsed {_clock(time.perf_counter() - start)}", flush=True)  # progress line
    total = time.perf_counter() - start  # total seconds
    print(f"results:  {total_rows} rows upserted into {display_path(results_path)}")  # where the rows went
    print(f"total time: {total:.1f} s ({total / 60:.1f} min) for {len(jobs)} runs x {len(model_names)} models")  # total time
    return {"runs": len(jobs), "rows": total_rows, "seconds": total, "results": results_path}  # returned for the tests


if __name__ == "__main__":  # only when run as a script, not when imported
    main()
