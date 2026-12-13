import statistics
import time

import baux
import click
import numpy as np
import pandas as pd
from baux.config import CandidateSampler, turbo_zero


def _asktime(d, num_candidates, sampler, key):
    bounds = np.tile(np.array([[0.0, 1.0]]), (d, 1))
    state = baux.init(
        bounds,
        config=turbo_zero(
            num_init=1,
            num_candidates=num_candidates,
            sampler=sampler,
        ),
        key=key,
    )
    state, batch0 = baux.ask(state, num_arms=1)
    state, _ = baux.tell(state, batch0.points, np.zeros((1, 1)))
    t0 = time.perf_counter()
    _, batch1 = baux.ask(state, num_arms=1)
    _ = float(np.sum(batch1.points))
    return time.perf_counter() - t0


def _replicate(d, n, num_candidates, rep):
    k_data, k_sobol, k_unif = baux.split(baux.key(rep), 3)
    rng = np.random.default_rng(k_data.seed())
    train_x = rng.random((n, d))
    train_y = rng.random((n, 1))
    cand_x = rng.random((num_candidates, d))
    t0 = time.perf_counter()
    model = baux.enn_init(train_x, train_y, scale_x=True)
    enn_init = time.perf_counter() - t0

    t0 = time.perf_counter()
    model.posterior_neighbors(cand_x, search_k=10, exclude_nearest=False)
    enn_search = time.perf_counter() - t0
    return {
        "ENN_Init (s)": enn_init,
        "ENN native search (s)": enn_search,
        "Sobol optimizer ask (s)": _asktime(
            d, num_candidates, CandidateSampler.SOBOL, k_sobol
        ),
        "Uniform optimizer ask (s)": _asktime(
            d, num_candidates, CandidateSampler.UNIFORM, k_unif
        ),
    }


def d_scaling(ds, n, num_candidates, reps):
    print(
        f"Benchmarking scaling with D (N={n}, num_candidates={num_candidates}, "
        f"reps={reps}; median over reps)\n"
    )

    results = []

    for d in ds:
        print(f"Running D={d}...")
        runs = [_replicate(d, n, num_candidates, rep) for rep in range(reps)]
        row = {"D": d}
        for col in runs[0]:
            row[col] = statistics.median(r[col] for r in runs)
        results.append(row)

    df = pd.DataFrame(results)
    print("\n" + df.to_string(index=False))

    print("\nEmpirical scaling (log-log slope vs D):")
    for col in df.columns[1:]:
        y = np.log(df[col].values[-2:])
        x = np.log(df["D"].values[-2:])
        slope = (y[1] - y[0]) / (x[1] - x[0])
        print(f"  {col:20}: {slope:.2f}")


@click.command()
@click.option("--dims", default="100,1000,5000,10000", show_default=True)
@click.option("--points", type=int, default=1000, show_default=True)
@click.option("--candidates", type=int, default=5000, show_default=True)
@click.option("--reps", type=int, default=8, show_default=True)
def main(dims, points, candidates, reps):
    d_scaling([int(v) for v in dims.split(",")], points, candidates, reps)


if __name__ == "__main__":
    main()
