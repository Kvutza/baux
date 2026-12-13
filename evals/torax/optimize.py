"""Bayesian optimization experiment over TORAX core transport parameters."""

import statistics

import baux
import click
import numpy as np
from runner import ToraxRunner


def run_experiment(rounds: int, rep: int) -> float:
    """Run one replicate; its key derives from `rep`."""
    runner = ToraxRunner(target_te=15.0, target_ti=12.0, max_steps=1)
    state = baux.init(runner.bounds, key=baux.key(rep))

    print(
        "[torax-opt] Starting BayesOptimizer over TORAX core transport "
        f"| rounds={rounds} rep={rep}"
    )

    best_score = -float("inf")
    best_cand = None

    for step in range(1, rounds + 1):
        state, batch = baux.ask(state, 1)
        pts = batch.points
        p_heat, loc = pts[0, 0], pts[0, 1]
        score = runner.evaluate(p_heat, loc)
        state, _ = baux.tell(state, batch, np.array([score]))

        is_best = score > best_score
        if is_best:
            best_score = score
            best_cand = pts[0]

        print(
            f"torax.round round={step}/{rounds} p_heat={p_heat:.2f}MW loc={loc:.2f} "
            f"score={score:.4f} best={best_score:.4f} accepted={is_best}"
        )

    print(
        f"[torax-opt] Completed: best P_heat={best_cand[0]:.2f}MW "
        f"best_loc={best_cand[1]:.2f} best_score={best_score:.4f}"
    )
    return float(best_score)


@click.command()
@click.option("--rounds", type=int, default=3, show_default=True)
@click.option("--reps", type=int, default=8, show_default=True)
def main(rounds: int, reps: int) -> None:
    """Run `reps` replicates and summarize the best scores."""
    scores = [run_experiment(rounds, rep) for rep in range(reps)]
    ranked = sorted(scores)
    print(
        f"[torax-opt] reps={reps} best_score median={statistics.median(ranked):.4f} "
        f"min={ranked[0]:.4f} max={ranked[-1]:.4f}"
    )


if __name__ == "__main__":
    main()
