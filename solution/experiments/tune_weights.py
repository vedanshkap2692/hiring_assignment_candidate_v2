"""
tune_weights.py — Bayesian hyperparameter optimisation for SmartStackStrategy.

ML Angle
────────
The scoring formula in strategy.py has 6 weights (w_dep, w_port, w_wt,
w_vsl, w_ht, w_empty).  Instead of hand-tuning them, we use Optuna to
minimise reshuffles_per_retrieval on the TRAINING data set.

This is "data-driven weight learning" — a form of supervised meta-learning
where the training signal is the simulator's reshuffle count.

Usage:
    python -m solution.tune_weights               # 100 trials (~7 min)
    python -m solution.tune_weights --trials 200  # more thorough (~14 min)

Output:
    solution/learned_weights.json   ← loaded automatically by strategy.py

Why not full RL?
    The median delay between placement and reward is 1,533 events. Optuna
    treats each full episode (~4s) as one evaluation and optimises at the
    episode level — this sidesteps the credit-assignment problem entirely.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Make sure we can import from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _OPTUNA_AVAILABLE = True
except ImportError:
    _OPTUNA_AVAILABLE = False

from src.yard_state import YardState
from src.event_reader import read_events
from src.simulator import Simulator


WEIGHTS_FILE = os.path.join(os.path.dirname(__file__), "learned_weights.json")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "train")
LAYOUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "yard_layout.json")


def run_simulation_with_weights(weights: dict, verbose: bool = False) -> float:
    """Run one full simulation episode and return reshuffles/retrieval."""
    # Deferred import to avoid circular imports
    from solution.strategy import SmartStackStrategy

    # Load data fresh each time (simulate from scratch)
    with open(LAYOUT_PATH) as f:
        yard_layout = json.load(f)
    initial_state_path = os.path.join(DATA_DIR, "initial_state.json")
    with open(initial_state_path) as f:
        initial_state = json.load(f)

    events = read_events(os.path.join(DATA_DIR, "events.jsonl"))

    yard = YardState(yard_layout)
    yard.load_initial_state(initial_state)

    strategy = SmartStackStrategy()
    strategy._weights = weights  # inject weights directly
    strategy.initialize(yard_layout, initial_state)

    sim = Simulator(yard, strategy, verbose=verbose)
    stats = sim.run(events)
    return stats.reshuffles_per_retrieval


def objective(trial: "optuna.Trial") -> float:
    """Optuna objective: minimise reshuffles/retrieval on train set."""
    weights = {
        "w_dep":   trial.suggest_float("w_dep",   1.0, 15.0),
        "w_port":  trial.suggest_float("w_port",  0.0,  5.0),
        "w_wt":    trial.suggest_float("w_wt",    0.0,  4.0),
        "w_vsl":   trial.suggest_float("w_vsl",   0.0,  5.0),
        "w_ht":    trial.suggest_float("w_ht",    0.0,  3.0),
        "w_empty": trial.suggest_float("w_empty", 0.0,  2.0),
    }
    return run_simulation_with_weights(weights)


def grid_search_fallback(n_trials: int = 50) -> dict:
    """Simple random search fallback if Optuna is not installed."""
    import random

    best_weights = None
    best_score = float("inf")

    print("Optuna not available — using random search fallback.")
    print(f"Running {n_trials} random trials...\n")

    for i in range(n_trials):
        weights = {
            "w_dep":   random.uniform(1.0, 15.0),
            "w_port":  random.uniform(0.0,  5.0),
            "w_wt":    random.uniform(0.0,  4.0),
            "w_vsl":   random.uniform(0.0,  5.0),
            "w_ht":    random.uniform(0.0,  3.0),
            "w_empty": random.uniform(0.0,  2.0),
        }
        score = run_simulation_with_weights(weights)
        if score < best_score:
            best_score = score
            best_weights = dict(weights)
            print(f"  Trial {i+1:3d}: R/R={score:.4f}  ← new best")
        elif (i + 1) % 10 == 0:
            print(f"  Trial {i+1:3d}: R/R={score:.4f}")

    return best_weights


def main():
    parser = argparse.ArgumentParser(description="Tune SmartStackStrategy weights")
    parser.add_argument("--trials", type=int, default=100,
                        help="Number of Optuna trials (default: 100)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show simulation progress during tuning")
    args = parser.parse_args()

    print("=" * 60)
    print("SmartStackStrategy — Weight Optimisation")
    print("=" * 60)
    print(f"Data dir: {DATA_DIR}")
    print(f"Trials:   {args.trials}")
    print()

    if _OPTUNA_AVAILABLE:
        study = optuna.create_study(
            direction="minimize",
            study_name="smartstack_weights",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        print(f"Running {args.trials} Optuna trials (TPE sampler)...")
        print("This takes ~4s per trial.\n")

        study.optimize(objective, n_trials=args.trials, show_progress_bar=True)

        best_weights = study.best_params
        best_score = study.best_value

        print(f"\nBest R/R:  {best_score:.4f}")
        print(f"Best weights: {best_weights}")

        # Print top 5 trials
        print("\nTop 5 trials:")
        trials = sorted(study.trials, key=lambda t: t.value)[:5]
        for t in trials:
            print(f"  Trial {t.number:3d}: R/R={t.value:.4f}  {t.params}")
    else:
        best_weights = grid_search_fallback(args.trials)
        best_score = run_simulation_with_weights(best_weights)
        print(f"\nBest R/R: {best_score:.4f}")
        print(f"Best weights: {best_weights}")

    # Save learned weights
    with open(WEIGHTS_FILE, "w") as f:
        json.dump(best_weights, f, indent=2)
    print(f"\nSaved learned weights → {WEIGHTS_FILE}")
    print("SmartStackStrategy will load these automatically on next run.")


if __name__ == "__main__":
    main()
