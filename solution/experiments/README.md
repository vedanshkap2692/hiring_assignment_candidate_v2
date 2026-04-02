# Experiments Archive

This directory contains all experimental and analysis scripts written during development.
None of these files are required to run the submission — they are included for transparency
and to show the research process.

## Contents

| File | Purpose |
|------|---------|
| `analyze_cascades.py` | Cascade chain depth analysis |
| `analyze_re_reshuffles.py` | Re-reshuffle pattern profiling |
| `analyze_reshuffle_dest.py` | Reshuffle destination stack tracking |
| `analyze_blocks.py` / `analyze_blocks2.py` | Block-level occupancy analysis |
| `compute_inversions.py` | Initial-state inversion count (theoretical floor) |
| `deep_cascade.py` | Deep cascade chain tracing |
| `diagnose.py` / `diagnose_destinations.py` | Reshuffle source/dest diagnostics |
| `investigate_ghost.py` / `count_ghosts.py` | Sparse-tier padding investigation |
| `investigate_test2.py` / `investigate_test_placed.py` | Test-set placement analysis |
| `oracle_strategy.py` | Early oracle prototype |
| `ml_strategy.py` | DQN-inspired ML strategy (failed) |
| `ml_lite_strategy.py` | GBT-weighted ML strategy (failed) |
| `ml_cascade_strategy.py` | Cascade-predictor ML strategy (failed) |
| `block_allocator.py` | Block segregation experiment |
| `priority_scorer.py` | Alternative priority scoring |
| `grid_search.py` | Parameter grid search |
| `tune_weights.py` | Hot-stack weight tuning |
| `check_divergence.py` | Presim vs live divergence check |
| `presim.py` / `two_pass.py` | Early presim prototypes |
| `test_*.py` | Scoring variant, tiebreaker, look-ahead experiments |

All experiments are documented with results in `docs/design.md §4.5`.
