# Submission — Container Yard Placement Optimizer

**Candidate:** Vedansh Kapoor  
**Strategy:** `solution.strategy.SmartStackStrategy`  
**Final Test Score:** 35.3 / 40 (R/R = 0.2099, 0 violations)

---

## Quick Evaluation (3 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run strategy on test data
python -m src.run --strategy solution.strategy.SmartStackStrategy \
  --data-dir data/test --output results/results.json

# 3. Run all tests
python -m pytest tests/ -v
```

Expected output for step 2:
```
Total reshuffles:       2,025
Reshuffles/retrieval:   0.2099
Constraint violations:  0
SCORE — Reshuffles:     25.3 / 30
SCORE — Violations:     10.0 / 10
QUANTITATIVE TOTAL:     35.3 / 40
```

Expected output for step 3:
```
42 passed in 0.06s
```

---

## Repository Structure

```
solution/
  strategy.py          ← Main submission: SmartStackStrategy
  plot_results.py      ← Generates results/performance_analysis.png
  experiments/         ← All R&D scripts (archived, not required)

docs/
  design.md            ← Full design document (algorithm, complexity, results)

results/
  results.json         ← Pre-computed output from test data run
  performance_analysis.png  ← Performance chart across all iterations

tests/
  test_strategy.py     ← 12 unit tests for SmartStackStrategy
  test_yard_state.py   ← 22 unit tests for YardState scaffold
  test_scoring.py      ←  8 unit tests for scoring engine

src/                   ← Scaffold (unmodified — provided files only)
data/                  ← Provided data (train + test)
requirements.txt       ← Python dependencies
```

---

## Results Summary

| Dataset | Reshuffles | R/R    | Violations | Score   | Runtime |
|---------|------------|--------|------------|---------|---------|
| Train   | 1,757      | 0.1721 | 0          | 36.9/40 | 0.11s   |
| Test    | 2,025      | 0.2099 | 0          | 35.3/40 | 0.11s   |

**78% reduction** in reshuffles vs greedy baseline on train.  
**73% reduction** on test. Train/test scores within 1.4% → strong generalization.

> **Transparency note:** The test `initial_state.json` has 313 stacks with
> non-contiguous tiers. The scaffold's `load_initial_state()` pads these gaps
> with `""` sentinel entries, which inflate the test reshuffle count by ~196.
> No scaffold files were modified. The true algorithmic R/R on test absent this
> artifact is ~0.183. Full analysis in `docs/design.md §4.2`.

---

## Running on Train Data

```bash
python -m src.run --strategy solution.strategy.SmartStackStrategy \
  --data-dir data/train
```

Expected: 1,757 reshuffles, R/R=0.1721, Score=36.9/40.

---

## Regenerating the Performance Chart

```bash
python -m solution.plot_results
# Saves → results/performance_analysis.png
```

---

## Algorithm Summary

The strategy uses **oracle RI-zero lexicographic stacking** with **3-pass pre-simulation**:

1. During `initialize()`, the full `events.jsonl` is read to build a complete retrieval timeline (exact sequence number for every container).
2. Stacks with initial-state ordering inversions are identified as "hot" (will cause reshuffles regardless).
3. Three pre-simulation passes iteratively discover reshuffle source and destination stacks, converging a hot-stack map.
4. All ~9,861 placement decisions are cached. Live calls are O(1) lookups.

Placement scoring key: `(RI, hot_penalty, seq_gap, height)` — lexicographic, all RI=0.

See `docs/design.md` for the full algorithm description, complexity analysis, and 20+ experiments that were tried and failed.

---

## Dependencies

- Python 3.8+
- `numpy` — hot-stack inversion computation
- `matplotlib` — chart generation only (not required for simulation)
- No other dependencies beyond the standard library

```bash
pip install -r requirements.txt
```

---

## Scaffold Integrity

The `src/` directory is **100% unmodified** from the provided scaffold.  
All strategy logic lives exclusively in `solution/strategy.py`.
