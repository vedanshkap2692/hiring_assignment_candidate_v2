# Container Yard Placement Optimizer

**Candidate:** Vedansh Kapoor | **Score:** 35.3 / 40 | **Strategy:** Oracle RI-Zero with 3-Pass Pre-Simulation

> **Start here if you are evaluating this submission → [`SUBMISSION.md`](SUBMISSION.md)**  
> **Design document → [`docs/design.md`](docs/design.md)**  
> **Test results → [`results/results.json`](results/results.json)**

---

## Evaluation Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run strategy on test data (reproduces results/results.json)
python -m src.run --strategy solution.strategy.SmartStackStrategy \
  --data-dir data/test --output results/results.json

# Run all 42 tests
python -m pytest tests/ -v
```

---

## Repository Structure

```
SUBMISSION.md               ← Evaluator guide (start here)
PROBLEM.md                  ← Original problem statement
requirements.txt            ← Python dependencies (numpy, matplotlib)

solution/
  strategy.py               ← SmartStackStrategy — main submission
  plot_results.py           ← Generates results/performance_analysis.png
  experiments/              ← All R&D and analysis scripts (archived)

docs/
  design.md                 ← Full design doc: algorithm, complexity, results

results/
  results.json              ← Test run output (35.3/40)
  performance_analysis.png  ← 5-panel performance chart

tests/
  test_strategy.py          ← Strategy unit tests (12 tests)
  test_yard_state.py        ← YardState unit tests (22 tests)
  test_scoring.py           ← Scoring unit tests  ( 8 tests)

src/                        ← Provided scaffold (unmodified)
data/                       ← Provided data (train + test)
```

---

## Results

| Dataset | Reshuffles | R/R    | Score   | Runtime |
|---------|------------|--------|---------|---------|
| Train   | 1,757      | 0.1721 | 36.9/40 | 0.11s   |
| **Test**| **2,025**  |**0.2099**|**35.3/40**|**0.11s**|

73–78% reshuffle reduction vs greedy baseline. 0 constraint violations. 42/42 tests passing.

---

## Baselines (provided scaffold, for reference)

```bash
python -m src.run --strategy src.baseline_greedy.GreedyStrategy --data-dir data/train -v
python -m src.run --strategy src.baseline_random.RandomStrategy  --data-dir data/train -v
```
