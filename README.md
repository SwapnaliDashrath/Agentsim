# agentsim

A small, seeded simulation for the article "When AI Agents Join the Software Team, Nobody Is Measuring What They Break" by Swapnali Dashrath (submitted to the IEEE Computer special issue on the Future of Software Engineering in an AI-Native World).

It measures three team-level metrics for AI agents in a software delivery pipeline:

- **Agent blast radius (BR):** services an action can reach through the dependency graph (potential) and services it actually hurt (realized).
- **Time to attribute (TTA):** working hours from detection until a failure is tied to the action and the specific agent.
- **Bounded-autonomy pass rate (BAPR):** share of agent actions that pass a pre-action check (scope, blast-radius budget, reversibility) without a human.

There are three governance regimes. A uses a shared bot identity. B adds per-agent provenance. C adds B plus a pre-action check.

All data is synthetic. Every parameter is an assumption and is listed in `PARAMS` in `agentsim.py`.

## Run

```
pip install numpy networkx matplotlib
python3 agentsim.py    # main results, budget sweep, sensitivity -> results.json (about 3 minutes)
python3 analyze.py     # per-run medians and IQR -> table2.json, figures
python3 per_agent.py   # per-agent blast radius and pass rates (Finding 4)
```

Seeds 1 to 50. Results are deterministic for a given seed.

## Files

- `agentsim.py`: the simulation.
- `analyze.py`: the table values and figures.
- `per_agent.py`: the per-agent figures in Finding 4.
- `results.json`, `table2.json`: the outputs used in the article.
- `fig1_metrics_pipeline.png`, `fig2_budget_sweep.png`: the article figures.

## Limits

The investigator follows a fixed search order. Detection is a random delay. The dependency graph is synthetic. Use the absolute numbers to explore trade-offs. Do not quote them as predictions.

## Citation

See `CITATION.cff`. License: MIT (see `LICENSE`).
