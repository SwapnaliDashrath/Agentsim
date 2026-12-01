"""Per-agent potential blast radius and pass rates (Finding 4 in the article).

Run from the repository folder:
    python3 per_agent.py

Pooled over seeds 1 to 50, using the same PARAMS as agentsim.py.
"""
import os, sys
import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
import agentsim as A

P = dict(A.PARAMS)
stats = {}
for seed in range(1, 51):
    rng = np.random.default_rng(seed)
    g = A.build_graph(rng, P["n_services"])
    acts, scopes, _ = A.gen_actions(rng, g, P)
    for a in acts:
        if a["kind"] != "agent":
            continue
        s = stats.setdefault(a["actor"], dict(pbr=[], passed=0, n=0, irrev=0, esc_irrev=0, esc=0))
        s["pbr"].append(len(a["pbr"]))
        s["n"] += 1
        s["irrev"] += a["irrev"]
        if a["oos"]:
            continue  # denied by the scope rule
        if len(a["pbr"]) > P["br_budget"] or a["irrev"]:
            s["esc"] += 1
            s["esc_irrev"] += (a["irrev"] and len(a["pbr"]) <= P["br_budget"])
        else:
            s["passed"] += 1

print(f"{'agent':14} {'median BR':>9} {'p90 BR':>7} {'pass rate':>9} {'irreversible':>12} {'escalations due only to irreversibility':>40}")
for k, s in sorted(stats.items()):
    print(f"{k:14} {np.median(s['pbr']):9.0f} {np.percentile(s['pbr'], 90):7.0f} "
          f"{s['passed'] / s['n']:9.0%} {s['irrev'] / s['n']:12.0%} {s['esc_irrev'] / max(1, s['esc']):40.0%}")
