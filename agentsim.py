"""
agentsim: a small, reproducible simulation of AI agents working inside a
software delivery organization. It measures three team-level metrics:

  1. Agent blast radius (BR): how many services an action can reach
     through the service dependency graph (potential), and how many it
     actually hurt (realized).
  2. Time to attribute (TTA): working hours from detection of a failure
     until the team has tied it to the causing action AND, for agent
     actions, to the specific agent.
  3. Bounded-autonomy pass rate (BAPR): share of agent actions that pass a
     pre-action check (scope, blast-radius budget, reversibility) and run
     without a human.

Three governance regimes are compared on the same seeded workload:
  A  shared bot identity, agent tool calls only in cloud audit logs
  B  per-agent identity + provenance record for every agent action
     (agent id, session, touched services, recorded blast set)
  C  B + bounded-autonomy pre-action check

Everything here is synthetic. Parameters are assumptions, stated in
PARAMS below and in the paper. Run:  python3 agentsim.py
"""
import json, math, sys
import numpy as np
import networkx as nx

PARAMS = dict(
    n_services=60,          # services in the dependency graph
    days=60,                # simulated working days
    humans=8,               # human engineers
    human_changes_per_day=3,
    agents={                # name: (actions/day, action type, scope size)
        "coding-agent": (12, "pr", 15),
        "deps-agent":   (4, "dep_bump", 60),
        "config-agent": (8, "config", 20),
        "ops-agent":    (10, "tool_call", 30),
    },
    base_fault={"pr": 0.03, "dep_bump": 0.04, "config": 0.03, "tool_call": 0.02},
    out_of_scope_rate=0.04,     # share of agent actions outside declared scope
    out_of_scope_fault=0.25,    # fault probability of an out-of-scope action
    irreversible_share={"tool_call": 0.15, "config": 0.0, "pr": 0.0, "dep_bump": 0.0},
    ci_catch={"pr": 0.5, "dep_bump": 0.4, "config": 0.1, "tool_call": 0.0},
    mean_latency_days={"pr": 3, "dep_bump": 7, "config": 1, "tool_call": 5},
    downstream_hit=0.5,         # chance a dependent service shows the fault
    review_hours=1.0,           # hours to rule a candidate change in or out
    log_entry_hours=0.25,       # hours per cloud audit log entry (regime A)
    identity_resolution_hours=4.0,
    identity_resolution_success=0.6,
    br_budget=8,                # regime C: escalate if potential BR > budget
    reviewer_catch=0.6,         # chance a human reviewer catches a faulty escalated action
    lookback_days=21,
    investigation_cap_hours=40,  # one engineer-week; after this the team
                                 # ships a generic fix and stops searching
    generic_fix_hours=8,
    hours_per_day=8,
)


def build_graph(rng, n):
    """Directed graph: edge u->v means v depends on u (u's change can reach v).
    Preferential attachment gives a few shared core services."""
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    indeg = np.ones(n)
    for v in range(1, n):
        k = min(v, rng.integers(1, 4))
        p = indeg[:v] / indeg[:v].sum()
        ups = rng.choice(v, size=k, replace=False, p=p)
        for u in ups:
            g.add_edge(int(u), v)
            indeg[u] += 1
    return g


def downstream(g, s, cache):
    if s not in cache:
        cache[s] = {s} | nx.descendants(g, s)
    return cache[s]


def gen_actions(rng, g, P):
    n = P["n_services"]
    ds_cache = {}
    acts = []
    core = sorted(range(n), key=lambda s: -len(downstream(g, s, ds_cache)))
    # each agent gets a declared scope
    scopes = {}
    for name, (_, typ, size) in P["agents"].items():
        scopes[name] = set(rng.choice(n, size=min(size, n), replace=False).tolist())
    for day in range(P["days"]):
        # humans
        for h in range(P["humans"]):
            for _ in range(rng.poisson(P["human_changes_per_day"])):
                typ = rng.choice(["pr", "config", "dep_bump"], p=[0.8, 0.15, 0.05])
                acts.append(dict(t=day + rng.random(), actor=f"human-{h}", kind="human",
                                 typ=str(typ), touched=_touch(rng, g, typ, None, core, n),
                                 oos=False))
        # agents
        for name, (rate, typ, _) in P["agents"].items():
            for _ in range(rng.poisson(rate)):
                oos = rng.random() < P["out_of_scope_rate"]
                scope = None if oos else scopes[name]
                acts.append(dict(t=day + rng.random(), actor=name, kind="agent", typ=typ,
                                 touched=_touch(rng, g, typ, scope, core, n), oos=oos))
    acts.sort(key=lambda a: a["t"])
    for i, a in enumerate(acts):
        a["id"] = i
        br = set()
        for s in a["touched"]:
            br |= downstream(g, s, ds_cache)
        a["pbr"] = br
        a["irrev"] = rng.random() < P["irreversible_share"][a["typ"]]
        pf = P["out_of_scope_fault"] if a["oos"] else P["base_fault"][a["typ"]]
        a["faulty"] = rng.random() < pf
    return acts, scopes, ds_cache


def _touch(rng, g, typ, scope, core, n):
    pool = list(scope) if scope else list(range(n))
    if typ == "dep_bump":
        # a shared library bump touches several services at once
        k = int(rng.integers(2, 7))
        return set(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
    if typ == "config" and rng.random() < 0.2:
        # shared config key on a core service
        return {int(rng.choice(core[:8]))}
    return {int(rng.choice(pool))}


def run(seed, P, regime):
    rng = np.random.default_rng(seed)
    g = build_graph(rng, P["n_services"])
    acts, scopes, ds_cache = gen_actions(rng, g, P)
    # independent stream for regime-specific randomness so workload is identical
    rr = np.random.default_rng(seed * 7919 + {"A": 1, "B": 2, "C": 3}[regime])

    gate = dict(agent_actions=0, passed=0, denied=0, escalated=0,
                faulty_agent=0, faulty_intercepted=0, safe_blocked=0)
    incidents = []
    executed = []
    for a in acts:
        run_it = True
        if regime == "C" and a["kind"] == "agent":
            gate["agent_actions"] += 1
            gate["faulty_agent"] += a["faulty"]
            if a["oos"]:
                gate["denied"] += 1
                run_it = False
                if a["faulty"]:
                    gate["faulty_intercepted"] += 1
                else:
                    gate["safe_blocked"] += 1
            elif len(a["pbr"]) > P["br_budget"] or a["irrev"]:
                gate["escalated"] += 1
                if a["faulty"] and rr.random() < P["reviewer_catch"]:
                    gate["faulty_intercepted"] += 1
                    run_it = False
                elif not a["faulty"]:
                    gate["safe_blocked"] += 1   # friction: safe action waited for a human
            else:
                gate["passed"] += 1
        elif a["kind"] == "agent":
            gate["agent_actions"] += 1
            gate["faulty_agent"] += a["faulty"]
            gate["passed"] += 1
        if run_it:
            executed.append(a)
            if a["faulty"]:
                incidents.append(a)

    horizon = P["days"]
    hpd = P["hours_per_day"]
    out = []
    for a in incidents:
        # detection draws are seeded per action, so all regimes see the
        # same detection outcome for the same faulty action (paired design)
        rd = np.random.default_rng([seed, a["id"]])
        if rd.random() < P["ci_catch"][a["typ"]]:
            continue   # caught by CI before merge: no incident
        lat = rd.exponential(P["mean_latency_days"][a["typ"]])
        det_t = a["t"] + lat
        affected = set(a["touched"])
        for s in a["pbr"] - a["touched"]:
            if rd.random() < P["downstream_hit"]:
                affected.add(s)
        if det_t > horizon:
            out.append(dict(kind=a["kind"], detected=False, attributed=False,
                            agent_attributed=False, rbr=len(affected), pbr=len(a["pbr"]),
                            ttd=None, tta=None, impact=len(affected) * (horizon - a["t"]) * hpd))
            continue
        sym = int(rd.choice(sorted(affected)))
        hours, found, agent_ok = attribute(a, sym, det_t, executed, g, ds_cache, P, regime, rr)
        tta_days = hours / hpd
        fix_h = (24 if a["irrev"] else 1) if found else P["generic_fix_hours"]
        impact = len(affected) * ((det_t - a["t"]) * hpd + hours + fix_h)
        out.append(dict(kind=a["kind"], detected=True, attributed=found,
                        agent_attributed=agent_ok if a["kind"] == "agent" else found,
                        rbr=len(affected), pbr=len(a["pbr"]),
                        ttd=(det_t - a["t"]) * hpd, tta=hours, impact=impact))
    return dict(gate=gate, incidents=out,
                agent_pbr=[len(a["pbr"]) for a in acts if a["kind"] == "agent"],
                human_pbr=[len(a["pbr"]) for a in acts if a["kind"] == "human"])


def attribute(cause, sym, det_t, executed, g, ds_cache, P, regime, rr):
    """Return (hours spent, cause found, agent identity found)."""
    lo = det_t - P["lookback_days"]
    window = [x for x in executed if lo <= x["t"] <= det_t]
    window.sort(key=lambda x: -x["t"])                     # newest first
    in_vcs = lambda x: not (x["kind"] == "agent" and x["typ"] == "tool_call")
    hours = 0.0
    if regime == "A":
        # 1) VCS changes on the symptomatic service
        # 2) all other VCS changes in the window
        # 3) shared-account cloud audit log entries
        phase1 = [x for x in window if in_vcs(x) and sym in x["touched"]]
        phase2 = [x for x in window if in_vcs(x) and sym not in x["touched"]]
        phase3 = [x for x in window if not in_vcs(x)]
        for phase, cost in ((phase1, P["review_hours"]), (phase2, P["review_hours"]),
                            (phase3, P["log_entry_hours"])):
            for x in phase:
                if hours + cost > P["investigation_cap_hours"]:
                    return P["investigation_cap_hours"], False, False
                hours += cost
                if x["id"] == cause["id"]:
                    if cause["kind"] == "agent":
                        hours += P["identity_resolution_hours"]
                        ok = rr.random() < P["identity_resolution_success"]
                        return hours, True, ok
                    return hours, True, True
        return hours, False, False
    # B and C: every agent action has a provenance record with its recorded
    # blast set, so candidates are exactly the actions whose blast set
    # contains the symptomatic service. Human VCS changes are filtered with
    # the same dependency data (it now exists in the platform).
    cands = [x for x in window if sym in x["pbr"]]
    # the recorded blast set keeps the dependency path, so candidates that
    # touched the symptomatic service directly are checked first, then by
    # graph distance, then newest first
    dist = _dist(g)
    cands.sort(key=lambda x: (min(dist[u].get(sym, 99) for u in x["touched"]), -x["t"]))
    for x in cands:
        if hours + P["review_hours"] > P["investigation_cap_hours"]:
            return P["investigation_cap_hours"], False, False
        hours += P["review_hours"]
        if x["id"] == cause["id"]:
            return hours, True, True
    return hours, False, False


_DIST = {}
def _dist(g):
    k = id(g)
    if k not in _DIST:
        _DIST.clear()
        _DIST[k] = dict(nx.all_pairs_shortest_path_length(g))
    return _DIST[k]


def summarize(results):
    inc = [i for r in results for i in r["incidents"]]
    ag = [i for i in inc if i["kind"] == "agent"]
    det = [i for i in ag if i["detected"]]
    tta = [i["tta"] for i in det if i["attributed"]]
    g = {k: sum(r["gate"][k] for r in results) for k in results[0]["gate"]}
    n = len(results)
    q = lambda v, p: float(np.percentile(v, p)) if v else float("nan")
    return dict(
        runs=n,
        agent_incidents_per_run=len(ag) / n,
        human_incidents_per_run=sum(1 for i in inc if i["kind"] == "human") / n,
        agent_detected_share=len(det) / max(1, len(ag)),
        agent_tta_median_h=q(tta, 50), agent_tta_p90_h=q(tta, 90),
        agent_tta_all_median_h=q([i["tta"] for i in det], 50),
        agent_tta_all_p90_h=q([i["tta"] for i in det], 90),
        agent_change_found_share=sum(i["attributed"] for i in det) / max(1, len(det)),
        agent_effort_h_per_run=sum(i["tta"] for i in det) / n,
        agent_ttd_median_h=q([i["ttd"] for i in det], 50),
        agent_attributed_to_agent_share=sum(i["agent_attributed"] for i in det) / max(1, len(det)),
        agent_rbr_mean=float(np.mean([i["rbr"] for i in ag])) if ag else float("nan"),
        agent_rbr_p90=q([i["rbr"] for i in ag], 90),
        agent_impact_service_hours_per_run=sum(i["impact"] for i in ag) / n,
        all_impact_service_hours_per_run=sum(i["impact"] for i in inc) / n,
        bapr=g["passed"] / max(1, g["agent_actions"]),
        escalated_share=g["escalated"] / max(1, g["agent_actions"]),
        denied_share=g["denied"] / max(1, g["agent_actions"]),
        faulty_intercepted_share=g["faulty_intercepted"] / max(1, g["faulty_agent"]),
        safe_blocked_per_1000=1000 * g["safe_blocked"] / max(1, g["agent_actions"]),
        escalations_per_day=g["escalated"] / (n * PARAMS["days"]),
    )


def experiment(P, seeds, regimes=("A", "B", "C")):
    return {r: summarize([run(s, P, r) for s in seeds]) for r in regimes}


if __name__ == "__main__":
    seeds = range(1, 51)
    res = {"main": experiment(PARAMS, seeds)}
    # pre-action check budget sweep (regime C only)
    sweep = {}
    for b in (2, 4, 6, 8, 12, 16, 24, 32, 60):
        P = dict(PARAMS, br_budget=b)
        sweep[b] = experiment(P, seeds, regimes=("C",))["C"]
    res["budget_sweep"] = sweep
    # sensitivity analyses (A vs B vs C)
    sens = {}
    for label, change in [
        ("fault_x0.5", dict(base_fault={k: v * 0.5 for k, v in PARAMS["base_fault"].items()})),
        ("fault_x2", dict(base_fault={k: v * 2 for k, v in PARAMS["base_fault"].items()})),
        ("oos_1pct", dict(out_of_scope_rate=0.01)),
        ("oos_10pct", dict(out_of_scope_rate=0.10)),
        ("identity_res_90pct", dict(identity_resolution_success=0.9, identity_resolution_hours=1.0)),
        ("reviewer_catch_30pct", dict(reviewer_catch=0.3)),
        ("log_entry_1h", dict(log_entry_hours=1.0)),
    ]:
        sens[label] = experiment(dict(PARAMS, **change), seeds)
    res["sensitivity"] = sens
    res["params"] = PARAMS
    json.dump(res, open("results.json", "w"), indent=1, default=str)
    m = res["main"]
    for r in "ABC":
        print(r, json.dumps({k: round(v, 3) for k, v in m[r].items()}))
