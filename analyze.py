"""Per-run spread (IQR) for the main table, and the two figures."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import agentsim as A

P = A.PARAMS
seeds = range(1, 51)


def per_run(r):
    ag = [i for i in r["incidents"] if i["kind"] == "agent"]
    det = [i for i in ag if i["detected"]]
    g = r["gate"]
    return dict(
        incidents=len(ag),
        attributed=np.mean([i["agent_attributed"] for i in det]) if det else np.nan,
        tta_med=np.median([i["tta"] for i in det]) if det else np.nan,
        effort=sum(i["tta"] for i in det),
        impact=sum(i["impact"] for i in ag),
        rbr_p90=np.percentile([i["rbr"] for i in ag], 90) if ag else np.nan,
        bapr=g["passed"] / max(1, g["agent_actions"]),
    )


rows = {}
for reg in "ABC":
    runs = [per_run(A.run(s, P, reg)) for s in seeds]
    rows[reg] = {k: (float(np.median([x[k] for x in runs])),
                     float(np.percentile([x[k] for x in runs], 25)),
                     float(np.percentile([x[k] for x in runs], 75))) for k in runs[0]}
json.dump(rows, open("table2.json", "w"), indent=1)
for reg in "ABC":
    print(reg, {k: tuple(round(v, 2) for v in t) for k, t in rows[reg].items()})

# Figure 2: budget sweep trade-off
res = json.load(open("results.json"))
sw = res["budget_sweep"]
xs = [sw[b]["escalations_per_day"] for b in sw]
ys = [100 * sw[b]["faulty_intercepted_share"] for b in sw]
imp = [sw[b]["agent_impact_service_hours_per_run"] for b in sw]
B_imp = res["main"]["B"]["agent_impact_service_hours_per_run"]
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
ax.plot(xs, ys, "-o", color="#1F3A5F", lw=1.6, ms=4)
offs = {"2": (-62, 6), "8": (-70, 6), "16": (8, -14), "32": (8, -14), "60": (8, -12)}
for b, x, y, i in zip(sw, xs, ys, imp):
    if b in offs:
        ax.annotate(f"budget {b}: impact -{100*(1-i/B_imp):.0f}%", (x, y), textcoords="offset points",
                    xytext=offs[b], fontsize=6.8, color="#333")
ax.set_xlabel("Agent actions sent to a human per day")
ax.set_ylabel("Faulty agent actions stopped (%)")
ax.set_ylim(20, 55)
ax.set_xlim(0, 16)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("fig2_budget_sweep.png")

# Figure 1: where the three metrics sit in the delivery pipeline
fig, ax = plt.subplots(figsize=(7.0, 2.5), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
boxes = [
    (1, "Agent proposes\naction", "#EEF2F7"),
    (21, "Pre-action check\nscope, blast radius,\nreversibility", "#FFF3CD"),
    (41, "Action runs\n(PR, config, deps,\ntool call)", "#EEF2F7"),
    (61, "Failure shows up\non some service", "#F8D7DA"),
    (81, "Team ties failure\nto action and agent", "#D4EDDA"),
]
for x, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 14), 17, 16, boxstyle="round,pad=0.4", fc=c, ec="#1F3A5F", lw=0.8))
    ax.text(x + 8.5, 22, t, ha="center", va="center", fontsize=6.8)
for x in (18.5, 38.5, 58.5, 78.5):
    ax.annotate("", xy=(x + 2.3, 22), xytext=(x, 22), arrowprops=dict(arrowstyle="->", lw=0.9))
lab = dict(fontsize=7.2, fontweight="bold", color="#1F3A5F", ha="center")
ax.text(29.5, 6.5, "BAPR: share that passes\nwithout a human", **lab)
ax.text(59.5, 6.5, "Blast radius: services\nreachable vs. actually hurt", **lab)
ax.text(89.5, 6.5, "TTA: hours to attribute", **lab)
ax.plot([41, 78], [11, 11], color="#1F3A5F", lw=0.6)
ax.text(1, 3, "Provenance record (agent ID, session, touched services, blast set) written at every step",
        fontsize=6.3, style="italic", color="#555")
plt.tight_layout()
plt.savefig("fig1_metrics_pipeline.png")
print("figures written")
