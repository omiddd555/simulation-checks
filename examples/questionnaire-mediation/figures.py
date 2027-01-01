"""figure.png. Needs results.json (python survey.py)."""
import json
import sys
import numpy as np
sys.path.insert(0, "..")
from style import *

d = json.load(open("results.json"))
A, B = (d["models"][k]["result"] for k in "AB")
T2, T3 = d["table2"], d["table3"]
GREY = "#7a8c86"
fig = plt.figure(figsize=(12, 5.4))
head(fig, "What a correlation table contains, and what it does not", "818 generated respondents, 2,000 times over, against Liang and Chen, PLoS ONE 20(3): e0319675 (2025). Lines span 95% of the generated surveys.")
a = fig.add_axes([.245, .13, .29, .61])
R = [("conflict on relationship", "PC1.WFC", T2["PC1"]["WFC"][0]), ("conflict, burnout included", "PC2.WFC", T2["PC2"]["WFC"][0]), ("burnout on relationship", "PC2.PB", T2["PC2"]["PB"][0]), ("conflict on burnout", "PB.WFC", T2["PB"]["WFC"][0]),
     ("conflict × compassion (given to B)", "PB.INT", T2["PB"]["INT"][0]), ("indirect, low compassion", "ind.low", T3["low"][0]), ("indirect, average", "ind.mean", T3["mean"][0]), ("indirect, high compassion", "ind.high", T3["high"][0])]
for i, (n, k, p) in enumerate(R[::-1]):
    for m, c, o in ((A, GREY, .17), (B, OURS, -.17)):
        a.plot(m[k][1:3], [i + o] * 2, c=c, lw=2.4, zorder=3)
        dot(a, [m[k][0]], [i + o], c=c, s=44)
    a.scatter([p], [i], marker="D", s=46, c=PAPER, edgecolors=BACK, linewidths=1.4, zorder=7)
a.axvline(0, c="#b9b6a6", lw=1)
a.set_yticks(range(8), [r[0] for r in R[::-1]])
a.set(ylim=(-.6, 7.6), xlim=(-.37, .24), xlabel="coefficient"); a.set_title("Numbers kept out of the generator", loc="left")
a.grid(axis="y", visible=False)
b = fig.add_axes([.62, .13, .35, .61])
w = np.array([1, 5.6])
for m, c, n in ((A, GREY, "A"), (B, OURS, "B")):
    for z, ls in (("low", "-"), ("high", "-")):
        sc = -1 if z == "low" else 1
        b.plot(w, 2.05 + m["PB.SC"][0] * sc * .55 + m["slope." + z][0] * (w - 3.05), c=c, lw=2.6, zorder=3 if n == "B" else 2)
for z, s in (("low", .30), ("high", .03)):
    sc = -1 if z == "low" else 1
    b.plot(w, 2.05 + T2["PB"]["SC"][0] * sc * .55 + s * (w - 3.05), c=PAPER, lw=1.8, ls=(0, (4, 3)), zorder=5)
b.text(1.1, 2.95, "low self-compassion", fontweight="bold"); b.text(1.1, 1.0, "high self-compassion", fontweight="bold")
b.set(xlim=(1, 5.6), ylim=(.6, 3.6), xlabel="work-family conflict", title="Parenting burnout: does self-compassion protect?")
h = [plt.Line2D([], [], c=GREY, lw=2.6), plt.Line2D([], [], c=OURS, lw=2.6), plt.Line2D([], [], c=PAPER, lw=2, ls=(0, (4, 3)), marker="D", ms=6)]
fig.legend(h, ["model A: correlation table only", "model B: plus one number, the interaction", "paper"], loc="upper left", bbox_to_anchor=(.02, .865), ncol=3, labelcolor=INK, columnspacing=2.2)
fig.savefig("figure.png", dpi=150)
