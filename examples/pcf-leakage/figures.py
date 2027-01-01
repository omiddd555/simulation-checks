"""figure.png. Needs pcf-results.json, multipole.json, pcf-sweep.json and pcf-fields.npz (see the two scripts)."""
import json
import sys
import numpy as np
sys.path.insert(0, "..")
from style import *
from matplotlib.colors import LinearSegmentedColormap

R = lambda n: json.load(open(n))
fe, mp, sw, z = R("pcf-results.json"), R("multipole.json"), R("pcf-sweep.json"), np.load("pcf-fields.npz")
CM = LinearSegmentedColormap.from_list("l", ["#0b2f27", "#135c4a", "#4f9a4a", "#c9f26b", "#fbffe8"])
fig = plt.figure(figsize=(12, 7.4))
head(fig, "Light leaking out of a crystal fibre, by two independent methods", "Six air holes, pitch 6.75 µm, diameter 5 µm, wavelength 1.45 µm. Reference: White et al. and Kuhlmey et al., JOSA B 19 (2002).", dy=.042)
for i in range(7):
    a = fig.add_axes([.03 + i * .1365, .635, .127, .206])
    a.imshow(np.clip(z["s"][i], 0, 1) ** .7, cmap=CM, origin="lower", extent=[-10, 10, -10, 10], interpolation="bicubic")
    for t in np.arange(6) * np.pi / 3:
        a.add_patch(plt.Circle((6.75 * np.cos(t), 6.75 * np.sin(t)), 2.5, fill=False, ec="#cfe0d2", lw=1, alpha=.7))
    a.axis("off")
    a.text(0, -11.7, f"mode {i+1}", ha="center", va="top", fontsize=10, color=MUTED)
a = fig.add_axes([.085, .09, .39, .42])
best = np.array([r[-1][1] for r in mp["rows"]])
five = np.array([r[1][1] for r in mp["rows"]])
fem = np.array([m[0][1] for m in fe["runs"][-1]["modes"]])
white = np.array([w[1] for w in fe["white"]])
x = np.arange(1, 8)
a.axhline(0, c="#b9b6a6", lw=1)
a.plot(x, 100 * (five / best - 1), c=OURS, lw=0, marker="o", ms=13, mfc="none", mew=2, label="our multipole code, order 5")
a.plot(x, 100 * (white / best - 1), c=PAPER, lw=0, marker="D", ms=6.5, label="paper, order 5")
a.plot(x, 100 * (fem / best - 1), c=THIRD, lw=0, marker="s", ms=7, label="our finite elements")
a.set(xticks=x, xlabel="mode", xlim=(.5, 7.5), ylim=(-8, 13), title="Leakage against the converged value (%)")
a.legend(loc="upper left", fontsize=9.5)
b = fig.add_axes([.56, .09, .41, .42])
for c in sw["curves"]:
    col, n = {1: PAPER, 2: OURS, 3: THIRD}[c["rings"]], np.array([q[1] for q in c["n"]])
    y = np.where(n > 2e-14, c["loss"], np.nan)
    b.plot(sw["lam"], y, c=col, lw=2.2, ls={2: "-", 3: (0, (6, 2)), 4: (0, (1.5, 2))}[int(c["d"])])
b.set_yscale("log")
b.set(xlim=(1, 2), ylim=(1e-7, 1e5), xlabel="wavelength (µm)", title="Our own sweep: loss (dB/m) with more rings of holes")
for n, c in (("1 ring", PAPER), ("2 rings", OURS), ("3 rings", THIRD)):
    b.plot([], [], c=c, lw=2.6, label=n)
for d, l in ((2, "-"), (3, (0, (6, 2))), (4, (0, (1.5, 2)))):
    b.plot([], [], c=MUTED, ls=l, label=f"hole {d} µm")
b.legend(loc="lower left", fontsize=9.5, ncol=2, columnspacing=1.4)
fig.savefig("figure.png", dpi=150)
