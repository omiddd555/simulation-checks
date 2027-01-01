"""figure.png: 500 generated trials per model as bands, the published numbers on top. Needs results.json (python trial.py)."""
import json
import sys
import numpy as np
sys.path.insert(0, "..")
from style import *
import trial

d = json.load(open("results.json"))["models"]
x = np.linspace(0, 24, 241)
fig = plt.figure(figsize=(12, 5.2))
head(fig, "Generated patients against a published lung cancer trial", "Bands: 95% of 500 generated trials of 582 patients. Circles and bars: numbers and intervals printed for CheckMate 057 (NEJM 2015). No real patient data.")
S = ((("os_medians"), trial.OS, "Overall survival, from two medians", "Close: nothing but the medians went in"),
     (("pfs_medians"), trial.PFS, "Progression-free, from two medians", "Wrong: the real curves cross"),
     (("pfs_shape"), trial.PFS, "Progression-free, 1-year rates added", "Close again: the hazard ratio was held back"))
for j, (key, pub, title, note) in enumerate(S):
    a = fig.add_axes([.055 + j * .325, .2, .285, .53])
    rng = np.random.default_rng(2)
    c = np.zeros((500, 2, len(x)))
    for i in range(500):
        t, e, g = trial.generate(rng, d[key]["arms"])
        for k in (0, 1):
            T, _, s = trial.km(t[g == 1 - k], e[g == 1 - k])
            c[i, k] = 100 * np.concatenate([[1], s])[np.searchsorted(T, x, side="right")]
    for k, col in ((1, THIRD), (0, OURS)):
        lo, mid, up = np.percentile(c[:, k], [2.5, 50, 97.5], axis=0)
        a.fill_between(x, lo, up, color=col, alpha=.2, lw=0)
        a.plot(x, mid, c=col)
        m, ci = pub["median"][k], pub["ci"][k]
        a.plot(ci, [50, 50], c=col, lw=5, alpha=.45, zorder=4)
        pts = [(m, 50), (12, pub["year"][k])] + ([(18, pub["m18"][k])] if "m18" in pub else [])
        a.plot([12, 12], pub["year_ci"][k], c=col, lw=5, alpha=.45, zorder=4)
        if "m18" in pub:
            a.plot([18, 18], pub["m18_ci"][k], c=col, lw=5, alpha=.45, zorder=4)
        a.scatter(*zip(*pts), s=62, facecolors=BACK, edgecolors=col, linewidths=2.2, zorder=6)
    a.set(xlim=(0, 24), ylim=(0, 100), xticks=range(0, 25, 6), xlabel="months", title=title)
    hr = d[key]["hr"][0]
    a.text(0, -.25, f"Hazard ratio {hr:.2f}, paper {pub['hr']:.2f}", transform=a.transAxes, fontweight="bold", color=PAPER if abs(np.log(hr / pub["hr"])) > .3 else INK)
    a.text(0, -.325, note, transform=a.transAxes, color=MUTED)
    if j == 0:
        a.text(15.3, 62, "nivolumab", color=OURS, fontweight="bold"); a.text(3.2, 30, "docetaxel", color=THIRD, fontweight="bold")
        a.set_ylabel("% of patients")
fig.savefig("figure.png", dpi=150)
