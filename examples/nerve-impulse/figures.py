"""figure.png and impulse.gif. Run `python nerve.py --frames` first."""
import json
import sys
import numpy as np
sys.path.insert(0, "..")
from style import *
from matplotlib.animation import FuncAnimation, PillowWriter
import nerve

d = json.load(open("hh-results.json"))
fig = plt.figure(figsize=(11, 5.4))
head(fig, "A nerve impulse from 1952, computed again", "Hodgkin and Huxley, J Physiol 117, 500. Constants as printed, nothing fitted.")
a = fig.add_axes([.065, .12, .47, .62])
for (v0, T, c, lab, lx) in ((100, 6.3, THIRD, "100 mV", .55), (15, 6.3, OURS, "15 mV", 2.9), (7, 6.3, "#7a8c86", "7 mV", 5.9)):
    t, y = nerve.membrane(v0, T, t_end=9)
    a.plot(t[::200], y[0][::200], c=c)
    i = int(np.argmax(y[0]))
    dot(a, t[i], nerve.PAPER[f"{v0} mV, 6.3"][0])
    a.annotate(lab, (t[i], y[0][i]), (14 if v0 == 100 else 12 if v0 == 15 else 0, 9), textcoords="offset points", ha="center", color=c, fontweight="bold")
a.set(xlim=(0, 9), ylim=(-20, 125), xlabel="time (ms)", title="Membrane voltage (mV) after three jolts, 6.3 °C")
dot(a, [6.3], [98]); a.text(6.48, 98, "peak in the paper", va="center", color=PAPER, fontweight="bold")
b = fig.add_axes([.66, .12, .31, .62])
cols = ["spike", "positive", "gmax", "rise", "fall", "posdur", "rate"]
names = ["peak voltage", "undershoot", "peak conductance", "rise time", "fall time", "undershoot time", "rate of rise"]
for j, c in enumerate(cols):
    k = nerve.NAMES.index(c)
    v = [100 * (d["ours"][n][k] / r[k] - 1) for n, r in nerve.PAPER.items() if r[k] is not None]
    dot(b, v, [len(cols) - 1 - j] * len(v), c=OURS, s=46, alpha=.85)
b.axvline(0, c=PAPER, lw=2)
b.set(xlim=(-1.5, 1.5), ylim=(-.6, 6.6), xlabel="our value minus the paper (%)", title="36 numbers of Table 4")
b.set_yticks(range(7), names[::-1])
b.grid(axis="y", visible=False)
fig.savefig("figure.png", dpi=150)

z = np.load("cable-frames.npz")
f, dx, dt = z["f"], float(z["dx"]), float(z["dt"])
x = np.arange(f.shape[2]) * dx
gk, gna = nerve.conductance(f[:, 1], f[:, 2], f[:, 3])
fig = plt.figure(figsize=(8, 4.5))
head(fig, "The impulse runs along the fibre", f"Full cable equation at 18.5 °C: {d['speed']['value']:.1f} m/s. The 1952 paper computed 18.8.", dy=.075)
a, b = fig.add_axes([.08, .42, .89, .36]), fig.add_axes([.08, .13, .89, .22])
la, = a.plot([], [], c=OURS, lw=2.6)
na, = b.plot([], [], c=PAPER)
k_, = b.plot([], [], c=THIRD)
a.set(xlim=(0, 12), ylim=(-20, 105), xticklabels=[]); a.set_title("voltage (mV)", fontsize=10)
b.set(xlim=(0, 12), ylim=(0, 32), xlabel="position on the fibre (cm)"); b.set_title("conductance (mS/cm²)", fontsize=10)
b.text(11.9, 26, "sodium", c=PAPER, ha="right", fontweight="bold"); b.text(11.9, 17, "potassium", c=THIRD, ha="right", fontweight="bold")
clock = a.text(.15, 88, "", color=MUTED)
s = range(4, len(f), 2)


def step(i):
    la.set_data(x, f[i, 0]); na.set_data(x, gna[i]); k_.set_data(x, gk[i]); clock.set_text(f"{i*dt:.1f} ms")
    return la, na, k_, clock


FuncAnimation(fig, step, s, blit=False).save("impulse.gif", PillowWriter(fps=18), dpi=90)
