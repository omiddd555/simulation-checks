"""figure.png and wake.gif.

Needs, in this folder: steady.json and shed-re100-*.json from cylinder.py, plus one period of saved fields:
  python cylinder.py shed --h 1.4 --dt 0.0005 --save frames-100.npz     (about ten minutes)
"""
import glob
import json
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
sys.path.insert(0, "..")
from style import *
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.tri import Triangulation
import cylinder as cy

CM = LinearSegmentedColormap.from_list("w", ["#9be7ff", "#3aa0d8", "#1b6fb3", "#124a5c", "#0b2f27", "#5a3a1c", "#cb4a04", "#ff9d5c", "#ffe3c4"])
W, H, NF = 1320, 246, 32


class Painter:
    """Vorticity of a saved velocity field on a pixel grid."""

    def __init__(s, h):
        s.F = F = cy.Flow(h)
        s.lu = splu(F.M.tocsc())
        e = F.V.element_dofs
        T = np.hstack([e[[0, 3, 5]], e[[3, 1, 4]], e[[5, 4, 2]], e[[3, 4, 5]]]).T      # each curved triangle cut in four
        x, y = F.V.doflocs
        gx, gy = np.meshgrid((np.arange(W) + .5) / W * cy.L, cy.H - (np.arange(H) + .5) / H * cy.H)
        k = Triangulation(x, y, T).get_trifinder()(gx.ravel(), gy.ravel())
        ok = k >= 0
        t, px, py = T[k[ok]], gx.ravel()[ok], gy.ravel()[ok]
        a, b, c = (np.array([x[t[:, i]], y[t[:, i]]]) for i in range(3))
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        l0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / d
        l1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / d
        s.I = sp.csr_matrix((np.concatenate([l0, l1, 1 - l0 - l1]), (np.tile(np.flatnonzero(ok), 3), t.T.ravel())), shape=(W * H, F.V.N))
        s.body = np.clip((np.hypot(gx - cy.CX, gy - cy.CY) - cy.R) / (cy.L / W) + .5, 0, 1)[..., None]

    def __call__(s, f, um):
        F, n = s.F, s.F.nv
        w = s.lu.solve(F.Pt @ (F.G[0] @ f[n:2 * n] - F.G[1] @ f[:n]))
        z = (s.I @ w).reshape(H, W) / (um / .1)
        im = CM(np.clip(.5 + .5 * np.sign(z) * np.abs(z / 2.6) ** .75, 0, 1))[..., :3]
        return im * s.body + (1 - s.body) * np.array([.91, .95, .90])


def main():
    z = np.load("frames-100.npz")
    f, T = z["f"].astype(float), float(z["T"])
    dtf = round(.33 / 48 / .0005) * .0005
    draw = Painter(1.4)
    hist = np.load(glob.glob("history-re100-h1.4-*.npz")[0])["rec"]
    t1 = np.floor(hist[0, -1] / dtf + 1e-6) * dtf                 # time of the last saved field
    times = t1 - T + np.arange(NF) / NF * T
    tf = t1 - dtf * np.arange(len(f))[::-1]

    def at(t):
        j = int(np.clip(np.searchsorted(tf, t) - 1, 0, len(f) - 2))
        g = (t - tf[j]) / (tf[j + 1] - tf[j])
        return draw((1 - g) * f[j] + g * f[j + 1], 1.0)
    st = json.load(open("steady.json"))
    sh = [json.load(open(p)) for p in glob.glob("shed-re100-*.json")]
    sh = min((r for r in sh), key=lambda r: r["h"])

    fig = plt.figure(figsize=(12, 6.5))
    head(fig, "Vortices behind a cylinder, against the benchmark of Schäfer and Turek (1996)", "Reynolds 100. Colour is the spin of the fluid, from our own finite element run.", dy=.046)
    a = fig.add_axes([.03, .5, .94, .345]); a.axis("off"); a.imshow(at(times[3]), aspect="auto", interpolation="bilinear")
    rows = [("drag, steady", st[-1]["cd"], (5.57, 5.59), 5.57953523384), ("lift, steady", st[-1]["cl"], (.0104, .0110), .010618948146), ("pressure drop, steady", st[-1]["dp"], (.1172, .1176), .11752016697),
            ("peak drag", sh["cd_max"], (3.22, 3.24), 3.22711), ("peak lift", sh["cl_max"], (.99, 1.01), .98658), ("Strouhal number", sh["St"], (.295, .305), .30188), ("pressure drop", sh["dp"], (2.46, 2.50), None)]
    b = fig.add_axes([.19, .09, .52, .33])
    for i, (n, v, (lo, up), ref) in enumerate(rows[::-1]):
        s = lambda q: (q - lo) / (up - lo)
        b.plot([0, 1], [i, i], c=PAPER, lw=9, alpha=.28, solid_capstyle="butt", zorder=2)
        if ref is not None:
            b.plot([s(ref)], [i], "|", c=PAPER, ms=13, mew=2.6, zorder=4)
        dot(b, [s(v)], [i], c=OURS)
        b.text(1.33, i, f"{v:.4g}" if i < 4 else f"{v:.5g}", va="center", fontweight="bold"); b.text(1.62, i, f"{lo:g} to {up:g}", va="center", color=MUTED)
    b.text(1.33, 7, "ours", color=OURS, fontweight="bold"); b.text(1.62, 7, "1996 range", color=PAPER, fontweight="bold")
    b.set_yticks(range(7), [r[0] for r in rows[::-1]])
    b.set(xlim=(-.5, 1.25), ylim=(-.6, 6.6), xticks=[0, 1], xticklabels=["low end", "high end"])
    b.set_title("Where our numbers fall in the published range", loc="left")
    b.grid(axis="y", visible=False)
    fig.text(.03, .018, "Short bars: later and much finer solutions of the same case (FEATFLOW).", color=MUTED, fontsize=9.5)
    fig.savefig("figure.png", dpi=150)

    fig = plt.figure(figsize=(8, 2.75))
    a = fig.add_axes([0, .42, 1, .58]); a.axis("off"); im = a.imshow(at(times[0]), aspect="auto", interpolation="bilinear")
    b = fig.add_axes([.07, .09, .9, .24]); tt = np.linspace(0, T, 200)
    lift = lambda t: np.interp(t1 - T + np.mod(t, T), hist[0], hist[2])
    b.plot(tt, lift(tt), c=OURS); p, = b.plot([], [], "o", c=PAPER, ms=8)
    b.set(xlim=(0, T), ylim=(-1.25, 1.25), xticks=[], yticks=[-1, 0, 1]); b.set_title("lift coefficient over one cycle", fontsize=9, pad=3)

    def step(i):
        im.set_data(at(times[i % NF])); q = i * T / NF; p.set_data([q], [lift(q)])
        return im, p
    FuncAnimation(fig, step, NF).save("wake.gif", PillowWriter(fps=16), dpi=90)


if __name__ == "__main__":
    main()
