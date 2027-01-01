"""Hodgkin and Huxley (1952), recomputed.

Solves the membrane equation for six stimuli and the full cable equation for the
travelling impulse, and compares every number with Table 4 of the paper.
Nothing is fitted: all constants are the ones printed in the paper (Table 3 and p. 528).

  python nerve.py            tables and hh-results.json
  python nerve.py --frames   also writes cable-frames.npz, used by figures.py

Source: J Physiol 117 (1952) 500-544, doi 10.1113/jphysiol.1952.sp004764
Sign convention here: V is the depolarisation from rest in mV (minus the V of the paper).
"""
import json
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

CM, GNA, GK, GL = 1.0, 120.0, 36.0, 0.3            # uF/cm2, mS/cm2 (Table 3)
VNA, VK, VL = 115.0, -12.0, 10.613                 # mV from rest (Table 3)
RADIUS, R2 = 238e-4, 35.4                          # cm, ohm cm (p. 528)
phi = lambda T: 3.0 ** ((T - 6.3) / 10)            # rates triple every 10 degrees

# Table 4 of the paper. None = not given there.
NAMES = ["spike", "positive", "gmax", "rise", "fall", "posdur", "lag", "rate"]
PAPER = {
    "travelling, 18.5": [90.5, 9.7, 32.6, .252, .67, 5.20, -.016, 431],
    "15 mV, 18.5": [96.8, 10.5, 30.7, .275, .61, 5.09, .012, 564],
    "100 mV, 6.3": [108.8, None, 45.5, None, None, None, .16, None],
    "90 mV, 6.3": [108.5, None, 44.8, None, None, None, .15, None],
    "15 mV, 6.3": [105.4, 11.2, 37.0, .59, 2.21, 14.15, .15, 311],
    "7 mV, 6.3": [102.1, None, 33.4, .62, None, None, .16, 277],
    "anode break, 6.3": [112.1, 11.2, 53.4, .50, 2.54, 14.4, .14, 414]}
SPEED_PAPER, SPEED_MEASURED = 18.8, 21.2           # m/s at 18.5 C (p. 528)


def vtrap(x, y):                                   # x / (exp(x/y) - 1), safe at x = 0
    z = x / y
    return np.where(np.abs(z) < 1e-6, y * (1 - z / 2), x / np.expm1(np.where(np.abs(z) < 1e-6, 1, z)))


def rates(V):
    return (.01 * vtrap(10 - V, 10.), .125 * np.exp(-V / 80),
            .1 * vtrap(25 - V, 10.), 4 * np.exp(-V / 18),
            .07 * np.exp(-V / 20), 1 / (np.exp((30 - V) / 10) + 1))


def steady(V):
    an, bn, am, bm, ah, bh = rates(V)
    return an / (an + bn), am / (am + bm), ah / (ah + bh)


def conductance(n, m, h):
    return GK * n ** 4, GNA * m ** 3 * h


def ionic(V, n, m, h):
    gk, gna = conductance(n, m, h)
    return gk * (V - VK) + gna * (V - VNA) + GL * (V - VL)


def membrane(V0, T, hold=0.0, t_end=40.0):
    """Patch of membrane, no current: start at V0 with the gates settled at `hold`."""
    q = phi(T)

    def f(t, y):
        V, n, m, h = y
        an, bn, am, bm, ah, bh = rates(V)
        return [-ionic(V, n, m, h) / CM, q * (an * (1 - n) - bn * n), q * (am * (1 - m) - bm * m), q * (ah * (1 - h) - bh * h)]
    s = solve_ivp(f, (0, t_end), [V0, *map(float, steady(hold))], method="DOP853", rtol=1e-11, atol=1e-12, dense_output=True)
    t = np.linspace(0, t_end, 400001)
    return t, s.sol(t)


def measure(t, y):
    """The eight columns of Table 4."""
    V, n, m, h = y
    gk, gna = conductance(n, m, h)
    g = gk + gna + GL
    top = lambda a: (lambda i: (t[i], a[i]))(int(np.argmax(a)))
    tp, vp = top(V)
    tg, gp = top(g)
    i = int(np.argmax(V))
    cross = lambda a, lev, lo, up: next((t[k] + (lev - a[k]) / (a[k + 1] - a[k]) * (t[k + 1] - t[k]) for k in range(lo, len(a) - 1)
                                         if (a[k] < lev <= a[k + 1] if up else a[k] > lev >= a[k + 1])), np.nan)
    t20 = cross(V, 20, 0, True) if V[0] < 20 else np.nan
    t0 = cross(V, 0, i, False)
    j = int(np.searchsorted(t, t0)) + 1 if np.isfinite(t0) else len(t) - 2
    t1 = cross(V, 0, j, True)
    dv = np.gradient(V, t)
    return [vp, -V[i:].min(), gp, tp - t20, t0 - tp, t1 - t0, tg - tp, dv[5:i].max() if i > 5 else np.nan]


def cable(T=18.5, dx=0.01, dt=0.001, length=8.0, t_end=14.0, keep=None, radius=RADIUS):
    """Travelling impulse. Strang splitting: gates half step, Crank-Nicolson for V, gates half step.
    dx and length in cm, dt and t_end in ms. Returns speed (m/s), the record at 5/8 of the fibre, frames."""
    N = int(round(length / dx)) + 1
    q = phi(T)
    k = radius / (2 * R2) * 1e3 / CM / dx ** 2     # 1/ms; 1e3 turns S/uF into 1/ms
    V = np.zeros(N)
    n, m, h = (np.full(N, float(v)) for v in steady(0.0))
    off = -k * dt / 2 * np.ones(N)
    up, lo = off.copy(), off.copy()
    up[1] *= 2
    lo[-2] *= 2                                    # sealed ends
    ia, ib, ic = int(.375 * N), int(.625 * N), int(.5 * N)
    rec, frames, old = [], [], V.copy()

    def gates(V, n, m, h, d):
        an, bn, am, bm, ah, bh = rates(V)
        out = []
        for x, a, b in ((n, an, bn), (m, am, bm), (h, ah, bh)):
            s = a + b
            out.append(a / s + (x - a / s) * np.exp(-q * s * d))
        return out
    steps = int(round(t_end / dt))
    for i in range(steps):
        t = i * dt
        Vm = V + .5 * (V - old)                    # potential at mid step
        n, m, h = gates(V + .25 * (V - old), n, m, h, dt / 2)
        gk, gna = conductance(n, m, h)
        G, E = gk + gna + GL, gk * VK + gna * VNA + GL * VL
        lap = np.empty(N)
        lap[1:-1] = V[2:] - 2 * V[1:-1] + V[:-2]
        lap[0], lap[-1] = 2 * (V[1] - V[0]), 2 * (V[-2] - V[-1])
        stim = np.zeros(N)
        if t < .2:
            stim[:max(1, int(.1 / dx))] = 800.0    # brief local shock that starts the impulse
        rhs = V + dt / 2 * (k * lap - G * V) + dt * (E + stim)
        ab = np.vstack([up, 1 + k * dt + dt / 2 * G, lo])
        old, V = V, solve_banded((1, 1), ab, rhs, check_finite=False)
        n, m, h = gates(.5 * (V + old) + .25 * (V - old), n, m, h, dt / 2)
        rec.append((t + dt, V[ia], V[ib], n[ib], m[ib], h[ib]))
        if keep and i % keep == 0:
            frames.append((V.copy(), n.copy(), m.copy(), h.copy()))
    r = np.array(rec).T
    arrive = [np.interp(20, v[:int(np.argmax(v)) + 1], r[0][:int(np.argmax(v)) + 1]) for v in (r[1], r[2])]
    speed = (ib - ia) * dx / (arrive[1] - arrive[0]) * 10      # cm/ms -> m/s
    return speed, r[0], r[2:6], frames


def main():
    out = {"paper": PAPER, "ours": {}, "columns": NAMES}
    cases = [("15 mV, 18.5", 15, 18.5, 0), ("100 mV, 6.3", 100, 6.3, 0), ("90 mV, 6.3", 90, 6.3, 0), ("15 mV, 6.3", 15, 6.3, 0),
             ("7 mV, 6.3", 7, 6.3, 0), ("anode break, 6.3", -30, 6.3, -30)]
    grid = []
    for dx, dt in ((.04, .004), (.02, .002), (.01, .001)):
        sp, t, y, _ = cable(dx=dx, dt=dt)
        grid.append(sp)
        print(f"cable dx={dx*10:.1f} mm dt={dt*1000:.0f} us: speed {sp:.4f} m/s")
    p = np.log2((grid[1] - grid[0]) / (grid[2] - grid[1]))
    ext = grid[2] + (grid[2] - grid[1]) / (2 ** p - 1)
    K = 2 * R2 * CM * 1e-6 * (ext * 100) ** 2 / RADIUS / 1000      # 1/ms, eq. (30); the paper found 10.47
    out["speed"] = dict(grid=grid, order=float(p), value=float(ext), paper=SPEED_PAPER, measured=SPEED_MEASURED, K=float(K), K_paper=10.47)
    print(f"order {p:.2f}, extrapolated {ext:.3f} m/s; paper {SPEED_PAPER}; measured on the fibre {SPEED_MEASURED}; K {K:.2f} /ms, paper 10.47")
    out["ours"]["travelling, 18.5"] = [float(v) for v in measure(t, y)]
    for name, v0, T, hold in cases:
        t, y = membrane(v0, T, hold)
        out["ours"][name] = [float(v) for v in measure(t, y)]
    print("\n" + " " * 18 + "".join(f"{c:>17}" for c in NAMES))
    worst = []
    for name, ref in PAPER.items():
        row = ""
        for c, a, b in zip(NAMES, out["ours"][name], ref):
            row += f"{a:9.3f}/" + (f"{b:7.3f}" if b is not None else "     - ")
            if b is not None and c != "lag":
                worst.append((abs(a / b - 1), name, c, a, b))
        print(f"{name:18s}{row}")
    worst.sort(reverse=True)
    out["median_diff"] = float(np.median([w[0] for w in worst]))
    print(f"\n{len(worst)} values (lag left out), median difference {out['median_diff']*100:.2f} %")
    for w in worst[:6]:
        print(f"  {w[0]*100:5.1f} %  {w[1]}  {w[2]}: ours {w[3]:.3f}, paper {w[4]}")
    # threshold: the smallest sudden depolarisation that fires a full spike at 6.3 C
    fires = lambda v: membrane(v, 6.3, t_end=25)[1][0].max() - 50
    out["threshold"] = float(brentq(fires, 6, 7.5, xtol=1e-4))
    print(f"threshold at 6.3 C: {out['threshold']:.3f} mV (paper: about 6 mV)")
    json.dump(out, open("hh-results.json", "w"), indent=1, default=float)
    if "--frames" in sys.argv:
        _, _, _, fr = cable(dx=.02, dt=.002, length=12, t_end=7.5, keep=25)
        np.savez_compressed("cable-frames.npz", f=np.array(fr, dtype=np.float32), dx=.02, dt=.05)


if __name__ == "__main__":
    main()
