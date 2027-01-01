"""The multipole method of White et al. (2002), written again from its equations.

A second, independent route to the same modes: the field around each hole is a sum of
cylindrical waves of order -M..M, and a mode is a complex index that makes the system singular.
Used here to see what the truncation M = 5 of the paper does to each row of its table,
then to ask what more rings of holes do to the loss.

  python multipole.py            every row of both tables, for growing M (multipole.json)
  python multipole.py --sweep    loss against wavelength for 1, 2 and 3 rings (pcf-sweep.json)
  python multipole.py --fields   intensity of the seven modes on a grid (pcf-fields.npz)

Needs numpy and scipy.
"""
import json
import sys
import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp

N_OUT, N_IN = 1.45, 1.0
DB = 20 / np.log(10) * 2 * np.pi * 1e6             # dB/m = DB * Im(n) / wavelength in um


def holes(rings=1, pitch=6.75):
    """Centres of the holes of a triangular lattice with the middle one missing."""
    a, b = np.exp(0j), np.exp(1j * np.pi / 3)
    p = [i * a + j * b for i in range(-rings, rings + 1) for j in range(-rings, rings + 1) if 0 < max(abs(i), abs(j), abs(i + j)) <= rings]
    return pitch * np.array(sorted(p, key=lambda z: (round(abs(z), 6), np.angle(z))))


def waves(ne, lam):
    k0 = 2 * np.pi / lam
    ke, ki = (np.sqrt(k0 ** 2 * (n ** 2 - ne ** 2) + 0j) for n in (N_OUT, N_IN))
    return k0, (ke if ke.real > 0 else -ke), ki


def one_hole(ne, M, lam, d):
    """For every order: outgoing and inside amplitudes caused by incoming (E_z, Z0 H_z), from continuity at the edge."""
    k0, ke, ki = waves(ne, lam)
    b, a = k0 * ne, d / 2
    out = []
    for q in range(-M, M + 1):
        H, Hp, J, Jp = hankel1(q, ke * a), h1vp(q, ke * a), jv(q, ke * a), jvp(q, ke * a)
        I, Ip = jv(q, ki * a), jvp(q, ki * a)
        s = 1j * q * b / a
        L = np.array([[H, 0, -I, 0], [0, H, 0, -I],
                      [s * H / ke ** 2, -k0 * Hp / ke, -s * I / ki ** 2, k0 * Ip / ki],
                      [k0 * N_OUT ** 2 * Hp / ke, s * H / ke ** 2, -k0 * N_IN ** 2 * Ip / ki, -s * I / ki ** 2]])
        r = -np.array([[J, 0], [0, J], [s * J / ke ** 2, -k0 * Jp / ke], [k0 * N_OUT ** 2 * Jp / ke, s * J / ke ** 2]])
        out.append(np.linalg.solve(L, r))
    return np.array(out)                           # (order, [outE, outH, inE, inH], [E, H])


def system(ne, M, lam=1.45, d=5.0, c=None, scaled=True):
    c = holes() if c is None else c
    _, ke, _ = waves(ne, lam)
    m = np.arange(-M, M + 1)
    n, N = len(m), len(c)
    S = one_hole(ne, M, lam, d)
    R = np.block([[np.diag(S[:, i, j]) for j in (0, 1)] for i in (0, 1)])
    A = np.eye(2 * n * N, dtype=complex)
    o = m[None, :] - m[:, None]
    q = np.arange(-2 * M, 2 * M + 1)
    for l in range(N):
        for j in range(N):
            if l != j:
                z = c[l] - c[j]                    # Graf's theorem: waves leaving hole j, seen from hole l
                T = (hankel1(q, ke * abs(z)) * np.exp(1j * q * np.angle(z)))[o + 2 * M]
                A[2 * n * l:2 * n * (l + 1), 2 * n * j:2 * n * (j + 1)] = -R @ np.kron(np.eye(2), T)
    sc = np.tile(np.abs(hankel1(m, ke * d / 2)), 2 * N)      # keeps the numbers near one
    return A * sc[:, None] / sc[None, :] if scaled else A


def find(guess, M, **kw):
    """Secant search for the index that makes the matrix singular."""
    U, S, Vh = np.linalg.svd(system(guess, M, **kw))
    u, v = U[:, -1], Vh[-1]
    f = lambda z: 1 / (v @ np.linalg.solve(system(z, M, **kw), u))
    x0, x1 = guess, guess + 1e-8
    f0, f1 = f(x0), f(x1)
    for _ in range(12):
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        if abs(x2 - x1) < 2e-13:
            return x2
        x0, f0, x1, f1 = x1, f1, x2, f(x2)
    return x1


def field(ne, M, x, y, lam=1.45, d=5.0, pair=False):
    """Axial power flow of a mode on a grid. pair: one of two equal modes, turned so that E_y = 0 in the middle."""
    c = holes()
    k0, ke, ki = waves(ne, lam)
    m = np.arange(-M, M + 1)
    n = len(m)
    A = system(ne, M, lam, d)
    sc = np.tile(np.abs(hankel1(m, ke * d / 2)), 2 * len(c))
    V = np.linalg.svd(A)[2].conj()[-2:] / sc
    S = one_hole(ne, M, lam, d)

    def maps(vec, x, y):
        B = vec.reshape(len(c), 2, n)
        g = np.zeros((2, 2) + x.shape, complex)    # D+ and D- of E_z and Z0 H_z
        z = x + 1j * y
        inside = np.full(x.shape, -1)
        for l, p in enumerate(c):
            inside[np.abs(z - p) < d / 2] = l
        for l, p in enumerate(c):
            w = z - p
            r, e = np.maximum(np.abs(w), 1e-9), np.exp(1j * np.angle(w))
            far = inside < 0
            H = {q: hankel1(q, ke * r[far]) * e[far] ** q for q in range(-M - 1, M + 2)}
            for F in (0, 1):
                g[F, 0][far] += -ke * sum(B[l, F, i] * H[q + 1] for i, q in enumerate(m))
                g[F, 1][far] += ke * sum(B[l, F, i] * H[q - 1] for i, q in enumerate(m))
            me = inside == l
            if me.any():
                for i, q in enumerate(m):
                    inc = np.linalg.solve(S[i, :2], B[l, :, i])
                    C = S[i, 2:] @ inc
                    for F in (0, 1):
                        g[F, 0][me] += -ki * C[F] * (jv(q + 1, ki * r[me]) * e[me] ** (q + 1))
                        g[F, 1][me] += ki * C[F] * (jv(q - 1, ki * r[me]) * e[me] ** (q - 1))
        dx, dy = (g[:, 0] + g[:, 1]) / 2, (g[:, 0] - g[:, 1]) / 2j
        nn = np.where(inside < 0, N_OUT, N_IN)
        q = 1j / (k0 ** 2 * (nn ** 2 - ne ** 2))
        b = k0 * ne
        ex, ey = q * (b * dx[0] + k0 * dy[1]), q * (b * dy[0] - k0 * dx[1])
        hx, hy = q * (b * dx[1] - k0 * nn ** 2 * dy[0]), q * (b * dy[1] + k0 * nn ** 2 * dx[0])
        return ex, ey, hx, hy
    v = V[-1]
    if pair:
        o = np.zeros(1)
        e0, e1 = (maps(q, o, o)[1][0] for q in V)
        v = V[0] * e1 - V[1] * e0
    ex, ey, hx, hy = maps(v, x, y)
    s = (ex * hy.conj() - ey * hx.conj()).real
    return s / np.abs(s).max()


START = [1.4453952 + 3.1945e-8j, 1.4385836 + 5.311e-7j, 1.4384448 + 9.731e-7j, 1.4383649 + 1.4165e-6j, 1.4304091 + 2.1566e-5j, 1.4299569 + 1.5915e-5j, 1.4292481 + 8.731e-6j]


def tables():
    from pcf import KUHLMEY, WHITE
    out = dict(M=[4, 5, 6, 8, 10, 12], rows=[], kuhlmey={})
    for (re, im, cls, _), g in zip(WHITE, START):
        rows = [find(g, M) for M in out["M"]]
        out["rows"].append([[z.real, z.imag] for z in rows])
        print(f"class {cls:4s} paper (M=5) {re:.9f} + {im:.3e}i")
        for M, z in zip(out["M"], rows):
            print(f"      M={M:2d}  {z.real:.10f} + {z.imag:.5e}i   {DB * z.imag / 1.45:8.2f} dB/m")
    for M, (re, im) in KUHLMEY.items():
        z = find(re + 1j * im, M)                  # the search starts at the printed value and is free to leave it
        out["kuhlmey"][M] = [z.real, z.imag]
        print(f"Kuhlmey M={M}: paper {re:.14f} + {im:.12e}i\n               ours {z.real:.14f} + {z.imag:.12e}i")
    json.dump(out, open("multipole.json", "w"))


def sweep():
    """Fundamental mode, pitch 6.75 um, index fixed at 1.45: loss in dB/m."""
    lams = np.round(np.arange(1.0, 2.0001, .1), 3)
    out = dict(lam=lams.tolist(), curves=[])
    for d in (2.0, 3.0, 4.0):        # smaller holes than the benchmark: at 5 um two rings already leak too little for double precision
        for rings in (1, 2, 3):
            c, z, row = holes(rings), None, []
            M = 6 if rings < 3 else 5
            for lam in lams[::-1]:
                if z is None:                      # start from the one-ring fibre at 5 um, and walk to this diameter
                    z = 1.4453952 + 3.19e-8j
                    for dd in np.linspace(5, d, 9):
                        z = find(z, 6, d=dd)
                    for ll in np.linspace(1.45, lam, 12):
                        z = find(z, 6, lam=ll, d=d)
                    one = z
                elif rings > 1:
                    one = find(prev1, 6, lam=lam, d=d)
                    z = one.real + 1j * max(z.imag * .6, 1e-15)
                prev1 = one if rings > 1 else None
                z = find(z, M, lam=lam, d=d, c=c)
                row.append([float(z.real), float(z.imag)])
            row = row[::-1]
            out["curves"].append(dict(d=d, rings=rings, n=row, loss=[DB * i / l for (_, i), l in zip(row, lams)]))
            print(f"d={d} rings={rings}: loss at 1.55 um {np.interp(1.55, lams, out['curves'][-1]['loss']):.3e} dB/m", flush=True)
    json.dump(out, open("pcf-sweep.json", "w"))


if __name__ == "__main__":
    if "--sweep" in sys.argv:
        sweep()
    elif "--fields" in sys.argv:
        g = np.linspace(-10, 10, 301)
        X, Y = np.meshgrid(g, g)
        np.savez_compressed("pcf-fields.npz", x=g, s=np.array([field(find(z, 7), 7, X, Y, pair=i in (0, 2, 5)) for i, z in enumerate(START)], np.float32))
    else:
        tables()
