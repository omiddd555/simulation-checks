"""Leakage loss of a photonic crystal fibre, by finite elements, against the multipole method.

Six air holes in silica (pitch 6.75 um, diameter 5 um, wavelength 1.45 um, index 1.45).
Reference values: White et al., J. Opt. Soc. Am. B 19, 2322 (2002), Table 1, and
Kuhlmey et al., J. Opt. Soc. Am. B 19, 2331 (2002), Table 1.
Full-vector solver: third-order edge elements for the transverse field, cubic nodes for the
axial field, curved triangles, a cylindrical absorbing layer, one quarter of the fibre.
No value from the papers enters the calculation, except where to start looking for modes.

  python pcf.py            convergence and comparison (pcf-results.json)

Needs numpy, scipy, scikit-fem, gmsh.
"""
import json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigs, splu
from skfem import Basis, BilinearForm, ElementTriN3, ElementTriP3, MeshTri2, asm

# White et al. Table 1 (truncation M = 5): real part, imaginary part, mode class, degeneracy
WHITE = [(1.445395345, 3.15e-8, "3,4", 2), (1.438585801, 4.986e-7, "2", 1), (1.438445842, 9.929e-7, "5,6", 2), (1.438366726, 1.374e-6, "1", 1),
         (1.430175, 2.22e-5, "8", 1), (1.4299694, 1.577e-5, "3,4", 2), (1.429255296, 9.337e-6, "7", 1)]
# Kuhlmey et al. Table 1: the class 1 mode again, for growing truncation M
KUHLMEY = {3: (1.43852886240663, 6.918242988502046e-6), 4: (1.43838719374803, 1.749096334333127e-6), 5: (1.43836672605884, 1.373925319699950e-6),
           6: (1.43836499998690, 1.414928166193201e-6), 7: (1.43836493475660, 1.416468499483090e-6), 8: (1.43836493461317, 1.416459892560528e-6),
           9: (1.43836493424529, 1.416475747100788e-6)}


def mesh(pitch, d, h, r0, r1):
    """Quarter of the fibre (x > 0, y > 0) with curved six-node triangles."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.model.add("pcf")
    o = gmsh.model.occ
    q = o.addDisk(0, 0, 0, r1, r1)
    box = o.addRectangle(0, 0, 0, 2 * r1, 2 * r1)
    o.intersect([(2, q)], [(2, box)])
    ring = o.addCircle(0, 0, 0, r0, angle1=0, angle2=np.pi / 2)
    holes = [(2, o.addDisk(pitch * np.cos(a), pitch * np.sin(a), 0, d / 2, d / 2)) for a in (0, np.pi / 3)]
    half = o.addRectangle(0, 0, 0, 2 * r1, 2 * r1)
    holes = o.intersect(holes, [(2, half)])[0]
    o.fragment(o.getEntities(2), holes + [(1, ring)])
    o.synchronize()
    centres = [np.array([pitch * np.cos(a), pitch * np.sin(a)]) for a in (0, np.pi / 3)]
    edge = []                                              # the curves that are hole edges
    for _, t in gmsh.model.getEntities(1):
        lo, up = (v[0] for v in gmsh.model.getParametrizationBounds(1, t))
        pts = np.array([gmsh.model.getValue(1, t, [u])[:2] for u in np.linspace(lo, up, 5)])
        edge += [t for c in centres if np.abs(np.hypot(*(pts - c).T) - d / 2).max() < 1e-6]
    f = gmsh.model.mesh.field
    f.add("Distance", 1)
    f.setNumbers(1, "CurvesList", edge)
    f.setNumber(1, "Sampling", 200)
    f.add("Threshold", 2)
    for k, v in dict(InField=1, SizeMin=.45 * h, SizeMax=1.3 * h, DistMin=.1, DistMax=2.5).items():
        f.setNumber(2, k, v)
    f.setAsBackgroundMesh(2)
    for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber("Mesh." + k, 0)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    tag, xyz, _ = gmsh.model.mesh.getNodes()
    at = np.zeros(int(tag.max()) + 1, int)
    at[tag.astype(int)] = np.arange(len(tag))
    t = at[gmsh.model.mesh.getElementsByType(9)[1].astype(int)].reshape(-1, 6)
    gmsh.finalize()
    used, inv = np.unique(t, return_inverse=True)
    return MeshTri2(xyz.reshape(-1, 3)[used, :2].T, inv.reshape(t.shape).T)


class Fibre:
    def __init__(s, pitch=6.75, d=5.0, h=1.0, n=1.45, nh=1.0, r0=10.5, r1=20.0, absorb=3.0):
        s.pitch, s.d, s.n, s.nh, s.r0, s.r1, s.absorb = pitch, d, n, nh, r0, r1, absorb
        m = s.m = mesh(pitch, d, h, r0, r1)
        s.E = Basis(m, ElementTriN3(), intorder=8)
        s.Z = s.E.with_element(ElementTriP3())
        x, y = np.asarray(s.E.global_coordinates())
        mid = m.p[:, m.t[:3]].mean(1)
        hole = np.zeros(m.nelements, bool)
        for a in (0, np.pi / 3):
            hole |= np.hypot(mid[0] - pitch * np.cos(a), mid[1] - pitch * np.sin(a)) < d / 2
        s.hole = hole
        eps = np.where(hole, nh ** 2, n ** 2)[:, None]
        r = np.hypot(x, y)
        u = np.where(mid[0] ** 2 + mid[1] ** 2 > r0 ** 2, 1, 0)[:, None] * np.clip((r - r0) / (r1 - r0), 0, None)
        st = 1 - 3j * absorb * u ** 2                       # stretching of the radius
        rt = 1 - 1j * absorb * u ** 3 * (r1 - r0) / np.maximum(r, 1e-9)
        c, sn = x / np.maximum(r, 1e-12), y / np.maximum(r, 1e-12)
        ten = lambda a, b: (a * c * c + b * sn * sn, (a - b) * c * sn, a * sn * sn + b * c * c)     # rr = a, phiphi = b
        e, t, lz = ten(eps * rt / st, eps * st / rt), ten(rt / st, st / rt), st * rt
        E, Z = s.E, s.Z
        quad = lambda T, a, b: T[0] * a[0] * b[0] + T[1] * (a[0] * b[1] + a[1] * b[0]) + T[2] * a[1] * b[1]
        C = complex
        s.cc = asm(BilinearForm(lambda u, v, w: u.curl * v.curl / lz, C), E).tocsr()
        s.me = asm(BilinearForm(lambda u, v, w: quad(e, u, v), C), E).tocsr()
        s.mt = asm(BilinearForm(lambda u, v, w: quad(t, u, v), C), E).tocsr()
        s.tz = asm(BilinearForm(lambda u, v, w: quad(t, u.grad, v), C), Z, E).tocsr()
        s.gz = asm(BilinearForm(lambda u, v, w: quad(t, u.grad, v.grad), C), Z).tocsr()
        s.mz = asm(BilinearForm(lambda u, v, w: eps * lz * u * v, C), Z).tocsr()
        f = m.boundary_facets()
        mp = m.p[:, m.facets[:, f]].mean(1)
        s.sides = [f[mp[1] < 1e-9], f[mp[0] < 1e-9], f[(mp[0] > 1e-9) & (mp[1] > 1e-9)]]      # y = 0, x = 0, rim
        s.ndof = E.N + Z.N

    def modes(s, lam, guess, walls, k=4, vectors=False):
        """walls = (w_y0, w_x0): 'e' electric or 'm' magnetic wall on the lines y = 0 and x = 0."""
        k0 = 2 * np.pi / lam
        A = sp.bmat([[s.cc - k0 ** 2 * s.me, None], [None, sp.csr_matrix((s.Z.N, s.Z.N))]], format="csr")
        B = sp.bmat([[s.mt, s.tz], [s.tz.T, s.gz - k0 ** 2 * s.mz]], format="csr")
        dead = [s.sides[2]] + [s.sides[i] for i in (0, 1) if walls[i] == "e"]
        dead = np.concatenate(dead)
        fix = np.concatenate([s.E.get_dofs(dead).all(), s.E.N + s.Z.get_dofs(dead).all()])
        free = np.setdiff1d(np.arange(s.ndof), fix)
        A, B = A[free][:, free], B[free][:, free]
        b2 = (k0 * guess) ** 2
        lu = splu((A + b2 * B).tocsc(), permc_spec="COLAMD")
        op = LinearOperator(A.shape, matvec=lambda v: lu.solve(B @ v), dtype=complex)
        w, V = eigs(op, k=k, which="LM", tol=1e-13, v0=np.ones(len(free), complex))
        ne = np.sqrt(b2 - 1 / w + 0j) / k0                  # (A + b2 B) x = (b2 - beta^2) B x
        o = np.argsort(-ne.real)
        if not vectors:
            return ne[o]
        full = np.zeros((s.ndof, k), complex)
        full[free] = V[:, o]
        return ne[o], full


WALLS = [("m", "e"), ("e", "m"), ("e", "e"), ("m", "m")]


# which walls see which mode class (one entry per member of a degenerate pair)
CLASS = {"3,4": ["em", "me"], "2": ["ee"], "5,6": ["ee", "mm"], "1": ["mm"], "8": ["em"], "7": ["me"]}
START = [1.4454, 1.438585, 1.438446, 1.438367, 1.4304, 1.42997, 1.42925]


def table(F, lam=1.45):
    """The seven rows of the paper's table, looked up by symmetry class."""
    seen = {}
    rows = []
    for (re, im, cls, _), g in zip(WHITE, START):
        row = []
        for w in CLASS[cls]:
            key = (w, round(g, 2))
            if key not in seen:
                seen[key] = F.modes(lam, {1.45: 1.4454, 1.44: 1.4385, 1.43: 1.43}[round(g, 2)], tuple(w), k=6)
            z = min((z for z in seen[key] if -z.imag < 1e-3), key=lambda z: abs(z.real - g) + abs(-z.imag - im))
            row.append([float(z.real), float(-z.imag), w])
        rows.append(row)
    return rows


def main():
    runs = []
    for h in (1.6, 1.1, .75):
        F = Fibre(h=h)
        row = table(F)
        runs.append(dict(h=h, triangles=int(F.m.nelements), ndof=int(F.ndof), modes=row))
        print(f"h={h}: {F.m.nelements} triangles, {F.ndof} unknowns")
        for (re, im, cls, deg), c in zip(WHITE, row):
            print(f"  class {cls:4s} White {re:.9f} + {im:.3e}i   ours " + "  ".join(f"{a:.10f} + {b:.4e}i [{w}]" for a, b, w in c), flush=True)
    out = dict(runs=runs, white=WHITE, kuhlmey=KUHLMEY)
    json.dump(out, open("pcf-results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
