"""Laminar flow past a cylinder in a channel: the DFG benchmark of Schaefer and Turek (1996).

Case 2D-1 (Re 20, steady) and case 2D-2 (Re 100, vortex shedding), solved with Taylor-Hood
finite elements on curved triangles. Nothing is fitted; the only choices are the mesh and the
time step, and both are refined.

  python cylinder.py steady                     case 2D-1 on three meshes
  python cylinder.py shed --h 1 --dt 0.001      case 2D-2 on one mesh (--h 0.5 halves every element)
  python cylinder.py shed --re 60               another Reynolds number (viscosity is kept, speed changes)

Needs numpy, scipy, scikit-fem, gmsh.
"""
import argparse
import json
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTriP1, ElementTriP2, MeshTri2, asm
from skfem.helpers import dot, grad

L, H, CX, CY, R, NU = 2.2, 0.41, 0.2, 0.2, 0.05, 1e-3


def mesh(h=1.0):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.model.add("cyl")
    o = gmsh.model.occ
    a, b = o.addRectangle(0, 0, 0, L, H), o.addDisk(CX, CY, 0, R, R)
    o.cut([(2, a)], [(2, b)])
    o.synchronize()
    circle = [t for d, t in gmsh.model.getEntities(1) if np.hypot(*(np.array(gmsh.model.getBoundingBox(1, t))[[0, 1]] - [CX - R, CY - R])) < 1e-3]
    f = gmsh.model.mesh.field
    f.add("Distance", 1)
    f.setNumbers(1, "CurvesList", circle)
    f.setNumber(1, "Sampling", 400)
    f.add("Threshold", 2)
    for k, v in dict(InField=1, SizeMin=.0045 * h, SizeMax=.032 * h, DistMin=.004, DistMax=.32).items():
        f.setNumber(2, k, v)
    f.add("Box", 3)
    for k, v in dict(VIn=.014 * h, VOut=.032 * h, XMin=.2, XMax=2.2, YMin=.05, YMax=.36, Thickness=.05).items():
        f.setNumber(3, k, v)
    f.add("Min", 4)
    f.setNumbers(4, "FieldsList", [2, 3])
    f.setAsBackgroundMesh(4)
    for k in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber("Mesh." + k, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    tag, xyz, _ = gmsh.model.mesh.getNodes()
    at = np.zeros(int(tag.max()) + 1, int)
    at[tag.astype(int)] = np.arange(len(tag))
    t = at[gmsh.model.mesh.getElementsByType(9)[1].astype(int)].reshape(-1, 6)      # six-node triangles
    gmsh.finalize()
    used, inv = np.unique(t, return_inverse=True)
    return MeshTri2(xyz.reshape(-1, 3)[used, :2].T, inv.reshape(t.shape).T)


class Flow:
    def __init__(s, h=1.0):
        m = s.m = mesh(h)
        s.V = Basis(m, ElementTriP2(), intorder=5)
        s.Q = s.V.with_element(ElementTriP1())
        V, Q = s.V, s.Q
        s.M = asm(BilinearForm(lambda u, v, w: u * v), V).tocsr()
        s.K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), V).tocsr()
        s.B = [asm(BilinearForm(lambda u, q, w, i=i: -grad(u)[i] * q), V, Q).tocsr() for i in (0, 1)]
        # values and slopes at the quadrature points, for the convection term
        nq, ne, nb = V.X.shape[1], V.nelems, V.Nbfun
        rows = np.arange(nq * ne).reshape(ne, nq)
        r = np.concatenate([rows.ravel()] * nb)
        c = np.concatenate([np.repeat(V.element_dofs[i], nq) for i in range(nb)])
        mat = lambda f: sp.csr_matrix((np.concatenate([np.broadcast_to(f(V.basis[i][0]), (ne, nq)).ravel() for i in range(nb)]), (r, c)), shape=(nq * ne, V.N))
        s.P, s.G = mat(np.asarray), [mat(lambda b, k=k: b.grad[k]) for k in (0, 1)]
        s.W = V.dx.ravel()
        s.Pt = (s.P.multiply(s.W[:, None])).T.tocsr()
        x, y = s.x = V.doflocs
        bd = V.get_dofs().all()
        e = 1e-9
        s.cyl = bd[np.hypot(x[bd] - CX, y[bd] - CY) < R + 1e-6]
        out = bd[(x[bd] > L - e) & (y[bd] > e) & (y[bd] < H - e)]
        s.fixed = np.setdiff1d(bd, out)
        s.inlet = bd[x[bd] < e]
        s.nv, s.np = V.N, Q.N
        s.profile = np.zeros(s.nv)
        s.profile[s.inlet] = 4 * y[s.inlet] * (H - y[s.inlet]) / H ** 2
        s.pa, s.pb = (int(np.argmin(np.hypot(Q.doflocs[0] - a, Q.doflocs[1] - .2))) for a in (.15, .25))
        s.ndof = 2 * s.nv + s.np

    def conv(s, u, v):
        pu, pv = s.P @ u, s.P @ v
        return [s.Pt @ (pu * (s.G[0] @ w) + pv * (s.G[1] @ w)) for w in (u, v)]

    def system(s, A):
        Z = sp.csr_matrix((s.np, s.np))
        S = sp.bmat([[A, None, s.B[0].T], [None, A, s.B[1].T], [s.B[0], s.B[1], Z]], format="csr")
        fix = np.concatenate([s.fixed, s.fixed + s.nv])
        free = np.setdiff1d(np.arange(s.ndof), fix)
        return S, fix, free

    def force(s, u, v, p, dudt, c, um):
        """Drag and lift coefficients from the momentum left over at the cylinder nodes (the accurate way)."""
        f = [-(s.M @ d + NU * (s.K @ w) + cc + b.T @ p)[s.cyl].sum() for d, w, cc, b in zip(dudt, (u, v), c, s.B)]
        return [2 * q / (um ** 2 * 2 * R) for q in f]

    def steady(s, um=.2, tol=1e-11):
        x = np.zeros(s.ndof)
        x[:s.nv] = 1.5 * um * s.profile
        S, fix, free = s.system(NU * s.K)
        for it in range(25):
            u, v, p = x[:s.nv], x[s.nv:2 * s.nv], x[2 * s.nv:]
            c = s.conv(u, v)
            res = S @ x + np.concatenate([*c, np.zeros(s.np)])
            pu, pv = s.P @ u, s.P @ v
            D = [[s.Pt @ sp.diags(s.G[k] @ w) @ s.P for k in (0, 1)] for w in (u, v)]
            N = s.Pt @ (sp.diags(pu) @ s.G[0] + sp.diags(pv) @ s.G[1])
            J = S + sp.bmat([[N + D[0][0], D[0][1], None], [D[1][0], N + D[1][1], None], [None, None, sp.csr_matrix((s.np, s.np))]], format="csr")
            d = splu(J[free][:, free].tocsc(), permc_spec="COLAMD").solve(-res[free])
            x[free] += d
            if np.abs(d).max() < tol:
                break
        u, v, p = x[:s.nv], x[s.nv:2 * s.nv], x[2 * s.nv:]
        z = np.zeros(s.nv)
        cd, cl = s.force(u, v, p, (z, z), s.conv(u, v), um)
        return cd, cl, p[s.pa] - p[s.pb], x

    def shed(s, um=1.0, dt=1e-3, t_end=8.0, warm=None, frames=None, log=True):
        """BDF2 in time, convection extrapolated to second order; the matrix is factorised once."""
        S, fix, free = s.system(1.5 / dt * s.M + NU * s.K)
        lu = splu(S[free][:, free].tocsc(), permc_spec="COLAMD")
        g = np.zeros(s.ndof)
        g[:s.nv] = 1.5 * um * s.profile
        lift = (S[free][:, fix]) @ g[fix]
        x = s.steady(um * .2)[3] * 5 if warm is None else warm.copy()       # a start that is not symmetric in y either
        x[s.nv:2 * s.nv] *= 1.3
        x[fix] = g[fix]
        u1, v1 = x[:s.nv].copy(), x[s.nv:2 * s.nv].copy()
        u0, v0 = u1.copy(), v1.copy()
        c0 = c1 = s.conv(u1, v1)
        rec, fr, t0 = [], [], time.time()
        n = int(round(t_end / dt))
        for i in range(n):
            b = np.zeros(s.ndof)
            ce = [2 * a - q for a, q in zip(c1, c0)]
            b[:s.nv] = s.M @ (2 * u1 - .5 * u0) / dt - ce[0]
            b[s.nv:2 * s.nv] = s.M @ (2 * v1 - .5 * v0) / dt - ce[1]
            x = g.copy()
            x[free] = lu.solve(b[free] - lift)
            u, v, p = x[:s.nv], x[s.nv:2 * s.nv], x[2 * s.nv:]
            dudt = [(1.5 * a - 2 * q + .5 * r) / dt for a, q, r in ((u, u1, u0), (v, v1, v0))]
            c0, c1 = c1, s.conv(u, v)
            cd, cl = s.force(u, v, p, dudt, c1, um)
            rec.append(((i + 1) * dt, cd, cl, p[s.pa] - p[s.pb]))
            u0, v0, u1, v1 = u1, v1, u, v
            if frames and (i + 1) * dt > t_end - frames[0] and (i + 1) % frames[1] == 0:
                fr.append((u.copy(), v.copy(), p.copy()))
            if log and i % 1000 == 999:
                print(f"  t={rec[-1][0]:.2f} cd={cd:.4f} cl={cl:+.4f} dp={rec[-1][3]:.4f}  {time.time()-t0:.0f} s", flush=True)
            if not np.isfinite(cd) or abs(cd) > 1e3:
                raise SystemExit("unstable: use a smaller --dt")
        return np.array(rec).T, fr, x


def periods(t, cd, cl, dp, um, n=6):
    """Maxima over the last n shedding periods, each peak located with a parabola."""
    up = [i for i in range(1, len(t)) if cl[i - 1] < 0 <= cl[i]]
    if len(up) < n + 1 or np.ptp(cl[-len(cl) // 4:]) < 1e-3:
        return dict(steady=True, cd=float(cd[-1]), cl=float(cl[-1]), dp=float(dp[-1]))
    tz = [t[i - 1] - cl[i - 1] * (t[i] - t[i - 1]) / (cl[i] - cl[i - 1]) for i in up]
    T = (tz[-1] - tz[-1 - n]) / n

    def peak(a, i0, i1):
        k = i0 + int(np.argmax(a[i0:i1]))
        y0, y1, y2 = a[k - 1:k + 2]
        d = .5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        return y1 - .25 * (y0 - y2) * d
    i0, i1 = up[-1 - n], up[-1]
    seg = [(up[-1 - n + j], up[-n + j]) for j in range(n)]
    # the benchmark takes dp half a period after the lift peak
    half = [float(np.interp(t[q[0] + int(np.argmax(cl[q[0]:q[1]]))] + T / 2, t, dp)) for q in seg[:-1]]
    av = lambda a: float(np.mean([peak(a, *q) for q in seg]))
    drift = float(np.ptp([peak(cl, *q) for q in seg]))
    dt = t[1] - t[0]
    return dict(cd_max=av(cd), cd_min=-av(-cd), cd_mean=float(cd[i0:i1].mean()), cl_max=av(cl), cl_min=-av(-cl), St=float(2 * R / (T * um)), T=float(T), drift=drift,
                dp=float(np.mean(half)), dt=float(dt))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("case", choices=["steady", "shed"])
    a.add_argument("--h", type=float, default=1.0)
    a.add_argument("--dt", type=float, default=1e-3)
    a.add_argument("--t", type=float, default=8.0)
    a.add_argument("--re", type=float, default=100)
    a.add_argument("--save", default="")
    o = a.parse_args()
    if o.case == "steady":
        print("reference intervals, Schaefer and Turek Table 3: cD 5.5700-5.5900, cL 0.0104-0.0110, dp 0.1172-0.1176")
        rows = []
        for h in (2, 1, .5):
            F = Flow(h)
            cd, cl, dp, _ = F.steady()
            rows.append(dict(h=h, cells=int(F.m.nelements), ndof=int(F.ndof), cd=float(cd), cl=float(cl), dp=float(dp)))
            print(f"h={h}: {F.m.nelements} triangles, {F.ndof} unknowns, cD {cd:.5f}  cL {cl:.6f}  dp {dp:.5f}", flush=True)
        json.dump(rows, open("steady.json", "w"), indent=1)
    else:
        um = o.re * NU / (2 * R)
        F = Flow(o.h)
        print(f"Re {o.re:g}: {F.m.nelements} triangles, {F.ndof} unknowns, dt {o.dt}", flush=True)
        T = .33 * 100 / o.re
        rec, fr, x = F.shed(um, o.dt, o.t, frames=(1.1 * T, max(1, int(round(T / 48 / o.dt)))) if o.save else None)
        r = periods(*rec, um)
        r.update(h=o.h, ndof=int(F.ndof), cells=int(F.m.nelements), re=o.re)
        print(json.dumps(r, indent=1))
        tag = f"re{o.re:g}-h{o.h:g}-dt{o.dt:g}"
        json.dump(r, open(f"shed-{tag}.json", "w"), indent=1)
        k = max(1, int(.002 / o.dt))
        np.savez_compressed(f"history-{tag}.npz", rec=rec[:, ::k].astype(np.float32))
        if o.save:
            np.savez_compressed(o.save, f=np.array([np.concatenate(q) for q in fr], np.float32), doflocs=F.V.doflocs, p=F.m.p, t=F.m.t, nv=F.nv, T=r.get("T", 0))
