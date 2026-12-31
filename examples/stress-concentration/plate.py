"""SimuThesis sample project: stress at a hole and at a sharp corner, own finite element code (plane stress, 8-node and 4-node quads).
Plate width 100, hole diameter 20, tension 1. Reference: Howland (1930) / Peterson's fit. Python 3, numpy, scipy.  python plate.py"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
E, NU = 210e3, .3; C = E/(1-NU**2)*np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1-NU)/2]]); G = np.sqrt(.6); GP = [(a, b, u*v) for a, u in ((-G, 5/9), (0, 8/9), (G, 5/9)) for b, v in ((-G, 5/9), (0, 8/9), (G, 5/9))]
def shape(q, a, b):
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    if q == 4: N = (1+a*c[:, 0])*(1+b*c[:, 1])/4; return N, np.array([c[:, 0]*(1+b*c[:, 1]), c[:, 1]*(1+a*c[:, 0])])/4
    x, y = c.T; N = np.r_[(1+a*x)*(1+b*y)*(a*x+b*y-1)/4, (1-a*a)*(1-b)/2, (1+a)*(1-b*b)/2, (1-a*a)*(1+b)/2, (1-a)*(1-b*b)/2]
    return N, np.array([np.r_[x*(1+b*y)*(2*a*x+b*y)/4, -a*(1-b), (1-b*b)/2, -a*(1+b), -(1-b*b)/2], np.r_[y*(1+a*x)*(2*b*y+a*x)/4, -(1-a*a)/2, -b*(1+a), (1-a*a)/2, -b*(1-a)]])
def solve(f, nr, nt, q=8):
    "f(s, t) maps the unit square to the quarter plate: s=0 on the hole, s=1 outside; t=0 on y=0, t=1 on x=0"
    m = 2 if q == 8 else 1; I = lambda i, j: i*(nt*m+1)+j; xy = np.array([f(i/(nr*m), j/(nt*m)) for i in range(nr*m+1) for j in range(nt*m+1)]); el = []
    for i in range(nr):
        for j in range(nt):
            a, b = i*m, j*m; n = [I(a, b), I(a+m, b), I(a+m, b+m), I(a, b+m)]; el.append(n+([I(a+1, b), I(a+2, b+1), I(a+1, b+2), I(a, b+1)] if q == 8 else []))
    el = np.array(el); nd = 2*len(xy); X = xy[el]; K = np.zeros((len(el), 2*q, 2*q)); dof = np.stack([2*el, 2*el+1], 2).reshape(len(el), -1)
    def B(a, b):
        _, d = shape(q, a, b); J = np.einsum('in,enk->eik', d, X); dt = np.linalg.det(J); g = np.linalg.solve(J, np.broadcast_to(d, (len(el),)+d.shape)); b_ = np.zeros((len(el), 3, 2*q)); b_[:, 0, 0::2] = g[:, 0]; b_[:, 1, 1::2] = g[:, 1]; b_[:, 2, 0::2] = g[:, 1]; b_[:, 2, 1::2] = g[:, 0]; return b_, dt
    for a, b, w in GP: b_, dt = B(a, b); K += w*np.einsum('eji,jk,ekl,e->eil', b_, C, b_, dt)
    A = sp.csr_matrix((K.ravel(), (np.repeat(dof, 2*q, 1).ravel(), np.tile(dof, (1, 2*q)).ravel())), (nd, nd)); F = np.zeros(nd); H = f.H
    for e in el:                                           # unit tension on the loaded edge x = H
        for ed in ([1, 2, 5] if q == 8 else [1, 2],):
            n = e[ed]
            if np.allclose(xy[n, 0], H): l = np.ptp(xy[n, 1]); F[2*n] += l*(np.array([1/6, 1/6, 4/6]) if q == 8 else np.array([.5, .5]))
    fix = np.r_[2*np.where(abs(xy[:, 0]) < 1e-9)[0], 2*np.where(abs(xy[:, 1]) < 1e-9)[0]+1]; fr = np.setdiff1d(np.unique(dof), fix); u = np.zeros(nd); u[fr] = sl.spsolve(A[fr][:, fr], F[fr])
    S = np.zeros((len(el), q, 3)); P = [(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0)][:q]
    for k, (a, b) in enumerate(P): S[:, k] = np.einsum('ij,ejk,ek->ei', C, B(a, b)[0], u[dof])
    s = np.zeros((len(xy), 3)); c = np.zeros(len(xy)); np.add.at(s, el, S); np.add.at(c, el, 1); return xy, s/np.maximum(c, 1)[:, None], len(np.unique(dof))
def ray(t, W, H):                                          # outer boundary point: from (H,0) up to the corner, then to (0,W)
    return (H, W*t/.5) if t <= .5 else (H*(1-t)/.5, W)
def hole(W=50., H=100., r=10.):
    def f(s, t): th = t*np.pi/2; x, y = ray(t, W, H); s = s**1.6; return ((1-s)*r*np.cos(th)+s*x, (1-s)*r*np.sin(th)+s*y)
    f.H = H; return f
def square(W=50., H=100., r=10.):
    def f(s, t): a = (r, r*t/.5) if t <= .5 else (r*(1-t)/.5, r); x, y = ray(t, W, H); s = s**1.6; return ((1-s)*a[0]+s*x, (1-s)*a[1]+s*y)
    f.H = H; return f
if __name__ == '__main__':
    k = 1-.2; ref = (2+.284*k-.6*k**2+1.32*k**3)/k; print('reference, gross-section factor for d/W = 0.2: %.3f' % ref); top = {}
    for q in (4, 8):
        for n in (4, 8, 16, 32, 64):
            xy, s, nd = solve(hole(), n, 2*n, q); i = np.hypot(xy[:, 0], xy[:, 1]-10).argmin(); print('%d-node, %d elements round the quarter hole, %d unknowns: %.3f, error %.1f%%' % (q, 2*n, nd, s[i, 0], 100*(s[i, 0]/ref-1)))
    for W in (100, 50, 25): 
        k = 1-10/W; r = (2+.284*k-.6*k**2+1.32*k**3)/k; xy, s, _ = solve(hole(W, 2*W), 32, 64, 8); print('d/W = %.1f: ours %.3f, reference %.3f' % (10/W, s[np.hypot(xy[:, 0], xy[:, 1]-10).argmin(), 0], r))
    print('square hole with sharp corners, largest stress at the corner:')
    for n in (4, 8, 16, 32, 64): xy, s, nd = solve(square(), n, 2*n, 8); i = np.hypot(xy[:, 0]-10, xy[:, 1]-10).argmin(); print(n, 'layers: %.2f' % s[i, 0])
