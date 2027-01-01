"""SimuThesis sample project: lid-driven cavity against Ghia, Ghia & Shin (1982).
Stream function and vorticity, second-order finite differences, own code. Python 3, numpy, scipy.  python cavity.py"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
Y = np.array([.0547, .0625, .0703, .1016, .1719, .2813, .4531, .5, .6172, .7344, .8516, .9531, .9609, .9688, .9766])
U = {100: [-.03717, -.04192, -.04775, -.06434, -.10150, -.15662, -.21090, -.20581, -.13641, .00332, .23151, .68717, .73722, .78871, .84123], 400: [-.08186, -.09266, -.10338, -.14612, -.24299, -.32726, -.17119, -.11477, .02135, .16256, .29093, .55892, .61756, .68439, .75837], 1000: [-.18109, -.20196, -.22220, -.29730, -.38289, -.27805, -.10648, -.06080, .05702, .18719, .33304, .46604, .51117, .57492, .65928]}
PSI = {100: -.103423, 400: -.113909, 1000: -.117929}
def solve(Re, N, x0=None):
    "Newton iteration on the coupled equations, N x N intervals"
    n = N-1; h = 1/N; I = sp.identity(n); d2 = sp.diags([1., -2., 1.], [-1, 0, 1], (n, n))/h**2; d1 = sp.diags([-1., 1.], [-1, 1], (n, n))/(2*h); Lp = sp.kron(d2, I)+sp.kron(I, d2); Dx, Dy = sp.kron(d1, I), sp.kron(I, d1); m = n*n; k = np.arange(m).reshape(n, n)
    bx0, bx1, by0, by1 = k[0], k[-1], k[:, 0], k[:, -1]
    # wall vorticity (Thom): w = -2 psi_inside / h^2, moving lid adds -2/h
    def add(M, rows, coef, cols): return M+sp.csr_matrix((np.full(n, coef), (rows, cols)), (m, m))
    z = sp.csr_matrix((m, m)); Lb = z
    for b in (bx0, bx1, by0, by1): Lb = add(Lb, b, -2/h**4, b)
    Bx = add(add(z, bx0, 2/h**2/(2*h), bx0), bx1, -2/h**2/(2*h), bx1); By = add(add(z, by0, 2/h**2/(2*h), by0), by1, -2/h**2/(2*h), by1); lid = np.zeros(m); lid[by1] = -2/h
    p, w = (np.zeros(m), np.zeros(m)) if x0 is None else x0
    for it in range(40):
        u, v = Dy@p, -(Dx@p); u = u.copy(); wx = Dx@w+Bx@p; wy = Dy@w+By@p+lid/(2*h)
        F1 = Lp@p+w; F2 = (Lp@w+Lb@p+lid/h**2)/Re-u*wx-v*wy
        J = sp.bmat([[Lp, sp.identity(m)], [Lb/Re-sp.diags(wx)@Dy+sp.diags(wy)@Dx-sp.diags(u)@Bx-sp.diags(v)@By, Lp/Re-sp.diags(u)@Dx-sp.diags(v)@Dy]], 'csc'); d = sl.spsolve(J, -np.r_[F1, F2]); p = p+d[:m]; w = w+d[m:]
        if abs(d[:m]).max() < 1e-10: break
    else: raise RuntimeError('no convergence at Re %g on %d x %d: raise Re in smaller steps' % (Re, N, N))
    P = np.zeros((N+1, N+1)); P[1:-1, 1:-1] = p.reshape(n, n); uc = np.r_[0, (P[N//2, 2:]-P[N//2, :-2])/(2*h), 1]; return P, uc, (p, w), it+1
def ramp(Re, N, step=100):
    "raises the Reynolds number in steps, so that Newton starts close to the answer on coarse meshes too"
    x = None
    for r in range(step, Re+1, step): P, u, x, it = solve(r, N, x)
    return P, u, x, it
if __name__ == '__main__':
    from scipy.interpolate import CubicSpline
    import sys
    for Re in map(int, sys.argv[1:] or (100, 400, 1000)):
        vs = []
        for N in (32, 64, 128):
            P, u, x, it = ramp(Re, N)
            y = np.linspace(0, 1, N+1); d = CubicSpline(y, u)(Y)-np.array(U[Re]); print('Re %d, %d x %d: largest difference in u %.4f, mean %.4f, vortex strength %.5f (Ghia %.5f)' % (Re, N, N, abs(d).max(), abs(d).mean(), P.min() if abs(P.min()) > P.max() else -P.max(), PSI[Re])); vs.append(abs(P).max())
        print('Re %d, extrapolated vortex strength %.5f, observed order %.2f' % (Re, vs[2]+(vs[2]-vs[1])/3, np.log2((vs[1]-vs[0])/(vs[2]-vs[1]))))
