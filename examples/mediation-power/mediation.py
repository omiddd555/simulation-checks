"""SimuThesis sample project: does a questionnaire study find a mediation that is really there?
Synthetic respondents with a known truth (a = 0.40, b = 0.40, direct effect 0.10, standardised), 5 items per scale, 5-point answers.
Python 3, numpy.  python mediation.py"""
import numpy as np
TA, TB, TC = .4, .4, .1; CUT = np.array([-1.5, -.5, .5, 1.5])
def data(g, n, load, R):
    X = g.normal(size=(R, n)); M = TA*X+np.sqrt(1-TA**2)*g.normal(size=(R, n)); v = TB**2+TC**2+2*TB*TC*TA; Y = TB*M+TC*X+np.sqrt(1-v)*g.normal(size=(R, n))
    out = []; al = []
    for F in (X, M, Y):
        it = np.searchsorted(CUT, load*F[..., None]+np.sqrt(1-load**2)*g.normal(size=(R, n, 5)))+1.; s = it.sum(2); al.append(1.25*(1-it.var(1, ddof=1).sum(1)/s.var(1, ddof=1))); out.append(s)
    return out, np.array(al)
def fit(x, m, y):
    z = lambda v: (v-v.mean(-1, keepdims=True))/v.std(-1, keepdims=True); x, m, y = z(x), z(m), z(y); n = x.shape[-1]; r = lambda a, b: (a*b).mean(-1); xm, xy, my = r(x, m), r(x, y), r(m, y)
    a = xm; sa = np.sqrt((1-a*a)/(n-2)); d = 1-xm**2; b = (my-xm*xy)/d; c = (xy-xm*my)/d; s2 = 1-b*my-c*xy; sb = np.sqrt(s2/(n-3)/d); return a, b, a/sa, b/sb, (xm, xy, my)
def cell(n, load, R=3000, seed=0):
    g = np.random.default_rng(seed+n+int(load*1000)); (x, m, y), al = data(g, n, load, R); a, b, ta, tb, (xm, xy, my) = fit(x, m, y); al = al.clip(.05)
    cxm, cxy, cmy = xm/np.sqrt(al[0]*al[1]), xy/np.sqrt(al[0]*al[2]), my/np.sqrt(al[1]*al[2]); ind2 = cxm*(cmy-cxm*cxy)/(1-cxm**2)
    return al.mean(), (a*b).mean(), np.median(ind2), ((abs(ta) > 1.96) & (abs(tb) > 1.96)).mean()
if __name__ == '__main__':
    print('true indirect effect %.3f' % (TA*TB)); grid = []
    for load in (.45, .55, .65, .75, .9):
        for n in (60, 100, 150, 200, 300, 400): r = cell(n, load); grid.append((load, n)+r); print('loading %.2f n %3d: alpha %.2f, estimated indirect effect %.3f, corrected for alpha %.3f, study finds it %.0f%%' % (load, n, *r[:3], 100*r[3]))
    print('\nbootstrap check (percentile, 1000 resamples, 300 studies)')
    for load, n in ((.55, 100), (.75, 100), (.75, 200)):
        g = np.random.default_rng(9); hit = 0
        (x, m, y), _ = data(g, n, load, 300)
        for k in range(300):
            i = g.integers(0, n, (1000, n)); a, b, *_ = fit(x[k][i], m[k][i], y[k][i]); lo, hi = np.percentile(a*b, [2.5, 97.5]); hit += lo > 0 or hi < 0
        print('loading %.2f n %d: %.0f%%' % (load, n, hit/3))
    np.savetxt('mediation-grid.csv', grid, fmt='%.4f', delimiter=',', header='loading,n,alpha,indirect,indirect_corrected,found', comments='')
