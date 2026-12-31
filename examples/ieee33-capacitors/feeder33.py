"""SimuThesis sample project: three capacitors on the IEEE 33-bus feeder (Baran & Wu 1989), 12.66 kV.
Every combination of buses and sizes is solved, so a swarm and a genetic algorithm can be judged against the true optimum.
Python 3, numpy.  python feeder33.py"""
import itertools, sys, numpy as np
D = """0 1 .0922 .0470 100 60;1 2 .4930 .2511 90 40;2 3 .3660 .1864 120 80;3 4 .3811 .1941 60 30;4 5 .8190 .7070 60 20;5 6 .1872 .6188 200 100;6 7 .7114 .2351 200 100;7 8 1.0300 .7400 60 20;8 9 1.0440 .7400 60 20;9 10 .1966 .0650 45 30;10 11 .3744 .1238 60 35;11 12 1.4680 1.1550 60 35;12 13 .5416 .7129 120 80;13 14 .5910 .5260 60 10;14 15 .7463 .5450 60 20;15 16 1.2890 1.7210 60 20;16 17 .7320 .5740 90 40;1 18 .1640 .1565 90 40;18 19 1.5042 1.3554 90 40;19 20 .4095 .4784 90 40;20 21 .7089 .9373 90 40;2 22 .4512 .3083 90 50;22 23 .8980 .7091 420 200;23 24 .8960 .7011 420 200;5 25 .2030 .1034 60 25;25 26 .2842 .1447 60 25;26 27 1.0590 .9337 60 20;27 28 .8042 .7006 120 70;28 29 .5075 .2585 200 600;29 30 .9744 .9630 150 70;30 31 .3105 .3619 210 100;31 32 .3410 .5302 60 40"""
L = np.array([list(map(float, r.split())) for r in D.split(';')]); Z = (L[:, 2]+1j*L[:, 3])/(12.66**2/10); S = (L[:, 4]+1j*L[:, 5])/1e4
A = np.zeros((32, 32))                                  # A[k, n] = 1 when branch k feeds bus n+1
for n in range(32):
    k = n
    while True:
        A[k, n] = 1; f = int(L[k, 0])
        if f == 0: break
        k = f-1
DLF = A.T @ (Z[:, None]*A)
def flow(q, scale=1., tol=1e-9):
    "q: (cases, 32) capacitor kvar at buses 2..33 -> losses in kW, voltages"
    s = S*scale-1j*q/1e4; V = np.ones(s.shape, complex)
    for _ in range(60):
        I = np.conj(s/V); W = 1-I@DLF.T
        if abs(W-V).max() < tol: break
        V = W
    J = I@A.T; return (abs(J)**2@Z.real)*1e4, abs(V)
def put(b, k): q = np.zeros((len(b), 32)); np.add.at(q, (np.arange(len(b))[:, None], b), k); return q
if __name__ == '__main__':
    l, v = flow(np.zeros((1, 32))); print('base: %.2f kW, lowest voltage %.4f at bus %d' % (l[0], v.min(), v.argmin()+2))
    sizes = np.arange(150, 1201, 150)
    b, k = map(np.array, zip(*itertools.product(range(32), sizes))); l, v = flow(put(b[:, None], k[:, None])); i = l.argmin(); print('one: bus %d, %d kvar, %.2f kW, Vmin %.4f' % (b[i]+2, k[i], l[i], v[i].min()))
    K = np.array(list(itertools.product(sizes, repeat=3))); best = (1e9,); P = []
    for t in itertools.combinations(range(32), 3):
        l, v = flow(put(np.tile(t, (len(K), 1)), K), tol=1e-6); i = l.argmin(); P.append((l[i], t, tuple(K[i])))
    P.sort(); n = len(P)*len(K); l, v = flow(put(np.array([P[0][1]]), np.array([P[0][2]]))); print('three, all %d combinations: buses %s, kvar %s, %.2f kW, Vmin %.4f' % (n, [x+2 for x in P[0][1]], P[0][2], l[0], v.min())); opt = l[0]
    print('next best:', [([x+2 for x in p[1]], [int(z) for z in p[2]], round(float(p[0]), 2)) for p in P[1:4]])
    dec = lambda X: (np.clip(X[:, :3].round(), 0, 31).astype(int), sizes[np.clip(X[:, 3:].round(), 0, 7).astype(int)]); cost = lambda X: flow(put(*dec(X)), tol=1e-6)[0]; hi = np.array([31]*3+[7]*3)
    def pso(g, N, T):
        X = g.random((N, 6))*hi; V = 0*X; p = X.copy(); c = cost(X); B = p[c.argmin()].copy(); m = c.min()
        for t in range(T-1):
            V = (.9-.5*t/T)*V+2*g.random((N, 6))*(p-X)+2*g.random((N, 6))*(B-X); X = np.clip(X+np.clip(V, -hi/3, hi/3), 0, hi); d = cost(X); w = d < c; p[w] = X[w]; c[w] = d[w]
            if c.min() < m: m = c.min(); B = p[c.argmin()].copy()
        return m
    def ga(g, N, T):
        X = np.c_[g.integers(0, 32, (N, 3)), g.integers(0, 8, (N, 3))].astype(float); c = cost(X)
        for t in range(T-1):
            a, b = (np.array([min(g.choice(N, 3, False), key=lambda i: c[i]) for _ in range(N)]) for _ in (0, 1)); Y = np.where(g.random((N, 6)) < .5, X[a], X[b]); m = g.random((N, 6)) < .15; Y = np.where(m, np.c_[g.integers(0, 32, (N, 3)), g.integers(0, 8, (N, 3))], Y); Y[0] = X[c.argmin()]; X = Y; c = cost(X)
        return c.min()
    def rnd(g, N, T): return cost(np.c_[g.integers(0, 32, (N*T, 3)), g.integers(0, 8, (N*T, 3))].astype(float)).min()
    for name, f in (('random search', rnd), ('PSO', pso), ('GA', ga)):
        for N, T in ((20, 25), (30, 100)): r = np.array([f(np.random.default_rng(s), N, T) for s in range(30)]); print('%s, %d evaluations: %.2f +- %.2f kW, worst %.2f, true optimum found in %d of 30' % (name, N*T, r.mean(), r.std(ddof=1), r.max(), (r < opt+.005).sum()))
    q = put(np.array([P[0][1]]), np.array([P[0][2]]))
    for s in (.4, .7, 1., 1.2): x, y = flow(0*q, s)[0][0], flow(q, s); print('load x%.1f: losses %.1f -> %.1f kW, highest voltage %.4f' % (s, x, y[0][0], y[1].max()))
    g = np.random.default_rng(1); m = g.normal(1, .1, (2000, 32)); a, b = flow(np.zeros((2000, 32)), m)[0], flow(np.tile(q, (2000, 1)), m)[0]; r = 100*(1-b/a); print('loads +-10%%: reduction %.1f%%, 95%% range %.1f to %.1f' % (r.mean(), *np.percentile(r, [2.5, 97.5])))
