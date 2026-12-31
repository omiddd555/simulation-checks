"""SimuThesis sample project: surface plasmon resonance sensor, prism / metal / water, 633 nm (Kretschmann).
Exact Fresnel solution by transfer matrix; metal data of Johnson & Christy (1972). Python 3, numpy.  python spr.py"""
import re, numpy as np
def metal(name, lam=.633):
    v = np.array([list(map(float, l.split())) for l in open(name+'-Johnson.yml') if re.match(r'^\s+[\d.]+ [\d.]+ [\d.]+\s*$', l)]); return np.interp(lam, v[:, 0], v[:, 1])+1j*np.interp(lam, v[:, 0], v[:, 2])
NP = 1.5151                                              # BK7 at 633 nm
def R(th, layers, n_out, lam=633., pol='p'):
    "th in degrees inside the prism; layers: [(index, nm), ...]"
    s = NP*np.sin(np.radians(th)); k = lambda n: np.sqrt(n*n-s*s+0j); q = (lambda n: k(n)/n**2) if pol == 'p' else k
    A, B, C, D = 1, 0, 0, 1
    for n, d in layers:
        b = 2*np.pi/lam*d*k(n); c, i, Q = np.cos(b), -1j*np.sin(b), q(n); A, B, C, D = A*c+B*i*Q, A*i/Q+B*c, C*c+D*i*Q, C*i/Q+D*c
    a, z = q(NP+0j), q(n_out+0j); r = ((A+B*z)*a-(C+D*z))/((A+B*z)*a+(C+D*z)); return abs(r)**2
def three(th, n, d, n_out, lam=633.):
    "independent check: closed three-layer formula"
    s = NP*np.sin(np.radians(th)); k = [np.sqrt(m*m-s*s+0j) for m in (NP, n, n_out)]; e = [NP**2, n**2, n_out**2]; f = lambda i, j: (k[i]/e[i]-k[j]/e[j])/(k[i]/e[i]+k[j]/e[j]); p = np.exp(4j*np.pi/lam*k[1]*d); return abs((f(0, 1)+f(1, 2)*p)/(1+f(0, 1)*f(1, 2)*p))**2
T = np.arange(61.5, 88, .001)
def dip(layers, n_out):
    r = R(T, layers, n_out); i = r.argmin(); h = (r[i]+r[:i].max())/2; a = np.where(r[:i] > h)[0]; b = np.where(r[i:] > h)[0]; return T[i], r[i], T[i+b[0]]-T[a[-1]] if len(a) and len(b) else np.nan
if __name__ == '__main__':
    au, ag = metal('Au'), metal('Ag'); print('Au n = %.3f+%.3fi, Ag n = %.3f+%.3fi' % (au.real, au.imag, ag.real, ag.imag))
    print('transfer matrix against closed formula, largest difference: %.1e' % abs(R(T, [(au, 50)], 1.333)-three(T, au, 50, 1.333)).max())
    for name, m in (('Au', au), ('Ag', ag)):
        for d in (30, 40, 45, 50, 55, 60, 70): t, r, w = dip([(m, d)], 1.333); t2 = dip([(m, d)], 1.338)[0]; s = (t2-t)/.005; print('%s %d nm: angle %.2f, lowest reflection %.3f, width %.2f deg, sensitivity %.0f deg/RIU, FOM %.0f 1/RIU' % (name, d, t, r, w, s, s/w))
    b = [(ag, 40), (au, 8)]; t, r, w = dip(b, 1.333); s = (dip(b, 1.338)[0]-t)/.005; print('Ag 40 + Au 8: angle %.2f, R %.3f, width %.2f, S %.0f, FOM %.0f' % (t, r, w, s, s/w))
    t0 = dip([(au, 50)], 1.333)[0]
    for h in (1, 2, 5, 10): print('protein layer n 1.45, %d nm: shift %.3f deg' % (h, dip([(au, 50), (1.45, h)], 1.333)[0]-t0))
    for dn in (.005, .01, .02, .04): print('index step %.3f: %.0f deg/RIU' % (dn, (dip([(au, 50)], 1.333+dn)[0]-t0)/dn))
    print('metal index off by 5%%: angle moves %.2f deg' % (dip([(au.real+1j*au.imag*1.05, 50)], 1.333)[0]-t0))
