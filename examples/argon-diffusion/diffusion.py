"""Self-diffusion of liquid argon at 90 K from LAMMPS trajectories, with a finite-size correction.
usage: python3 diffusion.py <folder with traj_<n>_<seed>.dat>
D per run: straight line through the time-origin-averaged MSD between 5 and 30 tau (about 11 to 65 ps).
Size correction: weighted line of D against 1/L (Yeh & Hummer, J. Phys. Chem. B 108, 15873, 2004)."""
import sys, glob, re, json, numpy as np
SIG, EPS, MASS, KB, NA = 3.405e-10, 119.8, 39.948e-3, 1.380649e-23, 6.02214076e23
TAU = SIG*np.sqrt(MASS/NA/(KB*EPS)); DU = SIG**2/TAU*1e9
def load(f):
    with open(f) as h: head=[next(h) for _ in range(9)]
    n=int(head[3]); L=float(head[5].split()[1]); per=n+9
    raw=open(f).read().split('ITEM: TIMESTEP\n')[1:]
    X=np.array([np.array(b.split('ITEM: ATOMS id xu yu zu\n')[1].split(),float).reshape(-1,4)[:,1:] for b in raw])
    return n,L,X
def msd(X):
    X=X-X.mean(1,keepdims=True); m=len(X); out=[]
    for k in range(0,76): d=X[k:]-X[:m-k]; out.append((d**2).sum(2).mean())
    return np.array(out)
if __name__=='__main__':
    dt=100*.004; res={}
    for f in sorted(glob.glob(sys.argv[1]+'/traj_*_[1-6].dat')):
        n,L,X=load(f); y=msd(X); t=np.arange(len(y))*dt; w=(t>=5)&(t<=30); D=np.polyfit(t[w],y[w],1)[0]/6*DU
        res.setdefault(n,[L*SIG*1e9,[],y*0]); res[n][1].append(D); res[n][2]=res[n][2]+y; print(f.split('/')[-1],n,'%.3f'%D,flush=True)
    N=sorted(res); L=np.array([res[n][0] for n in N]); m=np.array([np.mean(res[n][1]) for n in N]); se=np.array([np.std(res[n][1],ddof=1)/np.sqrt(len(res[n][1])) for n in N])
    pool=np.sqrt(sum((len(res[n][1])-1)*np.var(res[n][1],ddof=1) for n in N)/sum(len(res[n][1])-1 for n in N)); sp=np.array([pool/np.sqrt(len(res[n][1])) for n in N])
    A=np.vstack([np.ones(3),1/L]).T; Wt=np.diag(1/sp**2); C=np.linalg.inv(A.T@Wt@A); b=C@A.T@Wt@m
    eta=KB*90*2.837297/(6*np.pi*(-b[1]*1e-9*1e-9))
    print('L',L.round(4),'D',m.round(3),'se',se.round(3),'pooled se',sp.round(3)); print('D_inf %.3f +- %.3f slope %.3f eta %.3g Pa s'%(b[0],C[0,0]**.5,b[1],eta))
    json.dump(dict(size=[[int(n),round(float(l),4),round(float(d),3),round(float(s),3)] for n,l,d,s in zip(N,L,m,sp)],inf=[round(float(b[0]),3),round(float(C[0,0]**.5),3)],slope=round(float(b[1]),3),eta=float(eta),exp=2.43,runs={str(n):[round(float(x),3) for x in res[n][1]] for n in N}),open('md.json','w'))
