"""Energy and exergy analysis of a Rankine cycle with and without reheat. Needs: pip install CoolProp
pb boiler pressure, pr reheat pressure, Tt steam temperature, pc condenser pressure, et/ep turbine and pump efficiency,
T0 dead-state temperature, TH heat-source temperature (Pa, K)."""
from CoolProp.CoolProp import PropsSI as P
def cyc(pb,pr=3e6,Tt=823.15,pc=1e4,et=.87,ep=.85,reheat=True,T0=298.15,TH=1300.):
    F='Water'
    s1h=P('H','P',pc,'Q',0,F); s1s=P('S','P',pc,'Q',0,F)
    h2=s1h+(P('H','P',pb,'S',s1s,F)-s1h)/ep; s2=P('S','P',pb,'H',h2,F)
    h3=P('H','P',pb,'T',Tt,F); s3=P('S','P',pb,'T',Tt,F)
    if reheat:
        h4=h3-et*(h3-P('H','P',pr,'S',s3,F)); s4=P('S','P',pr,'H',h4,F)
        h5=P('H','P',pr,'T',Tt,F); s5=P('S','P',pr,'T',Tt,F)
    else: h4=h5=h3; s4=s5=s3
    h6=h5-et*(h5-P('H','P',pc,'S',s5,F)); s6=P('S','P',pc,'H',h6,F); x6=P('Q','P',pc,'H',h6,F)
    qin=h3-h2+h5-h4; wt=h3-h4+h5-h6; wp=h2-s1h; w=wt-wp
    exin=qin*(1-T0/TH)
    r=dict(eta=w/qin,w=w/1e3,x=x6,exin=exin/1e3,psi=w/exin,boiler=T0*((s3-s2)+(s5-s4)-qin/TH)/1e3,hp=T0*(s4-s3)/1e3,lp=T0*(s6-s5)/1e3,pump=T0*(s2-s1s)/1e3,cond=((h6-s1h)-T0*(s6-s1s))/1e3)
    r['res']=r['exin']-r['w']-r['boiler']-r['hp']-r['lp']-r['pump']-r['cond']; r['m']=100e3/r['w']; r['qin']=qin/1e3
    return r
if __name__=='__main__':
    print({k:round(v,4) for k,v in cyc(15e6).items()})
    for pb in range(8,21,2): a,b=cyc(pb*1e6),cyc(pb*1e6,reheat=False); print(pb,'%.4f %.4f | x %.3f %.3f'%(a['eta'],b['eta'],a['x'],b['x']))
