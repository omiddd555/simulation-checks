"""Corrected arm-reach model: writes torque curves and the summary table used on the site.
Segment data: Winter, Biomechanics and Motor Control of Human Movement, Table 4.1.
Forearm+hand mass centre and radius of gyration are fractions of elbow-to-ulnar-styloid length (0.146 H), not of forearm+hand."""
import numpy as np, json
M,H,g=75,1.75,9.81
def run(T,n=4001):
    m1,L1=.028*M,.186*H; m2=.022*M; Lf,Lh=.146*H,.108*H; L2=Lf+Lh
    c1=.436*L1; I1=m1*(.322*L1)**2; c2=.682*Lf; I2=m2*(.468*Lf)**2
    t=np.linspace(0,T,n); s=t/T; q=10*s**3-15*s**4+6*s**5; dq=(30*s**2-60*s**3+30*s**4)/T; ddq=(60*s-180*s**2+120*s**3)/T**2
    a0,a1=-np.pi/2,0.; f0,f1=np.radians(90),np.radians(10)
    q1=a0+(a1-a0)*q; w1=(a1-a0)*dq; A1=(a1-a0)*ddq; q2=f0+(f1-f0)*q; w2=(f1-f0)*dq; A2=(f1-f0)*ddq
    c=np.cos(q2); si=np.sin(q2); h=m2*L1*c2
    M11=I1+I2+m1*c1**2+m2*(L1**2+c2**2)+2*h*c; M12=I2+m2*c2**2+h*c; M22=I2+m2*c2**2
    G2=m2*g*c2*np.cos(q1+q2); G1=(m1*c1+m2*L1)*g*np.cos(q1)+G2
    D1=M11*A1+M12*A2-h*si*(2*w1*w2+w2**2); D2=M12*A1+M22*A2+h*si*w1**2
    vx=-L1*np.sin(q1)*w1-L2*np.sin(q1+q2)*(w1+w2); vy=L1*np.cos(q1)*w1+L2*np.cos(q1+q2)*(w1+w2)
    t1=D1+G1; t2=D2+G2; k=np.argmax(abs(t1))
    return dict(T=T,s=s,sh=t1,el=t2,g=G1,p1=abs(t1).max(),p2=abs(t2).max(),v=np.hypot(vx,vy).max(),P=(t1*w1).max(),dyn=D1[k]/t1[k])
if __name__=='__main__':
    R=[run(T) for T in(.4,.6,.8,1.2,2.)]
    for r in R: print(r['T'],round(r['p1'],2),round(r['p2'],2),round(r['v'],3),round(r['P'],1),round(r['dyn'],3))
    ix=np.linspace(0,4000,81).astype(int)
    json.dump({'s':[round(float(R[0]['s'][i]),4) for i in ix],'sh':{str(r['T']):[round(float(r['sh'][i]),2) for i in ix] for r in R},'el':{str(r['T']):[round(float(r['el'][i]),2) for i in ix] for r in R},'g':[round(float(R[0]['g'][i]),2) for i in ix]},open('arm.json','w'))
