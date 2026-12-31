"""Intrusion detection on NSL-KDD: three models on the official test set, repeated over seeds, plus the random split that inflates accuracy.
Data: KDDTrain+.txt and KDDTest+.txt (UNB / CIC, https://www.unb.ca/cic/datasets/nsl.html) in the same folder.
usage: python3 nsl_kdd.py rf|xgb|mlp|split [first seed] [last seed]"""
import sys, json, time, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
G=['normal','dos','probe','r2l','u2r']
M={'normal':'normal'}
M.update(dict.fromkeys('back land neptune pod smurf teardrop apache2 mailbomb processtable udpstorm worm'.split(),'dos'))
M.update(dict.fromkeys('ipsweep nmap portsweep satan mscan saint'.split(),'probe'))
M.update(dict.fromkeys('ftp_write guess_passwd imap multihop phf spy warezclient warezmaster sendmail named snmpgetattack snmpguess xlock xsnoop httptunnel'.split(),'r2l'))
M.update(dict.fromkeys('buffer_overflow loadmodule perl rootkit ps sqlattack xterm'.split(),'u2r'))
def load():
    a,b=[pd.read_csv(f,header=None) for f in('KDDTrain+.txt','KDDTest+.txt')]
    X=pd.get_dummies(pd.concat([a,b]).iloc[:,:41],columns=[1,2,3]).astype('float32'); X.columns=X.columns.astype(str)
    ya,yb=[d[41].map(M).map(G.index).to_numpy() for d in(a,b)]; novel=(~b[41].isin(set(a[41]))).to_numpy()
    return X.iloc[:len(a)].to_numpy(),ya,X.iloc[len(a):].to_numpy(),yb,novel
def model(k,s):
    if k=='rf': return RandomForestClassifier(300,n_jobs=2,random_state=s)
    if k=='xgb':
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400,max_depth=8,learning_rate=.1,subsample=.8,colsample_bytree=.8,tree_method='hist',n_jobs=2,random_state=s)
    return MLPClassifier((128,128),early_stopping=True,max_iter=40,batch_size=512,random_state=s)
def score(y,p,novel):
    C=confusion_matrix(y,p,labels=range(5)); r=C.diagonal()/C.sum(1)
    return dict(acc=accuracy_score(y,p),f1=f1_score(y,p,average='macro'),det=float((p[y>0]>0).mean()),fa=float((p[y==0]>0).mean()),novel=float((p[novel]>0).mean()) if novel is not None else None,recall=r.tolist(),f1c=f1_score(y,p,average=None).tolist(),C=C.tolist())
if __name__=='__main__':
    k=sys.argv[1]; Xa,ya,Xb,yb,nv=load(); out=[]; t=time.time()
    if k=='split': Xa,Xb,ya,yb=train_test_split(Xa,ya,test_size=.2,random_state=0,stratify=ya); nv=None; ks,seeds=['rf','xgb','mlp'],[0]
    else: ks,seeds=[k],range(1,11 if k=='mlp' else 4)
    if len(sys.argv)>3: seeds=range(int(sys.argv[2]),int(sys.argv[3])+1)
    tag='_'.join(sys.argv[1:4])
    for kk in ks:
        S=StandardScaler().fit(Xa) if kk=='mlp' else None; A,B=(S.transform(Xa),S.transform(Xb)) if S else (Xa,Xb)
        for s in seeds:
            r=score(yb,model(kk,s).fit(A,ya).predict(B),nv); r.update(model=kk,seed=s); out.append(r); json.dump(out,open(f'res_{tag}.json','w')); print(kk,s,{q:round(v,4) for q,v in r.items() if isinstance(v,float)},[round(x,2) for x in r['recall']],int(time.time()-t),flush=True)
