"""SimuThesis sample project: a diagnostic model on the Wisconsin breast cancer data (UCI, CC BY 4.0; copy shipped with scikit-learn).
Python 3, numpy, scikit-learn.  python breast.py"""
import numpy as np, warnings
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
warnings.filterwarnings('ignore')
D = load_breast_cancer(); X, y, N = D.data, 1-D.target, list(D.feature_names)      # 1 = malignant
five = [N.index(k) for k in ('mean texture', 'mean area', 'mean smoothness', 'mean concavity', 'mean symmetry')]; one = [N.index('mean radius')]
M = {'mean radius only': (one, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1e6))), 'logistic, 5 features': (five, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=5000))), 'logistic, 30 features, no penalty': (list(range(30)), lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1e6, max_iter=5000))), 'logistic, 30 features, ridge': (list(range(30)), lambda: make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, cv=5, n_jobs=4, scoring='neg_log_loss', max_iter=3000))), 'random forest, 30 features': (list(range(30)), lambda: RandomForestClassifier(200, random_state=0, n_jobs=4))}
def slope(y, p): p = np.clip(p, 1e-6, 1-1e-6); z = np.log(p/(1-p)); return LogisticRegression(C=1e6).fit(z[:, None], y).coef_[0, 0]
print(len(y), 'patients,', y.sum(), 'malignant'); keep = None
import sys
for k, (f, mk) in M.items():
    R = []; reps = 5 if len(f) < 30 or 'no penalty' in k else 2
    for s in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=s).split(X, y): p[te] = mk().fit(X[tr][:, f], y[tr]).predict_proba(X[te][:, f])[:, 1]
        t = p >= .5; R.append((roc_auc_score(y, p), brier_score_loss(y, p), slope(y, p), (t & (y == 1)).sum()/y.sum(), (~t & (y == 0)).sum()/(y == 0).sum()))
        if s == 0 and 'ridge' in k: keep = p
    R = np.array(R); print('%-36s AUC %.3f +- %.3f  Brier %.3f  calibration slope %.2f  sensitivity %.1f%%  specificity %.1f%%' % (k, R[:, 0].mean(), R[:, 0].std(ddof=1), R[:, 1].mean(), R[:, 2].mean(), 100*R[:, 3].mean(), 100*R[:, 4].mean()))
print('\nridge model, out-of-fold, threshold and what it means'); 
for c in (.5, .2, .1, .05):
    t = keep >= c; se, sp = (t & (y == 1)).sum()/y.sum(), (~t & (y == 0)).sum()/(y == 0).sum(); fn = (~t & (y == 1)).sum(); print('threshold %.2f: sensitivity %.1f%% (%d of %d missed), specificity %.1f%%, PPV here %.0f%%, PPV at 1%% prevalence %.0f%%' % (c, 100*se, fn, y.sum(), 100*sp, 100*(t & (y == 1)).sum()/t.sum(), 100*.01*se/(.01*se+.99*(1-sp))))
g = np.random.default_rng(0); b = []
for _ in range(2000): i = g.integers(0, len(y), len(y)); b.append(roc_auc_score(y[i], keep[i]))
print('AUC 95%% bootstrap interval %.3f to %.3f' % tuple(np.percentile(b, [2.5, 97.5])))
print('\nhow many patients does the model need? (ridge, tested on the rest, 20 repeats)')
for n in (30, 60, 120, 300):
    r = []
    for s in range(20): i = np.random.default_rng(s).permutation(len(y)); tr, te = i[:n], i[n:]; p = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]; r.append(roc_auc_score(y[te], p))
    print(n, 'patients: AUC %.3f, lowest %.3f' % (np.mean(r), min(r)))
np.savetxt('breast-predictions.csv', np.c_[np.arange(len(y)), y, keep], fmt=['%d', '%d', '%.4f'], delimiter=',', header='row,malignant,probability', comments='')
