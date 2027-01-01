"""Can a questionnaire study be rebuilt from its correlation table? GENERATED respondents, compared with a published study.

Liang and Chen, PLoS ONE 20(3): e0319675, 2025 (doi 10.1371/journal.pone.0319675, CC BY), surveyed 818 working parents:
work-family conflict (WFC), parenting burnout (PB), self-compassion (SC), parent-child relationship (PC), number of children (NC).

USED to generate:  Table 1 (means, SDs, correlations), number of items, answer scale and Cronbach's alpha of each scale.
NOT used:          Table 2 (three regressions) and Table 3 (indirect effects). Those are the test.
Model A stops there. Model B also takes ONE number from Table 2, the interaction -0.24, and is then tested on the rest.
Every answer written by this script is generated, not given by a person.

  python survey.py            results.json, 2000 generated surveys per model
  python survey.py --one 7    one generated survey, item by item, as generated-answers.csv

Needs numpy.
"""
import json
import sys
import numpy as np

N = 818
NAMES = ["NC", "WFC", "PC", "PB", "SC"]
MEAN, SD = np.array([1.59, 3.05, 3.77, 2.05, 3.53]), np.array([.56, 1.53, .59, 1.15, .55])
CORR = np.array([[1, -.01, -.11, .07, -.04], [-.01, 1, -.41, .37, -.32], [-.11, -.41, 1, -.68, .56], [.07, .37, -.68, 1, -.50], [-.04, -.32, .56, -.50, 1]])
# items, lowest and highest answer, alpha (Instruments section). NC is a count, not a scale.
SCALE = {"WFC": (5, 1, 7, .87), "PC": (22, 1, 5, .87), "PB": (21, 0, 6, .96), "SC": (26, 1, 5, .86)}
# Table 2 (raw units) and Table 3, kept apart for the test
TABLE2 = {"PC1": dict(NC=(-.12, -3.50), WFC=(-.16, -12.79), R2=.18, F=87.65),
          "PC2": dict(NC=(-.07, -2.52), WFC=(-.07, -6.68), PB=(-.31, -22.55), R2=.49, F=264.40),
          "PB": dict(NC=(-.10, 1.75), WFC=(.16, 7.08), SC=(-.90, -14.43), INT=(-.24, -6.54), R2=.33, F=104.00)}
TABLE3 = {"low": (-.09, .01), "mean": (-.05, .008), "high": (-.008, .008)}
NC_P = np.array([.45, .51, .04])                   # 1, 2, 3 children: our choice, gives mean 1.59 and SD 0.57


class Survey:
    """Each scale is a latent trait plus item noise, rounded to whole answers inside the answer scale.
    The tuning loop only matches Table 1 and the alphas."""

    def __init__(s, inter=0.0, steps=14, seed=3):
        s.inter = inter
        s.mu = MEAN[1:].copy()
        al = np.array([SCALE[k][3] for k in NAMES[1:]])
        k = np.array([SCALE[q][0] for q in NAMES[1:]])
        s.a, s.e = np.sqrt(al) * SD[1:], np.sqrt(k * (1 - al)) * SD[1:]
        rel = np.sqrt(np.concatenate([[1], al]))
        s.L = CORR / np.outer(rel, rel)
        np.fill_diagonal(s.L, 1)
        rng = np.random.default_rng(seed)
        for it in range(steps):
            X, alpha = s.draw(rng, 60000, alpha=True)
            m, sd, r = X.mean(0), X.std(0), np.corrcoef(X.T)
            s.mu += MEAN[1:] - m[1:]
            true = alpha * sd[1:] ** 2
            s.a *= np.sqrt(al * SD[1:] ** 2 / true)
            s.e *= np.sqrt((1 - al) * SD[1:] ** 2 / ((1 - alpha) * sd[1:] ** 2))
            s.L += (CORR - r) / np.outer(rel, rel) * (1 - np.eye(5))
        s.fit = dict(mean=m.tolist(), sd=sd.tolist(), corr=r.tolist(), alpha=alpha.tolist())

    def draw(s, rng, n, alpha=False, items=False):
        w, v = np.linalg.eigh(s.L)
        Z = rng.standard_normal((n, 5)) @ (v * np.sqrt(np.maximum(w, 1e-9))).T
        edges = np.sqrt(2) * np.array([_erfinv(2 * c - 1) for c in np.cumsum(NC_P)[:-1]])
        out, al, it = [1.0 + np.searchsorted(edges, Z[:, 0])], [], []
        if s.inter:                                # burnout also gets the product of conflict and self-compassion
            Z[:, 3] += s.inter * (Z[:, 1] * Z[:, 4] - s.L[1, 4])
        for j, k in enumerate(NAMES[1:]):
            ni, lo, up, _ = SCALE[k]
            x = s.mu[j] + s.a[j] * Z[:, j + 1, None] + s.e[j] * rng.standard_normal((n, ni))
            x = np.clip(np.rint(x), lo, up)
            out.append(x.mean(1))
            if alpha:
                al.append(ni / (ni - 1) * (1 - x.var(0).sum() / x.sum(1).var()))
            if items:
                it.append(x.astype(int))
        X = np.column_stack(out)
        return (X, np.array(al)) if alpha else (X, it) if items else X


def _erfinv(y):
    from statistics import NormalDist
    return NormalDist().inv_cdf((y + 1) / 2) / np.sqrt(2)


def ols(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    G = np.linalg.inv(X.T @ X)
    b = G @ X.T @ y
    e = y - X @ b
    p = X.shape[1] - 1
    s2 = e @ e / (len(y) - p - 1)
    r2 = 1 - e @ e / ((y - y.mean()) ** 2).sum()
    return b[1:], (b / np.sqrt(s2 * np.diag(G)))[1:], r2, r2 / p / ((1 - r2) / (len(y) - p - 1))


def analyse(X):
    """The three regressions of Table 2 and the indirect effects of Table 3, in the units of the paper."""
    NC, WFC, PC, PB, SC = X.T
    w, c = WFC - WFC.mean(), SC - SC.mean()
    out = {}
    for name, y, cols, lab in (("PC1", PC, [NC, WFC], ["NC", "WFC"]), ("PC2", PC, [NC, WFC, PB], ["NC", "WFC", "PB"]),
                               ("PB", PB, [NC, w, c, w * c], ["NC", "WFC", "SC", "INT"])):
        b, t, r2, F = ols(y, cols)
        out.update({f"{name}.{l}": v for l, v in zip(lab, b)})
        out.update({f"{name}.{l}.t": v for l, v in zip(lab, t)})
        out[f"{name}.R2"], out[f"{name}.F"] = r2, F
    sd = SC.std(ddof=1)
    for lab, z in (("low", -sd), ("mean", 0), ("high", sd)):
        slope = out["PB.WFC"] + out["PB.INT"] * z
        out["slope." + lab], out["ind." + lab] = slope, slope * out["PC2.PB"]
    return out


def study(sv, trials=2000, seed=11):
    rng = np.random.default_rng(seed)
    rows = [analyse(sv.draw(rng, N)) for _ in range(trials)]
    return {k: [float(np.median(v)), *(float(q) for q in np.percentile(v, [2.5, 97.5])), float(np.std(v))] for k in rows[0] for v in [np.array([r[k] for r in rows])]}


def find_interaction(target=-.24):
    """Model B: the one extra number. Secant search for the latent product term that gives the published interaction."""
    f = lambda c: analyse(Survey(c).draw(np.random.default_rng(5), 200000))["PB.INT"] - target
    c0, c1 = -.1, -.2
    f0, f1 = f(c0), f(c1)
    for _ in range(4):
        c0, f0, c1 = c1, f1, c1 - f1 * (c1 - c0) / (f1 - f0)
        f1 = f(c1)
    return c1


def main():
    out = dict(table2=TABLE2, table3=TABLE3, models={})
    for name, sv in (("A", Survey()), ("B", Survey(find_interaction()))):
        r = study(sv)
        out["models"][name] = dict(result=r, fit=sv.fit, inter=float(sv.inter))
        print(f"\nModel {name}  (latent product term {sv.inter:.3f})")
        print("  Table 1 reproduced: largest gap in r", np.round(np.abs(np.array(sv.fit['corr']) - CORR).max(), 3), " mean", np.round(sv.fit["mean"], 2), " sd", np.round(sv.fit["sd"], 2), " alpha", np.round(sv.fit["alpha"], 2))
        for eq, t in TABLE2.items():
            for k, v in t.items():
                if isinstance(v, tuple):
                    a, b = r[f"{eq}.{k}"], r[f"{eq}.{k}.t"]
                    print(f"  {eq:4s}{k:4s} paper {v[0]:6.2f} (t {v[1]:6.2f})   generated {a[0]:6.3f} [{a[1]:.3f}, {a[2]:.3f}]  t {b[0]:6.2f} [{b[1]:.1f}, {b[2]:.1f}]")
                else:
                    a = r[f"{eq}.{k}"]
                    print(f"  {eq:4s}{k:4s} paper {v:6.2f}              generated {a[0]:6.3f} [{a[1]:.3f}, {a[2]:.3f}]")
        for k, v in TABLE3.items():
            a = r["ind." + k]
            print(f"  indirect effect, {k:4s} self-compassion: paper {v[0]:6.3f} (SE {v[1]})   generated {a[0]:6.3f} [{a[1]:.3f}, {a[2]:.3f}] SE {a[3]:.3f};  slope {r['slope.'+k][0]:.3f}")
    json.dump(out, open("results.json", "w"), indent=1)


if __name__ == "__main__":
    if "--one" in sys.argv:
        X, items = Survey().draw(np.random.default_rng(int(sys.argv[sys.argv.index("--one") + 1])), N, items=True)
        head = ["children"] + [f"{k}{i+1}" for k, v in zip(NAMES[1:], items) for i in range(v.shape[1])]
        M = np.column_stack([X[:, 0].astype(int)] + items)
        with open("generated-answers.csv", "w") as f:
            f.write("# GENERATED DATA (model A), not the answers of the 818 parents of Liang and Chen (2025)\nid," + ",".join(head) + "\n")
            f.writelines(f"G{i+1:03d}," + ",".join(map(str, r)) + "\n" for i, r in enumerate(M))
    else:
        main()
