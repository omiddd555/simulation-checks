"""How far do the two medians of a trial take you? GENERATED patients, compared with a published trial.

CheckMate 057 (Borghaei et al., N Engl J Med 373, 1627, 2015; doi 10.1056/NEJMoa1507643)
compared nivolumab (292 patients) with docetaxel (290). We do not have its patient data.
We generate patients from a few published numbers, then look at published numbers
that were NOT used. Every row written by this script is generated, not measured.

  python trial.py             results.json, 4000 generated trials per model
  python trial.py --one 7     one generated trial as generated-patients.csv (seed 7)

Needs numpy and scipy.
"""
import json
import sys
import numpy as np
from scipy import stats

N = (292, 290)                                     # nivolumab, docetaxel
# Published (March 18, 2015 database lock unless noted), from the abstract and the Results section
OS = dict(median=(12.2, 9.4), ci=((9.7, 15.0), (8.1, 10.7)), year=(51, 39), year_ci=((45, 56), (33, 45)), hr=.73, hr_ci96=(.59, .89), p=.002, deaths=413,
          m18=(39, 23), m18_ci=((34, 45), (19, 28)))          # 18 months: July 2, 2015 lock
PFS = dict(median=(2.3, 4.2), ci=((2.2, 3.3), (3.5, 4.9)), year=(19, 8), year_ci=((14, 23), (5, 12)), hr=.92, hr_ci95=(.77, 1.1), p=.39)
# Follow-up at the lock: at least 13.2 months (paper). Patients entered from November 2012 to December 2013,
# so we spread it evenly from 13.2 to 27.5 months. That spread is our assumption.
FOLLOW = (13.2, 27.5)


def km(t, d):
    o = np.argsort(t, kind="stable")
    t, d = t[o], d[o]
    s = np.cumprod(1 - d / np.arange(len(t), 0, -1))
    return t, d, s


def at(t, s, x):
    i = np.searchsorted(t, x, side="right") - 1
    return 1.0 if i < 0 else s[i]


def median_ci(t, d, z=1.96):
    """Median with the log-log interval of Brookmeyer and Crowley."""
    t, d, s = km(t, d)
    n = np.arange(len(t), 0, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.cumsum(np.where(n > 1, d / (n * (n - 1.0)), 0))
        w = np.log(-np.log(s))
        se = np.sqrt(g) / np.abs(np.log(s))
    lo, up = np.exp(-np.exp(w + z * se)), np.exp(-np.exp(w - z * se))
    first = lambda a: float(t[np.argmax(a <= .5)]) if (a <= .5).any() else np.nan
    return first(s), first(np.nan_to_num(lo, nan=1)), first(np.nan_to_num(up, nan=1))


def cox(t, d, x):
    """Hazard ratio of x = 1 against x = 0, its standard error, and the log-rank p value (one covariate, no ties)."""
    o = np.argsort(t, kind="stable")
    d, x = d[o].astype(bool), x[o].astype(float)
    n1 = np.cumsum(x[::-1])[::-1]
    n0 = np.cumsum((1 - x)[::-1])[::-1]
    n1, n0, y = n1[d], n0[d], x[d]
    b = 0.0
    for _ in range(30):
        q = n1 * np.exp(b) / (n1 * np.exp(b) + n0)
        step = (y - q).sum() / (q * (1 - q)).sum()
        b += step
        if abs(step) < 1e-10:
            break
    q0 = n1 / (n1 + n0)
    z = (y - q0).sum() / np.sqrt((q0 * (1 - q0)).sum())
    return np.exp(b), (q * (1 - q)).sum() ** -.5, 2 * stats.norm.sf(abs(z))


def weibull(median, year, at_=12.0):
    """Shape and scale that pass through the median and the 12-month rate."""
    k = np.log(-np.log(year / 100) / np.log(2)) / np.log(at_ / median)
    return k, median / np.log(2) ** (1 / k)


def generate(rng, arms, follow=FOLLOW):
    """arms: (shape, scale) for each group. Returns time in months, event flag, group (1 = nivolumab)."""
    t = np.concatenate([b * rng.weibull(k, n) for (k, b), n in zip(arms, N)])
    c = rng.uniform(*follow, sum(N))
    return np.minimum(t, c), t <= c, np.repeat([1, 0], N)


def summary(t, d, g):
    out = {}
    for a, k in ((1, "nivo"), (0, "doce")):
        m, lo, up = median_ci(t[g == a], d[g == a])
        T, _, S = km(t[g == a], d[g == a])
        out.update({f"{k}_median": m, f"{k}_lo": lo, f"{k}_up": up, f"{k}_year": 100 * at(T, S, 12)})
    hr, se, p = cox(t, d, g)
    out.update(hr=hr, hr_lo=hr * np.exp(-1.96 * se), hr_up=hr * np.exp(1.96 * se), p=p, events=int(d.sum()))
    return out


def study(arms, trials=4000, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(trials):
        t, d, g = generate(rng, arms)
        rows.append(summary(t, d, g))
    keys = rows[0].keys()
    a = {k: np.array([r[k] for r in rows], float) for k in keys}
    return {k: [float(np.nanmedian(v)), *(float(q) for q in np.nanpercentile(v, [2.5, 97.5]))] for k, v in a.items()} | {"power": float((a["p"] < .05).mean())}


def main():
    expo = lambda m: [(1.0, v / np.log(2)) for v in m]
    models = {
        "os_medians": dict(arms=expo(OS["median"]), used="two medians"),
        "pfs_medians": dict(arms=expo(PFS["median"]), used="two medians"),
        "pfs_shape": dict(arms=[weibull(m, y) for m, y in zip(PFS["median"], PFS["year"])], used="two medians and two 12-month rates")}
    out = dict(published=dict(os=OS, pfs=PFS), models={})
    for name, m in models.items():
        r = study(m["arms"])
        r["rate18"] = [100 * float(np.exp(-(18 / b) ** k)) for k, b in m["arms"]]
        r["rate12"] = [100 * float(np.exp(-(12 / b) ** k)) for k, b in m["arms"]]
        r["arms"], r["used"] = [list(map(float, a)) for a in m["arms"]], m["used"]
        out["models"][name] = r
        print(f"\n{name}: generated from {m['used']};  Weibull (shape, scale) {[(round(k,3), round(b,2)) for k,b in m['arms']]}")
        for k in ("hr", "hr_lo", "hr_up", "nivo_median", "nivo_lo", "nivo_up", "doce_median", "doce_lo", "doce_up", "nivo_year", "doce_year", "events", "p"):
            print(f"   {k:12s} {r[k][0]:8.3f}   middle 95% of trials {r[k][1]:.3f} to {r[k][2]:.3f}")
        print("   true rates at 12 and 18 months:", np.round(r["rate12"], 1), np.round(r["rate18"], 1))
    json.dump(out, open("results.json", "w"), indent=1)


if __name__ == "__main__":
    if "--one" in sys.argv:
        rng = np.random.default_rng(int(sys.argv[sys.argv.index("--one") + 1]))
        t, d, g = generate(rng, [(1.0, v / np.log(2)) for v in OS["median"]])
        with open("generated-patients.csv", "w") as f:
            f.write("# GENERATED DATA, not patients of CheckMate 057. Overall survival from two published medians.\nid,group,months,died\n")
            f.writelines(f"G{i+1:03d},{'nivolumab' if a else 'docetaxel'},{x:.2f},{int(e)}\n" for i, (x, e, a) in enumerate(zip(t, d, g)))
    else:
        main()
