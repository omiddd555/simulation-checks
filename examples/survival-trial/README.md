# Generated patients against a published lung cancer trial

**All patients here are generated.** We do not have the patient data of CheckMate 057 ([Borghaei et al., NEJM 2015](https://doi.org/10.1056/NEJMoa1507643)), and nothing in this folder stands in for it.

The question: if you build 582 patients from only two published medians, how many of the trial's other numbers come out right by themselves?

![Bands of 500 generated trials with the published numbers on top](figure.png)

| Held-back number | Paper | Generated |
|---|---:|---:|
| Overall survival, hazard ratio | 0.73 (96% interval 0.59 to 0.89) | 0.77 (95% interval 0.63 to 0.93) |
| Overall survival, deaths | 413 | 420 |
| Overall survival at 1 year | 51% / 39% | 51% / 41% |
| Progression-free, hazard ratio, from two medians | 0.92 | **1.82** |
| Progression-free, hazard ratio, 1-year rates added | 0.92 (0.77 to 1.1) | 0.93 (0.78 to 1.11) |

**What does not match:** for progression-free survival two medians are not enough; the real curves cross and the simple model does not know it. Adding two 1-year rates repairs the hazard ratio. The interval of the nivolumab median stays too wide (1.6 to 3.1 months against 2.2 to 3.3), probably because a real trial sees progression only on scan days.

Use such data to test code, an analysis plan or a sample size. They prove nothing about a drug. The spread of follow-up between 13.2 and 27.5 months is our own assumption.

```
python trial.py             # 4,000 generated trials per model, results.json
python trial.py --one 7     # one generated trial, generated-patients.csv
python figures.py
```

Needs numpy and scipy; matplotlib for the figure.

The same project with a live tool you can play with: [researchhub-ai.com](https://researchhub-ai.com/en/case-studies/synthetic-survival-trial-checkmate-057/).
