# What a correlation table contains, and what it does not

**All answers here are generated.** They are not the answers of the 818 working parents surveyed by [Liang and Chen, PLoS ONE 20(3): e0319675 (2025)](https://doi.org/10.1371/journal.pone.0319675), whose article is CC BY.

`survey.py` builds 818 questionnaires, item by item, from the paper's table of means, standard deviations and correlations and the reliability of each scale. The regressions and indirect effects of the paper are kept out and used as the test.

![Held-back numbers under two models](figure.png)

| Held-back number | Paper | A: table only | B: plus the interaction |
|---|---:|---:|---:|
| Conflict on relationship | −0.16 | −0.159 | −0.159 |
| Burnout on relationship | −0.31 | −0.312 | −0.311 |
| Interaction, conflict × self-compassion | −0.24 | **−0.002** | given |
| Indirect effect, low self-compassion | −0.09 | −0.055 | −0.091 |
| Indirect effect, high self-compassion | −0.008 | −0.054 | −0.009 |
| F of the burnout model | 104.0 | 89.2 | 103.7 |

The plain regressions follow from the correlation table. The interaction does not: no correlation table contains it. Anyone who generates data from a correlation table alone and then "confirms" a moderator has a problem.

**What does not match:** the coefficient of number of children on burnout is +0.11 here and −0.10 in the printed table. The t value in the same row is positive and the interval runs from −0.01 to 0.22, so the sign seems to have slipped in print.

The distribution of the number of children is our own choice, and the skew of the real answers is unknown.

```
python survey.py            # 2,000 generated surveys per model, results.json
python survey.py --one 7    # one survey, generated-answers.csv
python figures.py
```

Needs numpy; matplotlib for the figure.

The same project with a live tool you can play with: [researchhub-ai.com](https://researchhub-ai.com/en/case-studies/synthetic-questionnaire-moderated-mediation-paper/).
