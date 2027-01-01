# The nerve impulse of 1952, recomputed

Hodgkin and Huxley solved their nerve equations with a hand-cranked calculator and printed the results in Table 4 of [their paper](https://doi.org/10.1113/jphysiol.1952.sp004764). This folder solves the same equations with the constants of their Table 3 and puts the two side by side. Nothing is fitted.

![Membrane voltage and the gap from Table 4](figure.png)

| Quantity | Paper | Here |
|---|---:|---:|
| Peak voltage, 15 mV jolt, 6.3 °C (mV) | 105.4 | 105.41 |
| Fall time, 15 mV jolt, 6.3 °C (ms) | 2.21 | 2.208 |
| Peak conductance, 7 mV jolt, 6.3 °C (mS/cm²) | 33.4 | 33.37 |
| Speed of the impulse, 18.5 °C (m/s) | 18.8 | 18.73 |

Over 36 numbers the median gap is 0.13% and the largest 0.9%. The seven delays between the peaks of voltage and conductance are left out of that count because they are close to zero; the largest difference there is 0.008 ms.

**What does not match:** the speed measured on the fibre was 21.2 m/s. The 1952 model and this code both fall short of it, so that gap belongs to the model.

![The impulse running along 12 cm of fibre](impulse.gif)

```
python nerve.py              # tables and hh-results.json, under a minute
python nerve.py --frames     # also the frames for the animation
python figures.py
```

Needs numpy and scipy; matplotlib and pillow for the figures.

The same project with a live tool you can play with: [researchhub-ai.com](https://researchhub-ai.com/en/case-studies/hodgkin-huxley-nerve-impulse-1952-paper/).
