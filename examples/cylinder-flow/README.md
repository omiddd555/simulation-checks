# Vortices behind a cylinder, against the 1996 benchmark

Schäfer and Turek collected solutions from seventeen research groups and published accepted ranges for the forces on a cylinder in a channel ([1996](https://doi.org/10.1007/978-3-322-89849-4_39)). `cylinder.py` is a small finite element solver of our own (Taylor-Hood elements on curved triangles, implicit second-order time stepping) put to that test.

![Vorticity and our numbers inside the published ranges](figure.png)

| Quantity | 1996 range | Later, much finer | Here |
|---|---:|---:|---:|
| Drag, Re 20, steady | 5.57 to 5.59 | 5.57954 | 5.57953 |
| Lift, Re 20, steady | 0.0104 to 0.0110 | 0.010619 | 0.010619 |
| Pressure drop, Re 20 | 0.1172 to 0.1176 | 0.11752 | 0.11753 |
| Peak drag, Re 100 | 3.22 to 3.24 | 3.2271 | 3.2274 |
| Peak lift, Re 100 | 0.99 to 1.01 | 0.9866 | 0.9866 |
| Strouhal number | 0.295 to 0.305 | 0.3019 | 0.3018 |
| Pressure drop, Re 100 | 2.46 to 2.50 | | 2.486 |

The later values are from the [FEATFLOW benchmark pages](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow.html) and, for the peaks at Re 100, from their solution with 667,264 unknowns as quoted in Table 3 of [Fu (2018)](https://arxiv.org/abs/1808.04669).

**What does not match:** our peak lift is just below the 1996 range. The much finer later solution gives the same 0.9866. It took a fine mesh to get there: with 13,188, 25,960, 50,142 and 101,280 unknowns the peak was 0.922, 0.974, 0.986 and 0.987. The coarsest picture looks just as good.

![One shedding cycle](wake.gif)

```
python cylinder.py steady                                  # three meshes, about a minute
python cylinder.py shed --h 0.7 --dt 0.000333333           # Re 100 on the finest mesh, about 45 minutes
python cylinder.py shed --h 1 --dt 0.0005                  # the next one, ten minutes or more
python cylinder.py shed --h 1.4 --dt 0.0005 --t 9 --save frames-100.npz   # fields for the pictures
python figures.py
```

Needs numpy, scipy, scikit-fem and gmsh; matplotlib and pillow for the figures. `shed-*.json` are the results of our runs.

The same project with a live tool you can play with: [researchhub-ai.com](https://researchhub-ai.com/en/case-studies/flow-around-cylinder-schafer-turek-benchmark/).
