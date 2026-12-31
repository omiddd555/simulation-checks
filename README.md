# Simulations and analyses you can check

Eleven small research computations, each with an answer you can compare against something: an exact solution, a published experiment, or a brute-force optimum. Plus a tool that turns three meshes into an order of convergence and a GCI.

No sign-up and no hidden steps. Python 3; most examples need only numpy and scipy.

## The mesh tool

```
$ python gci/gci.py 0.97050 0.96854 0.96178 --r 2
observed order        1.786
extrapolated value    0.9713
GCI fine mesh         0.103 %
GCI medium mesh       0.356 %
asymptotic ratio      1.002   (should be close to 1)
```

Give it one reported quantity (Nusselt number, drag, peak stress, resonance wavelength) from a fine, a medium and a coarse mesh. It works for any solver, handles unequal refinement ratios (`--r21`, `--r32`), and warns you when the results oscillate or are outside the asymptotic range. It needs nothing beyond the standard library.

The numbers above are [NASA's worked example](https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html), and the tests check that the tool reproduces the published values. The method is Celik et al., *J. Fluids Eng.* 130 (2008) 078001.

The same check runs [in the browser](https://researchhub-ai.com/en/services/engineering-simulation/).

## What a mesh study cannot tell you

`examples/fin-wrong-boundary` solves a cooling fin with a known exact solution twice, once with the right condition at the tip and once with a wrong one:

| elements | right tip, largest error | wrong tip, largest error |
|---:|---:|---:|
| 10 | 0.086% | 26.6% |
| 20 | 0.021% | 26.6% |
| 40 | 0.005% | 26.6% |

Both converge. Only the comparison with a known answer shows that the second one is wrong.

## The examples

| Folder | Question | Result | Compared with | Needs |
|---|---|---|---|---|
| `fin-wrong-boundary` | Does refining the mesh find a wrong model? | No: 26.6% error on every mesh | Exact solution | numpy |
| `cavity-flow` | Lid-driven cavity, Re 100 to 1000 | Vortex strength at Re 1000 extrapolates to 0.1189 | Ghia, Ghia and Shin (1982): 0.1179 | numpy, scipy |
| `stress-concentration` | Hole in a plate, and a sharp corner | 3.150 at the hole; at the corner the stress never settles (2.55 to 8.89) | Peterson's fit: 3.149 | numpy, scipy |
| `spr-sensor` | Plasmon sensor: gold or silver? | Silver: figure of merit 5 times higher, sensitivity 22% lower | Exact Fresnel solution, Johnson and Christy (1972) data | numpy |
| `ieee33-capacitors` | Where do three capacitors go on the IEEE 33-bus feeder? | 132.37 kW; a swarm with 3,000 evaluations finds it in 18 of 30 runs | All 2,539,520 combinations solved | numpy |
| `mediation-power` | How often does a questionnaire study of 100 people find a mediation that is there? | 57% when reliability is about 0.65 | Synthetic data with a known truth | numpy |
| `breast-cancer-calibration` | Is a diagnostic model's probability true? | Moving the threshold from 0.50 to 0.10 takes missed cancers from 11 to 1, out of 212 | UCI Wisconsin data | scikit-learn |
| `argon-diffusion` | Self-diffusion of liquid argon at 90 K | 13 runs, 3 box sizes, corrected for box size | Published experiment | LAMMPS, numpy |
| `nsl-kdd` | How good is an intrusion detector really? | 78.3% on the official test set, 99.6% with a random split | Official NSL-KDD test set | the dataset, scikit-learn, xgboost |
| `rankine-exergy` | Where does a reheat steam cycle lose its exergy? | Mostly in the boiler | Steam properties from CoolProp | CoolProp |
| `arm-dynamics` | Shoulder and elbow torque in a reach | 20.8 N·m in 0.4 s, 11 N·m in 2 s | Segment data after Winter | numpy |

The first seven and `arm-dynamics` were run again from these files on 31 December 2026 (Python 3.13, numpy 2.6, scipy 1.18). `argon-diffusion`, `nsl-kdd` and `rankine-exergy` need LAMMPS, a dataset you download yourself, and CoolProp; their result files are included.

Each project has a page with figures, sources and limits: [sample projects](https://researchhub-ai.com/en/case-studies/).

## Run it

```
python gci/gci.py FINE MEDIUM COARSE --r 2
python -m unittest discover tests
cd examples/spr-sensor && python spr.py
```

Run each example from inside its own folder, because some read a data file next to the script. `cavity-flow` and `stress-concentration` take about a minute; `ieee33-capacitors` and `breast-cancer-calibration` take a few minutes.

## Found a mistake?

Open an issue with the numbers you got and the version of Python and numpy. A wrong number here matters more to us than a missing feature.

## Licence and data

The code is under the MIT licence. Optical constants in `spr-sensor` come from the refractiveindex.info database (CC0). The Wisconsin breast cancer data ship with scikit-learn (UCI, CC BY 4.0). NSL-KDD belongs to the Canadian Institute for Cybersecurity and is not included.

Made by [SimuThesis](https://researchhub-ai.com/en/), which builds and checks simulations and analyses for researchers.
