# Light leaking out of a photonic crystal fibre, by two methods

The leakage of a crystal fibre sits in the eighth decimal place of its effective index. A poor absorbing layer multiplies it without any warning. So we computed it twice, with two codes that share nothing:

- `multipole.py`, the multipole method rewritten from the equations of [White et al. (2002)](https://doi.org/10.1364/JOSAB.19.002322)
- `pcf.py`, a full-vector finite element solver with third-order edge elements and a cylindrical absorbing layer

![Seven modes, the comparison and a loss sweep](figure.png)

Imaginary part of the index, six holes, pitch 6.75 µm, diameter 5 µm, wavelength 1.45 µm:

| Mode | Paper, order 5 | Multipole, order 5 | Multipole, converged | Finite elements |
|---:|---:|---:|---:|---:|
| 1 | 3.15×10⁻⁸ | 3.151×10⁻⁸ | 3.1945×10⁻⁸ | 3.1945×10⁻⁸ |
| 2 | 4.986×10⁻⁷ | 4.986×10⁻⁷ | 5.3108×10⁻⁷ | 5.3109×10⁻⁷ |
| 3 | 9.929×10⁻⁷ | 9.929×10⁻⁷ | 9.7309×10⁻⁷ | 9.7308×10⁻⁷ |
| 4 | 1.374×10⁻⁶ | 1.374×10⁻⁶ | 1.4165×10⁻⁶ | 1.4165×10⁻⁶ |
| 5 | 2.22×10⁻⁵ | 2.218×10⁻⁵ | 2.1566×10⁻⁵ | 2.1566×10⁻⁵ |
| 6 | 1.577×10⁻⁵ | 1.577×10⁻⁵ | 1.5915×10⁻⁵ | 1.5915×10⁻⁵ |
| 7 | 9.337×10⁻⁶ | 9.337×10⁻⁶ | 8.7313×10⁻⁶ | 8.7314×10⁻⁶ |

At the order used in the paper the multipole code returns the printed digits. It also returns the convergence table of [Kuhlmey et al. (2002)](https://doi.org/10.1364/JOSAB.19.002331) from order 3 to 9. With a higher order some leakages move by up to 7%, and the finite element code lands on the converged value to within 0.01%.

**What does not match:** for mode 5 the paper prints a real part of 1.430175. Both methods here give 1.4304, while the imaginary part of the same row agrees. We think it is a slip in print, but we cannot be certain.

```
python pcf.py                  # three meshes, pcf-results.json
python multipole.py            # both tables of the papers
python multipole.py --sweep    # loss with one, two and three rings of holes
python multipole.py --fields   # the mode pictures
python figures.py
```

Needs numpy and scipy, plus scikit-fem and gmsh for `pcf.py`; matplotlib for the figure.

The same project with a live tool you can play with: [researchhub-ai.com](https://researchhub-ai.com/en/case-studies/photonic-crystal-fiber-leakage-benchmark/).
