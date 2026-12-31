"""A finer mesh does not find a wrong model.

Straight cooling fin, base at 1, ambient at 0, parameter mL = 2, insulated tip.
Exact solution: theta(x) = cosh(m (L - x)) / cosh(m L).
Linear finite elements on 10, 20 and 40 elements, once with the right tip condition and once
with a wrong one (tip held at ambient). The wrong model converges too, to the wrong answer.

    python fin.py
"""
import numpy as np

ML = 2.0


def solve(n, wrong_tip):
    h = 1 / n
    k = np.array([[1, -1], [-1, 1]]) / h + ML ** 2 * h / 6 * np.array([[2, 1], [1, 2]])
    a = np.zeros((n + 1, n + 1))
    for e in range(n):
        a[e:e + 2, e:e + 2] += k
    b = np.zeros(n + 1)
    fixed = [(0, 1.0)] + ([(n, 0.0)] if wrong_tip else [])
    for i, value in fixed:
        a[i, :] = 0
        a[i, i], b[i] = 1, value
    return np.linspace(0, 1, n + 1), np.linalg.solve(a, b)


def largest_error(n, wrong_tip):
    x, t = solve(n, wrong_tip)
    return 100 * np.abs(t - np.cosh(ML * (1 - x)) / np.cosh(ML)).max()


if __name__ == "__main__":
    print("largest temperature error, % of the base-to-ambient difference")
    print("elements   right tip   wrong tip")
    for n in (10, 20, 40):
        print(f"{n:8d}   {largest_error(n, False):8.3f}%   {largest_error(n, True):8.1f}%")
