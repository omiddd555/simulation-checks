"""Grid convergence from three meshes: observed order, Richardson extrapolation and GCI.

    python gci.py FINE MEDIUM COARSE --r 2
    python gci.py 48.62 48.11 46.35 --r 2
    python gci.py FINE MEDIUM COARSE --r21 1.5 --r32 1.6

Works for any solver: give one reported quantity (Nusselt number, drag, peak stress, resonance
wavelength) computed on three meshes. No dependencies beyond the Python standard library.

Method: Celik et al., "Procedure for estimation and reporting of uncertainty due to
discretization in CFD applications", J. Fluids Eng. 130 (2008) 078001.
"""
import argparse
import math
from dataclasses import dataclass


@dataclass
class Result:
    order: float          # observed order of convergence
    extrapolated: float   # value extrapolated to zero element size
    gci_fine: float       # relative uncertainty of the fine mesh (0.01 = 1 %)
    gci_medium: float
    asymptotic: float     # close to 1 when the meshes are in the asymptotic range
    oscillating: bool     # differences change sign: do not trust the order


def gci(fine, medium, coarse, r21=2.0, r32=None, safety=1.25):
    """Three results from fine to coarse; r21 = h_medium/h_fine, r32 = h_coarse/h_medium."""
    r32 = r21 if r32 is None else r32
    if min(r21, r32) <= 1:
        raise ValueError("refinement ratios must be greater than 1")
    e21, e32 = medium - fine, coarse - medium
    if e21 == 0 or e32 == 0:
        raise ValueError("two meshes gave the same value; the order cannot be computed")
    if fine == 0 or medium == 0:
        raise ValueError("a relative uncertainty needs non-zero results")
    ratio = e32 / e21
    sign = -1 if ratio < 0 else 1
    p = 1.0
    for _ in range(200):
        try:
            q = 0.0 if r21 == r32 else math.log((r21 ** p - sign) / (r32 ** p - sign))
        except (ValueError, ZeroDivisionError):
            raise ValueError("no order fits these three values") from None
        p = abs(math.log(abs(ratio)) + q) / math.log(r21)
    if p == 0:
        raise ValueError("the results do not converge: both differences are equal")
    f21 = r21 ** p - 1
    g21 = safety * abs(e21 / fine) / f21
    g32 = safety * abs(e32 / medium) / (r32 ** p - 1)
    return Result(p, fine - e21 / f21, g21, g32, g32 / (r21 ** p * g21), ratio < 0)


def report(res, r21):
    lines = [
        f"observed order        {res.order:.3f}",
        f"extrapolated value    {res.extrapolated:.6g}",
        f"GCI fine mesh         {100 * res.gci_fine:.3f} %",
        f"GCI medium mesh       {100 * res.gci_medium:.3f} %",
        f"asymptotic ratio      {res.asymptotic:.3f}   (should be close to 1)",
    ]
    if res.oscillating:
        lines.append("WARNING: the results oscillate. Add a fourth mesh before you report an order.")
    elif abs(res.asymptotic - 1) > 0.1:
        lines.append("WARNING: not in the asymptotic range. Refine again before you report a GCI.")
    elif not 0.5 < res.order < 4.5:
        lines.append("WARNING: unusual order. Check mesh quality and solver settings.")
    return "\n".join(lines)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Grid convergence index from three meshes")
    a.add_argument("values", type=float, nargs=3, metavar=("FINE", "MEDIUM", "COARSE"))
    a.add_argument("--r", type=float, default=2.0, help="one refinement ratio for both steps (default 2)")
    a.add_argument("--r21", type=float, help="medium/fine element size, if the two ratios differ")
    a.add_argument("--r32", type=float, help="coarse/medium element size, if the two ratios differ")
    a.add_argument("--safety", type=float, default=1.25)
    o = a.parse_args()
    r21, r32 = o.r21 or o.r, o.r32 or o.r
    try:
        print(report(gci(*o.values, r21, r32, o.safety), r21))
    except ValueError as err:
        a.exit(2, f"error: {err}\n")
