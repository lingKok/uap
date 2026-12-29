#!/usr/bin/env python
"""make_theory_fig.py -- regenerate figs/theory_sat.pdf (Figure 1/3, minimal model).

Model (Proposition 1): per-coordinate, decoupled projected gradient ascent
    x_{t+1} = clip( x_t + eta*(mu_i + sigma*xi_t), -eps, +eps ),  x_0 = 0,
for T=200 steps, N=20,000 coordinates, mu_i ~ LogNormal(0, sigma_ln),
xi_t ~ N(0,1).  Several budgets eps are simulated; the closed forms are
    noiseless:  1 - F_mu(eps/(eta*T))
    drift noise: E_z[ 1 - F_mu( (eps - eta*sigma*sqrt(T)*z)_+ / (eta*T) ) ],
computed by Gauss-Hermite quadrature, and the scale-up level is sat_w :=
the noiseless saturation at eps_w = 0.05 (budget invariant, Proposition 2).

Run:  python theory/make_theory_fig.py [--out DIR]
Writes theory_sat.pdf + .png and prints the MAE over the budget grid.
"""
import argparse
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ETA = 0.01
T = 200
SIGMA_DRIFT = 0.1     # per-step noise scale sigma in the update
SIGMA_LN = 1.5        # lognormal shape of mu (median exp(0)=1)
N = 20000
EPS = np.linspace(0.05, 1.2, 25)


def lognorm_cdf(x, sigma_ln=SIGMA_LN):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = 0.5 * (1.0 + np.array([math.erf(math.log(v) / (sigma_ln * math.sqrt(2.0)))
                                      for v in x[pos]]))
    return out


def noiseless(eps, sigma_ln=SIGMA_LN):
    return 1.0 - lognorm_cdf(np.asarray(eps, dtype=float) / (ETA * T), sigma_ln)


def drift_noise(eps, sigma_ln=SIGMA_LN, sigma=SIGMA_DRIFT, n_q=80):
    """E_z[1 - F_mu((eps - eta*sigma*sqrt(T)*z)_+ / (eta*T))], Hermite quadrature."""
    xs, ws = np.polynomial.hermite.hermgauss(n_q)
    ws = ws / math.sqrt(math.pi)
    z = xs * math.sqrt(2.0)
    shift = 1.0 * eta_sigma_T(sigma) * z
    eps = np.atleast_1d(eps)
    out = []
    for e in eps:
        arg = np.maximum(0.0, e - shift) / (ETA * T)
        out.append(float(np.sum(ws * (1.0 - lognorm_cdf(arg, sigma_ln)))))
    return np.array(out)


def eta_sigma_T(sigma):
    return ETA * sigma * math.sqrt(T)


def simulate(eps_list, sigma=SIGMA_DRIFT, sigma_ln=SIGMA_LN, seed=0, n=N):
    """Simulate saturated fraction for every budget (N coordinates, T steps)."""
    rng = np.random.default_rng(seed)
    mu = rng.lognormal(0.0, sigma_ln, size=n)
    out = []
    for e in eps_list:
        x = np.zeros(n)
        for _ in range(T):
            g = mu + sigma * rng.standard_normal(n)
            x = np.clip(x + ETA * g, -e, e)
        out.append(float(np.mean(np.abs(x) >= e - 1e-4)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    _figs = os.path.join(ROOT, "icml2027", "figs")
    if not os.path.isdir(_figs) and os.path.isdir(os.path.join(ROOT, "paper", "figs")):
        _figs = os.path.join(ROOT, "paper", "figs")
    ap.add_argument("--out", default=_figs)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = simulate(EPS, seed=a.seed)
    nl = noiseless(EPS)
    dn = drift_noise(EPS)
    sat_w = float(noiseless(0.05))
    mae = float(np.mean(np.abs(dn - sim)))

    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    # The noiseless and drift-noise closed forms differ by <0.001 at these
    # parameters; only the drift-noise one is drawn (a separate dashed copy
    # would sit exactly underneath it, which a reader cannot see).
    ax.plot(EPS, dn, ls="-", lw=1.6, color="#1f77b4", zorder=2,
            label="Closed form (drift-noise; noiseless identical at these $\\sigma$)")
    ax.scatter(EPS, sim, s=16, color="#d62728", zorder=3,
               label="Direct (simulated, $n{=}20{,}000$)")
    ax.axhline(sat_w, ls=":", lw=1.3, color="#2ca02c", zorder=0,
               label=r"Scale-up level $\mathrm{sat}_w$")
    ax.set_xlabel(r"Budget $\epsilon$", fontsize=8.5)
    ax.set_ylabel("Saturation fraction", fontsize=8.5)
    ax.set_xlim(0.0, 1.25)
    ax.set_ylim(0.0, 1.02)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=6.2, frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, "theory_sat." + ext), dpi=200)
    print(f"sat_w={sat_w:.3f}  MAE(drift-noise vs sim, {len(EPS)} budgets)={mae:.3f}")
    print(f"wrote {os.path.join(a.out, 'theory_sat.pdf')}")


if __name__ == "__main__":
    main()
