r"""
action_numerical.py
--------------------
Numerically illustrate the central message of Guo, Tao & Chen (ICLR 2025):
for an annealing curve, the ACTION can stay bounded / grow polynomially in the
mode separation r, while the log-Sobolev (LSI) constant of the target blows up
exponentially in r.

We use the Gaussian-convolution (heat-flow) curve of the paper's Example 1,

        rho_t = rho_0 * N(0, 2 S t I),     t in [0, 1],

whose action admits the closed-form bound (Example 1, part 2)

        A  <=  (S d / 2) * log(1 + 2 S / sigma^2),

INDEPENDENT of the number of components, their weights, and their means.
We verify this numerically in d = 1 for a two-mode mixture

        rho_0 = 1/2 N(-r, sigma^2) + 1/2 N(+r, sigma^2)

by computing, for each separation r, the action

        A  =  S * \int_0^S  I(p_s)  ds,      p_s = rho_0 * N(0, 2 s I),

where I(p_s) = E_{p_s}|| grad log p_s ||^2 is the Fisher information of the
s-smoothed density.  We contrast A(r) with a reference exponential curve
proportional to exp(r^2 / (2 sigma^2)) that tracks the LSI constant of a
two-well target (Eyring--Kramers / Schlichting 2019).

Outputs:
    figures/action_vs_separation.pdf
    figures/interpolation_curve.pdf

Dependencies: numpy, matplotlib only.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIGDIR, exist_ok=True)

SIGMA = 1.0          # per-mode standard deviation of rho_0
S = 50.0             # total convolution "budget"; 2S = 100 >> r^2 for r <= 6


def mixture_density(x, means, sig2):
    """Equal-weight Gaussian mixture density on a 1-D grid x."""
    w = 1.0 / len(means)
    p = np.zeros_like(x)
    for m in means:
        p += w * np.exp(-0.5 * (x - m) ** 2 / sig2) / np.sqrt(2 * np.pi * sig2)
    return p


def fisher_information(x, means, sig2):
    r"""I(p) = \int p(x) (d/dx log p(x))^2 dx for an equal-weight mixture,
    computed by a fine deterministic quadrature on the grid x."""
    w = 1.0 / len(means)
    comps = np.stack(
        [w * np.exp(-0.5 * (x - m) ** 2 / sig2) / np.sqrt(2 * np.pi * sig2)
         for m in means])
    p = comps.sum(axis=0)
    # d/dx of each Gaussian component is comp * (-(x-m)/sig2)
    dp = np.stack([comps[i] * (-(x - m) / sig2) for i, m in enumerate(means)]).sum(0)
    score = dp / np.maximum(p, 1e-300)
    dx = x[1] - x[0]
    return np.sum(p * score ** 2) * dx


def action_convolution_curve(r, n_s=240, grid_half=None, n_x=4000):
    r"""Numerically integrate A = S * \int_0^S I(p_s) ds, p_s = rho_0 * N(0,2sI)."""
    means = np.array([-r, +r])
    if grid_half is None:
        grid_half = r + 8.0 * np.sqrt(SIGMA ** 2 + 2 * S)
    x = np.linspace(-grid_half, grid_half, n_x)
    s_grid = np.linspace(1e-3, S, n_s)
    vals = np.empty_like(s_grid)
    for j, s in enumerate(s_grid):
        sig2_s = SIGMA ** 2 + 2.0 * s
        vals[j] = fisher_information(x, means, sig2_s)
    integral = np.trapezoid(vals, s_grid)
    return S * integral


def make_action_figure():
    rs = np.linspace(0.5, 6.0, 14)
    A_num = np.array([action_convolution_curve(r) for r in rs])
    A_bound = (S / 2.0) * np.log(1.0 + 2.0 * S / SIGMA ** 2) * np.ones_like(rs)
    # LSI reference for a symmetric two-well target ~ exp(barrier), barrier ~ r^2/(2 sigma^2)
    lsi_ref = np.exp(rs ** 2 / (2.0 * SIGMA ** 2))

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.semilogy(rs, A_num, "o-", color="tab:blue",
                label=r"action $\mathcal{A}(r)$ (numerical)")
    ax.semilogy(rs, A_bound, "--", color="tab:green",
                label=r"bound $\frac{Sd}{2}\log(1+\frac{2S}{\sigma^2})$")
    ax.semilogy(rs, lsi_ref, "-.", color="tab:red",
                label=r"exp. LSI/barrier proxy $\sim e^{\,r^2/2\sigma^2}$")
    ax.set_xlabel(r"mode separation $r$")
    ax.set_ylabel("value  (log scale)")
    ax.set_title("Action stays bounded while an exponential barrier proxy explodes")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "action_vs_separation.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)
    print("  numerical action range: [%.3f, %.3f]" % (A_num.min(), A_num.max()))
    print("  closed-form bound      : %.3f" % A_bound[0])
    print("  LSI ref at r=6         : %.3e" % lsi_ref[-1])
    return rs, A_num, A_bound


def make_interpolation_figure():
    """Cartoon of the interpolation curve pi_theta morphing the easy Gaussian
    pi_0 = N(0, 1/lambda0) into a far-separated bimodal target pi_1."""
    x = np.linspace(-8, 8, 1200)
    r = 4.0
    lam0 = 0.25  # pi_0 ~ N(0, 1/lam0) = N(0,4): wide, unimodal, easy
    thetas = [0.0, 0.35, 0.7, 1.0]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(thetas)))
    for theta, c in zip(thetas, colors):
        eta = theta
        lam = lam0 * (1 - theta)
        # unnormalized pi_theta propto exp(-eta V - lam/2 x^2), V=(x^2-r... use barrier
        V = (x ** 2 / (r ** 2) - 1.0) ** 2 * r ** 2  # double well, minima near +-r
        logp = -eta * V - 0.5 * lam * x ** 2
        logp -= logp.max()
        p = np.exp(logp)
        p /= np.trapezoid(p, x)
        ax.plot(x, p, color=c, lw=2,
                label=r"$\theta=%.2f$" % theta)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\pi_\theta(x)$")
    ax.set_title(r"Interpolation curve $\pi_\theta\propto e^{-\eta(\theta)V-\frac{\lambda(\theta)}{2}\|x\|^2}$")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "interpolation_curve.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    make_action_figure()
    make_interpolation_figure()
