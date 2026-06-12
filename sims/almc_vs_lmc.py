r"""
almc_vs_lmc.py
--------------
Additional-task experiment for the ECE 273 writeup of Guo, Tao & Chen
(ICLR 2025).  Two questions:

  (Q1) On a well-separated bimodal target, does plain Langevin Monte Carlo
       (LMC, single temperature) get stuck in one mode while annealed LMC
       (ALMC) recovers the correct bimodal law?

  (Q2) For ALMC, how does the number of oracle calls M needed to reach KL
       accuracy epsilon^2 actually scale with epsilon?  The paper proves the
       sufficient bound M = O~(d beta^2 A^2 / epsilon^6).  We measure the
       empirical exponent alpha in  M ~ epsilon^{-alpha}  and ask whether the
       practical exponent is < 6 (i.e. the worst-case bound is loose).

Target (1-D):  pi(x) ∝ exp(-V(x)),   V(x) = A0 * (x^2 - 1)^2  (double well,
minima at x = ±1, barrier height A0 at x = 0).

ALMC uses the paper's interpolation curve (Eq. 5)
        pi_theta ∝ exp(-eta(theta) V - (lambda(theta)/2) x^2),
with schedule eta(theta) = theta, lambda(theta) = lam0 (1 - theta), so that
pi_0 = N(0, 1/lam0) is sampled exactly and pi_1 = pi.  Each annealing step is
the exact exponential integrator of Algorithm 1, with the per-step constants
Lambda0, H, Lambda1 evaluated by Gauss-Legendre quadrature.

For each total number of steps M we couple the horizon T to M by the
optimal rule T = kappa * M^{1/3} (which balances the continuous-time error
A/(4T) ~ 1/T against the discretization error ~ beta^2 d T^2 / M; see the
writeup §4.3), so that KL ~ M^{-1/3} is the theoretical best case for this
scheme -- exactly the M ~ epsilon^{-6} prediction.  We then fit the realized
(M, KL) pairs.

Outputs:
    figures/almc_vs_lmc_double_well.pdf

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

RNG = np.random.default_rng(0)

# ---------------------------------------------------------------- target ----
A0 = 6.0                      # barrier height of the double well
CLIP = 6.0                    # confine the cubic drift so rare outliers can't blow up
def V(x):      return A0 * (x ** 2 - 1.0) ** 2
def gradV(x):  return A0 * 4.0 * x * (x ** 2 - 1.0)

# true (normalized) target on a fine grid, used as ground truth for KL
XG = np.linspace(-CLIP, CLIP, 2400)
DXG = XG[1] - XG[0]
_logpi = -V(XG); _logpi -= _logpi.max()
PI_TRUE = np.exp(_logpi); PI_TRUE /= np.trapezoid(PI_TRUE, XG)

# ----------------------------------------------------------- annealing curve
LAM0 = 6.0                    # pi_0 = N(0, 1/LAM0)
def eta(th):     return th
def lam(th):     return LAM0 * (1.0 - th)

# Gauss-Legendre nodes/weights on [-1,1] (8 point) for per-step integrals
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
def _quad(f, a, b):
    xm = 0.5 * (b - a) * _GL_X + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(_GL_W * f(xm))


def almc_constants(th_lo, th_hi, T):
    """Lambda0, H, Lambda1 for the exponential-integrator step on
    [th_lo, th_hi] with total horizon T (Algorithm 1)."""
    # Lambda0(th', th) = exp(-T \int_th^th' lam(u) du),  here th'=th_hi, th=th_lo
    Lam0 = np.exp(-T * _quad(lam, th_lo, th_hi))
    # H(th',th) = T \int_th^th' eta(u) Lambda0(u, th') du
    H = T * _quad(lambda u: eta(u) * np.exp(-T * np.array(
        [_quad(lam, ui, th_hi) for ui in np.atleast_1d(u)])), th_lo, th_hi)
    # Lambda1(th',th) = sqrt( 2T \int_th^th' Lambda0^2(u, th') du )
    inner = 2.0 * T * _quad(lambda u: np.exp(-2.0 * T * np.array(
        [_quad(lam, ui, th_hi) for ui in np.atleast_1d(u)])), th_lo, th_hi)
    Lam1 = np.sqrt(max(inner, 0.0))
    return Lam0, H, Lam1


def run_almc(M, T, n_particles=8000, rng=None):
    """Run Algorithm 1 with M uniform annealing steps; return output samples."""
    rng = rng or RNG
    x = rng.normal(0.0, 1.0 / np.sqrt(LAM0), size=n_particles)  # x ~ pi_0
    ths = np.linspace(0.0, 1.0, M + 1)
    for ell in range(1, M + 1):
        Lam0, H, Lam1 = almc_constants(ths[ell - 1], ths[ell], T)
        xi = rng.normal(size=n_particles)
        x = Lam0 * x - H * gradV(x) + Lam1 * xi
        np.clip(x, -CLIP, CLIP, out=x)
    return x


def run_lmc(M, h, n_particles=8000, rng=None, x0=1.0):
    """Plain LMC at the target temperature, started from a single mode."""
    rng = rng or RNG
    x = np.full(n_particles, x0) + 0.05 * rng.normal(size=n_particles)
    for _ in range(M):
        x = x - h * gradV(x) + np.sqrt(2.0 * h) * rng.normal(size=n_particles)
        np.clip(x, -CLIP, CLIP, out=x)
    return x


def kl_to_truth(samples, bw=0.12):
    """Estimate KL(pi || nu) where nu is a kernel-smoothed density of samples."""
    # Gaussian-KDE evaluated on XG (vectorized, modest bandwidth)
    s = samples[(samples > XG[0]) & (samples < XG[-1])]
    if len(s) < 50:
        return np.nan
    diff = (XG[:, None] - s[None, :]) / bw
    nu = np.exp(-0.5 * diff ** 2).sum(1) / (len(s) * bw * np.sqrt(2 * np.pi))
    nu = np.maximum(nu, 1e-12)
    nu /= np.trapezoid(nu, XG)
    integrand = PI_TRUE * (np.log(np.maximum(PI_TRUE, 1e-12)) - np.log(nu))
    return float(np.trapezoid(integrand, XG))


def main():
    # ---- Q1: ALMC vs LMC density recovery at a matched budget --------------
    M_show = 1500
    T_show = 2.5 * M_show ** (1.0 / 3.0)
    almc_s = run_almc(M_show, T_show, n_particles=12000)
    lmc_s = run_lmc(M_show, h=0.01, n_particles=12000, x0=1.0)

    # ---- Q2: empirical scaling of M vs epsilon for ALMC --------------------
    Ms = np.array([60, 120, 240, 480, 960, 1920, 3840])
    kappa = 2.5
    kls = []
    for M in Ms:
        T = kappa * M ** (1.0 / 3.0)
        # average KL over a few independent runs to reduce MC noise
        vals = [kl_to_truth(run_almc(M, T, n_particles=8000,
                                     rng=np.random.default_rng(100 + k)))
                for k in range(3)]
        kls.append(np.mean(vals))
        print("M=%5d  T=%6.2f  KL=%.4f" % (M, T, kls[-1]))
    kls = np.array(kls)
    eps = np.sqrt(np.maximum(kls, 1e-12))           # epsilon = sqrt(KL)

    # fit log M = alpha * log(1/eps) + c  (only over the monotone-decreasing part)
    good = np.isfinite(kls) & (kls > 0)
    lx = np.log(1.0 / eps[good])
    ly = np.log(Ms[good].astype(float))
    alpha, c = np.polyfit(lx, ly, 1)
    print("fitted empirical exponent alpha = %.2f  (theory: 6)" % alpha)

    # ---- plot --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))

    ax = axes[0]
    ax.plot(XG, PI_TRUE, "k-", lw=2, label=r"target $\pi$")
    for s, lab, col in [(almc_s, "ALMC", "tab:blue"), (lmc_s, "LMC", "tab:red")]:
        diff = (XG[:, None] - s[None, :]) / 0.12
        nu = np.exp(-0.5 * diff ** 2).sum(1) / (len(s) * 0.12 * np.sqrt(2 * np.pi))
        nu /= np.trapezoid(nu, XG)
        ax.plot(XG, nu, col, lw=1.8, label=lab)
    ax.set_xlabel(r"$x$"); ax.set_ylabel("density")
    ax.set_title(r"Recovery of $\pi\propto e^{-A_0(x^2-1)^2}$ ($M=%d$)" % M_show)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.25)

    ax = axes[1]
    ax.loglog(eps[good], Ms[good], "o", color="tab:blue", label="ALMC (measured)")
    xx = np.linspace(eps[good].min(), eps[good].max(), 50)
    ax.loglog(xx, np.exp(c) * xx ** (-alpha), "--", color="tab:blue",
              label=r"fit $M\propto\varepsilon^{-%.1f}$" % alpha)
    ax.loglog(xx, Ms[good][0] * (xx / eps[good][0]) ** (-6.0), ":",
              color="tab:gray", label=r"theory $\varepsilon^{-6}$")
    ax.set_xlabel(r"accuracy $\varepsilon=\sqrt{\mathrm{KL}}$")
    ax.set_ylabel("# oracle calls $M$")
    ax.set_title("Empirical complexity exponent")
    ax.legend(fontsize=8); ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    out = os.path.join(FIGDIR, "almc_vs_lmc_double_well.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)
    print("ALMC KL=%.4f   LMC KL=%.4f" %
          (kl_to_truth(almc_s), kl_to_truth(lmc_s)))
    return alpha


if __name__ == "__main__":
    main()
