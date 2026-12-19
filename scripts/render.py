"""Render out/frame_*.bin from src/hybrid.cpp into frames/f_*.png."""

import glob
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Must match NX, NZ, NPOUT in src/hybrid.cpp.
NX, NZ, NPOUT = 24, 48, 15000
# Phase boundaries in t; 16 and 22 are RAMP_T0 and RAMP_T1 in src/hybrid.cpp.
T_MERGE, T_COMPRESS, T_SUSTAIN = 14, 16, 22
files = sorted(glob.glob("out/frame_*.bin"))
os.makedirs("frames", exist_ok=True)


def load(fn):
    d = np.fromfile(fn, dtype=np.float32)
    t = d[0]
    o = 1
    den = d[o : o + NX * NZ].reshape(NZ, NX)
    o += NX * NZ
    bz = d[o : o + NX * NZ].reshape(NZ, NX)
    o += NX * NZ
    bx = d[o : o + NX * NZ].reshape(NZ, NX)
    o += NX * NZ
    pp = d[o : o + NPOUT * 4].reshape(NPOUT, 4)
    return t, den, bz, bx, pp


def flux(bx, bz):
    # stream function for in-plane field lines: dpsi/dz=Bx, dpsi/dx=-Bz
    psi = np.zeros((NZ, NX))
    psi[0, 1:] = -np.cumsum(0.5 * (bz[0, 1:] + bz[0, :-1]))
    for k in range(1, NZ):
        psi[k] = psi[k - 1] + 0.5 * (bx[k] + bx[k - 1])
    return psi


plt.rcParams.update(
    {
        "figure.facecolor": "#07060d",
        "axes.facecolor": "#07060d",
        "axes.edgecolor": "#3a3560",
        "text.color": "#c9c4e8",
        "axes.labelcolor": "#8f89b8",
        "xtick.color": "#6f6a94",
        "ytick.color": "#6f6a94",
        "font.family": "monospace",
        "font.size": 8,
    }
)

for n, fn in enumerate(files):
    t, den, bz, bx, pp = load(fn)
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(7.0, 7.4), dpi=100, gridspec_kw={"height_ratios": [1.15, 1]}
    )
    # particles
    s = pp[:, 3]
    a1.scatter(
        pp[:, 2],
        pp[:, 0],
        c=s,
        s=1.1,
        cmap="plasma",
        vmin=0.1,
        vmax=1.9,
        alpha=0.55,
        lw=0,
    )
    a1.set_xlim(0, 48)
    a1.set_ylim(0, 24)
    a1.set_ylabel("x / $d_i$")
    a1.set_xticklabels([])
    a1.set_title(
        f"hybrid PIC  |  220k kinetic ions, 24x24x48 grid  |  t = {t:5.1f} "
        r"$\Omega_{ci}^{-1}$",
        loc="left",
        fontsize=9,
        color="#efeafc",
    )
    im = a2.imshow(
        bz.T,
        origin="lower",
        extent=[0, 48, 0, 24],
        cmap="RdBu_r",
        vmin=-1.2,
        vmax=3.0,
        aspect="auto",
        interpolation="bilinear",
    )
    psi = flux(bx, bz)
    a2.contour(
        np.linspace(0, 48, NZ),
        np.linspace(0, 24, NX),
        psi.T,
        levels=18,
        colors="#efeafc",
        linewidths=0.5,
        alpha=0.55,
    )
    a2.set_xlabel("z / $d_i$")
    a2.set_ylabel("x / $d_i$")
    a2.text(
        0.99,
        0.03,
        "$B_z$ + in-plane field lines (y midplane)",
        transform=a2.transAxes,
        ha="right",
        fontsize=7,
        color="#8f89b8",
    )
    cb = fig.colorbar(im, ax=a2, fraction=0.03, pad=0.01)
    cb.ax.tick_params(labelsize=6)
    if t < T_MERGE:
        phase = "TRANSLATION"
    elif t < T_COMPRESS:
        phase = "MERGE"
    elif t < T_SUSTAIN:
        phase = "COMPRESSION"
    else:
        phase = "SUSTAIN"
    a1.text(
        0.99,
        0.94,
        phase,
        transform=a1.transAxes,
        ha="right",
        fontsize=9,
        color="#ff4fd8",
        weight="bold",
    )
    fig.tight_layout()
    fig.savefig(f"frames/f_{n:04d}.png")
    plt.close(fig)
print(f"rendered {len(files)} frames")
