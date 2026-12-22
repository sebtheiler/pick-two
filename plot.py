"""Draws figures/di_trilemma.pdf and figures/di_trilemma.png from values.npz (run simulate.py first)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from simulate import D_K, V_K, trajectories

PANELS = [
    ("zero", r"(a) $c = 0$, $\gamma = 0.95$"),
    ("h", r"(b) $c = h$, $\gamma = 0.95$"),
    ("undiscounted", r"(c) $\gamma = 1$"),
    ("known", r"(d) $c = -\mathbf{1}_K$, $\gamma = 0.95$"),
]
ROLLOUT_V0 = 33.0  # start speed of the doomed rollout drawn in panel (b)
ARROW_D = 16.0  # distance at which its arrowhead sits

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "hatch.linewidth": 0.5,
})


def rollout(d0, v0):
    """One trajectory, cut at the first crash or stop."""
    d, v = trajectories(np.array(d0), np.array(v0))
    end = np.argmax((d <= 0) | (v == 0))
    return np.column_stack([d[:end + 1], v[:end + 1]])


def doomed_rollout(D, Vel, falsely_certified):
    j = np.argmin(np.abs(Vel[:, 0] - ROLLOUT_V0))
    cols = np.flatnonzero(falsely_certified[j])
    i = cols[len(cols) // 2]
    return rollout(D[j, i], Vel[j, i])


def main():
    data = np.load("values.npz")
    D, Vel = np.meshgrid(data["d"], data["v"])
    doomed = data["doomed"]
    d_max, v_max = data["d"][-1], data["v"][-1]
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.85), sharey=True,
                             gridspec_kw=dict(wspace=0.08, left=0.07, right=0.9, bottom=0.22, top=0.88))
    for ax, (kind, title) in zip(axes, PANELS):
        V = data[f"V_{kind}"]
        falsely_certified = doomed & (V <= 0)
        mesh = ax.pcolormesh(D, Vel, V, cmap="RdBu_r", norm=norm, shading="auto", rasterized=True)
        ax.contour(D, Vel, doomed.astype(float), levels=[0.5], colors="k", linewidths=0.9)
        if falsely_certified.any():
            m = falsely_certified.astype(float)
            ax.contourf(D, Vel, m, levels=[0.5, 1.5], colors="none", hatches=["////"])
            ax.contour(D, Vel, m, levels=[0.5], colors="k", linewidths=0.5, linestyles="--")
        if kind == "h":
            roll = doomed_rollout(D, Vel, falsely_certified)
            ax.plot(roll[:, 0], roll[:, 1], color="k", lw=0.9)
            ax.plot(*roll[0], "o", ms=3, mfc="white", mec="k", mew=0.8)
            k = np.argmin(np.abs(roll[:, 0] - ARROW_D))
            ax.annotate("", xy=roll[k + 1], xytext=roll[k - 1],
                        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color="k",
                                        lw=0.9, shrinkA=0, shrinkB=0))
            ax.plot(max(roll[-1, 0], 0.0), roll[-1, 1], "x", ms=4, mec="k", mew=1.0, clip_on=False)
        if kind == "known":
            ax.add_patch(plt.Rectangle((D_K, 0), d_max - D_K, V_K, fill=False, ec="k", lw=0.7, ls=":"))
            ax.text(d_max - 4, V_K / 2, r"$K$", fontsize=9, color="white", ha="right", va="center")
        ax.set_xlim(0, d_max)
        ax.set_ylim(0, v_max)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 20, 40])
        ax.set_title(title, pad=4)
        ax.set_xlabel(r"distance $d$ (m)")
    axes[0].set_ylabel(r"speed $v$ (m/s)")

    cax = fig.add_axes([0.915, 0.22, 0.012, 0.66])
    cb = fig.colorbar(mesh, cax=cax, ticks=[-1, 0, 1])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5)
    cb.set_label(r"$V$", labelpad=2)

    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/di_trilemma.pdf", dpi=400)
    fig.savefig("figures/di_trilemma.png", dpi=300)


if __name__ == "__main__":
    main()
