"""Journal-size panels for the population profiles and yarn calibration."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
from matplotlib.transforms import Affine2D

from .profiles import REFERENCE


WIDTH = 4.72
BLUE, ORANGE, PURPLE, BLACK = "#0072B2", "#D55E00", "#A34E86", "#222222"
LABELS = {
    "D": (r"Log hazard ratio, $D$", [0.6, 1, 1.4, 1.8]),
    "kappa": (r"Censoring probability, $\kappa$", [0.05, 0.25, 0.45, 0.65, 0.85]),
    "rho": (r"Initial missing-label rate, $\gamma$", [0.2, 0.4, 0.6, 0.75]),
    "alpha": (r"Mechanism strength, $-\xi_1$", [0, 1, 2, 3]),
    "pi": (r"Class-1 proportion, $\pi$", [0.2, 0.4, 0.6, 0.8]),
    "Omega": (r"Cumulative-hazard multiplier, $\Omega$", [1.5, 2, 2.5, 3]),
}
COMPONENTS = (
    ("mathcal_G", "delta_G", r"$\mathcal{G}$", r"$\Delta\mathcal{G}$", BLUE, "-"),
    ("mathcal_L_E", "minus_delta_LE", r"$\mathcal{L}_{\mathrm{E}}$", r"$-\Delta\mathcal{L}_{\mathrm{E}}$", ORANGE, "--"),
    ("mathcal_L_T", "minus_delta_LT", r"$\mathcal{L}_{\mathrm{T}}$", r"$-\Delta\mathcal{L}_{\mathrm{T}}$", PURPLE, "-."),
    ("N", "delta_N", r"$\mathcal{G}_{\mathrm{net}}$", r"$\Delta\mathcal{G}_{\mathrm{net}}$", BLACK, ":"),
)
DEFAULT_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 8.7,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "axes.labelsize": 8.5,
    "legend.fontsize": 8.0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "lines.linewidth": 1.4, "path.simplify": False, "figure.constrained_layout.w_pad": 0.04,
    "figure.constrained_layout.h_pad": 0.05, "figure.constrained_layout.wspace": 0.05,
    "figure.constrained_layout.hspace": 0.07,
}
PROFILE_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.6, "axes.titlesize": 8.8,
    "xtick.labelsize": 8.1, "ytick.labelsize": 8.1, "legend.fontsize": 8.4,
    "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.65, "pdf.fonttype": 42, "path.simplify": False,
}
METADATA = {"Creator": "Matplotlib", "CreationDate": None, "ModDate": None}


def decorate(ax, baseline=None):
    ax.grid(axis="y", color="#d9dfe4", lw=0.45)
    ax.set_axisbelow(True)
    if baseline is not None:
        ax.axhline(baseline, color="#666", lw=0.65, zorder=1)


def mechanism(panel):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.08), layout="constrained")
    a.plot(panel["alpha"], panel["ARE"], color=BLUE)
    root = panel["root"]
    a.plot(root, 1, "o", color=BLACK, ms=3)
    a.annotate(f"{root:.4f}", (root, 1), (0.24, 0.956),
               arrowprops={"arrowstyle": "-", "lw": 0.6}, fontsize=8)
    for key, _, label, _, color, style in COMPONENTS:
        b.plot(panel["alpha"], panel[key], label=label, color=color, ls=style)
    for ax, title in ((a, "(a) Relative efficiency"), (b, "(b) Gain and label losses")):
        ax.set_title(title, loc="left")
        ax.set(xlim=(0, 0.5), xticks=[0, .1, .2, .3, .4, .5], xlabel=LABELS["alpha"][0])
    a.set(ylabel="ARE", yticks=[.90, .95, 1, 1.05, 1.10])
    b.set(ylabel="Normalised component")
    decorate(a, 1)
    decorate(b, 0)
    b.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, ncol=2,
             loc="lower right", borderpad=.15, borderaxespad=.2, handlelength=2.2,
             columnspacing=.9, handletextpad=.4)
    return fig


def profiles(panel, coordinates):
    rows = len(coordinates) // 2
    height = 2.14 if rows == 1 else 1.56 * rows + .28
    fig, axes = plt.subplots(rows, 2, figsize=(WIDTH, height), sharey=True,
                             squeeze=False, layout="constrained")
    fig.get_layout_engine().set(w_pad=.04, h_pad=.06, wspace=.04, hspace=.08)
    for index, (ax, coord) in enumerate(zip(axes.flat, coordinates)):
        for setting, color, style in (("P", BLUE, "-"), ("R", PURPLE, "--")):
            x, gain = np.asarray(panel[coord][setting]).T
            ax.plot(x, gain, color=color, ls=style, lw=1.4, label=setting)
            ax.plot(REFERENCE[setting][coord], panel["reference_logARE"][setting], "o",
                    mfc="white", mec=color, ms=4, mew=1, clip_on=False, zorder=3)
            if coord == "pi":
                roots = panel["pi_crossings"][setting]
                marker, offset = ("^", -.5) if setting == "P" else ("v", .5)
                mark = MarkerStyle(marker).transformed(Affine2D().translate(0, offset))
                ax.plot(roots, np.zeros(len(roots)), ls="none", marker=mark, ms=4.6,
                        c=color, mew=.25, mec="white", zorder=4)
        name, ticks = LABELS[coord]
        ax.set_title(f"({chr(97 + index)})", loc="left", pad=3)
        ax.set_xlabel(name, fontsize=8.8, labelpad=3)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.tick_params(length=3, pad=2.5)
        ax.set_yticks([-.1, 0, .1, .2, .3] if rows == 2 else [0, .1, .2, .3])
        ax.set_ylim((-.165, .318) if rows == 2 else (-.047, .345))
        ax.axhline(0, color="#696969", lw=.68, zorder=1)
        ax.grid(axis="y", color="#dadada", lw=.42)
        ax.set_axisbelow(True)
    axes[0, 0].legend(loc="upper right", ncol=2, frameon=False, handlelength=1.6,
                      columnspacing=1, handletextpad=.4, borderaxespad=.2)
    fig.supylabel(r"$\log(\mathrm{ARE})$", fontsize=9.0)
    return fig


def boundaries(panel):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.65), layout="constrained")
    a, b, c, d = axes.ravel()
    mesh = panel["mesh"]
    z = np.array(mesh["value"])
    limit = np.max(np.abs(z))
    heatmap = a.pcolormesh(mesh["kappa"], mesh["rate"], z, cmap="RdBu_r",
                           norm=TwoSlopeNorm(0, -limit, limit), rasterized=True,
                           shading="auto", lw=0, antialiased=False, edgecolors="none")
    bar = fig.colorbar(heatmap, ax=a, fraction=.083, pad=.035)
    bar.set_label(r"$\log(\mathrm{ARE})$", labelpad=.8)
    bar.set_ticks([-.03, 0, .03])
    bar.ax.tick_params(length=2, pad=1, labelsize=8)
    for omega, color in (("2.05", BLUE), ("2.2", ORANGE), ("2.35", "#009E73")):
        curve = panel["curves"][omega]
        for branch, style in (("lower", "-"), ("upper", "--")):
            label = rf"$\Omega={omega}$" if branch == "lower" else None
            b.plot(curve[branch], curve["rate"], color=color, ls=style, lw=1.2, label=label)
            if omega == "2.2":
                a.plot(curve[branch], curve["rate"], color="white", lw=2)
                a.plot(curve[branch], curve["rate"], color=BLACK, lw=.95)
                for i, symbol in ((0, "o"), (-1, "s")):
                    a.plot(curve[branch][i], curve["rate"][i], marker=symbol, ls="none",
                           mec=BLACK, mfc="white", mew=.7, ms=3.8, clip_on=False)
    b.legend(frameon=False, loc="center", bbox_to_anchor=(.44, .53), handlelength=1.25,
             borderpad=.05, handletextpad=.25)
    a.set_title(r"(a) $\Omega=2.2$", loc="left")
    b.set_title("(b) Crossing locations", loc="left")
    for ax in (a, b):
        ax.set(xlim=(mesh["kappa"][0], mesh["kappa"][-1]), yticks=[.4, .45, .5, .55, .6],
               ylim=(.4, .6), xticks=[.15, .25, .35], xlabel=LABELS["kappa"][0],
               ylabel=LABELS["rho"][0])
    for ax, coord, title in (
        (c, "rho", r"(c) $\gamma: 0.4\to0.6,\ \Omega=2.2$"),
        (d, "Omega", r"(d) $\Omega: 2.05\to2.35,\ \gamma=0.5$"),
    ):
        changes = panel["changes"][coord]
        x = changes["kappa"]
        for _, key, _, label, color, style in COMPONENTS:
            ax.plot(x, changes[key], color=color, ls=style, lw=1.2, label=label)
        ax.set(xlim=(x[0], x[-1]), xticks=[.15, .25, .35], xlabel=LABELS["kappa"][0],
               ylabel="Signed change")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title(title, loc="left")
        decorate(ax, 0)
    handles, labels = c.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False,
               columnspacing=.8, handletextpad=.32, handlelength=1.6)
    return fig


def yarn(panel):
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, WIDTH * .55), layout="constrained")
    navy, teal, rust = "#193c5a", "#008782", "#A13B2C"
    a.plot(panel["time"], panel["survival"], color=navy, label="Fitted mixture")
    a.step(panel["event"], panel["empirical"], where="post", color=teal, ls="--",
           label="Group-balanced\nempirical")
    a.plot(panel["mark_t"], panel["mark_model"], ls="none", marker="o", color=navy, ms=3)
    a.plot(panel["mark_t"], panel["mark_empirical"], ls="none", marker="s",
           mec=teal, mfc="white", ms=3)
    a.set(xlim=(84.4, 121), ylim=(.63, 1.025), xticks=[85, 100, 110, 120],
          yticks=[.65, .75, .85, .95, 1], xlabel="Lifetime (kilocycles)",
          ylabel="Conditional survival")
    a.set_title("(a) Survival beyond 85", loc="left")
    a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none",
             framealpha=1, handlelength=1.45, handletextpad=.32, borderaxespad=0, borderpad=.15)

    minima = np.array(panel["resample_thresholds"])
    threshold = panel["threshold"]
    x = np.unique(np.r_[0, .05, .10, .15, .20, threshold, minima[(minima >= 0) & (minima <= .2)]])
    b.step(x, np.searchsorted(minima, x, side="left") / len(minima), where="pre", color=navy)
    b.axvline(threshold, color="#556772", ls="--", lw=1)
    b.annotate(f"Minimum\nthreshold\n{threshold:.2%}", (threshold, .95), (-3, 0),
               textcoords="offset points", ha="right", va="top", fontsize=8)
    for share, dx, dy, align in ((0, 2, 3, "left"), (.05, 0, 3, "center"), (.10, -5, 2, "right")):
        count = np.searchsorted(minima, share, side="left")
        y = count / len(minima)
        b.plot(share, y, "o", color=rust, ms=3)
        b.annotate(str(count), (share, y), (dx, dy), textcoords="offset points",
                   ha=align, va="bottom", color=rust, fontsize=8)
    b.set(xlim=(-.004, .204), ylim=(-.025, 1.03), xticks=[0, .05, .1, .15, .2],
          yticks=[0, .25, .50, .75, 1], xlabel=r"Overhead share, $s_{\mathrm{M}}$",
          ylabel="Resamples with higher\nMSE for J")
    b.set_title("(b) Budget disadvantage", loc="left")
    b.xaxis.set_major_formatter(PercentFormatter(1, 0))
    b.yaxis.set_major_formatter(PercentFormatter(1, 0))
    for ax in (a, b):
        decorate(ax)
    return fig


def draw(name, values, path):
    is_profile = name in ("Fig2", "FigS1")
    style = PROFILE_STYLE if is_profile else DEFAULT_STYLE
    with plt.rc_context({**matplotlib.rcParamsDefault, **style}):
        if is_profile:
            coords = ("D", "kappa", "rho", "alpha") if name == "Fig2" else ("pi", "Omega")
            figure = profiles(values, coords)
            options = {"bbox_inches": "tight", "pad_inches": .085}
        else:
            figure = {"Fig1": mechanism, "Fig3": boundaries, "FigS2": yarn}[name](values)
            options = {"dpi": 450, "bbox_inches": "tight", "pad_inches": .07} if name == "Fig3" else {}
        try:
            figure.savefig(path, metadata=METADATA, **options)
        finally:
            plt.close(figure)
