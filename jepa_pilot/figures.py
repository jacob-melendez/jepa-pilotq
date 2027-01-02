"""The figure and the GIF for the one-page note. Reads only results/ and the rollouts; computes nothing new.

    python -m jepa_pilot.figures        results/figure.{png,pdf}, results/rollout.gif
"""
from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw, ImageFont

from . import constants as C
from . import io, paths

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
JEPA, DIAMOND, BASE = "#257de0", "#f47230", "#8a8a8a"              # blue and orange stay apart in every common colour blindness
BAND_COLORS = {"low": "#a797f0", "mid": "#6a4ce2", "high": "#2f1c80"}   # one hue, light to dark, because bands are ordered
SET_NAMES = {"R20": "R20: random actions, player roams", "P20": "P20: agent plays, player stays close"}
# Panel (b), top to bottom: arm in tracking_scores.csv, label, colour
LOSS_ARMS = [("jepa_latent", "JEPA", JEPA), ("jepa_decoded", "JEPA, decoded", JEPA), ("diamond_orig", "DIAMOND, original", DIAMOND),
             ("diamond_mean", "DIAMOND, mean of 8", DIAMOND), ("average_guess", "Average guess", BASE), ("frozen", "Frozen last frame", BASE),
             ("unrelated", "Unrelated episode", BASE)]
GIF_STEPS, GIF_MS, GIF_ZOOM = 200, 100, 4


def style() -> None:
    # DejaVu Sans ships with matplotlib, so the layout is the same on every machine
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.8, "axes.titlesize": 6.8, "axes.labelsize": 6.8, "xtick.labelsize": 6.3,
                         "ytick.labelsize": 6.3, "legend.fontsize": 6.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "pdf.fonttype": 42})


def step_axis(ax, T: int, label: str | None) -> None:
    """Log axis, because everything interesting happens in the first 100 of 500 steps."""
    ax.set_xscale("log")
    ax.set_xlim(4, T)
    ticks = [t for t in (4, 10, 20, 50, 100, 200, 500) if t <= T]
    ax.set_xticks(ticks, [str(t) for t in ticks] if label else [])
    ax.minorticks_off()
    ax.set_xlabel(label or "")


def heading(ax, title: str, keys: list[tuple[str, str]]) -> None:
    """Subtitle and legend above the axes, where they can't cover a line."""
    handles = [Line2D([], [], color=c, marker="o", ms=4.5, mec="white", mew=0.8, label=t) for t, c in keys]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.8, borderaxespad=0, borderpad=0.2,
              labelspacing=0.25, frameon=False)
    ax.annotate(title, (0, 1), (0, 4 + 9 * len(keys)), xycoords="axes fraction", textcoords="offset points", color=MUTED)


def dashed(ax, y: float) -> None:
    ax.axhline(y, color=MUTED, lw=0.9, ls=(0, (5, 3)), zorder=1)


def dot(ax, x, y, color) -> None:
    ax.plot(x, y, "o", ms=5.5, mfc=color, mec="white", mew=0.9, zorder=5, clip_on=False)


def panel_skill(axes, h1: dict, df: pd.DataFrame) -> None:
    df = df[df.object == "player"]
    for ax, s in zip(axes, ("R20", "P20")):
        T, keys = h1["sets"][s]["T"], []
        for arm, name, col in (("jepa_latent", "JEPA", JEPA), ("diamond_mean", "DIAMOND, mean of 8", DIAMOND)):
            d = df[(df.set == s) & (df.arm == arm)]
            ax.fill_between(d.start, d.lo95, d.hi95, color=col, alpha=0.13, lw=0)
            ax.plot(d.start, d.skill, color=col, zorder=3)
            h = h1["sets"][s]["player"][arm]["horizon_step"]
            if h < T:
                dot(ax, h, C.SKILL_MIN, col)
            keys.append((f"{name}: " + ("stays above 0.2" if h == T else f"first below 0.2 at step {h}"), col))
        ax.axhline(0, color=INK, lw=0.8, zorder=2)
        dashed(ax, C.SKILL_MIN)
        ax.set_ylim(-0.27, 1.02)
        ax.set_yticks([0, 0.2, 0.5, 1], ["0", "0.2", "0.5", "1"])
        ax.set_ylabel("Tracking skill")
        ax.text(T, -0.13, "0 = average guess", ha="right", va="top", fontsize=6, color=MUTED)
        heading(ax, SET_NAMES[s], keys)
        step_axis(ax, T, "First step of a 10-step window" if s == "P20" else None)


def panel_loss(ax, h1: dict, df: pd.DataFrame) -> None:
    df, T = df[(df.object == "player") & (df.set == "P20")], h1["sets"]["P20"]["T"]
    never, rng, left = T * 1.14, np.random.default_rng(0), ax.get_yaxis_transform()
    for y, (arm, name, col) in enumerate(LOSS_ARMS):
        x, lost = df[df.arm == arm].loss_step_4px.to_numpy(float), h1["sets"]["P20"]["player"][arm]["loss_4px"]
        jitter = y + rng.uniform(-0.17, 0.17, len(x))
        ax.scatter(np.where(np.isnan(x), never, x), jitter, s=8, color=col, alpha=0.45, lw=0, zorder=3, clip_on=False)
        m = lost["median_among_lost"]
        if m is not None:
            ax.plot([m, m], [y - 0.28, y + 0.28], color=INK, lw=1.5, zorder=4)
            ax.text(m, y - 0.32, f"{m:.0f}", ha="center", va="bottom", fontsize=6.3)
        ax.text(-0.05, y + 0.02, name, transform=left, ha="right", va="bottom")
        ax.text(-0.05, y + 0.07, f"lost in {lost['lost']} of {lost['n']}", transform=left, ha="right", va="top", fontsize=6, color=MUTED)
    ax.axvline(T * 1.06, color="#bbbbbb", lw=0.6)
    ticks = [t for t in (0, 200, 400) if t < 0.9 * T]
    ax.set_xticks(ticks + [never], [str(t) for t in ticks] + ["never"])
    ax.set_xlim(0, never)
    ax.set_ylim(len(LOSS_ARMS) - 0.5, -0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.vlines(ticks, -0.6, len(LOSS_ARMS) - 0.5, color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel("Step where the player is lost, P20")
    ax.annotate("Dots: rollouts\nBars: median of the lost ones", (0, 1), (0, 5), xycoords="axes fraction", textcoords="offset points",
                color=MUTED, linespacing=1.5)


def panel_bands(axes, h2: dict, df: pd.DataFrame) -> None:
    r = h2["sets"]["P20"]
    T = r["T"]
    edges = np.unique(np.geomspace(C.CTX, T, 45).round().astype(int))      # equal steps on the log axis; the CSV has every step
    for ax, arm, title in zip(axes, ("jepa_latent", "misplaced_control"), ("Decoded JEPA prediction", "Control: real frame, misplaced boxers")):
        dep, keys = r["band_order"][arm]["median_departure"], []
        for band in ("high", "mid", "low"):
            d = df[(df.set == "P20") & (df.arm == arm) & (df.band == band) & (df.t >= C.CTX)]
            g = d.groupby(np.digitize(d.t, edges))[["t", "error_over_chance"]].mean()
            ax.plot(g.t, g.error_over_chance, color=BAND_COLORS[band], lw=1.4, zorder=3)
            if dep[band] < T:
                dot(ax, dep[band], 0.5, BAND_COLORS[band])
            keys.append((f"{band} band: " + (f"departs at step {dep[band]:.0f}" if dep[band] < T else "never departs"), BAND_COLORS[band]))
        dashed(ax, 0.5)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_ylabel("Error / chance level")
        heading(ax, title, keys)
        step_axis(ax, T, "Step" if arm != "jepa_latent" else None)
    keeps = r["conditions"]["decoder_keeps_high_band"]
    if not keeps["ok"]:                                                    # too little power is blur; enough power with a low correlation is misplaced
        why = "is too blurry" if min(keeps["value"].values()) < keeps["minimum"] else "misplaces fine detail"
        axes[0].text(0.99, 0.03, f"decoder {why}:\nhigh band not testable", transform=axes[0].transAxes, ha="right", fontsize=6, color=MUTED)


def main_figure(h1: dict, h2: dict) -> None:
    style()
    res = paths.results()
    skill, scores, corr = (pd.read_csv(res / f) for f in ("tracking_skill.csv", "tracking_scores.csv", "spectral_corr.csv"))
    fig = plt.figure(figsize=(7.4, 4.8))
    low, high, h = 0.09, 0.525, 0.29             # bottoms of the two rows, and their height
    col = lambda x, w: [fig.add_axes([x, high, w, h]), fig.add_axes([x, low, w, h])]
    panel_skill(col(0.063, 0.25), h1, skill)
    panel_loss(fig.add_axes([0.495, low, 0.16, high + h - low]), h1, scores)
    panel_bands(col(0.74, 0.245), h2, corr)
    for x, t in ((0.012, "(a) Tracking skill, all sequences"), (0.36, "(b) Project 1's 4 px rule"), (0.69, "(c) Which band departs first")):
        fig.text(x, 0.965, t, fontsize=8, weight="bold")
    for ext in ("png", "pdf"):
        with io.atomic(res / f"figure.{ext}") as tmp:
            fig.savefig(tmp, dpi=300)
    plt.close(fig)


def typical_seed(set_name: str = "P20") -> int:
    """The sequence whose JEPA error is the (lower) median, so that the GIF isn't a hand-picked one."""
    d = pd.read_csv(paths.results() / "tracking_scores.csv")
    d = d[(d.set == set_name) & (d.arm == "jepa_latent") & (d.object == "player")].groupby("seed").rms_px.mean().sort_values(kind="stable")
    return int(d.index[(len(d) - 1) // 2])


def rollout_gif(label: str) -> int:
    seed, z = typical_seed(), GIF_ZOOM
    load = lambda arm, run: io.load_rollout(paths.rollout_file("P20", arm, run, seed)).frames[:GIF_STEPS]
    vids = [("Real game", load("real", "real")), ("DIAMOND", load("diamond", "orig")), ("JEPA, decoded", load("jepa_latent", label))]
    ttf = font_manager.findfont("DejaVu Sans")
    big, small = ImageFont.truetype(ttf, 16), ImageFont.truetype(ttf, 13)
    side, pad, head, foot = C.SIZE * z, 8, 26, 24
    W, H, out = 3 * side + 4 * pad, side + head + foot, []
    for t in range(len(vids[0][1])):
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        for k, (name, v) in enumerate(vids):
            x = pad + k * (side + pad)
            im.paste(Image.fromarray(v[t]).resize((side, side), Image.NEAREST), (x, head))
            d.text((x + side // 2, head // 2), name, INK, big, anchor="mm")
        what = "real context frames" if t < C.CTX else "predicted from the actions alone"
        d.text((pad, head + side + foot // 2), f"step {t:3d}   {what}", INK, small, anchor="lm")
        out.append(im.quantize(64, dither=Image.Dither.NONE))
    with io.atomic(paths.results() / "rollout.gif") as tmp:
        out[0].save(tmp, save_all=True, append_images=out[1:], duration=GIF_MS, loop=0)
    return seed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="figures")
    ap.add_argument("--force", action="store_true")
    a, res = ap.parse_args(argv), paths.results()
    h1, h2 = io.read_json(res / "h1.json"), io.read_json(res / "h2.json")
    if h1["runs"] != h2["runs"]:
        raise ValueError(f"h1.json and h2.json describe different models: {h1['runs']} and {h2['runs']}")
    if a.force or not all((res / f).exists() for f in ("figure.png", "figure.pdf")):
        main_figure(h1, h2)
        print(f"wrote {res / 'figure.png'} and .pdf", flush=True)
    if a.force or not (res / "rollout.gif").exists():
        print(f"wrote {res / 'rollout.gif'}: P20 sequence {rollout_gif(h1['runs'][0])}, the one with the median JEPA error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
