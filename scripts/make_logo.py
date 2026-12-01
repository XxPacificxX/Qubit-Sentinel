"""Draw the Qubit Sentinel logo: mark + light/dark banners, as SVG and PNG.

The mark is a shield (the sentinel: security / post-quantum crypto) holding a
Bloch sphere whose state vector points at a qubit state (quantum). Colours match
the README charts in make_figures.py.

    python scripts/make_logo.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, Polygon

OUT = Path(__file__).resolve().parent.parent / "docs" / "logo"
plt.rcParams["svg.fonttype"] = "path"  # text becomes outlines: renders identically everywhere
plt.rcParams["svg.hashsalt"] = "qubit-sentinel"  # stable ids, so re-running gives the same SVG

BLUE, BLUE_DEEP, ORANGE, WHITE = "#2a78d6", "#1b5bb0", "#eb6834", "#ffffff"
# DejaVu Sans ships inside matplotlib under a free license.
FONT = "DejaVu Sans"
assert FONT in {f.name for f in font_manager.fontManager.ttflist}, "matplotlib's bundled DejaVu Sans is missing"

THEMES = {
    "light": {"text": "#0b0b0b", "accent": BLUE, "muted": "#52514e"},
    "dark": {"text": "#f0efec", "accent": "#3987e5", "muted": "#c3c2b7"},
}


def bezier(p0, c, p1, n=60):
    t = np.linspace(0, 1, n)[:, None]
    p0, c, p1 = map(np.asarray, (p0, c, p1))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


def shield(scale=1.0):
    top = bezier((-0.86, 0.80), (0, 1.12), (0.86, 0.80))
    right = np.array([[0.86, 0.80], [0.86, 0.10]])
    br = bezier((0.86, 0.10), (0.80, -0.72), (0, -1.10))
    bl = bezier((0, -1.10), (-0.80, -0.72), (-0.86, 0.10))
    left = np.array([[-0.86, 0.10], [-0.86, 0.80]])
    return np.vstack([top, right, br, bl, left]) * scale


def draw_mark(ax):
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(Polygon(shield(), closed=True, fc=BLUE, ec="none", zorder=0))
    ax.add_patch(Polygon(shield(0.86) + [0, 0.005], closed=True, fc="none", ec=WHITE, lw=1.6,
                         alpha=0.35, joinstyle="round", zorder=1))

    c, r = np.array([0, -0.04]), 0.52
    lw = 3.2
    # Bloch sphere: outline, equator (back half dashed), meridian
    ax.add_patch(Circle(c, r, fill=False, ec=WHITE, lw=lw, zorder=2))
    t = np.linspace(0, np.pi, 80)
    ax.plot(c[0] + r * np.cos(t), c[1] + 0.32 * r * np.sin(t), color=WHITE, lw=1.6,
            ls=(0, (2.5, 2.5)), alpha=0.75, zorder=2)
    t = np.linspace(np.pi, 2 * np.pi, 80)
    ax.plot(c[0] + r * np.cos(t), c[1] + 0.32 * r * np.sin(t), color=WHITE, lw=2.2, zorder=2)
    ax.add_patch(Ellipse(c, 0.62 * r, 2 * r, fill=False, ec=WHITE, lw=1.3, alpha=0.45, zorder=2))

    # state vector |psi>
    ang = np.deg2rad(52)
    tip = c + 0.92 * r * np.array([np.cos(ang), np.sin(ang)])
    ax.plot([c[0], tip[0]], [c[1], tip[1]], color=ORANGE, lw=4.2, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle(tip, 0.085, fc=ORANGE, ec=WHITE, lw=2.4, zorder=5))
    ax.add_patch(Circle(c, 0.05, fc=WHITE, ec="none", zorder=5))


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", transparent=True, dpi=220,
                    bbox_inches="tight", pad_inches=0.04, metadata={"Date": None} if ext == "svg" else None)
    plt.close(fig)


def mark():
    fig = plt.figure(figsize=(4, 4))
    draw_mark(fig.add_axes([0, 0, 1, 1]))
    save(fig, "logo-mark")


def banner(theme):
    c = THEMES[theme]
    fig = plt.figure(figsize=(8.8, 2.4))
    draw_mark(fig.add_axes([0.0, 0.02, 0.26, 0.96]))
    ax = fig.add_axes([0.25, 0, 0.75, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    x = 0.02
    for part, color in (("Qubit ", c["text"]), ("Sentinel", c["accent"])):
        txt = ax.text(x, 0.47, part, fontsize=56, fontfamily=FONT, fontweight="bold", color=color, va="baseline")
        x = txt.get_window_extent(renderer=rend).transformed(ax.transData.inverted()).x1
    ax.text(0.024, 0.22, "AI experiments for the quantum era", fontsize=19,
            fontfamily=FONT, color=c["muted"], va="baseline")
    save(fig, f"banner-{theme}")


if __name__ == "__main__":
    mark()
    for theme in THEMES:
        banner(theme)
    print("Wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))
