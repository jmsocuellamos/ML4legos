"""Colours shared by the plots."""

BLUE, RED, GREEN, PURPLE, GREY, BLACK = "#2563eb", "#dc2626", "#059669", "#7c3aed", "#9ca3af", "#111827"

# One colour per class or model
COLORS = [BLUE, "#ea580c", GREEN, PURPLE, RED, "#0891b2", "#ca8a04", "#db2777", "#4b5563", "#65a30d"]


def wrap(names, width=13):
    """Labels split into short lines, for the vertices of the star plots."""
    import textwrap

    return [textwrap.fill(str(v).replace("_", " "), width, break_long_words=False) for v in names]


def polar_grid(n, ncol, size=4.3, height=4.5):
    """Figure with ``n`` polar axes in rows of ``ncol``."""
    import matplotlib.pyplot as plt

    ncol = max(1, min(ncol, n))
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(size * ncol, height * nrow),
                             subplot_kw={"projection": "polar"}, squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.remove()
    return fig, axes[:n], nrow


def star_layout(fig):
    """Leave room for the general title, the names of the axes and the legend."""
    import numpy as np

    for ax in fig.axes:
        for a, label in zip(ax.get_xticks(), ax.get_xticklabels()):  # names outwards from the circle
            x = np.cos(a)
            label.set_horizontalalignment("center" if abs(x) < 0.3 else "left" if x > 0 else "right")
        ax.tick_params(axis="x", pad=2)
    h = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0.5 / h, 1, 1 - 0.5 / h), h_pad=2)


def closed(v):
    """The values with the first one repeated at the end, to close the star."""
    import numpy as np

    return np.r_[v, v[:1]]


def signed_star(ax, names, values, color=PURPLE, reference=None, fmt="{:.0f}%", ticks=None, tick_fmt="{:g}%",
                min_label=1.0):
    """Star whose radius is ``|value|`` (square-root scale) and whose vertices are green (+) or red (-)."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    p = len(v)
    ang = np.linspace(0, 2 * np.pi, p, endpoint=False)
    r = np.sqrt(np.abs(v))
    top = max(r.max(), np.sqrt(reference) if reference else 0) or 1.0
    ax.fill(closed(ang), closed(r), color=color, alpha=0.10)
    ax.plot(closed(ang), closed(r), color=color, lw=1.8)
    ax.scatter(ang, r, c=[GREEN if x >= 0 else RED for x in v], s=60, edgecolor="black", zorder=5)
    if p > 12:  # with many predictors, only the largest ones are labelled
        min_label = max(min_label, np.sort(np.abs(v))[-6])
    for a, rr, x in zip(ang, r, v):
        if abs(x) >= min_label and x != 0:
            ax.annotate(fmt.format(x), (a, rr), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=8, weight="bold")
    if reference:
        ax.plot(np.linspace(0, 2 * np.pi, 200), np.full(200, np.sqrt(reference)), color=BLACK, ls="--", lw=1)
    ax.set_xticks(ang, wrap(names), fontsize=8 if p <= 12 else 7, linespacing=0.95)
    ax.tick_params(axis="x", pad=7)
    if ticks is None:
        ticks = [1, 5, 10, 25, 50, 75, 100]
    ticks = np.array([t for t in ticks if np.sqrt(t) <= top * 1.12])
    ax.set_ylim(0, top * 1.18)
    ax.set_yticks(np.sqrt(ticks), [tick_fmt.format(t) for t in ticks], fontsize=7, color="#636363")


def sign_handles(positive, negative, reference=None):
    """Legend of the signed stars."""
    from matplotlib.lines import Line2D

    out = [Line2D([], [], marker="o", ls="", markerfacecolor=c, markeredgecolor="black", ms=8, label=t)
           for c, t in ((GREEN, positive), (RED, negative))]
    if reference:
        out.append(Line2D([], [], color=BLACK, ls="--", label=reference))
    return out
