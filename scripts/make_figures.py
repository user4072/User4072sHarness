"""Generate the result figures from the audited numbers.

Every number below is copied from the composition analysis, where each
value was regenerated from the result checkpoints under results/.  Provenance comments cite the table
or section each figure panel reproduces.

Output: docs/figures/*.png (300 dpi), used by the README.
LaTeX manuscript.

Run:  .venv/Scripts/python.exe scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(exist_ok=True)

# Handwriting face (Caveat, OFL — license next to the file). Bundled
# with the repo so regeneration is identical everywhere; falls back to the
# default font when the asset is missing (e.g. a bare wheel install).
FONT_PATH = ROOT / "assets" / "fonts" / "Caveat.ttf"
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))
    HAND_FONT = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
else:  # pragma: no cover - defensive fallback
    HAND_FONT = "DejaVu Sans"

# Palette (Paul Tol muted, CVD-safe).  Threaded across every figure:
# blue = the finishing layer (floor / draft finishing), orange = the
# model's own sampling, purple = structural decomposition, gray =
# residual / unattributed.
FLOOR = "#4477AA"
DRAFT = "#66CCEE"
MODEL = "#EE7733"
STRUCT = "#AA3377"
BOTH = "#666677"
NONE = "#DDDDDD"
INK = "#222222"

# Role-mapped size ladder (§5.2): base / legend+annotations / ticks.
# The handwriting face runs visually small, so the ladder sits one step up.
SIZES = (11, 10, 9)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": HAND_FONT,
            "font.size": SIZES[0],
            "axes.titlesize": SIZES[0],
            "axes.labelsize": SIZES[0],
            "legend.fontsize": SIZES[1],
            "xtick.labelsize": SIZES[2],
            "ytick.labelsize": SIZES[2],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def check_overlaps(fig: plt.Figure, name: str) -> None:
    """§9.1 geometric check: no two visible text boxes may overlap, and
    no text may sit on a spine it does not belong to."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [
        (t, t.get_window_extent(r))
        for t in fig.findobj(matplotlib.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    spines = [
        (s, s.get_window_extent(r))
        for ax in fig.axes
        for s in ax.spines.values()
        if s.get_visible()
    ]
    ticklabels = {
        id(ax): set(ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both"))
        for ax in fig.axes
    }
    bad = []
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1 :]:
            if a in ticklabels.get(id(b.axes), set()) and b in ticklabels.get(
                id(a.axes), set()
            ):
                continue  # neighbouring tick labels may abut
            if ba.overlaps(bb):
                bad.append((a.get_text(), b.get_text()))
    for t, bt in texts:
        for s, bs in spines:
            if bt.overlaps(bs) and t not in ticklabels.get(id(s.axes), set()):
                bad.append((t.get_text(), "spine"))
    if bad:
        raise AssertionError(f"{name}: overlapping text {bad[:6]}")


# ---------------------------------------------------------------------------
# Figure 1 — the automation gradient (Table 1 / §4.1).
# Fate of each slice's best-of-8 misses: closed by the zero-draw floor,
# closed by draft finishing, or residual beyond both.
# ---------------------------------------------------------------------------
# slice, misses, floor closures, draft closures  (Table 1)
TABLE1 = [
    ("FormalMATH easy", 16, 7, 2),
    ("FormalMATH non-Prealgebra", 14, 1, 0),
    ("miniF2F", 84, 2, 0),
]


def fig_gradient() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    labels = [f"{name}\n({m} misses)" for name, m, _, _ in TABLE1]
    floors = [f for _, _, f, _ in TABLE1]
    drafts = [d for _, _, _, d in TABLE1]
    resid = [m - f - d for _, m, f, d in TABLE1]
    y = range(len(TABLE1))[::-1]
    ax.barh(y, floors, color=FLOOR, label="floor (zero-draw control)")
    ax.barh(
        y, drafts, left=floors, color=DRAFT,
        label="draft finisher (zero-draw)",
    )
    lefts = [f + d for f, d in zip(floors, drafts)]
    ax.barh(y, resid, left=lefts, color=NONE, label="residual (beyond both)")
    ax.set_yticks(list(y), labels)
    ax.tick_params(axis="y", pad=10)  # keep two-line labels off the axis
    ax.set_xlabel("best-of-8 misses (theorems)")
    ax.set_xlim(0, 112)
    ax.margins(x=0.02)
    # headline shares sit in whitespace beside each bar (§2.5) — never on
    # a fill, so no label competes with a bar edge.
    for yy, (_, m, f, _d) in zip(y, TABLE1):
        share = f / m
        ax.text(
            m + 1.5, yy, f"{share:.1%} automation",
            va="center", fontsize=SIZES[1], color=FLOOR, fontweight="bold",
        )
    ax.set_title(
        "Most easy-slice misses are automation failures,\n"
        "not model failures",
        loc="left",
    )
    ax.legend(loc="upper right", frameon=False, fontsize=SIZES[1])
    fig.tight_layout()
    check_overlaps(fig, "fig_gradient")
    fig.savefig(OUT / "fig1_automation_gradient.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 — four-way partition of the easy slice (Table 2, n = 55).
# ---------------------------------------------------------------------------
PARTITION = [
    ("proved by both\n(31)", 31, BOTH),
    ("best-of-8 only\n(8)", 8, MODEL),
    ("floor only\n(7)", 7, FLOOR),
    ("draft finishing only\n(2)", 2, DRAFT),
    ("proved by neither\n(7)", 7, NONE),
]


def fig_partition() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.set_xlim(0, 55)
    ax.set_ylim(-0.75, 1.05)
    ax.axis("off")
    # composition bar: one row, five segments (Table 2, n = 55)
    segs = [
        ("proved by both — 31 (56.4%)", 31, BOTH),
        ("best-of-8 only — 8 (14.5%)", 8, MODEL),
        ("floor only — 7 (12.7%)", 7, FLOOR),
        ("draft finishing only — 2 (3.6%)", 2, DRAFT),
        ("proved by neither — 7 (12.7%)", 7, NONE),
    ]
    x0 = 0.0
    for _, width, color in segs:
        ax.barh(0.5, width, left=x0, height=0.42, color=color,
                edgecolor="white", linewidth=1.2)
        x0 += width
    # above-bar labels for the wide segments, union at the right
    ax.text(15.5, 0.86, "proved by both — 31 (56.4%)",
            ha="center", fontsize=SIZES[1], color=INK)
    ax.text(35.0, 0.86, "best-of-8 only — 8 (14.5%)",
            ha="center", fontsize=SIZES[1], color=INK)
    ax.text(54.5, 0.86, "union 48/55 (87.3%)", ha="right",
            fontsize=SIZES[1], fontweight="bold", color=INK)
    # the two 7-theorem segments sit directly under their segments, so
    # their labels need no leader; the 2-theorem segment is narrower than
    # its label, so its label drops to a second row with one vertical
    # leader through the gap between the row-one labels.
    ax.text(42.5, -0.18, "floor only — 7", ha="center", fontsize=SIZES[1], color=INK)
    ax.text(51.5, -0.18, "neither — 7", ha="center", fontsize=SIZES[1], color=INK)
    ax.text(47.5, -0.58, "draft finishing only — 2", ha="center",
            fontsize=SIZES[1], color=INK)
    _leader(ax, 47.5, -0.45, 47.5, 0.27)
    ax.set_title(
        "An 8-draw prover and a zero-draw portfolio prove\n"
        "nearly disjoint theorem sets (easy slice, n = 55)",
        loc="left", y=1.32,
    )
    fig.tight_layout()
    check_overlaps(fig, "fig_partition")
    fig.savefig(OUT / "fig2_partition.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 — miniF2F composition funnel (§7.2 and §7.4).
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, face, edge=INK, fs=None, tc=INK, lw=0.9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            facecolor=face, edgecolor=edge, linewidth=lw,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fs or SIZES[1], color=tc, linespacing=1.25,
    )


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=7,
            color=INK, linewidth=0.8, shrinkA=0, shrinkB=0,
        )
    )


def _leader(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-", color=INK, linewidth=0.6,
            shrinkA=0, shrinkB=0,
        )
    )


def fig_funnel() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage 1: the 84 decomposed roots (§7.2 / §7.4 four-way split).
    # Every arrow keeps a clear gap to both boxes: shafts start after one
    # box's border and heads stop short of the next box's border.
    _box(ax, 0.01, 0.42, 0.175, 0.18, "84 decomposed\nroots", "#F2F2F2", fs=SIZES[1])
    _box(ax, 0.25, 0.79, 0.17, 0.13, "5 close", STRUCT)
    _box(ax, 0.25, 0.545, 0.17, 0.155, "17 all children\nproved, root fails", STRUCT, tc="white")
    _box(ax, 0.25, 0.32, 0.17, 0.13, "52 lose a child", NONE)
    _box(ax, 0.25, 0.09, 0.17, 0.13, "10 no proposal", NONE)
    # distribution bus: a stub out of the box, a vertical spine, then
    # horizontal arrows — no shaft touches a box border.
    _arrow(ax, 0.193, 0.51, 0.205, 0.51)
    ax.plot([0.210, 0.210], [0.155, 0.855], color=INK, lw=0.8,
            solid_capstyle="butt")
    for yy in (0.855, 0.6225, 0.385, 0.155):
        _arrow(ax, 0.215, yy, 0.242, yy)

    # Stage 2: inside the 17 near-misses (§7.4)
    _box(ax, 0.485, 0.545, 0.14, 0.155, "53 proved\nchildren", "#F2F2F2")
    _arrow(ax, 0.448, 0.6225, 0.467, 0.6225)
    _box(ax, 0.675, 0.735, 0.20, 0.115,
         "33 disconnected by\nimplicit quantification", NONE)
    _box(ax, 0.675, 0.575, 0.20, 0.115, "47 lift cleanly (89%)", FLOOR, tc="white")
    _arrow(ax, 0.648, 0.65, 0.665, 0.7925)
    _arrow(ax, 0.648, 0.61, 0.665, 0.6325)

    # Outcome row: what closes a near-miss root (§7.4)
    _box(ax, 0.675, 0.36, 0.20, 0.115, "3 composers: 0 of 17", NONE)
    _box(ax, 0.675, 0.175, 0.20, 0.135, "102 model draws:\n2 of 17", MODEL)
    _arrow(ax, 0.7775, 0.563, 0.7775, 0.488)
    _arrow(ax, 0.7775, 0.348, 0.7775, 0.323)

    ax.text(
        0.01, 1.02,
        "All-children-proved roots fail because the lemmas\n"
        "never mention the goal",
        ha="left", va="bottom", fontsize=SIZES[0], fontweight="bold",
    )
    ax.text(
        0.7775, 0.055,
        "both conversions are fresh proofs that cite no child",
        ha="center", fontsize=SIZES[2], color=MODEL, style="italic",
    )
    fig.tight_layout()
    check_overlaps(fig, "fig_funnel")
    fig.savefig(OUT / "fig3_composition_funnel.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 — protocol emission audit (Table 4, §6).
# 63 audited draws: 7 on solved theorems, 56 on hard misses.
# Non-overlapping split of the 56 failures: no block (27), bare-sorry
# body (17), block with content (12).
# ---------------------------------------------------------------------------
def fig_protocol() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    groups = ["solved theorems\n(7 draws)", "hard misses\n(56 draws)"]
    recovered = [7, 0]
    totals = [7, 56]
    x = [0, 1]
    ax.bar(x, totals, width=0.52, color=NONE, label="failed chat draws")
    ax.bar(x, recovered, width=0.52, color=FLOOR, label="recovered by any finisher arm")
    ax.set_xticks(x, groups)
    ax.set_ylabel("draws")
    ax.set_ylim(0, 62)
    # non-overlapping failure composition, in whitespace beside the bar:
    # no leader line, so nothing rides the bar's edge.
    ax.text(
        1.44, 56,
        "of the 56 failures:\n"
        "27 contain no code block\n"
        "17 are bare-sorry bodies\n"
        "12 carry real Lean with errors",
        ha="left", va="top", fontsize=SIZES[1], color=INK, linespacing=1.35,
    )
    ax.text(0, 8.6, "7/7", ha="center", fontsize=SIZES[0], fontweight="bold", color=FLOOR)
    ax.text(1, 3.2, "0/56", ha="center", fontsize=SIZES[0], fontweight="bold", color=INK)
    ax.set_xlim(-0.55, 2.05)
    ax.margins(x=0.02)
    ax.set_title(
        "A failed chat reply usually contains\nnothing for the finisher to finish",
        loc="left",
    )
    ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    check_overlaps(fig, "fig_protocol")
    fig.savefig(OUT / "fig4_protocol_audit.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5 — miniF2F policy comparison on the single v19 run (§7.2, §7.5).
# B and D share the direct prefix (paired); the floor adds one theorem
# D misses, so the union is 166.  Draw counts are actual draws.
# ---------------------------------------------------------------------------
def fig_minif2f() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    policies = [
        ("B best-of-8\n(1,952 draws)", 160, MODEL),
        ("D one-level DAG\n(1,542 draws)", 165, STRUCT),
        ("union of B, D, floor\n(floor at zero draws)", 166, BOTH),
    ]
    x = range(len(policies))
    vals = [p[1] for p in policies]
    cols = [p[2] for p in policies]
    ax.bar(x, vals, width=0.5, color=cols)
    ax.set_xticks(list(x), [p[0] for p in policies])
    ax.set_ylabel("miniF2F theorems proved (of 244)")
    ax.set_ylim(150, 172)
    ax.set_yticks([150, 155, 160, 165, 170])
    ax.margins(x=0.04)
    for xi, (_, val, _) in zip(x, policies):
        ax.text(xi, val + 0.5, str(val), ha="center", fontsize=SIZES[0], fontweight="bold")
    ax.set_title(
        "Decomposition and the floor add six miniF2F\n"
        "theorems on one shared stream",
        loc="left",
    )
    fig.tight_layout()
    check_overlaps(fig, "fig_minif2f")
    fig.savefig(OUT / "fig5_minif2f_policies.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    apply_style()
    fig_gradient()
    fig_partition()
    fig_funnel()
    fig_protocol()
    fig_minif2f()
    for png in sorted(OUT.glob("*.png")):
        print("wrote", png.relative_to(ROOT))


if __name__ == "__main__":
    main()
