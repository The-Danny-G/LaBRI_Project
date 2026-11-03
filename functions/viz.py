"""Drawing for the minimality notebooks.

`draw_network` is the paper's Figure-4 style (render/render_network.py) refactored into a
function that takes an arbitrary edge list, so a 44-edge minimal graph and the 131-edge
committed network are drawn by the same code and can be put side by side. Node colour is
the cell type, shape is receptor (flat rectangle) / ligand (circle), edge colour the sign,
intercellular edges thicker.

`plot_core_variable` is the L->R core/variable bar chart.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cadot_ccc as ccc

CELL = ccc.CELL_TYPES
# Node fills chosen away from the edge colours of the stacked graph (powder-blue activation,
# peach-amber inhibition): NK green, CLL B coral red, T CD4 pink, T CD8 violet.
COL = {**ccc.CELL_COLORS, "NK": "#9BD49B", "CLL_B": "#E2694E", "T_CD4": "#E8A0BF", "T_CD8": "#B39DDB"}
DISPLAY = {"CLL_B": "CLL B", "T_CD4": "T CD4", "T_CD8": "T CD8", "NK": "NK"}
QUAD = {"CLL_B": (-1, 1), "T_CD4": (1, 1), "NK": (-1, -1), "T_CD8": (1, -1)}

RECT_ASPECT = 0.62
_r = RECT_ASPECT / 2
RECT = MarkerStyle(Path([(-.5, -_r), (.5, -_r), (.5, _r), (-.5, _r), (-.5, -_r)],
                        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]))


def parse(n):
    """R_{ct}_{gene} / L_{ct}_{gene} -> (kind, cell type, gene)."""
    kind, rest = n[0], n[2:]
    for ct in sorted(CELL, key=len, reverse=True):
        if rest.startswith(ct + "_"):
            return kind, ct, rest[len(ct) + 1:]
    return kind, "?", rest


def gene_label(g):
    # the only underscored symbols here are the HLA genes, whose official spelling is hyphenated
    return g.replace("_", "-")
    #return(g)


def freq_color(sign, f):
    """The toy model's stacked-influence-graph scheme (toymodel/render_toy_ig_cadot_style.py):
    powder-blue for activation, peach-amber for inhibition, saturating with the fraction of the
    ensemble that contains the edge."""
    if sign >= 0:
        r, g, b = (0xA0 + (0x6A - 0xA0) * f, 0xC0 + (0x9F - 0xC0) * f, 0xD8 + (0xC0 - 0xD8) * f)
    else:
        r, g, b = (0xF0 + (0xE8 - 0xF0) * f, 0xC0 + (0xA5 - 0xC0) * f, 0x90 + (0x6A - 0x90) * f)
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def _layout(nodes, ncol, node_frac, row_gap, band_gap, block_gap, receptors_top):
    """Shared block layout: 2x2 cell blocks, receptors banded above ligands inside each."""
    meta = {n: parse(n) for n in nodes}
    cts = [ct for ct in CELL if any(meta[n][1] == ct for n in nodes)]
    H_L, H_R = node_frac, node_frac * RECT_ASPECT
    rel, size = {}, {}
    for ct in cts:
        ns = [n for n in nodes if meta[n][1] == ct]
        ligs = sorted([n for n in ns if meta[n][0] == "L"], key=lambda n: meta[n][2])
        recs = sorted([n for n in ns if meta[n][0] == "R"], key=lambda n: meta[n][2])
        y = 0.0
        bands = ((recs, H_R + row_gap), (ligs, H_L + row_gap)) if receptors_top \
            else ((ligs, H_L + row_gap), (recs, H_R + row_gap))
        for band, pitch in bands:
            for i in range(0, len(band), ncol):
                row = band[i:i + ncol]
                for cix, n in enumerate(row):
                    rel[n] = np.array([(cix - (len(row) - 1) / 2), y])
                y -= pitch
            y -= band_gap
        ys = [rel[n][1] for n in ns]
        xs = [rel[n][0] for n in ns]
        mid = (max(ys) + min(ys)) / 2
        for n in ns:
            rel[n] = rel[n] - np.array([0.0, mid])
        size[ct] = (max(xs) - min(xs) + node_frac, max(ys) - min(ys) + H_L)

    gx, gy = block_gap
    h_row = {q: max((size[ct][1] for ct in cts if QUAD.get(ct, (0, 0))[1] == q), default=0.0)
             for q in (1, -1)}
    y_top = {1: gy / 2 + h_row[1], -1: -gy / 2}
    pos, extent = {}, {}
    for ct in cts:
        qx, qy = QUAD.get(ct, (0, 0))
        hw, hh = size[ct][0] / 2, size[ct][1] / 2
        anchor = np.array([qx * (gx / 2 + hw), y_top[qy] - hh])
        for n in [n for n in nodes if meta[n][1] == ct]:
            pos[n] = anchor + rel[n]
        extent[ct] = (anchor, hh)
    return pos, extent, meta, cts


def draw_stacked(agg, N, ax=None, title="", ncol=5, font=6.0, node_frac=0.60,
                 points_per_unit=54, row_gap=0.40, band_gap=0.50, block_gap=(1.00, 1.10),
                 receptors_top=True, legend=True, lw_range=(0.9, 4.6), min_freq=0.0,
                 label_scale=1.45, label_halo=2.6, legend_scale=1.9, node_style="fill"):
    """Stacked influence graph of a whole ensemble, in the toy model's Figure-3 encoding.

    Every edge any minimal network uses is drawn once, with its **width and colour intensity
    set by the fraction of the ensemble containing it**: a core edge (present in all N) is
    thick and saturated, an edge in a quarter of them is thin and pale. Palest are drawn
    first so the core stays readable on top.

    `agg` is {(u, v, sign): count} and `N` the ensemble size.
    """
    items = [((u, v, s), cnt / N) for (u, v, s), cnt in agg.items() if cnt / N >= min_freq]
    nodes = sorted({x for ((u, v, s), f) in items for x in (u, v)})
    pos, extent, meta, cts = _layout(nodes, ncol, node_frac, row_gap, band_gap,
                                     block_gap, receptors_top)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    xlim = (min(xs) - .75, max(xs) + .75)
    ylim = (min(ys) - 1.10, max(ys) + 1.05)
    if ax is None:
        W = (xlim[1] - xlim[0]) * points_per_unit / 72
        H = (ylim[1] - ylim[0]) * points_per_unit / 72
        _, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")

    D_PT = node_frac * points_per_unit
    NODE_SIZE = D_PT ** 2
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for ((u, v, s), f) in items:
        G.add_edge(u, v, sign=s)
    SHRINK = {n: NODE_SIZE * (RECT_ASPECT ** 2 if meta[n][0] == "R" else 1.0) for n in nodes}

    lo, hi = lw_range
    for ((u, v, s), f) in sorted(items, key=lambda kv: kv[1]):      # palest first
        # inhibition head: a flat T bar. Plain "-[" draws a bracket, whose two side ticks
        # read as a rake; lengthB=0 removes them, as in the toy model's renderer.
        head = "-|>" if s >= 0 else "-[,widthB=0.55,lengthB=0.0"
        nx.draw_networkx_edges(
            G, pos, edgelist=[(u, v)], ax=ax, arrows=True, arrowstyle=head,
            edge_color=freq_color(s, f), width=lo + (hi - lo) * f, alpha=.40 + .60 * f,
            arrowsize=max(9, 5.5 * (lo + (hi - lo) * f)),
            node_size=[NODE_SIZE if x == v else SHRINK[x] for x in G.nodes()],
            connectionstyle="arc3,rad=0.12")

    for ct in cts:
        center, hh = extent[ct]
        above = center[1] >= 0
        ax.text(center[0], center[1] + (hh + .28 if above else -hh - .28), DISPLAY.get(ct, ct),
                ha="center", va="bottom" if above else "top", fontsize=font * 1.9,
                fontweight="bold", color=COL[ct], alpha=.95)
    for kind, shape in [("R", RECT), ("L", "o")]:
        ns = [n for n in nodes if meta[n][0] == kind]
        if node_style == "outline":
            # white fill, cell colour on a thick border: the cell identity stays readable and
            # the only saturated areas of the figure are the edges
            ax.scatter([pos[n][0] for n in ns], [pos[n][1] for n in ns], marker=shape,
                       s=NODE_SIZE, c="white", edgecolors=[COL[meta[n][1]] for n in ns],
                       linewidths=2.4, zorder=1000)
        else:
            ax.scatter([pos[n][0] for n in ns], [pos[n][1] for n in ns], marker=shape,
                       s=NODE_SIZE, c=[COL[meta[n][1]] for n in ns],
                       edgecolors="0.25", linewidths=.7, zorder=1000)
    # gene labels sit on top of the node patches and over any edge passing behind them, so
    # each is given a white outline to hold its contrast
    import matplotlib.patheffects as pe
    lab = nx.draw_networkx_labels(G, pos, labels={n: gene_label(meta[n][2]) for n in nodes},
                                  font_size=font * label_scale, font_weight="bold",
                                  font_color="0.05", ax=ax)
    for t in lab.values():
        t.set_path_effects([pe.withStroke(linewidth=label_halo, foreground="white"), pe.Normal()])
    for t in ax.texts:
        t.set_zorder(1001)

    if legend:
        handles = [Line2D([0], [0], color=freq_color(1, f), lw=lo + (hi - lo) * f,
                          alpha=.40 + .60 * f, label=f"in {f:.0%} of the {N} graphs")
                   for f in (0.17, 0.5, 1.0)]
        handles += [Line2D([0], [0], color=freq_color(-1, 1.0), lw=hi, label="inhibition"),
                    Line2D([0], [0], color=freq_color(1, 1.0), lw=hi, label="activation")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.005), ncol=5,
                  fontsize=font * legend_scale, frameon=True, framealpha=.95, borderaxespad=0.,
                  handletextpad=.7, columnspacing=1.8)
    if title:
        ax.set_title(title, fontsize=font * 2.0, fontweight="bold", pad=10)
    ax.axis("off")
    return ax

import warnings

def _match_highlight(entries, edges, meta):
    """Return {(u, v)} of drawn edges matching 'CT_src & CT_tgt & gene_src & gene_tgt' entries."""
    def gene_ok(n, g):
        raw = meta[n][2]
        return g in (str(raw), str(gene_label(raw)))

    hit = set()
    for entry in entries or []:
        if isinstance(entry, str):
            parts = [p.strip() for p in entry.split("&")]
        else:
            parts = [str(p).strip() for p in entry]
        if len(parts) != 4:
            raise ValueError(f"Highlight entry needs 4 fields "
                             f"'ct_src & ct_tgt & gene_src & gene_tgt', got: {entry!r}")
        cs, ct, gs, gt = parts
        found = {(u, v) for (u, v) in edges
                 if str(meta[u][1]) == cs and str(meta[v][1]) == ct
                 and gene_ok(u, gs) and gene_ok(v, gt)}
        if not found:
            warnings.warn(f"Highlight entry matched no drawn edge: {entry!r}")
        hit |= found
    return hit


import matplotlib.patheffects as pe

GREEN, RED, BLUE = "#2ca02c", "#d62728", "#1f77b4"


def draw_stacked_vs_true(agg, true_agg, N, ax=None, title="", ncol=5, font=6.0, node_frac=0.60,
                         points_per_unit=54, row_gap=0.40, band_gap=0.50, block_gap=(1.00, 1.10),
                         receptors_top=True, legend=True, lw_range=(0.9, 4.6), min_freq=0.0,
                         label_scale=1.45, label_halo=2.6, legend_scale=1.9, node_style="fill",
                         red_freq=0.5, match_sign=True):
    """Ensemble ('liana') influence graph compared against a single 'true' network.

    agg       {(u, v, sign): count} for the ensemble, N = ensemble size
    true_agg  {(u, v, sign): count} for the true network (any positive count = present)

    Nodes: union of the nodes of both networks.
    Edges:
      green : in the true network AND in the ensemble at all (ensemble thickness)
      red   : in the true network but in NO ensemble graph (fixed medium thickness, `red_freq`)
      blue  : in the ensemble only (ensemble thickness)
    `match_sign=False` matches edges on (u, v) only, ignoring sign.
    """
    key = (lambda e: e) if match_sign else (lambda e: e[:2])
    true_set = {key(e) for e, c in true_agg.items() if c > 0}
    ens_set = {key(e) for e, c in agg.items() if c > 0}

    # (edge, frequency used for width/alpha, colour, category rank)
    items = []
    for e, cnt in agg.items():
        f = cnt / N
        if f < min_freq or cnt <= 0:
            continue
        if key(e) in true_set:
            items.append((e, f, GREEN, 1))
        else:
            items.append((e, f, BLUE, 0))
    for e, c in true_agg.items():
        if c > 0 and key(e) not in ens_set:
            items.append((e, red_freq, RED, 2))

    nodes = sorted({x for (u, v, s), *_ in items for x in (u, v)})
    pos, extent, meta, cts = _layout(nodes, ncol, node_frac, row_gap, band_gap,
                                     block_gap, receptors_top)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    xlim = (min(xs) - .75, max(xs) + .75)
    ylim = (min(ys) - 1.10, max(ys) + 1.05)
    if ax is None:
        W = (xlim[1] - xlim[0]) * points_per_unit / 72
        H = (ylim[1] - ylim[0]) * points_per_unit / 72
        _, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")

    D_PT = node_frac * points_per_unit
    NODE_SIZE = D_PT ** 2
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for (u, v, s), *_ in items:
        G.add_edge(u, v, sign=s)
    SHRINK = {n: NODE_SIZE * (RECT_ASPECT ** 2 if meta[n][0] == "R" else 1.0) for n in nodes}

    lo, hi = lw_range
    # blue first, then green, then red on top; palest first within each class
    for (u, v, s), f, col, _ in sorted(items, key=lambda it: (it[3], it[1])):
        head = "-|>" if s >= 0 else "-[,widthB=0.55,lengthB=0.0"
        nx.draw_networkx_edges(
            G, pos, edgelist=[(u, v)], ax=ax, arrows=True, arrowstyle=head,
            edge_color=col, width=lo + (hi - lo) * f, alpha=.40 + .60 * f,
            arrowsize=max(9, 5.5 * (lo + (hi - lo) * f)),
            node_size=[NODE_SIZE if x == v else SHRINK[x] for x in G.nodes()],
            connectionstyle="arc3,rad=0.12")

    for ct in cts:
        center, hh = extent[ct]
        above = center[1] >= 0
        ax.text(center[0], center[1] + (hh + .28 if above else -hh - .28), DISPLAY.get(ct, ct),
                ha="center", va="bottom" if above else "top", fontsize=font * 1.9,
                fontweight="bold", color=COL[ct], alpha=.95)
    for kind, shape in [("R", RECT), ("L", "o")]:
        ns = [n for n in nodes if meta[n][0] == kind]
        if node_style == "outline":
            ax.scatter([pos[n][0] for n in ns], [pos[n][1] for n in ns], marker=shape,
                       s=NODE_SIZE, c="white", edgecolors=[COL[meta[n][1]] for n in ns],
                       linewidths=2.4, zorder=1000)
        else:
            ax.scatter([pos[n][0] for n in ns], [pos[n][1] for n in ns], marker=shape,
                       s=NODE_SIZE, c=[COL[meta[n][1]] for n in ns],
                       edgecolors="0.25", linewidths=.7, zorder=1000)
    lab = nx.draw_networkx_labels(G, pos, labels={n: gene_label(meta[n][2]) for n in nodes},
                                  font_size=font * label_scale, font_weight="bold",
                                  font_color="0.05", ax=ax)
    for t in lab.values():
        t.set_path_effects([pe.withStroke(linewidth=label_halo, foreground="white"), pe.Normal()])
    for t in ax.texts:
        t.set_zorder(1001)

    if legend:
        w = lambda f: lo + (hi - lo) * f
        handles = [
            Line2D([0], [0], color=GREEN, lw=w(1.0), label="true & in ensemble (width = freq.)"),
            Line2D([0], [0], color=RED, lw=w(red_freq), label="true, missed by ensemble"),
            Line2D([0], [0], color=BLUE, lw=w(1.0), label="ensemble only (width = freq.)"),
            Line2D([0], [0], color="0.4", lw=2, marker=">", markersize=7, label="activation"),
            Line2D([0], [0], color="0.4", lw=2, marker="|", markersize=10,
                   markeredgewidth=2.5, label="inhibition"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.005), ncol=5,
                  fontsize=font * legend_scale, frameon=True, framealpha=.95, borderaxespad=0.,
                  handletextpad=.7, columnspacing=1.8)
    if title:
        ax.set_title(title, fontsize=font * 2.0, fontweight="bold", pad=10)
    ax.axis("off")
    return ax

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch

GREEN, RED, BLUE = "#2ca02c", "#d62728", "#1f77b4"


def draw_stacked_vs_true_2(agg, true_agg, N, ax=None, title="", font=6.5, pt_per_edge=13,
                           height_in=4.0, node_frac=0.60, lw_range=(0.9, 4.6), min_freq=0.0,
                           label_scale=1.0, red_freq=0.5, match_sign=True, legend=True,
                           legend_scale=1.4, node_style="fill", legend_ncol=6, highlight = False, allones = None):
    """Barcode version of draw_stacked_vs_true: one vertical line per edge.

    Ligand node on top, receptor node on the bottom (so genes repeat across the row).
    Order, left to right:
      1. ensemble ('liana') edges, thickest (most frequent) to thinnest
         green = also in the true network, blue = ensemble only (ensemble thickness)
      2. true edges missed by the whole ensemble, red, fixed medium thickness (`red_freq`)
    `match_sign=False` matches edges on (u, v) only.
    """
    key = (lambda e: e) if match_sign else (lambda e: e[:2])
    true_set = {key(e) for e, c in true_agg.items() if c > 0}
    ens_set = {key(e) for e, c in agg.items() if c > 0}

    # liana edges, thickest first (ties broken by name so the order is reproducible)
    liana = sorted(((e, cnt / N) for e, cnt in agg.items()
                    if cnt > 0 and cnt / N >= min_freq),
                   key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    items = [(e, f, GREEN if key(e) in true_set else BLUE) for e, f in liana]
    # missed true edges go at the end
    missed = sorted(e for e, c in true_agg.items() if c > 0 and key(e) not in ens_set)
    items += [(e, red_freq, RED) for e in missed]

    nodes = sorted({x for (u, v, s), *_ in items for x in (u, v)})
    _, _, meta, cts = _layout(nodes, 5, node_frac, 0.40, 0.50, (1.00, 1.10), True)

    n = len(items)
    node_pt = node_frac * pt_per_edge * 1.6            # node diameter in points
    fs = font * label_scale
    max_len = max(len(gene_label(meta[x][2])) for x in nodes)
    label_pt = fs * 0.62 * max_len + 8                 # room for the rotated gene labels
    H = height_in * 72                                 # y axis is in points
    pad = node_pt / 2 + label_pt

    if ax is None:
        W = n * pt_per_edge / 72 + 1.0
        _, ax = plt.subplots(figsize=(W, height_in + 2 * pad / 72 + 1.5))
    ax.set_xlim(-0.8, n - 0.2)
    ax.set_ylim(-pad, H + pad)

    lo, hi = lw_range
    xs_top, ys_top, c_top, xs_bot, c_bot = [], [], [], [], []
    for i, ((u, v, s), f, col) in enumerate(items):
        lw = lo + (hi - lo) * f
        head = "-|>" if s >= 0 else "-[,widthB=0.55,lengthB=0.0"
        shrink_b = (node_pt * (RECT_ASPECT if meta[v][0] == "R" else 1.0)) / 2 + 1
        ax.add_patch(FancyArrowPatch((i, H), (i, 0), arrowstyle=head, color=col,
                                     lw=lw, alpha=.40 + .60 * f,
                                     mutation_scale=max(9, 5.5 * lw),
                                     shrinkA=node_pt / 2 + 1, shrinkB=shrink_b,
                                     zorder=1))
        xs_top.append(i)
        c_top.append(COL[meta[u][1]])
        c_bot.append(COL[meta[v][1]])

    # nodes: ligands (circles) on top, receptors (RECT) on the bottom
    xs = list(range(n))
    for ys_, cols, shape in [(H, c_top, "o"), (0, c_bot, RECT)]:
        if node_style == "outline":
            ax.scatter(xs, [ys_] * n, marker=shape, s=node_pt ** 2, c="white",
                       edgecolors=cols, linewidths=2.4, zorder=10)
        else:
            ax.scatter(xs, [ys_] * n, marker=shape, s=node_pt ** 2, c=cols,
                       edgecolors="0.25", linewidths=.7, zorder=10)

    # yellow halo behind the nodes listed in `allones` (names given without the L_/R_ prefix)
    hl_handle = None
    if highlight and allones:
        hl = set(allones)
        strip = lambda name: name[2:] if name[:2] in ("L_", "R_") else name
        for ys_, shape, idx in [(H, "o", 0), (0, RECT, 1)]:
            xh = [i for i, (e, f, col) in enumerate(items) if strip(e[idx]) in hl]
            if xh:
                ax.scatter(xh, [ys_] * len(xh), marker=shape, s=(node_pt * 1.7) ** 2,
                           c="#ffe600", edgecolors="#e6b800", linewidths=1.5,
                           alpha=.85, zorder=9)
        hl_handle = Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffe600",
                           markeredgecolor="#e6b800", markersize=10,
                           label="highlighted node")

    # gene labels, rotated, outside the nodes (ligand above, receptor below)
    halo = [pe.withStroke(linewidth=2.0, foreground="white"), pe.Normal()]
    for i, ((u, v, s), f, col) in enumerate(items):
        t1 = ax.annotate(gene_label(meta[u][2]), (i, H), xytext=(0, node_pt / 2 + 2),
                         textcoords="offset points", rotation=90, ha="center", va="bottom",
                         fontsize=fs, fontweight="bold", color="0.05", zorder=11)
        t2 = ax.annotate(gene_label(meta[v][2]), (i, 0), xytext=(0, -node_pt / 2 - 2),
                         textcoords="offset points", rotation=90, ha="center", va="top",
                         fontsize=fs, fontweight="bold", color="0.05", zorder=11)
        t1.set_path_effects(halo)
        t2.set_path_effects(halo)

    if legend:
        w = lambda f: lo + (hi - lo) * f
        handles = [
            Line2D([0], [0], color=GREEN, lw=w(1.0), label="true & in ensemble"),
            Line2D([0], [0], color=RED, lw=w(red_freq), label="true, missed by ensemble"),
            Line2D([0], [0], color=BLUE, lw=w(1.0), label="ensemble only"),
            Line2D([0], [0], color="0.4", lw=2, marker=">", markersize=7, label="activation"),
            Line2D([0], [0], color="0.4", lw=2, marker="|", markersize=10,
                   markeredgewidth=2.5, label="inhibition"),
        ]
        handles += [Patch(facecolor=COL[ct], edgecolor="0.25", label=DISPLAY.get(ct, ct))
                    for ct in cts]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 0.0),
                  ncol=legend_ncol, fontsize=font * legend_scale, frameon=True,
                  framealpha=.95, borderaxespad=0.5)
    if title:
        ax.set_title(title, fontsize=font * 2.0, fontweight="bold", pad=10)
    ax.axis("off")
    return ax


def export_cytoscape(agg, N, out_path, ncol=5, node_frac=0.68, points_per_unit=90, row_gap=0.45,
                     band_gap=0.50, block_gap=(1.00, 1.10), receptors_top=True, lw_range=(0.9, 4.6),
                     font=12):
    """Cytoscape XGMML of the stacked influence graph: the same file-level content as `draw_stacked`
    called with make_fig5's settings (the defaults here).

    Same nodes and positions (`_layout`, 2x2 cell blocks, receptors banded above ligands, rows of
    `ncol`), same cell colours, receptor rectangles / ligand circles, one edge per (u, v, sign) with
    the width, colour and opacity set by the fraction of the N networks containing it, an arrowhead
    for activation and a T bar for inhibition, and a bold title per cell block. Palest edges come
    first so the core is drawn on top. Layout units are scaled by `points_per_unit`; y is flipped
    because Cytoscape's y axis points down.

    `agg` is {(u, v, sign): count}, as in `draw_stacked`. Returns (out_path, n_nodes, n_edges).
    """
    import xml.sax.saxutils as X
    esc = lambda s: X.escape(str(s), {'"': "&quot;"})
    items = [((u, v, s), c / N) for (u, v, s), c in agg.items()]
    nodes = sorted({x for ((u, v, s), f) in items for x in (u, v)})
    pos, extent, meta, cts = _layout(nodes, ncol, node_frac, row_gap, band_gap, block_gap,
                                     receptors_top)
    P = points_per_unit
    w = node_frac * P
    lo, hi = lw_range
    att = lambda name, value, typ=None: (f'<att name="{name}" value="{value}"' +
                                         (f' type="{typ}"' if typ else "") + "/>")

    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<graph label="cadot_stacked_influence_graph" directed="1" '
           'xmlns="http://www.cs.rpi.edu/XGMML">',
           f'  {att("networks", N, "integer")}']
    for n in nodes:
        kind, ct, g = meta[n]
        h = w * (RECT_ASPECT if kind == "R" else 1.0)
        x, y = pos[n][0] * P, -pos[n][1] * P
        out += [f'  <node id="{esc(n)}" label="{esc(gene_label(g))}">',
                f'    <graphics type="{"RECTANGLE" if kind == "R" else "ELLIPSE"}" x="{x:.1f}" '
                f'y="{y:.1f}" w="{w:.1f}" h="{h:.1f}" fill="{COL[ct]}" outline="#404040" width="1">',
                f'      {att("NODE_LABEL_FONT_SIZE", font, "integer")}',
                f'      {att("NODE_LABEL_FONT_FACE", "SansSerif.bold")}',
                f'      {att("NODE_LABEL_COLOR", "#0D0D0D")}', '    </graphics>',
                f'    {att("cell_type", esc(ct))}', f'    {att("layer", kind)}',
                f'    {att("gene", esc(gene_label(g)))}', '  </node>']
    for ct in cts:                       # block titles: label-only nodes, no fill, no border
        center, hh = extent[ct]
        above = center[1] >= 0
        y = center[1] + (hh + .28 if above else -hh - .28)
        out += [f'  <node id="title_{esc(ct)}" label="{esc(DISPLAY.get(ct, ct))}">',
                f'    <graphics type="RECTANGLE" x="{center[0] * P:.1f}" y="{-y * P:.1f}" w="{w * 2:.1f}" '
                f'h="{w * .6:.1f}" fill="#FFFFFF" outline="#FFFFFF" width="0">',
                f'      {att("NODE_TRANSPARENCY", 0, "integer")}',
                f'      {att("NODE_BORDER_TRANSPARENCY", 0, "integer")}',
                f'      {att("NODE_LABEL_FONT_SIZE", int(font * 1.9), "integer")}',
                f'      {att("NODE_LABEL_FONT_FACE", "SansSerif.bold")}',
                f'      {att("NODE_LABEL_COLOR", COL[ct])}', '    </graphics>',
                f'    {att("layer", "title")}', '  </node>']
    for i, ((u, v, s), f) in enumerate(sorted(items, key=lambda kv: kv[1])):     # palest first
        col = freq_color(s, f)
        out += [f'  <edge id="e{i}" source="{esc(u)}" target="{esc(v)}" '
                f'label="{"+" if s >= 0 else "-"}">',
                f'    <graphics width="{lo + (hi - lo) * f:.2f}" fill="{col}">',
                f'      {att("EDGE_STROKE_UNSELECTED_PAINT", col)}',
                f'      {att("EDGE_TRANSPARENCY", int(255 * (.40 + .60 * f)), "integer")}',
                f'      {att("EDGE_TARGET_ARROW_SHAPE", "DELTA" if s >= 0 else "T")}',
                f'      {att("EDGE_TARGET_ARROW_UNSELECTED_PAINT", col)}',
                f'      {att("EDGE_CURVED", "true", "boolean")}', '    </graphics>',
                f'    {att("sign", int(s), "integer")}',
                f'    {att("frequency", f"{f:.4f}", "real")}',
                f'    {att("n_networks", int(round(f * N)), "integer")}', '  </edge>']
    out.append('</graph>')
    with open(out_path, "w") as fh:
        fh.write("\n".join(out))
    return out_path, len(nodes), len(items)


def draw_network(edges, ax=None, title="", ncol=5, font=6.0, node_frac=0.60,
                 points_per_unit=54, row_gap=0.40, band_gap=0.50,
                 block_gap=(1.00, 1.10), receptors_top=True, legend=True,
                 highlight=None, nodes=None):
    """Draw a signed L/R network. `edges` is an iterable of (u, v, sign).

    highlight  optional set of (u, v) drawn with a halo, for marking what differs
    nodes      optional node list to lay out even if an edge never touches them, so that
               several networks can be drawn on a shared node set and compared position
               by position
    """
    edges = [(u, v, s) for (u, v, s) in edges]
    nodes = sorted(set(nodes) if nodes else {x for (u, v, s) in edges for x in (u, v)})
    meta = {n: parse(n) for n in nodes}
    cts = [ct for ct in CELL if any(meta[n][1] == ct for n in nodes)]

    # --- per-block grid, in slot units ---
    H_L, H_R = node_frac, node_frac * RECT_ASPECT
    rel, size = {}, {}
    for ct in cts:
        ns = [n for n in nodes if meta[n][1] == ct]
        ligs = sorted([n for n in ns if meta[n][0] == "L"], key=lambda n: meta[n][2])
        recs = sorted([n for n in ns if meta[n][0] == "R"], key=lambda n: meta[n][2])
        y = 0.0
        bands = ((recs, H_R + row_gap), (ligs, H_L + row_gap)) if receptors_top \
            else ((ligs, H_L + row_gap), (recs, H_R + row_gap))
        for band, pitch in bands:
            for i in range(0, len(band), ncol):
                row = band[i:i + ncol]
                for c, n in enumerate(row):
                    rel[n] = np.array([(c - (len(row) - 1) / 2), y])
                y -= pitch
            y -= band_gap
        ys = [rel[n][1] for n in ns]
        xs = [rel[n][0] for n in ns]
        mid = (max(ys) + min(ys)) / 2
        for n in ns:
            rel[n] = rel[n] - np.array([0.0, mid])
        size[ct] = (max(xs) - min(xs) + node_frac, max(ys) - min(ys) + H_L)

    # --- pack the blocks 2x2, each row sharing a top edge ---
    gx, gy = block_gap
    h_row = {q: max((size[ct][1] for ct in cts if QUAD.get(ct, (0, 0))[1] == q), default=0.0)
             for q in (1, -1)}
    y_top = {1: gy / 2 + h_row[1], -1: -gy / 2}
    pos, extent = {}, {}
    for ct in cts:
        qx, qy = QUAD.get(ct, (0, 0))
        hw, hh = size[ct][0] / 2, size[ct][1] / 2
        anchor = np.array([qx * (gx / 2 + hw), y_top[qy] - hh])
        for n in [n for n in nodes if meta[n][1] == ct]:
            pos[n] = anchor + rel[n]
        extent[ct] = (anchor, hh)

    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for (u, v, s) in edges:
        G.add_edge(u, v, sign=s)

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    xlim = (min(xs) - .75, max(xs) + .75)
    ylim = (min(ys) - 1.10, max(ys) + 1.05)
    if ax is None:
        W = (xlim[1] - xlim[0]) * points_per_unit / 72
        H = (ylim[1] - ylim[0]) * points_per_unit / 72
        _, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")

    D_PT = node_frac * points_per_unit
    NODE_SIZE = D_PT ** 2

    for ct in cts:
        center, hh = extent[ct]
        above = center[1] >= 0
        ax.text(center[0], center[1] + (hh + .28 if above else -hh - .28),
                DISPLAY.get(ct, ct), ha="center", va="bottom" if above else "top",
                fontsize=font * 1.9, fontweight="bold", color=COL[ct], alpha=.95)

    # a custom path marker cannot go through draw_networkx_nodes (it np.unique()s the shape)
    for kind, shape in [("R", RECT), ("L", "o")]:
        ns = [n for n in nodes if meta[n][0] == kind]
        ax.scatter([pos[n][0] for n in ns], [pos[n][1] for n in ns], marker=shape,
                   s=NODE_SIZE, c=[COL[meta[n][1]] for n in ns],
                   edgecolors="0.25", linewidths=.7, zorder=2)

    # an edge ENDING on a receptor shrinks by the half-width so the arrowhead clears the flat
    # box from any angle; one that only starts there keeps the tighter half-height
    SHRINK = [NODE_SIZE * (RECT_ASPECT ** 2 if meta[n][0] == "R" else 1.0) for n in G.nodes()]
    ecol = lambda u, v: ("#2ca02c" if G[u][v]["sign"] > 0
                         else ("#d62728" if G[u][v]["sign"] < 0 else "0.6"))
    same = lambda u, v: meta[u][1] == meta[v][1]
    inter = [(u, v) for (u, v, s) in edges if meta[v][0] == "R" and not same(u, v)]
    intra = [(u, v) for (u, v, s) in edges if (u, v) not in inter]
    for el, kw in ((intra, dict(width=.9, alpha=.55, arrowsize=7, node_size=SHRINK,
                                connectionstyle="arc3,rad=0.10")),
                   (inter, dict(width=2.2, alpha=.90, arrowsize=15, node_size=NODE_SIZE,
                                connectionstyle="arc3,rad=0.14"))):
        if el:
            nx.draw_networkx_edges(G, pos, edgelist=el, edge_color=[ecol(u, v) for u, v in el],
                                   arrows=True, arrowstyle="-|>", ax=ax, **kw)
    if highlight:
        hl = [(u, v) for (u, v, s) in edges if (u, v) in highlight]
        if hl:
            nx.draw_networkx_edges(G, pos, edgelist=hl, edge_color="#F2B705", arrows=True,
                                   arrowstyle="-|>", ax=ax, width=4.2, alpha=.55,
                                   arrowsize=15, node_size=NODE_SIZE,
                                   connectionstyle="arc3,rad=0.14")

    nx.draw_networkx_labels(G, pos, labels={n: gene_label(meta[n][2]) for n in nodes},
                            font_size=font, font_weight="bold", font_color="0.08", ax=ax)
    if legend:
        handles = [
            Line2D([0], [0], marker=RECT, color="w", markerfacecolor="0.7",
                   markeredgecolor="0.3", markersize=10, label="receptor"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="0.7",
                   markeredgecolor="0.3", markersize=9, label="ligand"),
            Line2D([0], [0], color="#2ca02c", lw=2.2, label="activation (+)"),
            Line2D([0], [0], color="#d62728", lw=2.2, label="inhibition (-)"),
            Line2D([0], [0], color="0.4", lw=2.8, label="intercellular"),
            Line2D([0], [0], color="0.4", lw=1.2, alpha=.7, label="within one cell type"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.005), ncol=3,
                  fontsize=font * 1.15, frameon=True, framealpha=.95, borderaxespad=0.,
                  handletextpad=.5, columnspacing=1.6)
    if title:
        ax.set_title(title, fontsize=font * 2.0, fontweight="bold", pad=10)
    ax.axis("off")
    return ax


def plot_core_variable(agg, N, committed, ax=None, layer="L->R"):
    """Horizontal bars: every edge of one layer by the fraction of graphs containing it."""
    pick = (lambda e: e[0].startswith("L_")) if layer == "L->R" else (lambda e: e[0].startswith("R_"))
    rows = sorted(((f"{u.removeprefix('L_').removeprefix('R_')} -> "
                    f"{v.removeprefix('R_').removeprefix('L_')}", c / N, (u, v, s) in committed)
                   for (u, v, s), c in agg.items() if pick((u, v, s))), key=lambda r: r[1])
    if ax is None:
        _, ax = plt.subplots(figsize=(9, max(3, .30 * len(rows))))
    ax.barh([r[0] for r in rows], [r[1] for r in rows],
            color=["#2b6cb0" if r[1] == 1 else "#90cdf4" for r in rows])
    for i, r in enumerate(rows):
        ax.text(r[1] + .012, i, "committed" if r[2] else "new", va="center", fontsize=7,
                color="#444" if r[2] else "#c05621")
    ax.set_xlim(0, 1.20)
    ax.set_xlabel(f"fraction of the {N} subset-minimal graphs")
    ax.set_title(f"{layer} edges: core (dark, 100%) vs variable (light)")
    ax.tick_params(labelsize=7.5)
    return ax
