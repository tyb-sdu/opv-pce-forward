import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from audit_panel_alignment import require_matplotlib_panel_alignment

directory = Path(__file__).resolve().parent
info = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
expected = json.loads((directory / "test_scores.json").read_text(encoding="utf-8"))
columns = [info["target"], "Ridge", "GBRT"]
test = pd.read_csv(directory / "test_predictions.csv", encoding="utf-8-sig")
memberships = pd.read_csv(directory / "split_assignments.csv", encoding="utf-8-sig")
assert len(test) == info["test_count"] == 1254
assert info["train_count"] == 6048
assert test.sample_id.tolist() == memberships.loc[memberships.set.eq("test"), "sample_id"].tolist()
assert not memberships.groupby("doi_group").set.nunique().gt(1).any()
assert np.isfinite(test[columns].to_numpy()).all()
observed = test[info["target"]].to_numpy()

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 9.4,
    "axes.titlesize": 11,
    "axes.linewidth": 0.72,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.1,
    "ytick.major.size": 3.1,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.90), dpi=600)
fig.subplots_adjust(left=0.087, right=0.988, bottom=0.181, top=0.900, wspace=0.20)
lower = min(-2, math.floor(float(test[columns].min().min()) - 0.03))
x_max = max(22.7, float(observed.max()) + 0.7)
y_max = max(25.35, float(test[["Ridge", "GBRT"]].max().max()) + 3.9)
red, blue = "#bd302d", "#2877ae"
panels = []
for i, (ax, model, title) in enumerate(
    zip(axes, ("Ridge", "GBRT"), ("Ridge regression", "GBRT"))
):
    predicted = test[model].to_numpy()
    residual = predicted - observed
    score = {
        "n": len(observed),
        "rmse_pce_pp": np.sqrt(np.mean(residual**2)),
        "mae_pce_pp": np.mean(np.abs(residual)),
        "r_squared": 1 - np.sum(residual**2) / np.sum((observed - observed.mean())**2),
        "pearson_r": np.corrcoef(observed, predicted)[0, 1],
    }
    assert all(np.isclose(value, expected[model][key], atol=1e-12, rtol=1e-12)
               for key, value in score.items())
    ax.set_title(title, fontweight="bold", pad=5)
    ax.annotate(
        "ab"[i], (0, 1), xycoords="axes fraction", xytext=(0, 5),
        textcoords="offset points", ha="left", va="bottom", fontweight="bold",
        fontsize=10, annotation_clip=False,
    )
    ax.set(xlim=(lower, x_max), ylim=(lower, y_max),
           xlabel="Experimental PCE (%)", ylabel="Predicted PCE (%)")
    ax.set_aspect("equal", adjustable="box")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(2.5))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.labelpad = 3.5
    ax.tick_params(direction="out", color="#2d3034", pad=2)
    ax.scatter(observed, predicted, s=10, color=blue, alpha=0.53,
               linewidths=0, edgecolors="none", zorder=2)
    ax.plot([lower, x_max], [lower, x_max], color=red, linestyle=(0, (4.1, 2.4)),
            linewidth=1.05, zorder=3)

    stats = ax.text(
        0.031, 0.975,
        f"N = {score['n']:,}\nRMSE = {score['rmse_pce_pp']:.3f}\nMAE = {score['mae_pce_pp']:.3f}"
        f"\nR² = {score['r_squared']:.4f}\nPearson r = {score['pearson_r']:.4f}",
        transform=ax.transAxes, ha="left", va="top", linespacing=1.06, fontsize=7.35,
        bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.18",
                  facecolor="white", edgecolor="#9aa1a7", linewidth=0.65),
        zorder=6,
    )
    handle = Line2D([0], [0], color=red, linestyle=(0, (4.1, 2.4)), linewidth=1.05,
                    label="Ideal prediction")
    legend = ax.legend(
        handles=[handle], loc="lower right", bbox_to_anchor=(0.992, 0.028),
        borderaxespad=0, borderpad=0.24, handlelength=1.65, handletextpad=0.45,
        fontsize=7.35, frameon=False,
    )
    panels.append((ax, stats, legend, predicted))

def annotation_geometry():
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_bounds = []
    overlaps = []
    for ax, stats, legend, prediction in panels:
        boxes = [
            bbox.padded(2).transformed(ax.transData.inverted())
            for bbox in (stats.get_bbox_patch().get_window_extent(renderer),
                         legend.get_window_extent(renderer))
        ]
        panel_bounds.append(boxes)
        hits = []
        for box in boxes:
            hits.append(int(np.sum((observed >= box.x0) & (observed <= box.x1)
                                   & (prediction >= box.y0) & (prediction <= box.y1))))
        overlaps.append(hits)
    return panel_bounds, overlaps

for extra_height in (0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0):
    for ax in axes:
        ax.set_ylim(lower, y_max + extra_height)
    bounds_by_panel, overlaps = annotation_geometry()
    if not any(sum(panel) for panel in overlaps):
        break
else:
    raise ValueError(f"Plot annotations obscure points {overlaps}")

def draw_grid(ax, boxes, values, vertical):
    style = dict(color="#e2e7eb", linewidth=0.44, linestyle=(0, (1.5, 2.1)), zorder=0)
    for value in values:
        segments = [ax.get_ylim() if vertical else ax.get_xlim()]
        for box in boxes:
            across = (box.x0, box.x1) if vertical else (box.y0, box.y1)
            if not across[0] <= value <= across[1]:
                continue
            cut_low, cut_high = (box.y0, box.y1) if vertical else (box.x0, box.x1)
            kept = []
            for start, end in segments:
                if cut_high <= start or cut_low >= end:
                    kept.append((start, end))
                    continue
                if start < cut_low:
                    kept.append((start, cut_low))
                if cut_high < end:
                    kept.append((cut_high, end))
            segments = kept
        for start, end in segments:
            if vertical:
                ax.plot([value, value], [start, end], **style)
            else:
                ax.plot([start, end], [value, value], **style)

for ax, bounds in zip(axes, bounds_by_panel):
    draw_grid(ax, bounds, np.arange(0, x_max, 2.5), vertical=True)
    draw_grid(ax, bounds, np.arange(0, ax.get_ylim()[1], 2.5), vertical=False)
fig.text(
    0.095, 0.061,
    f"Single holdout test. {info['train_count']:,} training records and "
    f"{info['test_count']:,} test records from {info['test_doi_count']} test DOIs.",
    ha="left", va="center", fontsize=7.7, color="#353a41",
)
require_matplotlib_panel_alignment(
    fig, json_out=str(directory / "alignment.json"), tolerance_pt=1.5,
    gutter_tolerance_pt=1.5, require_panel_labels=True, strict=True,
)
basename = "Ridge_GBRT_PCE_Single_Holdout"
fig.savefig(directory / f"{basename}.png", dpi=600)
fig.savefig(directory / f"{basename}.pdf", dpi=600)
fig.savefig(directory / f"{basename}.svg")
fig.savefig(directory / f"{basename}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)
