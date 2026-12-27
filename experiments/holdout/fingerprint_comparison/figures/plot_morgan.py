"""Render the verified seed-42 comparison with the supplied parity-plot layout."""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from audit_panel_alignment import require_matplotlib_panel_alignment

HERE = Path(__file__).resolve().parent
SEED = 42
MODELS = {"CatBoost": "CatBoost", "RandomForest": "Random forest", "LightGBM": "LightGBM"}
SINGLE = "Morgan_LightGBM_PCE"
PAIR = "Morgan_CatBoost_RandomForest_PCE"
LOWER, XMAX, YMAX = -2.0, 22.7, 25.35
BLUE, RED = "#2877ae", "#bd302d"

def load_results():
    path = HERE.parent
    predictions = pd.read_csv(path / f"paired_predictions_{SEED}.csv", encoding="utf-8-sig")
    membership = pd.read_csv(path.parent / "stratified" / "splits" / f"assignment_{SEED}.csv",
                             encoding="utf-8-sig")
    test = membership.loc[membership["set"].eq("test")].reset_index(drop=True)
    assert predictions.sample_id.equals(test.sample_id)
    assert predictions.doi_group.equals(test.doi_group)
    assert predictions.sample_id.is_unique and len(predictions) == 1461
    assert membership["set"].value_counts().to_dict() == {"train": 5841, "test": 1461}
    records = pd.read_csv(path / "paired_scores.csv")
    ref = records.loc[records.seed.eq(SEED) & records.fingerprint.eq("Morgan")].set_index("model")
    observed = predictions.PCE_max_percent.to_numpy()
    assert np.isfinite(observed).all()
    result = {}
    for name in MODELS:
        values = predictions[f"{name}_Morgan"].to_numpy()
        assert np.isfinite(values).all()
        metric = dict(n=len(observed), rmse_pce_pp=root_mean_squared_error(observed, values),
                      mae_pce_pp=mean_absolute_error(observed, values), r_squared=r2_score(observed, values),
                      pearson_r=pearsonr(observed, values).statistic)
        np.testing.assert_allclose(list(metric.values()), ref.loc[name, list(metric)],
                                   rtol=0, atol=1e-10)
        assert observed.min() >= LOWER and observed.max() <= XMAX
        assert values.min() >= LOWER and values.max() <= YMAX
        result[name] = (values, metric)
        print(name, {key: round(value, 6) for key,value in metric.items()})
    return observed, result

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "axes.labelsize": 10.1, "axes.titlesize": 12.4, "axes.linewidth": 0.85,
    "xtick.labelsize": 9.0, "ytick.labelsize": 9.0, "xtick.major.width": 0.72, "ytick.major.width": 0.72,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "svg.fonttype": "none", "pdf.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})

def draw_panel(ax, model, letter, observed, values, m):
    ax.set_title(MODELS[model], fontweight="bold", pad=5)
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, 6.25),
                textcoords="offset points", ha="left", va="bottom", fontweight="bold",
                fontsize=11.0, annotation_clip=False)
    ax.set(xlim=(LOWER, XMAX), ylim=(LOWER, YMAX),
           xlabel="Experimental PCE (%)", ylabel="Predicted PCE (%)")
    ax.set_aspect("equal", adjustable="box")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(2.5))
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.labelpad = 4.2
    ax.tick_params(direction="out", color="#25282c", pad=2.2)
    ax.scatter(observed, values, s=10.7, color=BLUE, alpha=0.52, linewidths=0, edgecolors="none", zorder=2)
    ax.plot([LOWER,XMAX], [LOWER,XMAX], color=RED, linestyle=(0,(4.1,2.4)), linewidth=1.15, zorder=3)
    text = ax.text(
        0.030, 0.974, f"N = {m['n']:,}\nRMSE = {m['rmse_pce_pp']:.3f}\nMAE = {m['mae_pce_pp']:.3f}"
        f"\nR² = {m['r_squared']:.4f}\nPearson r = {m['pearson_r']:.4f}",
        transform=ax.transAxes, ha="left", va="top", linespacing=1.03, fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.18", facecolor="white",
                  edgecolor="#9aa1a7", linewidth=.75), zorder=5,
    )
    marker = Line2D([0], [0], color=RED, linestyle=(0,(4.1,2.4)), linewidth=1.15,
                    label="Ideal prediction")
    legend = ax.legend(handles=[marker], loc="lower right", bbox_to_anchor=(.991,.032),
                       borderaxespad=0, borderpad=.22, handlelength=1.58, handletextpad=.52,
                       fontsize=8.2, frameon=False)
    return text,legend

def grid_segments(ax, boundaries, positions, vertical):
    for position in positions:
        edge = ax.get_ylim() if vertical else ax.get_xlim()
        cuts = sorted((box.y0,box.y1) if vertical else (box.x0,box.x1)
                      for box in boundaries
                      if ((box.x0 <= position <= box.x1) if vertical else
                          (box.y0 <= position <= box.y1)))
        remaining = []
        start, end = edge
        for floor, ceiling in cuts:
            if start < floor < end:
                remaining.append((start, floor))
            start = max(start, ceiling)
        if start < end:
            remaining.append((start, end))
        style = dict(color="#e1e8eb", linewidth=.5, linestyle=(0,(1.25,2.0)), zorder=0)
        for a,b in remaining:
            if vertical:
                ax.plot([position,position],[a,b],**style)
            else:
                ax.plot([a,b],[position,position],**style)

def export(names, basename, observed, results):
    if len(names) == 2:
        fig, panel = plt.subplots(1, 2, figsize=(7.35,4.3275), dpi=600)
        fig.subplots_adjust(left=.078, right=.958, bottom=.160, top=.885, wspace=.28)
    else:
        fig, ax = plt.subplots(1, 1, figsize=(3.70,4.3275), dpi=600)
        panel = [ax]
        fig.subplots_adjust(left=.155, right=.920, bottom=.160, top=.885)
    artists = [draw_panel(ax, name, "abc"[i] if len(names)>1 else "c", observed, *results[name])
               for i,(ax,name) in enumerate(zip(panel,names))]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax,name,(text,legend) in zip(panel,names,artists):
        boxes = [element.padded(3).transformed(ax.transData.inverted()) for element in
                 (text.get_bbox_patch().get_window_extent(renderer),legend.get_window_extent(renderer))]
        values = results[name][0]
        for box in boxes:
            hidden = (observed >= box.x0) & (observed <= box.x1) & (values >= box.y0) & (values <= box.y1)
            assert not hidden.any(), (name, int(hidden.sum()), box.extents.tolist())
        grid_segments(ax, boxes, np.arange(0, XMAX, 2.5), True)
        grid_segments(ax, boxes, np.arange(0, YMAX, 2.5), False)
    require_matplotlib_panel_alignment(
        fig, json_out=str(HERE / f"{basename}.alignment.json"), tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, strict=True, require_panel_labels=len(names)>1,
    )
    fig.savefig(HERE / f"{basename}.png", dpi=600)
    fig.savefig(HERE / f"{basename}.pdf", dpi=600)
    fig.savefig(HERE / f"{basename}.svg")
    fig.savefig(HERE / f"{basename}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

if __name__ == "__main__":
    observed, results = load_results()
    export(["CatBoost", "RandomForest"], PAIR, observed, results)
    export(["LightGBM"], SINGLE, observed, results)
