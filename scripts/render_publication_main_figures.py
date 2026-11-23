"""Render the five revised main-text figures from saved numerical results.

The script uses fixed held-out predictions and analysis summaries only. It does not
train models or alter the canonical analysis outputs. PNG files are embedded in the
Markdown manuscript; matching vector PDFs are written for subsequent TeX assembly.
"""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PNG = ROOT / "results" / "figure_previews"
PDF = ROOT / "JCIM_tex" / "main" / "figures"
PNG.mkdir(parents=True, exist_ok=True)
PDF.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colors, with a neutral random-retention reference.
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GOLD = "#E69F00"
GRAY = "#666666"
LIGHT_GRAY = "#A6A6A6"
INK = "#222222"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#555555",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(PNG / f"{stem}.png", dpi=450)
    fig.savefig(PDF / f"{stem}.pdf")
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str, x: float = -0.16, y: float = 1.06) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def clean_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)
    ax.tick_params(width=0.65, length=3)


def figure1() -> None:
    fig = plt.figure(figsize=(7.5, 3.55))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.92, 1.48], wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(3)
    width = 0.32
    released = np.array([0.592, 0.834, np.nan])
    retrained = np.array([0.595, 0.881, 1.484])
    ax.bar(x - width / 2, np.nan_to_num(released), width, color=BLUE,
           label="Released weights", zorder=3)
    ax.bar(x + width / 2, retrained, width, color=ORANGE,
           label="Architecture-matched retraining", zorder=3)
    ax.errorbar([2 + width / 2], [1.484], yerr=[0.161], fmt="none", ecolor=INK,
                elinewidth=0.8, capsize=3, zorder=4)
    ax.scatter([0, 1], [0.599, 0.834], marker="D", s=25, facecolor="white",
               edgecolor=INK, linewidth=0.8, label="Published value", zorder=5)
    for i, value in enumerate([0.595, 0.881, 1.484]):
        ax.text(i + width / 2, value + 0.05, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, ["Random-record\nsplit", "External ligand\nholdout", "Ligand-disjoint\ncross-validation"])
    ax.set_ylabel(r"Mean absolute error ($\log K$)")
    ax.set_ylim(0, 1.82)
    ax.set_title("Evaluation regime")
    clean_axis(ax)
    panel_label(ax, "a", -0.23)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.01), fontsize=6.6,
              handlelength=1.2, borderaxespad=0)

    ax = fig.add_subplot(gs[0, 1])
    data = pd.read_csv(ROOT / "results/downstream_cv/ad_hoc_selectivity/ad_hoc_selectivity_summary.csv")
    data = data[data["scope"].eq("all_pairs")].copy()
    data["construction"] = np.where(data["selectivity_method"].str.startswith("direct"),
                                    "Direct selectivity model", "Composed from absolute binding")
    point = data[data["mop_ace"].isna()]
    for _, row in point.iterrows():
        ax.axvline(row["mop_rmse"], color="#CCCCCC", linewidth=0.65, linestyle=":", zorder=1)
    best_point = point.loc[point["mop_rmse"].idxmin()]
    ax.axvline(best_point["mop_rmse"], color=GRAY, linewidth=0.9, linestyle="--",
               label="Best point-only model", zorder=2)
    for construction, color in [("Composed from absolute binding", ORANGE),
                                ("Direct selectivity model", BLUE)]:
        subset = data[data["construction"].eq(construction) & data["mop_ace"].notna()]
        ax.errorbar(subset["mop_rmse"], subset["mop_ace"],
                    xerr=subset["mop_rmse_sd"], yerr=subset["mop_ace_sd"],
                    fmt="none", ecolor=color, elinewidth=0.45, capsize=0,
                    alpha=0.24, linestyle="none", zorder=2)
        ax.scatter(subset["mop_rmse"], subset["mop_ace"], s=15,
                   facecolor=color, edgecolor="white", linewidth=0.45,
                   alpha=0.90, label=construction, zorder=3)
    selected = data[data["source_model_id"].eq("DS2_RDKIT_MLPENS5_HETERO")].iloc[0]
    ax.scatter(selected["mop_rmse"], selected["mop_ace"], marker="*", s=125,
               facecolor=GOLD, edgecolor=INK, linewidth=0.65,
               label="Selected direct model", zorder=6)
    ax.set_xlabel(r"Pair-averaged RMSE ($\Delta\log K$)")
    ax.set_ylabel("Pair-averaged ACE")
    ax.set_title("Selectivity target and uncertainty calibration")
    ax.set_xlim(1.82, 2.48)
    ax.set_ylim(0.12, 0.40)
    clean_axis(ax)
    panel_label(ax, "b", -0.15)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, handletextpad=0.4,
              borderaxespad=0.1)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.88)
    save(fig, "fig1")


def pair_averaged_rmse(frame: pd.DataFrame) -> float:
    work = frame.copy()
    work["squared_error"] = (work["y_true"] - work["y_pred"]) ** 2
    by_pair = work.groupby("metal_species_pair")["squared_error"].agg(["count", "mean"])
    by_pair = by_pair[by_pair["count"] >= 3]
    return float(np.sqrt(by_pair["mean"]).mean())


def primary_retention() -> pd.DataFrame:
    folder = ROOT / "results/downstream_cv/ad_retention/fold_scores/DS2_RDKIT_MLPENS5_HETERO"
    scores = [
        "sigma_total", "pair_density_risk", "euclidean_feature_median",
        "mahalanobis_feature_centroid", "tanimoto_median_distance", "tanimoto_nn_distance",
    ]
    grid = [0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    rows = []
    for fold_number in range(5):
        frame = pd.read_csv(folder / f"fold{fold_number}.csv")
        n = len(frame)
        rng = np.random.default_rng(0)
        random_orders = [rng.permutation(n) for _ in range(20)]
        for retention in grid:
            k = n if retention == 1 else int(np.floor(retention * n))
            for score in scores:
                ordered = frame.sort_values([score, "record_id"], ascending=[True, True], kind="stable")
                value = pair_averaged_rmse(ordered.iloc[:k])
                rows.append({"fold_id": fold_number, "retention": retention,
                             "criterion": score, "rmse": value})
            random_values = [pair_averaged_rmse(frame.iloc[order[:k]]) for order in random_orders]
            rows.append({"fold_id": fold_number, "retention": retention,
                         "criterion": "random", "rmse": float(np.mean(random_values))})
    raw = pd.DataFrame(rows)
    raw.to_csv(PNG / "figure2_retention_source.csv", index=False)
    return raw


def figure2() -> None:
    curves = primary_retention()
    summary = curves.groupby(["criterion", "retention"])["rmse"].agg(["mean", "std"]).reset_index()
    labels = {
        "sigma_total": r"Predictive uncertainty $\sigma_{\mathrm{total}}$",
        "pair_density_risk": "Training-frequency count",
        "euclidean_feature_median": "Descriptor Euclidean median",
        "mahalanobis_feature_centroid": "Descriptor Mahalanobis centroid",
        "tanimoto_median_distance": "Fingerprint median distance",
        "tanimoto_nn_distance": "Fingerprint nearest-neighbor distance",
        "random": "Random retention",
    }
    colors = {
        "sigma_total": BLUE, "pair_density_risk": GOLD,
        "euclidean_feature_median": GREEN, "mahalanobis_feature_centroid": ORANGE,
        "tanimoto_median_distance": PURPLE, "tanimoto_nn_distance": "#56B4E9",
        "random": GRAY,
    }
    markers = {"sigma_total": "o", "pair_density_risk": "s",
               "euclidean_feature_median": "^", "mahalanobis_feature_centroid": "D",
               "tanimoto_median_distance": "v", "tanimoto_nn_distance": "P", "random": "o"}
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.15), gridspec_kw={"width_ratios": [1.42, 1], "wspace": 0.30})
    ax = axes[0]
    for criterion in labels:
        subset = summary[summary["criterion"].eq(criterion)].sort_values("retention")
        x = 100 * subset["retention"].to_numpy()
        y = subset["mean"].to_numpy()
        sd = subset["std"].fillna(0).to_numpy()
        ax.plot(x, y, color=colors[criterion], linewidth=1.65,
                linestyle="--" if criterion == "random" else "-",
                marker=markers[criterion], markersize=3.0, label=labels[criterion], zorder=3)
        ax.fill_between(x, y - sd, y + sd, color=colors[criterion],
                        alpha=0.16, linewidth=0, zorder=2)
    ax.set_xlabel("Held-out predictions retained (%)")
    ax.set_ylabel(r"Pair-averaged RMSE ($\Delta\log K$)")
    ax.set_xticks([10, 25, 50, 75, 100])
    ax.set_xlim(7, 103)
    ax.set_ylim(0.15, 2.35)
    ax.set_title("Retention against held-out error")
    clean_axis(ax)
    panel_label(ax, "a", -0.16)

    ax = axes[1]
    corr_labels = [
        "Predictive uncertainty", "Training-frequency count", "Descriptor Euclidean median",
        "Descriptor Mahalanobis centroid", "Fingerprint median distance",
        "Fingerprint nearest-neighbor",
    ]
    means = [0.648, 0.274, 0.250, 0.125, 0.102, -0.087]
    sds = [0.020, 0.024, 0.078, 0.076, 0.096, 0.070]
    corr_colors = [BLUE, GOLD, GREEN, ORANGE, PURPLE, "#56B4E9"]
    y = np.arange(len(corr_labels))[::-1]
    ax.barh(y, means, xerr=sds, color=corr_colors, height=0.46,
            error_kw={"ecolor": INK, "elinewidth": 0.65, "capsize": 2}, zorder=3)
    ax.axvline(0, color=INK, linewidth=0.8, zorder=2)
    ax.set_yticks([])
    ax.set_ylim(-0.60, 5.75)
    for yi, label in zip(y, corr_labels):
        ax.text(-0.20, yi + 0.29, label, ha="left", va="bottom", fontsize=7.0)
    ax.set_xlabel(r"Spearman $\rho$ with absolute error")
    ax.set_xlim(-0.22, 0.78)
    ax.set_title("Error-ordering association")
    clean_axis(ax)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.55, zorder=0)
    ax.grid(axis="y", visible=False)
    panel_label(ax, "b", -0.16)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, loc="lower center", ncol=3,
               handlelength=2.3, columnspacing=1.2, handletextpad=0.5, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.27, top=0.90)
    save(fig, "figure2_error_ordering")


def external_curve(data: pd.DataFrame, strategy: str, metric: str,
                   full_summary: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = data[data["strategy"].eq(strategy)]
    fold = selected.groupby(["fold_id", "retention"], as_index=False)[metric].mean()
    summary = fold.groupby("retention")[metric].agg(["mean", "std"]).reset_index()
    full = pd.read_json(full_summary, typ="series")["full_model"]
    x = np.append(summary["retention"].to_numpy() * 100, 100.0)
    y = np.append(summary["mean"].to_numpy(), full[f"{metric}_fold_mean"])
    sd = np.append(summary["std"].fillna(0).to_numpy(), full[f"{metric}_fold_sd"])
    return x, y, sd


def figure3() -> None:
    reference = ROOT / "external_validation" / "reference"
    big = pd.read_csv(reference / "bigsoldb" / "retention_fold_metrics.csv")
    liu = pd.read_csv(reference / "lanthanide" / "distance_retention" / "retention_fold_metrics.csv")
    big_summary = reference / "bigsoldb" / "main_text_summary.json"
    liu_summary = reference / "lanthanide" / "main_text_evaluation" / "main_text_summary.json"
    labels = {"uncertainty": r"Predictive uncertainty $\sigma_{\mathrm{total}}$",
              "tanimoto": "Fingerprint nearest-neighbor distance",
              "mahalanobis": "Joint-descriptor Mahalanobis distance", "random": "Random retention"}
    colors = {"uncertainty": BLUE, "tanimoto": PURPLE, "mahalanobis": GREEN, "random": GRAY}
    markers = {"uncertainty": "o", "tanimoto": "P", "mahalanobis": "^", "random": "o"}
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.55), gridspec_kw={"wspace": 0.34})
    settings = [
        (big, "row_rmse", big_summary, "BigSolDB: solute-disjoint solubility", r"Row-wise RMSE ($\log S$)"),
        (liu, "metal_pair_balanced_rmse", liu_summary, "Liu et al.: liquid–liquid extraction",
         r"Pair-averaged RMSE ($\log_{10}\alpha_{X/Y}$)"),
    ]
    for ax, (data, metric, summary, title, ylabel), letter in zip(axes, settings, ["a", "b"]):
        for strategy in ["uncertainty", "tanimoto", "mahalanobis", "random"]:
            x, y, sd = external_curve(data, strategy, metric, summary)
            ax.plot(x, y, color=colors[strategy], linewidth=1.75, marker=markers[strategy],
                    markersize=3.7, linestyle="--" if strategy == "random" else "-",
                    label=labels[strategy], zorder=3)
            ax.fill_between(x, y - sd, y + sd, color=colors[strategy],
                            alpha=0.18, linewidth=0, zorder=2)
        ax.set_title(title, pad=7)
        ax.set_xlabel("Held-out predictions retained (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlim(20, 105)
        clean_axis(ax)
        panel_label(ax, letter, -0.19)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, loc="lower center", ncol=2,
               handlelength=2.4, columnspacing=1.8, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.29, top=0.86)
    save(fig, "figure3_external_validation")


def figure4() -> None:
    absolute = np.array([
        [0.545, 0.821, 1.438, 2.974],
        [0.280, 0.650, 1.321, 2.524],
        [0.223, 0.509, 0.940, 2.150],
        [0.275, 0.545, 0.898, 1.817],
    ])
    normalized = np.array([
        [0.400, 0.448, 0.596, 0.783],
        [0.413, 0.650, 0.678, 0.968],
        [0.418, 0.628, 0.646, 0.988],
        [0.201, 0.305, 0.434, 0.872],
    ])
    marginals = [np.array([0.252, 0.604, 1.182, 2.569]),
                 np.array([0.407, 0.509, 0.558, 0.872])]
    fig = plt.figure(figsize=(7.5, 4.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.27, 1.0], hspace=0.10, wspace=0.42)
    for col, (matrix, marginal, title, cbar_label, marginal_label, letter) in enumerate([
        (absolute, marginals[0], r"Absolute error ($\Delta\log K$)", "Mean absolute error", "Marginal\nMAE", "a"),
        (normalized, marginals[1], "Normalized error", "Normalized RMSE", "Marginal\nnorm. RMSE", "b"),
    ]):
        top = fig.add_subplot(gs[0, col])
        top.plot(np.arange(4), marginal, color=BLUE, marker="o", markersize=3.5, linewidth=1.5)
        top.fill_between(np.arange(4), 0, marginal, color=BLUE, alpha=0.08)
        top.set_xlim(-0.5, 3.5)
        top.set_ylim(bottom=0)
        top.set_xticks(np.arange(4), [])
        top.set_ylabel(marginal_label, fontsize=7)
        top.set_title(title, pad=6)
        clean_axis(top)
        panel_label(top, letter, -0.18, 1.18)

        ax = fig.add_subplot(gs[1, col])
        image = ax.imshow(matrix, cmap="viridis", aspect="auto")
        norm = mpl.colors.Normalize(vmin=matrix.min(), vmax=matrix.max())
        colormap = mpl.colormaps["viridis"]
        for i in range(4):
            for j in range(4):
                red, green, blue, _ = colormap(norm(matrix[i, j]))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                        fontsize=7.2, color=INK if luminance > 0.52 else "white")
        ax.set_xticks(np.arange(4), ["Q1", "Q2", "Q3", "Q4"])
        ax.set_yticks(np.arange(4), ["Q1", "Q2", "Q3", "Q4"])
        ax.set_xlabel("Predictive uncertainty quartile")
        ax.set_ylabel("Training-support quartile")
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(which="major", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
        colorbar.set_label(cbar_label, fontsize=7.2)
        colorbar.ax.tick_params(labelsize=6.8, width=0.6)
        colorbar.outline.set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.12, top=0.89)
    save(fig, "fig4")


def figure5() -> None:
    data = pd.read_csv(ROOT / "results/task_level_decision_value/fixed_coverage_fold_metrics.csv")
    methods = ["uncertainty_mean", "tanimoto", "mahalanobis", "random"]
    labels = {"uncertainty_mean": r"Mean predictive uncertainty $\bar\sigma$",
              "tanimoto": "Mean fingerprint nearest-neighbor distance",
              "mahalanobis": "Mean joint-descriptor Mahalanobis distance", "random": "Random retention"}
    colors = {"uncertainty_mean": BLUE, "tanimoto": PURPLE, "mahalanobis": GREEN, "random": GRAY}
    markers = {"uncertainty_mean": "o", "tanimoto": "P", "mahalanobis": "^", "random": "o"}
    titles = {"primary": "Stability constants", "lanthanide": "Liu et al.: extraction", "bigsoldb": "BigSolDB: solubility"}
    units = {"primary": r"$\Delta\log K$", "lanthanide": r"$\log_{10}\alpha_{X/Y}$", "bigsoldb": r"$\log S$"}
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.65), gridspec_kw={"wspace": 0.42})
    for ax, dataset, letter in zip(axes, ["primary", "lanthanide", "bigsoldb"], ["a", "b", "c"]):
        for method in methods:
            selected = data[data["dataset"].eq(dataset) & data["method"].eq(method)]
            summary = selected.groupby("coverage")["task_equal_rmse"].agg(["mean", "std"]).reset_index()
            x = 100 * summary["coverage"].to_numpy()
            y = summary["mean"].to_numpy()
            sd = summary["std"].fillna(0).to_numpy()
            ax.plot(x, y, color=colors[method], linewidth=1.65, marker=markers[method], markersize=3.5,
                    linestyle="--" if method == "random" else "-", label=labels[method], zorder=3)
            ax.fill_between(x, y - sd, y + sd, color=colors[method],
                            alpha=0.18, linewidth=0, zorder=2)
        ax.set_title(titles[dataset], pad=7)
        ax.set_xlabel("Prediction groups retained (%)")
        ax.set_ylabel(f"Group-averaged RMSE\n({units[dataset]})")
        ax.set_xticks([25, 50, 75, 100])
        ax.set_xlim(20, 105)
        clean_axis(ax)
        panel_label(ax, letter, -0.25)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, frameon=False, loc="lower center", ncol=2,
               handlelength=2.4, columnspacing=1.5, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.29, top=0.86)
    save(fig, "figure5_groupwise_retention")


def main() -> None:
    for function in [figure1, figure2, figure3, figure4, figure5]:
        function()
        print(f"Rendered {function.__name__}")


if __name__ == "__main__":
    main()
