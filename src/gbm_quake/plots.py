from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .codebook import feature_label
from .triage import operating_curve, threshold_for_recall, to_band, triage_score

BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
GRADE_COLORS = {1: "#84b9f3", 2: "#257de0", 3: "#0f4a96"}
GRADE_NAMES = {1: "Grade 1 (low)", 2: "Grade 2 (medium)", 3: "Grade 3 (severe)"}
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#84b9f3", "#1757ac", "#0e3d7e"]
)

MODEL_NAMES = {
    "lightgbm_default": "LightGBM (default)",
    "lightgbm_tuned": "LightGBM (tuned)",
    "xgboost_default": "XGBoost (default)",
    "xgboost_tuned": "XGBoost (tuned)",
    "catboost_default": "CatBoost (default)",
    "catboost_tuned": "CatBoost (tuned)",
    "random_forest": "Random forest",
    "logistic_regression": "Logistic regression",
    "majority": "Majority class",
}


def model_name(variant: str) -> str:
    return MODEL_NAMES.get(variant, variant)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
        }
    )


def _caption(fig, text: str) -> None:
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=8.5, color=INK2, wrap=True)


def class_distribution(y: pd.Series):
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar([GRADE_NAMES[g] for g in counts.index], counts.values, width=0.5, color=BLUE)
    for i, v in enumerate(counts.values):
        ax.annotate(
            f"{v:,}  ({v / counts.sum():.0%})",
            (i, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.margins(y=0.12)
    ax.set_title(f"Damage grade of {counts.sum():,} surveyed buildings")
    ax.set_ylabel("Buildings")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
    ax.grid(axis="x", visible=False)
    return fig


def model_comparison(cv_summary: pd.DataFrame):
    df = cv_summary.copy()
    df["name"] = df["model"].map(model_name)
    df["is_gbm"] = df["model"].str.contains("lightgbm|xgboost|catboost")
    df = df.sort_values("accuracy_mean")
    ypos = np.arange(len(df))
    colors = np.where(df["is_gbm"], BLUE, MUTED)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11, 0.42 * len(df) + 1.6),
        sharey=True,
        gridspec_kw={"width_ratios": [1.2, 1.2, 1]},
    )
    panels = [("accuracy", "Accuracy (micro-F1)"), ("macro_f1", "Macro-F1")]
    for ax, (metric, title) in zip(axes[:2], panels, strict=True):
        ax.errorbar(
            df[f"{metric}_mean"],
            ypos,
            xerr=df[f"{metric}_ci95"],
            fmt="none",
            ecolor=AXIS,
            elinewidth=1.5,
            capsize=0,
        )
        ax.scatter(
            df[f"{metric}_mean"], ypos, s=55, c=colors, edgecolors="white", linewidths=1.5, zorder=3
        )
        best = df[f"{metric}_mean"].max()
        ax.annotate(
            f"{best:.3f}",
            (best, ypos[np.argmax(df[f"{metric}_mean"].to_numpy())]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(left=max(0.5, df["accuracy_mean"].min() - 0.03))
    axes[1].set_xlim(left=max(0.2, df["macro_f1_mean"].min() - 0.03))

    fit = df["fit_seconds_mean"].clip(lower=0.01)
    axes[2].barh(ypos, fit, height=0.5, color=colors)
    axes[2].set_xscale("log")
    axes[2].set_title("Training time (s, log scale)")
    axes[2].grid(axis="y", visible=False)
    for y_, v in zip(ypos, fit, strict=True):
        axes[2].text(
            v * 1.15, y_, f"{v:.0f}s" if v >= 1 else "<1s", va="center", fontsize=8.5, color=INK2
        )

    axes[0].set_yticks(ypos, df["name"])
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=BLUE, markersize=7, label="Gradient boosting"),
        plt.Line2D([], [], marker="o", ls="", color=MUTED, markersize=7, label="Baseline"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.04))
    fig.suptitle(
        "Model comparison: 5-fold cross-validation on 208,480 buildings",
        x=0.0,
        ha="left",
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    return fig


def confusion(y_true, pred, title: str):
    labels = [1, 2, 3]
    cm = (
        pd.crosstab(pd.Series(y_true, name="t"), pd.Series(pred, name="p"))
        .reindex(index=labels, columns=labels, fill_value=0)
        .to_numpy()
    )
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n{share[i, j]:.0%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if share[i, j] > 0.45 else INK,
            )
    ax.set_xticks(range(3), ["1", "2", "3"])
    ax.set_yticks(range(3), ["1", "2", "3"])
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
    return fig


def triage_operating_curve(y_true, proba, anchors, cuts, target_recall: float):
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    score = triage_score(proba, anchors)
    curve = operating_curve(score, y_true)
    p3_curve = operating_curve(100 * proba[:, 2], y_true)
    prevalence = (y_true == 3).mean()

    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.plot([0, 100], [0, 100], color=AXIS, lw=1, zorder=1)
    ax.text(62, 57, "Random order", color=INK2, fontsize=8.5, rotation=33)
    ax.plot(
        100 * p3_curve["flagged_share"],
        100 * p3_curve["recall"],
        color=ORANGE,
        lw=2,
        label="Ranked by P(grade 3) only",
    )
    ax.plot(
        100 * curve["flagged_share"],
        100 * curve["recall"],
        color=BLUE,
        lw=2,
        label="Ranked by triage score (1–100)",
    )

    pred = np.asarray([1, 2, 3])[np.argmax(proba, axis=1)]
    points = []
    argmax_flag = (pred == 3).mean()
    argmax_rec = ((pred == 3) & (y_true == 3)).sum() / (y_true == 3).sum()
    points.append((argmax_flag, argmax_rec, "Predicted grade 3 (argmax)"))
    band3 = to_band(score, cuts) == 3
    points.append(
        (
            band3.mean(),
            (band3 & (y_true == 3)).sum() / (y_true == 3).sum(),
            f"Score ≥ {cuts[1]:g} (band 3)",
        )
    )
    t = threshold_for_recall(score, y_true, target_recall)
    flagged = score >= t
    points.append(
        (flagged.mean(), (flagged & (y_true == 3)).sum() / (y_true == 3).sum(), f"Score ≥ {t:.1f}")
    )
    offsets = [(10, -22), (10, -6), (-12, 10)]
    for (fx, rx, label), (dx, dy) in zip(points, offsets, strict=True):
        ax.scatter(100 * fx, 100 * rx, s=60, color=INK, edgecolors="white", linewidths=2, zorder=4)
        ax.annotate(
            f"{label}\ninspect {fx:.0%}, catch {rx:.0%}",
            (100 * fx, 100 * rx),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            ha="right" if dx < 0 else "left",
            va="bottom" if dy > 0 else "top",
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Buildings flagged for inspection (% of all buildings)")
    ax.set_ylabel("Severely damaged (grade 3) buildings caught (%)")
    ax.set_title("Choosing an inspection threshold with the triage score")
    ax.legend(loc="lower right")
    _caption(
        fig,
        f"Holdout set, {len(y_true):,} buildings; {prevalence:.0%} are grade 3. "
        "Every point on a curve is one threshold.",
    )
    return fig


def score_by_grade(y_true, score, cuts):
    y_true, score = np.asarray(y_true), np.asarray(score)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bins = np.linspace(0, 100, 51)
    for g in (1, 2, 3):
        ax.hist(
            score[y_true == g],
            bins=bins,
            density=True,
            histtype="step",
            lw=2,
            color=GRADE_COLORS[g],
            label=f"True {GRADE_NAMES[g].lower()}",
        )
    for c in cuts:
        ax.axvline(c, color=AXIS, lw=1)
    top = ax.get_ylim()[1]
    for x, txt in [
        (cuts[0] / 2, "band 1"),
        (sum(cuts) / 2, "band 2"),
        ((cuts[1] + 100) / 2, "band 3"),
    ]:
        ax.text(x, top * 0.97, txt, ha="center", va="top", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Triage score")
    ax.set_ylabel("Density")
    ax.set_yticks([])
    ax.set_title("Triage score distribution by true damage grade")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
    return fig


def calibration(reliability: pd.DataFrame, ece: float):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
    ax.text(0.62, 0.55, "Perfect calibration", rotation=42, fontsize=8.5, color=INK2)
    for g, d in reliability.groupby("grade"):
        ax.plot(
            d["mean_predicted"],
            d["observed_rate"],
            color=GRADE_COLORS[g],
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=GRADE_NAMES[g],
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(f"Probability calibration (top-label ECE = {ece:.3f})")
    ax.legend(loc="upper left")
    return fig


def spatial(summary: pd.DataFrame):
    order = ["all", "structure-only"]
    names = {"all": "All features", "structure-only": "Building features only\n(no location IDs)"}
    schemes = [
        ("random", BLUE, "Random CV (regions seen in training)"),
        ("spatial", ORANGE, "Unseen regions (leave-regions-out CV)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    for ax, (metric, title) in zip(
        axes, [("accuracy", "Accuracy"), ("grade3_recall", "Grade-3 recall")], strict=True
    ):
        for k, (scheme, color, label) in enumerate(schemes):
            d = summary[summary["cv"] == scheme].set_index("features").loc[order]
            y = np.arange(len(order)) + (k - 0.5) * 0.28
            ax.errorbar(
                d[f"{metric}_mean"],
                y,
                xerr=d[f"{metric}_ci95"],
                fmt="none",
                ecolor=AXIS,
                elinewidth=1.5,
            )
            ax.scatter(
                d[f"{metric}_mean"],
                y,
                s=55,
                color=color,
                edgecolors="white",
                linewidths=1.5,
                zorder=3,
                label=label,
            )
            for xv, yv in zip(d[f"{metric}_mean"], y, strict=True):
                ax.text(xv, yv + 0.13, f"{xv:.3f}", ha="center", fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.25)
    axes[0].set_yticks(range(len(order)), [names[o] for o in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.18), ncol=2)
    fig.suptitle(
        "Does the model work in regions it has never seen?",
        x=0.0,
        ha="left",
        fontweight="bold",
        y=1.13,
    )
    return fig


def shap_by_grade(importance: pd.DataFrame, top: int = 12):
    order = (
        importance[importance["grade"].astype(str) == "all"]
        .nlargest(top, "mean_abs_shap")["feature"]
        .tolist()[::-1]
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.32 * top + 1.4), sharey=True, sharex=True)
    for ax, g in zip(axes, (1, 2, 3), strict=True):
        d = importance[importance["grade"].astype(str) == str(g)].set_index("feature").loc[order]
        ax.barh(range(len(order)), d["mean_abs_shap"], height=0.6, color=GRADE_COLORS[g])
        ax.set_title(GRADE_NAMES[g])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Mean |SHAP value|")
    axes[0].set_yticks(range(len(order)), [feature_label(f) for f in order])
    fig.suptitle(
        "What drives each grade's prediction (LightGBM, holdout sample)",
        x=0.0,
        ha="left",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def shap_direction(direction: pd.DataFrame, top: int = 14):
    d = direction[(direction["kind"] == "binary") & (direction["prevalence"] >= 0.005)]
    d = d.reindex(d["direction"].abs().sort_values(ascending=False).index).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(d) + 1.4))
    colors = np.where(d["direction"] > 0, RED, BLUE)
    ax.barh(range(len(d)), d["direction"], height=0.6, color=colors)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(
        range(len(d)),
        [
            f"{lbl}  ·  {p:.0%} of buildings"
            for lbl, p in zip(d["label"], d["prevalence"], strict=True)
        ],
    )
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Shift in grade-3 SHAP value when the feature is present (model log-odds units)")
    ax.set_title("Which building traits raise or lower severe-damage risk")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=RED, label="Raises grade-3 risk"),
        plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Lowers grade-3 risk"),
    ]
    ax.legend(handles=handles, loc="lower right")
    return fig


def shap_beeswarm(values_k: np.ndarray, X: np.ndarray, names, max_display: int = 15):
    import shap

    feats = pd.DataFrame(X, columns=[feature_label(n) for n in names])
    shap.summary_plot(
        values_k,
        feats,
        max_display=max_display,
        show=False,
        plot_size=(10.5, 6.5),
        cmap=LinearSegmentedColormap.from_list("bee", ["#84b9f3", "#0e3d7e"]),
        color_bar_label="Feature value (low to high)",
    )
    fig = plt.gcf()
    fig.axes[0].set_title("Grade-3 SHAP values per building (LightGBM, holdout sample)", loc="left")
    fig.axes[0].set_xlabel("SHAP value for grade 3 (positive = pushes toward severe damage)")
    fig.axes[0].tick_params(axis="y", labelsize=10.5)
    fig.tight_layout()
    _caption(
        fig,
        "One dot per building. Color is the feature value (meaningless for the region IDs, "
        "which are arbitrary codes).",
    )
    return fig
