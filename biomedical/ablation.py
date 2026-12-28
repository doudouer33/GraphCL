"""Verify the three saved runs and create the augmentation comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data/processed"
RESULTS = BASE / "results"
OUT = RESULTS / "ablation"
MODES = ["edge", "mask", "both"]
GROUPS = ["overall", "low", "medium", "high"]
METRICS = ["auc_roc", "auprc", "precision", "recall", "f1", "accuracy"]


def collect():
    test = pd.read_csv(DATA / "pairs.csv").query("split == 'test'").reset_index(drop=True)
    entities = pd.read_csv(DATA / "entity_mapping.csv", index_col="entity_id")
    groups = pd.read_csv(DATA / "disease_groups.csv", index_col="entity_id")
    test["group"] = test.disease.map(groups.group)
    for col in ["disease", "gene"]:
        test[col + "_id"] = test[col].map(entities.original_id)
    assert not test.duplicated(["disease", "gene"]).any()
    keys = ["seed", "smoke", "pretrain_epochs", "temperature", "augmentation_p",
            "lr", "dim", "center_batch", "classifier_batch", "threshold"]
    reference = json.loads((RESULTS / "graphcl_both/run.json").read_text())
    frames = []
    for mode in MODES:
        folder = RESULTS / f"graphcl_{mode}"
        run = json.loads((folder / "run.json").read_text())
        assert run["mode"] == mode and not run["smoke"]
        assert all(run[k] == reference[k] for k in keys)
        pred = pd.read_csv(folder / "predictions.csv")
        pd.testing.assert_frame_equal(pred.drop(columns="probability"), test)
        assert pred.probability.between(0, 1).all()
        scores = pd.read_csv(folder / "metrics.csv").set_index("group").loc[GROUPS]
        assert scores.n.tolist() == [len(test), *test.group.value_counts()[GROUPS[1:]]]
        assert scores[METRICS].apply(lambda s: s.between(0, 1)).all().all()
        scores.insert(0, "model", "GraphCL-" + mode.title())
        frames.append(scores.reset_index())
    print(f"All three runs match the same {len(test)} ordered test samples.")
    return pd.concat(frames, ignore_index=True)


def plot(values, labels, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(13 if len(labels) == 6 else 9, 4.8))
    x = np.arange(len(labels))
    for i, (name, color) in enumerate(zip(values.columns, ["#24588A", "#07877C", "#C35A28"])):
        bars = ax.bar(x + (i - 1) * .26, values[name], .245, color=color, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9, color="#223247")
    ax.set(xticks=x, xticklabels=labels, ylabel=ylabel, ylim=(0, 1), xlim=(-.5, len(x)-.5))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5ED", linewidth=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=11)
    fig.suptitle(title, weight="bold", fontsize=15, color="#172E46", y=.97)
    fig.legend(loc="upper center", bbox_to_anchor=(.5, .90), ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(top=.78, bottom=.12, left=.085, right=.985)
    fig.savefig(OUT / filename, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    table = collect()
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "comparison.csv", index=False)
    print(table.round(4).to_string(index=False))
    overall = table[table.group == "overall"].set_index("model")[METRICS].T
    plot(overall, ["ROC-AUC", "AUPRC", "Precision", "Recall", "F1", "Accuracy"],
         "Overall test performance by augmentation strategy", "Score", "overall.png")
    auc = table.pivot(index="group", columns="model", values="auc_roc")
    sizes = table.groupby("group").n.first()
    plot(auc.loc[GROUPS[1:], overall.columns],
         [f"{g.title()} (n = {sizes[g]:,})" for g in GROUPS[1:]],
         "ROC-AUC by disease information level", "ROC-AUC", "group_auc.png")
