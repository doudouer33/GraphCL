"""Generate tables and 300 dpi figures from the two saved evaluations."""
import pandas as pd
from ablation import METRICS, RESULTS, plot

out = RESULTS / "baseline"
both = RESULTS / "graphcl_both"
base_pred = pd.read_csv(out / "predictions.csv")
reference = pd.read_csv(both / "predictions.csv").drop(columns="probability")
pd.testing.assert_frame_equal(base_pred[reference.columns], reference)
assert not reference.duplicated(["disease", "gene"]).any()

rows = []
for folder, name in [(out, "MetaPath2Vec + SVM"), (both, "GraphCL-Both")]:
    scores = pd.read_csv(folder / "metrics.csv")
    scores.insert(0, "model", name)
    rows.append(scores)
table = pd.concat(rows, ignore_index=True)
overall = table[table.group == "overall"]
groups = table[table.group != "overall"]
overall.to_csv(out / "overall.csv", index=False)
groups.to_csv(out / "groups.csv", index=False)
plot(overall.set_index("model")[METRICS].T,
     ["ROC-AUC", "AUPRC", "Precision", "Recall", "F1", "Accuracy"],
     "Gene–disease association prediction", "Test score", out.resolve() / "overall.png")
levels = ["low", "medium", "high"]
auc = groups.pivot(index="group", columns="model", values="auc_roc")
sizes = reference.group.value_counts()
plot(auc.loc[levels, overall.model], [f"{g.title()} (n = {sizes[g]:,})" for g in levels],
     "ROC-AUC by disease information level", "ROC-AUC", out.resolve() / "group_auc.png")
print(table.round(4).to_string(index=False))
