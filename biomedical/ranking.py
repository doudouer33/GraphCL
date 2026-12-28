"""Frozen-model scoring, filtered link ranking and unknown-only prioritization."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from graphcl import DATA, ROOT, GraphCL

RESULTS = ROOT / "results"
OUT = RESULTS / "ranking"
FULL = OUT / "full"
MODELS = ["MetaPath2Vec + SVM", "GraphCL-Both"]
KS = [10, 50, 100, 200, 500]


@torch.inference_mode()
def score(targets, genes):
    base, graph = RESULTS / "baseline", RESULTS / "graphcl_both"
    z = torch.load(base / "embeddings.pt", weights_only=True).numpy()
    scaler = joblib.load(base / "scaler.joblib")
    svc = joblib.load(base / "classifier.joblib")
    data = torch.load(DATA / "train_graph.pt", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GraphCL(data["num_nodes"])
    head = nn.Sequential(nn.Linear(256,128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128,1))
    for net, file in [(model,"pretrained.pt"), (head,"classifier.pt")]:
        net.load_state_dict(torch.load(graph / file, map_location=device, weights_only=True))
        net.to(device).eval()
    h = model.encode(model.embedding.weight, data["edge_index"].to(device))
    for d, target in targets.iterrows():
        frame = genes.rename(columns={"original_id":"gene_id", "name":"gene_name"}).copy()
        frame.index.name = "gene"
        svm, probs = [], []
        for start in range(0, len(genes), 2048):
            batch = genes.index.values[start:start+2048]
            idx = np.column_stack([np.full_like(batch, d), batch])
            x = z[idx].reshape(len(batch), 256)
            svm.extend(svc.decision_function(scaler.transform(x)))
            x = h[torch.as_tensor(idx, device=device)].flatten(1)
            probs.extend(head(x).flatten().sigmoid().cpu().tolist())
        frame["decision"], frame["probability"] = svm, probs
        assert np.isfinite(frame[["decision","probability"]]).all().all()
        frame.to_csv(FULL / f"{d}_scores.csv")
        print(target['name'], len(frame), "scored")


def ranked(frame, excluded):
    # Break exact score ties consistently using global gene IDs.
    result = frame.drop(index=excluded).sort_values(["score","gene"], ascending=[False,True]).copy()
    result.insert(0, "rank", np.arange(1,len(result)+1))
    return result


def report(targets):
    pairs = pd.read_csv(DATA / "pairs.csv")
    rows, overlaps = [], []
    for d, target in targets.iterrows():
        doid = target.original_id.split("::")[-1]
        folder = OUT / doid.replace(":", "_")
        folder.mkdir(exist_ok=True)
        scores = pd.read_csv(FULL / f"{d}_scores.csv", index_col="gene", keep_default_na=False)
        positive = pairs[(pairs.disease == d) & (pairs.label == 1)]
        held = positive.loc[positive.split == "test","gene"]
        known = positive.loc[positive.split != "test","gene"]
        assert len(held) == target.test_pos and len(positive) == target.all_pos
        common = dict(disease_id=doid, disease=target["name"], note=target.note)
        top, names = [], {}
        for model, field, key, source in zip(MODELS, ["decision","probability"],
                ["baseline","graphcl"], ["baseline","graphcl_both"]):
            previous = pd.read_csv(RESULTS / source / "predictions.csv").set_index("gene")
            previous = previous[previous.disease == d]
            np.testing.assert_allclose(scores.loc[previous.index,field], previous[field], atol=1e-5)
            frame = scores[["gene_id","gene_name",field]].rename(columns={field:"score"})
            evaluation = ranked(frame, known)
            hits = evaluation.loc[evaluation.index.isin(held)]
            assert len(hits) == len(held)
            hits.to_csv(folder / f"{key}_test_ranks.csv", index=False)
            evaluation.to_csv(FULL / f"{d}_{key}_evaluation.csv", index=False)
            first = int(hits['rank'].min())
            row = dict(**common, model=model, candidates=len(evaluation), positives=len(held),
                       first_rank=first, rr=1/first)
            for k in KS:
                row[f"recall@{k}"] = (hits["rank"] <= k).mean()
                if k <= 100:
                    row[f"hit@{k}"] = int(first <= k)
            rows.append(row)
            unknown = ranked(frame, positive.gene)
            assert not unknown.index.isin(positive.gene).any()
            unknown.to_csv(FULL / f"{d}_{key}_unknown.csv", index=False)
            best = unknown.head(50)
            best.to_csv(folder / f"{key}_top50.csv", index=False)
            names[key] = set(best.gene_id)
            top.append(best.head(10).set_index("rank").add_prefix(key+"_"))
            if key == "graphcl":
                (folder / "graphcl_genes.txt").write_text("\n".join(best.gene_name)+"\n")
        pd.concat(top,axis=1).to_csv(folder / "top10.csv")
        overlaps.append(dict(**common, unknown=len(unknown), overlap=len(names["baseline"] & names["graphcl"])))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv",index=False)
    cols = [c for c in metrics if "@" in c] + ["rr"]
    macro = metrics.groupby("model")[cols].mean().rename(columns={"rr":"MRR"})
    macro.to_csv(OUT / "macro.csv")
    pd.DataFrame(overlaps).to_csv(OUT / "overlap.csv",index=False)
    print(metrics.to_string(index=False), macro, overlaps, sep="\n")
    fig, axes = plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax, (title, group) in zip(axes, metrics.groupby("disease",sort=False)):
        for _, row in group.iterrows():
            ax.plot(KS,[row[f"recall@{k}"] for k in KS],marker="o",label=row.model)
        ax.set(xscale="log", xlabel="K", title=title, ylim=(-.04,1.04))
        ax.set_xticks(KS, labels=KS)
        ax.minorticks_off()
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Recall@K")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.tight_layout(rect=[0,.1,1,1])
    fig.savefig(OUT / "recall.png",dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FULL.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv(DATA / "entity_mapping.csv", index_col="entity_id", keep_default_na=False)
    genes = nodes.loc[nodes.kind == "Gene", ["original_id", "name"]]
    targets = pd.read_csv(RESULTS / "targets.csv", index_col="entity_id", keep_default_na=False)
    assert len(genes) == 17576
    score(targets, genes)
    report(targets)
