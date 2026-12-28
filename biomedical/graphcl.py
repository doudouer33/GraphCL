"""运行 python biomedical/graphcl.py --smoke 或 python biomedical/graphcl.py。"""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import dropout_edge, k_hop_subgraph

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed"
DEVICE = "cuda"
SEED, DIM, BATCH = 42, 128, 1024
P, TEMP, LR = 0.2, 0.2, 0.001


class GraphCL(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embedding = nn.Embedding(n, DIM)
        self.conv1 = GCNConv(DIM, DIM)
        self.conv2 = GCNConv(DIM, DIM)
        self.dropout = nn.Dropout(0.3)
        self.project = nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU(), nn.Linear(DIM, DIM))

    def encode(self, x, edges):
        x = self.dropout(self.conv1(x, edges).relu())
        return self.conv2(x, edges)

    def view(self, x, edges, centers, aug):
        if aug == "edge":
            edges, _ = dropout_edge(edges, p=P, force_undirected=True)
        else:
            mask = torch.rand(len(x), 1, device=x.device) < P
            x = x.masked_fill(mask, 0)
        h = self.encode(x, edges)[centers]
        return F.normalize(self.project(h), dim=1)


def contrastive_loss(a, b):
    # 只有当前批次的中心节点参与对比，对角线是相同节点。
    logits = a @ b.T / TEMP
    labels = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def pretrain(model, edges, seeds, mode, smoke, out):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    aug1, aug2 = ("edge", "mask") if mode == "both" else (mode, mode)
    history = []
    for epoch in range(1, 4 if smoke else 51):
        shuffled = seeds[torch.randperm(len(seeds), device=DEVICE)]
        if smoke:
            shuffled = shuffled[:3 * BATCH]
        total = 0.
        for batch in shuffled.split(BATCH):
            # 合并本批中心节点的一跳邻域，两个视图使用同一个局部编号。
            nodes, local, centers, _ = k_hop_subgraph(
                batch, 1, edges, relabel_nodes=True, num_nodes=model.embedding.num_embeddings)
            x = model.embedding(nodes)
            a = model.view(x, local, centers, aug1)
            b = model.view(x, local, centers, aug2)
            loss = contrastive_loss(a, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        mean = total / len(shuffled)
        if not np.isfinite(mean):
            raise ValueError("InfoNCE 非有限值")
        history.append((epoch, mean))
        print(f"pretrain {epoch} loss={mean:.5f}")
    torch.save(model.state_dict(), out / "pretrained.pt")
    df = pd.DataFrame(history, columns=["epoch", "infonce"])
    df.to_csv(out / "pretrain.csv", index=False)
    return df


def pair_features(frame, h):
    idx = torch.as_tensor(frame[["disease", "gene"]].values, device=DEVICE)
    return h[idx].flatten(1)


def fit_head(pairs, h, smoke, out):
    train = pairs.query("split == 'train'")
    val = pairs.query("split == 'val'")
    x, vx = pair_features(train, h), pair_features(val, h)
    y = torch.tensor(train.label.values, dtype=torch.float, device=DEVICE)
    head = nn.Sequential(nn.Linear(2 * DIM, DIM), nn.ReLU(), nn.Dropout(.3),
                         nn.Linear(DIM, 1)).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()
    best, best_epoch = -1, 0
    history = []
    for epoch in range(1, 4 if smoke else 101):
        head.train()
        total = 0.
        for i in torch.randperm(len(y), device=DEVICE).split(256):
            loss = criterion(head(x[i]).flatten(), y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(i)
        head.eval()
        with torch.no_grad():
            prob = head(vx).flatten().sigmoid().cpu().numpy()
        auc = roc_auc_score(val.label, prob)
        history.append((epoch, total.item() / len(y), auc))
        if auc > best:
            best, best_epoch = auc, epoch
            torch.save(head.state_dict(), out / "classifier.pt")
        if epoch % 5 == 0 or smoke:
            print(f"classifier {epoch} val_auc={auc:.5f}")
        if epoch - best_epoch >= 10:
            break
    head.load_state_dict(torch.load(out / "classifier.pt", weights_only=True))
    df = pd.DataFrame(history, columns=["epoch", "bce", "val_auc"])
    df.to_csv(out / "classifier.csv", index=False)
    return head, df, best_epoch, best


@torch.no_grad()
def evaluate(head, h, pairs, entities, out):
    test = pairs.query("split == 'test'").copy()
    groups = pd.read_csv(DATA / "disease_groups.csv", index_col="entity_id")
    test["group"] = test.disease.map(groups.group)
    for col in ["disease", "gene"]:
        test[col + "_id"] = test[col].map(entities.original_id)
    test["probability"] = head(pair_features(test, h)).flatten().sigmoid().cpu().numpy()
    assert not test.isna().any().any()
    test.to_csv(out / "predictions.csv", index=False)
    rows = []
    for group in ["overall", "low", "medium", "high"]:
        sub = test if group == "overall" else test[test.group == group]
        y, p = sub.label, sub.probability
        pred = p >= .5
        rows.append(dict(group=group, n=len(y), auc_roc=roc_auc_score(y, p),
                         auprc=average_precision_score(y, p),
                         precision=precision_score(y, pred, zero_division=0),
                         recall=recall_score(y, pred), f1=f1_score(y, pred),
                         accuracy=accuracy_score(y, pred)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(metrics.to_string(index=False))


def main(mode, smoke):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    out = ROOT / "results" / ("graphcl_" + mode + ("_smoke" if smoke else ""))
    out.mkdir(exist_ok=True)
    graph = torch.load(DATA / "train_graph.pt", weights_only=True)
    edges = graph["edge_index"].to(DEVICE)
    entities = pd.read_csv(DATA / "entity_mapping.csv", index_col="entity_id")
    seeds = torch.tensor(entities.index[entities.kind.isin(["Gene", "Disease"])].values,
                         device=DEVICE)
    pairs = pd.read_csv(DATA / "pairs.csv")
    model = GraphCL(graph["num_nodes"]).to(DEVICE)
    torch.cuda.synchronize()
    start = perf_counter()
    pre = pretrain(model, edges, seeds, mode, smoke, out)
    torch.cuda.synchronize()
    mid = perf_counter()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        h = model.encode(model.embedding.weight, edges)
    head, clf, epoch, auc = fit_head(pairs, h, smoke, out)
    torch.cuda.synchronize()
    end = perf_counter()
    if not smoke:
        evaluate(head, h, pairs, entities, out)
    info = dict(seed=SEED, mode=mode, smoke=smoke, gpu=torch.cuda.get_device_name(),
                pretrain_seconds=mid-start, downstream_seconds=end-mid,
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                best_epoch=epoch, best_val_auc=auc, pretrain_epochs=len(pre),
                classifier_epochs=len(clf), temperature=TEMP, augmentation_p=P,
                lr=LR, dim=DIM, center_batch=BATCH, classifier_batch=256, threshold=.5)
    print(info)
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, frame, key, title in zip(axes, [pre, clf, clf], ["infonce", "bce", "val_auc"],
                                    ["Pretraining InfoNCE", "Classifier BCE", "Validation ROC-AUC"]):
        ax.plot(frame.epoch, frame[key], color="#087e83", linewidth=2)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=.2)
    axes[-1].scatter(epoch, auc, color="#d55530", zorder=3, label=f"Best {auc:.4f}")
    axes[-1].legend()
    fig.savefig(out / "curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["edge", "mask", "both"], default="both")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.mode, args.smoke)
