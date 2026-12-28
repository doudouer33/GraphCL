"""从 Hetionet 原始文件生成共用的稀疏训练图和固定的 DaG 预测样本。"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

BASE = Path(__file__).resolve().parent
RAW = BASE / "data/raw/task1/raw"
OUT = BASE / "data/processed"
RESULTS = BASE / "results"
SEED = 42
TYPES = {"DaG": ("Disease", "Gene"), "GiG": ("Gene", "Gene"),
         "GpBP": ("Gene", "Biological Process")}
TARGETS = ["Disease::DOID:" + x for x in ("90", "1686", "14330")]
SPLITS = ("train", "val", "test")


def read_graph():
    nodes = pd.read_csv(RAW / "hetionet-v1.0-nodes.tsv", sep="\t", keep_default_na=False)
    edges = pd.read_csv(RAW / "hetionet-v1.0-edges.sif.gz", sep="\t", keep_default_na=False)
    for df in (nodes, edges):
        for col in df:
            df[col] = df[col].str.strip()
    nodes = nodes[nodes.kind.isin(["Gene", "Disease", "Biological Process"])].drop_duplicates()
    nodes = nodes[nodes.id.str.match(r"^.+::.+$") &
                  (nodes.id.str.split("::").str[0] == nodes.kind) & nodes.name.ne("")]
    if nodes.id.duplicated().any():
        raise ValueError("实体 ID 冲突")
    kinds = nodes.set_index("id").kind
    parts = []
    for rel, (src, dst) in TYPES.items():
        part = edges[edges.metaedge == rel].copy()
        if not (part.source.map(kinds).eq(src) & part.target.map(kinds).eq(dst)).all():
            raise ValueError(f"{rel} 有悬空引用或实体类型错误")
        if rel == "GiG":  # 无向相互作用，反向记录也视为重复
            part[["source", "target"]] = np.sort(part[["source", "target"]].values, axis=1)
        parts.append(part.drop_duplicates())
        print(rel, "原始", len(part), "去重后", len(parts[-1]))
    edges = pd.concat(parts, ignore_index=True)
    used = set(edges.source) | set(edges.target)
    nodes = nodes[nodes.id.isin(used)].sort_values("id").reset_index(drop=True)
    nodes = nodes.rename(columns={"id": "original_id"})
    nodes.index.name = "entity_id"
    ids = pd.Series(nodes.index, index=nodes.original_id)
    triples = pd.DataFrame({"head": edges.source.map(ids),
                            "relation": edges.metaedge.map({r: i for i, r in enumerate(TYPES)}),
                            "tail": edges.target.map(ids)})
    assert not triples.isna().any().any() and not triples.duplicated().any()
    return nodes, triples


def allocate(counts, ratio, minimum, maximum):
    # 按疾病取整，再按与理想配额的差额调整到全局目标。
    ideal = counts * ratio
    quota = np.clip(np.floor(ideal).astype(int), minimum, maximum)
    target = round(counts.sum() * ratio)
    while quota.sum() != target:
        step = 1 if quota.sum() < target else -1
        allowed = quota < maximum if step == 1 else quota > minimum
        if not allowed.any():
            raise ValueError("分层约束不可满足")
        quota[np.argmax(np.where(allowed, step * (ideal - quota), -np.inf))] += step
    return quota


def split_pairs(nodes, dag):
    rng = np.random.default_rng(SEED)
    genes = nodes.index[nodes.kind == "Gene"].to_numpy()
    groups = dag.groupby("head", sort=True)["tail"]
    counts = groups.size().to_numpy()
    # 每病至少一个训练样本，至少三条关联时覆盖全部集合。
    val_min = (counts >= 3).astype(int)
    test = allocate(counts, .2, (counts >= 2).astype(int), counts - 1 - val_min)
    val = allocate(counts, .1, val_min, counts - 1 - test)
    rows = []
    for i, (disease, known) in enumerate(groups):
        pos = rng.permutation(known.to_numpy())
        neg = rng.choice(np.setdiff1d(genes, pos), len(pos), replace=False)
        start = 0
        for split, size in zip(SPLITS, (len(pos) - val[i] - test[i], val[i], test[i])):
            for label, pool in enumerate((neg, pos)):
                rows.extend((split, disease, g, label) for g in pool[start:start + size])
            start += size
    return pd.DataFrame(rows, columns=["split", "disease", "gene", "label"]).sample(
        frac=1, random_state=SEED).reset_index(drop=True)


def training_triples(triples, pairs):
    train = pairs.query("split == 'train' and label == 1")[["disease", "gene"]]
    dag = train.rename(columns={"disease": "head", "gene": "tail"}).assign(relation=0)
    return pd.concat([dag[triples.columns], triples[triples.relation != 0]], ignore_index=True)


def make_graph(train, num_nodes):
    edges = torch.tensor(train[["head", "tail"]].values.T, dtype=torch.long)
    rel = torch.tensor(train.relation.values)
    reverse = edges[0] != edges[1]
    return Data(edge_index=torch.cat([edges, edges.flip(0)[:, reverse]], dim=1),
                edge_type=torch.cat([rel, rel[reverse]]), num_nodes=num_nodes)


def check_saved():
    nodes = pd.read_csv(OUT / "entity_mapping.csv", index_col="entity_id", keep_default_na=False)
    triples = pd.read_csv(OUT / "triples.csv")
    pairs = pd.read_csv(OUT / "pairs.csv")
    train = pd.read_csv(OUT / "train_triples.csv")
    graph = Data.from_dict(torch.load(OUT / "train_graph.pt", weights_only=True))
    graph.validate(raise_on_error=True)
    assert graph.num_nodes == len(nodes) and graph.x is None
    assert set(triples["head"]) | set(triples["tail"]) == set(range(len(nodes)))
    assert not pairs.duplicated(["disease", "gene"]).any()
    assert pairs.disease.map(nodes.kind).eq("Disease").all()
    assert pairs.gene.map(nodes.kind).eq("Gene").all()
    counts = pairs.groupby(["disease", "split", "label"]).size().unstack(fill_value=0)
    assert counts[0].equals(counts[1])
    for target in TARGETS:
        idx, = nodes.index[nodes.original_id == target]
        assert set(counts.loc[idx].index) == set(SPLITS)
    dag = triples[triples.relation == 0]
    known = set(zip(dag["head"], dag["tail"]))
    for label, part in pairs.groupby("label"):
        keys = set(zip(part.disease, part.gene))
        assert keys == known if label else keys.isdisjoint(known)
    pd.testing.assert_frame_equal(train, training_triples(triples, pairs))
    # 独立核对磁盘上每种关系的双向边集合，包括反向泄漏、漏边和重复边。
    for rel, part in train.groupby("relation"):
        src, dst = part["head"].to_numpy(), part["tail"].to_numpy()
        expected = np.unique(np.r_[src * len(nodes) + dst, dst * len(nodes) + src])
        u, v = graph.edge_index.numpy()[:, graph.edge_type.numpy() == rel]
        np.testing.assert_array_equal(np.sort(u * len(nodes) + v), expected)
    assert set(graph.edge_type.numpy().tolist()) == {0, 1, 2}
    print("磁盘回读、样本互斥、全量正例覆盖、负例排除、训练图双向边检查通过")
    return nodes, triples, pairs, graph


def report(nodes, triples, pairs, graph):
    stats = nodes[nodes.kind == "Disease"].copy()
    for split in SPLITS:
        for label, suffix in enumerate(("neg", "pos")):
            subset = pairs[(pairs.split == split) & (pairs.label == label)]
            stats[split + "_" + suffix] = subset.disease.value_counts().reindex(stats.index, fill_value=0)
    stats["all_pos"] = stats[["train_pos", "val_pos", "test_pos"]].sum(axis=1)
    stats["note"] = np.where(stats.original_id == TARGETS[0], "与 IDD 对应关系待核实", "")
    a, b = stats.train_pos.quantile([1/3, 2/3])
    stats["group"] = pd.cut(stats.train_pos, [-np.inf, a, b, np.inf], labels=["low", "medium", "high"])
    stats.to_csv(OUT / "disease_groups.csv")
    targets = stats[stats.original_id.isin(TARGETS)]
    groups = stats.groupby("group", observed=True).agg(diseases=("name", "size"),
        test_pos=("test_pos", "sum"), test_neg=("test_neg", "sum"))
    groups["test_total"] = groups.test_pos + groups.test_neg
    targets.to_csv(RESULTS / "targets.csv")
    groups.to_csv(RESULTS / "groups.csv")
    summary = dict(seed=SEED, entities=nodes.kind.value_counts().to_dict(),
                   relations=dict(zip(TYPES, triples.relation.value_counts().sort_index().tolist())),
                   train_directed_edges=graph.num_edges, train_pos_tertiles=[a, b],
                   splits=pairs.groupby("split").size().to_dict(), leakage_checks="passed")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, targets.to_string(), groups, sep="\n")


if __name__ == "__main__":
    for folder in (OUT, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)
    nodes, triples = read_graph()
    pairs = split_pairs(nodes, triples[triples.relation == 0])
    train = training_triples(triples, pairs)
    nodes.to_csv(OUT / "entity_mapping.csv")
    pd.Series(list(TYPES), name="relation").to_csv(OUT / "relation_mapping.csv", index_label="relation_id")
    triples.to_csv(OUT / "triples.csv", index=False)
    train.to_csv(OUT / "train_triples.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    torch.save(make_graph(train, len(nodes)).to_dict(), OUT / "train_graph.pt")
    report(*check_saved())
