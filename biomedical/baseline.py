"""Hetionet MetaPath2Vec + RBF SVM. Run with --smoke for a train/val check."""
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn import metrics as m
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch_geometric.nn import MetaPath2Vec

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/processed'
RESULTS = ROOT / 'results'
D, G, B = 'Disease', 'Gene', 'Biological Process'
DG, GG, GB = (D, 'DaG', G), (G, 'GiG', G), (G, 'GpBP', B)
GD, BG = (G, 'revDaG', D), (B, 'revGpBP', G)
PATHS = [[DG, GG, GB, BG, GD], [GG], [GB, BG], [BG, GB], [GD, DG]]
SEED = 42


def graph(nodes, pairs):
    triples = pd.read_csv(DATA / 'train_triples.csv')
    dag = triples[triples.relation == 0]
    train = pairs.query("split == 'train' and label == 1")
    assert not pairs.duplicated(['disease', 'gene']).any()
    assert set(zip(dag['head'], dag['tail'])) == set(zip(train.disease, train.gene))
    ids = {k: torch.tensor(n.index.values) for k, n in nodes.groupby('kind')}
    local = nodes.groupby('kind').cumcount()
    edges = {}
    for i, key in enumerate([DG, GG, GB]):
        part = triples[triples.relation == i]
        assert part['head'].map(nodes.kind).eq(key[0]).all()
        assert part['tail'].map(nodes.kind).eq(key[2]).all()
        edges[key] = torch.tensor(np.stack([part[c].map(local) for c in ['head', 'tail']]))
    edges[GD], edges[BG] = edges[DG].flip(0), edges[GB].flip(0)
    edges[GG] = torch.cat([edges[GG], edges[GG].flip(0)], 1)
    return ids, edges


def embed(ids, edges, smoke, out):
    # Each PyG sampler has its own type offsets. Translate all windows to
    # the main model's indices and train one shared embedding table.
    samplers = []
    for i, path in enumerate(PATHS):
        sampler = MetaPath2Vec({k: edges[k] for k in path}, 128, path, 20 if i == 0 else 4,
                               5, 5, 5, {k: len(v) for k, v in ids.items()})
        if i == 0:
            model = sampler.cuda()
            torch.nn.init.normal_(model.embedding.weight, std=.1)
        remap = torch.empty(sampler.dummy_idx, dtype=torch.long)
        for k, start in sampler.start.items():
            remap[start:sampler.end[k]] = model.start[k] + torch.arange(len(ids[k]))
        samplers.append((sampler, remap))

    opt = torch.optim.Adam(model.parameters(), lr=.005)
    seen = torch.zeros(model.dummy_idx, dtype=torch.bool)
    history = []
    for epoch in range(1, 3 if smoke else 31):
        positives, negatives, counts = [], [], []
        for sampler, remap in samplers:
            starts = sampler.rowcount_dict[sampler.metapath[0]].nonzero().flatten()
            if smoke:
                starts = starts[:128]
            pos, neg = sampler._sample(starts)
            valid = (pos != sampler.dummy_idx).all(1)
            # Negative windows repeat the same starts five times per position.
            mask = valid.reshape(-1, 5, len(starts)).repeat(1, 5, 1).flatten()
            p = remap[pos[valid]]
            n = remap[neg[mask]]
            assert len(n) == 5 * len(p) and len(p)
            seen[p.flatten()] = True
            counts.append([len(p), len(pos)])
            positives.append(p)
            negatives.append(n)
        pos, neg = torch.cat(positives).cuda(), torch.cat(negatives).cuda()
        pos = pos[torch.randperm(len(pos), device='cuda')]
        neg = neg[torch.randperm(len(neg), device='cuda')]
        total = 0.
        for j in range(0, len(pos), 4096):
            batch = pos[j:j+4096]
            loss = model.loss(batch, neg[5*j:5*(j+len(batch))])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.detach() * len(batch)
        avg = total.item()/len(pos)
        assert np.isfinite(avg)
        history.append([epoch, avg, len(pos), *counts[0]])
        print(epoch, round(avg, 5), counts[0], int(seen.sum()))
    pd.DataFrame(history, columns=['epoch','loss','valid_windows','main_valid','main_total']).to_csv(
        out / 'training.csv', index=False)
    z = torch.empty((model.dummy_idx, 128))
    coverage = {}
    for k, idx in ids.items():
        ok = seen[model.start[k]:model.end[k]]
        vectors = model(k).detach().cpu()
        vectors[~ok] = vectors[ok].mean(0)
        z[idx] = vectors
        coverage[k] = [int(ok.sum()), len(idx)]
        if not smoke:
            assert int(ok.sum()) == len(torch.cat([v[0] for r,v in edges.items() if r[0]==k]).unique())
    assert torch.isfinite(z).all()
    torch.save(z, out / 'embeddings.pt')
    return z.numpy(), coverage, np.sum(np.array(history)[:, 3:], axis=0).astype(int).tolist()


def features(z, frame):
    return np.concatenate([z[frame.disease], z[frame.gene]], axis=1)


def evaluate(test, out):
    rows = []
    for group in ['overall', 'low', 'medium', 'high']:
        sub = test if group == 'overall' else test[test.group == group]
        y, score, pred = sub.label, sub.decision, sub.prediction
        rows.append([group,len(y),m.roc_auc_score(y,score),m.average_precision_score(y,score),
                     m.precision_score(y,pred,zero_division=0),m.recall_score(y,pred),
                     m.f1_score(y,pred),m.accuracy_score(y,pred)])
    frame = pd.DataFrame(rows, columns='group n auc_roc auprc precision recall f1 accuracy'.split())
    frame.to_csv(out / 'metrics.csv', index=False)
    print(frame.to_string(index=False))


def main(smoke):
    start = perf_counter()
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out = RESULTS / ('baseline_smoke' if smoke else 'baseline')
    out.mkdir(exist_ok=True)
    nodes = pd.read_csv(DATA / 'entity_mapping.csv', index_col='entity_id')
    pairs = pd.read_csv(DATA / 'pairs.csv')
    ids, edges = graph(nodes, pairs)
    z, coverage, windows = embed(ids, edges, smoke, out)
    mid = perf_counter()
    train = pairs.query("split == 'train'")
    if smoke:
        train = train.iloc[:1000]
    scaler = StandardScaler()
    x = scaler.fit_transform(features(z, train))
    clf = SVC(C=10, kernel='rbf', gamma='scale', cache_size=2048, random_state=SEED)
    clf.fit(x, train.label)
    joblib.dump(clf, out / 'classifier.joblib')
    joblib.dump(scaler, out / 'scaler.joblib')
    test = pairs[pairs.split == ('val' if smoke else 'test')].copy().reset_index(drop=True)
    groups = pd.read_csv(DATA / 'disease_groups.csv', index_col='entity_id')
    test['group'] = test.disease.map(groups.group)
    for key in ['disease','gene']:
        test[key+'_id'] = test[key].map(nodes.original_id)
    if not smoke:
        ref = pd.read_csv(RESULTS / 'graphcl_both/predictions.csv')
        pd.testing.assert_frame_equal(test, ref.drop(columns='probability'))
    x = scaler.transform(features(z, test))
    test['decision'] = clf.decision_function(x)
    test['prediction'] = clf.predict(x)
    test.to_csv(out / 'predictions.csv', index=False)
    evaluate(test, out)
    info = dict(seed=SEED, smoke=smoke, coverage_seen_total=coverage, main_valid_total=windows,
                gpu=torch.cuda.get_device_name(), embedding_and_load_s=mid-start,
                total_seconds=perf_counter()-start, support_vectors=int(clf.n_support_.sum()))
    print(info)
    (out / 'run.json').write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    main('--smoke' in sys.argv)
