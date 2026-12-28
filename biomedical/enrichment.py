"""Top-50 enrichment and cross-disease similarity. No model inference."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import false_discovery_control, hypergeom

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/enrichment"
CACHE = ROOT / "data/annotations"
LIBS = {"GO_BP": "GO_Biological_Process_2025", "KEGG": "KEGG_2021_Human"}
DISEASES = {"90": "degenerative disc disease", "1686": "glaucoma", "14330": "Parkinson's disease"}


def load_library(name, universe):
    url = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=" + name
    path = CACHE / (name + ".gmt")
    if not path.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    terms = {}
    for line in path.read_text().splitlines():
        term, _, *genes = line.split("\t")
        assert term not in terms and genes
        terms[term] = universe.intersection(genes)
    active = {t: s for t, s in terms.items() if s}
    bg = set.union(*active.values())
    return active, bg, dict(library=name, url=url, sha256=sha256(path.read_bytes()).hexdigest(),
                            terms=len(terms), tested=len(active), background=len(bg))


def enrich(terms, background, query):
    sizes = np.array(list(map(len, terms.values())))
    hits = [sorted(query & genes) for genes in terms.values()]
    counts = np.array(list(map(len, hits)))
    p = hypergeom.sf(counts-1, len(background), sizes, len(query))
    q = false_discovery_control(p, method="bh")
    df = pd.DataFrame({"Term": list(terms), "P-value": p, "Adjusted P-value": q,
                       "Gene count": counts, "Overlap": [f"{a}/{b}" for a,b in zip(counts,sizes)],
                       "Genes": [";".join(h) for h in hits]})
    return df.sort_values(["Adjusted P-value","P-value","Term"])


def plot(sig, disease, lib, path):
    top = sig.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 2.4 + .82*len(top)), layout="constrained")
    if top.empty:
        ax.text(.5,.5,"No terms with BH-adjusted P < 0.05",ha="center",va="center")
        ax.axis("off")
    else:
        values = -np.log10(top["Adjusted P-value"])
        bars = ax.barh(range(len(top)), values, color="#087C81" if lib=="GO_BP" else "#365E9E",height=.66)
        ax.set_yticks(range(len(top)), [fill(t, 48) for t in top.Term], fontsize=10)
        ax.bar_label(bars, labels=[f"n={x}" for x in top["Gene count"]], padding=5)
        ax.set_xlim(0,values.max()*1.2)
        ax.set_xlabel("−log₁₀(BH-adjusted P)     •     n = overlapping genes")
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",alpha=.2)
        ax.set_axisbelow(True)
    label = "GO Biological Process" if lib=="GO_BP" else "KEGG Human"
    fig.suptitle(f"GraphCL-Both   |   {disease}   |   {label}", fontsize=14, weight="bold")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    nodes = pd.read_csv(ROOT/"data/processed/entity_mapping.csv",keep_default_na=False)
    names = nodes[nodes.kind=="Gene"].set_index("original_id").name
    assert len(names)==17576 and names.index.is_unique and names.is_unique
    libraries = {k:load_library(v,set(names)) for k,v in LIBS.items()}
    pd.DataFrame([v[2] for v in libraries.values()]).to_csv(OUT/"sources.csv",index=False)
    summary, similarity = [], []
    for model in ["graphcl","baseline"]:
        sets = {}
        for code, disease in DISEASES.items():
            folder = "DOID_"+code
            dest = OUT / folder
            dest.mkdir(exist_ok=True)
            frame = pd.read_csv(ROOT/"results/ranking"/folder/f"{model}_top50.csv",keep_default_na=False)
            assert frame["rank"].tolist()==list(range(1,51))
            assert frame.gene_id.is_unique and frame.gene_name.is_unique
            assert frame.gene_id.map(names).eq(frame.gene_name).all()
            sets[code] = set(frame.gene_id)
            symbols = set(frame.gene_name)
            for lib,(terms,bg,meta) in libraries.items():
                query = symbols & bg
                df = enrich(terms,bg,query)
                df.to_csv(dest/f"{model}_{lib}.csv",index=False, float_format="%.12g")
                sig = df[df["Adjusted P-value"] < .05]
                summary.append(dict(disease=folder,model=model,library=lib,unique_ids=len(sets[code]),
                                    unique_symbols=len(symbols),mapped=len(query),background=len(bg),
                                    tested=len(df),significant=len(sig),unmapped=";".join(sorted(symbols-bg))))
                if model=="graphcl":
                    plot(sig,disease,lib,dest/f"{model}_{lib}.png")
        for n in [2,3]:
            for combo in combinations(sets,n):
                lists = [sets[c] for c in combo]
                common = set.intersection(*lists)
                union = set.union(*lists)
                similarity.append(dict(model=model,diseases="|".join("DOID:"+c for c in combo),
                                       intersection=len(common),union=len(union),jaccard=len(common)/len(union),
                                       genes=";".join(sorted(names[g] for g in common))))
    for key, rows in [("summary",summary),("similarity",similarity)]:
        df = pd.DataFrame(rows)
        df.to_csv(OUT/f"{key}.csv",index=False)
        print(df.iloc[:,:-1].to_string(index=False))


if __name__ == "__main__":
    main()
