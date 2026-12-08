"""
Stochastic block models (graph-tool; Peixoto). Runs in the separate conda
environment that has graph-tool; it only writes label vectors and a CSV of model
statistics, and the usual metrics are computed afterwards in the main environment.

Models (all fitted by minimising the description length, so the number of groups is
chosen by the model itself, with no resolution parameter):
  dcsbm      flat degree-corrected SBM
  nested     nested (hierarchical) degree-corrected SBM; its finest level is reported,
             plus the number of groups at every level
  pp         degree-corrected planted-partition model (assortative communities only)
On the weighted network, n_interactions enters as an edge covariate
(rec_types="discrete-geometric") for dcsbm and nested; pp has no covariate option and
is fitted to the topology only.
"""
import os
import time

import graph_tool.all as gt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi


def append(path, row):
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def done(path, **kw):
    if not os.path.exists(path):
        return False
    d = pd.read_csv(path)
    m = np.ones(len(d), bool)
    for k, v in kw.items():
        m &= d[k].astype(str) == str(v)
    return bool(m.any())


def fit(g, model, seed, weight=None):
    gt.seed_rng(seed)
    np.random.seed(seed)
    sa = dict(deg_corr=True)
    if weight is not None:
        sa.update(recs=[weight], rec_types=["discrete-geometric"])
    if model == "dcsbm":
        st = gt.minimize_blockmodel_dl(g, state_args=sa)
        b, levels = np.asarray(st.get_blocks().a), None
    elif model == "nested":
        st = gt.minimize_nested_blockmodel_dl(g, state_args=sa)
        b = np.asarray(st.get_levels()[0].get_blocks().a)
        levels = [int(len(np.unique(np.asarray(s.get_blocks().a)))) for s in st.get_levels()]
        while len(levels) > 1 and levels[-1] == 1 and levels[-2] == 1:
            levels.pop()                               # drop the repeated single-group top levels
    elif model == "pp":
        st = gt.minimize_blockmodel_dl(g, state=gt.PPBlockState)
        b, levels = np.asarray(st.get_blocks().a), None
    _, lab = np.unique(b, return_inverse=True)
    return lab.astype(np.int32), float(st.entropy()), levels


def moltbook(data_dir, out_dir, seeds=range(5), prefix="moltgraph"):
    """Fits the block models to <data_dir>/<prefix>_edges_30d.csv (any network in this format)."""
    e = pd.read_csv(os.path.join(data_dir, f"{prefix}_edges_30d.csv"))
    versions = {"baseline": e, "weighted": e, "strong": e[e.n_interactions >= 2]}
    csv = os.path.join(out_dir, "runs_sbm.csv")
    os.makedirs(os.path.join(out_dir, "partitions", "sbm"), exist_ok=True)
    for net, df in versions.items():
        G = nx.Graph()
        for a, b, w in df[["agent_a", "agent_b", "n_interactions"]].itertuples(index=False):
            G.add_edge(a, b, w=int(w))
        G = G.subgraph(max(nx.connected_components(G), key=len))
        nodes = sorted(G.nodes())                  # same order as pipeline.save_labels
        idx = {v: i for i, v in enumerate(nodes)}
        g = gt.Graph(directed=False)
        g.add_vertex(len(nodes))
        wprop = g.new_ep("int")
        g.add_edge_list([(idx[u], idx[v], d["w"]) for u, v, d in G.edges(data=True)], eprops=[wprop])
        for model in ["dcsbm", "nested", "pp"]:
            for s in seeds:
                if done(csv, network=net, model=model, seed=s):
                    continue
                t0 = time.perf_counter()
                use_w = wprop if (net == "weighted" and model != "pp") else None
                lab, dl, levels = fit(g, model, s, use_w)
                rt = time.perf_counter() - t0
                np.save(os.path.join(out_dir, "partitions", "sbm", f"{net}__sbm_{model}__s{s}.npy"), lab)
                append(csv, {"network": net, "model": model, "seed": s, "runtime_s": rt,
                             "n_groups": int(lab.max() + 1), "description_length": dl,
                             "largest_share": float(np.bincount(lab).max() / len(lab)),
                             "hierarchy_levels": "" if levels is None else "-".join(map(str, levels))})
            print(time.strftime("%H:%M:%S"), net, model, "done", flush=True)


def lfr(out_dir, seeds=(0,)):
    csv = os.path.join(out_dir, "runs_lfr_sbm.csv")
    for f in sorted(os.listdir(os.path.join(out_dir, "lfr_graphs"))):
        mu = float(f.split("_")[0][2:])
        gi = int(f.split("_g")[1].split(".")[0])
        z = np.load(os.path.join(out_dir, "lfr_graphs", f))
        truth = z["truth"]
        g = gt.Graph(directed=False)
        g.add_vertex(len(truth))
        g.add_edge_list(z["edges"])
        for model in ["dcsbm", "nested", "pp"]:
            for s in seeds:
                if done(csv, mu=mu, graph=gi, model=model, seed=s):
                    continue
                t0 = time.perf_counter()
                lab, dl, levels = fit(g, model, s)
                append(csv, {"mu": mu, "graph": gi, "model": model, "seed": s,
                             "runtime_s": time.perf_counter() - t0, "k_true": int(truth.max() + 1),
                             "n_groups": int(lab.max() + 1), "nmi": nmi(truth, lab), "ari": ari(truth, lab),
                             "largest_share": float(np.bincount(lab).max() / len(lab))})
        print(time.strftime("%H:%M:%S"), f, "done", flush=True)
