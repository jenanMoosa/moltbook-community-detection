"""Summarises the block-model fits of one dataset (Table 5): number of groups, share of edges
inside groups, eta^2 of log(1+degree) by group, and the description-length advantage of the
best general model (degree-corrected or nested) over the planted-partition model, in bits per
edge. Runs in the main environment.

Usage: python 22_block_model_summary.py --data data/moltgraph --out results/moltgraph"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import glob
import os

import networkx as nx
import numpy as np
import pandas as pd


a = args(__doc__, "data/moltgraph", "results/moltgraph")


def graph(net):
    e = pd.read_csv(os.path.join(a.data, f"{a.prefix}_edges_30d.csv"))
    if net == "strong":
        e = e[e.n_interactions >= 2]
    G = nx.Graph()
    G.add_edges_from(e[["agent_a", "agent_b"]].itertuples(index=False))
    G = G.subgraph(max(nx.connected_components(G), key=len))
    idx = {v: i for i, v in enumerate(sorted(G.nodes()))}       # same order as sbm_runs
    E = np.array([(idx[u], idx[v]) for u, v in G.edges()])
    return E, np.bincount(E.ravel(), minlength=len(idx))


runs = pd.read_csv(os.path.join(a.out, "runs_sbm.csv"))
rows = []
for net in ["baseline", "strong"]:
    E, deg = graph(net)
    x = np.log1p(deg)
    for f in glob.glob(os.path.join(a.out, "partitions", "sbm", f"{net}__sbm_*__s*.npy")):
        lab = np.load(f)
        model = f.split("__")[1].replace("sbm_", "")
        seed = int(f.split("__s")[-1][:-4])
        g = pd.Series(x).groupby(lab)
        eta = (g.size() * (g.mean() - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum()
        dl = runs[(runs.network == net) & (runs.model == model) & (runs.seed == seed)].description_length.iloc[0]
        rows.append(dict(network=net, model=model, seed=seed, edges=len(E), groups=lab.max() + 1,
                         within=np.mean(lab[E[:, 0]] == lab[E[:, 1]]), eta=eta, DL=dl))
R = pd.DataFrame(rows).groupby(["network", "model"]).mean(numeric_only=True).drop(columns="seed")
for net in R.index.get_level_values(0).unique():
    best = min(R.loc[(net, "dcsbm"), "DL"], R.loc[(net, "nested"), "DL"])
    R.loc[(net, slice(None)), "advantage_bits"] = R.loc[(net, "pp"), "DL"] - best
    R.loc[(net, slice(None)), "advantage_per_edge"] = (R.loc[(net, "pp"), "DL"] - best) / R.loc[(net, "pp"), "edges"]
R.to_csv(os.path.join(a.out, "summary_sbm.csv"))
print(R.round(3).to_string())
