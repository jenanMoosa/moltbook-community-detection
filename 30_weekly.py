"""Splits the MoltGraph window into four consecutive periods of 7.5 days, builds a network for
each, runs Leiden, Louvain, Infomap and label propagation, and measures how far Leiden partitions
of agents active in consecutive periods agree (NMI).

Usage: python 30_weekly.py --data data/moltgraph --out results/moltgraph"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import itertools
import os

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as nmi

import algorithms as A
import metrics as M

a = args(__doc__, "data/moltgraph", "results/moltgraph")
e = pd.read_csv(os.path.join(a.data, "moltgraph_edges_30d.csv"))
f = pd.to_datetime(e.first_ts, utc=True, format="ISO8601")
l = pd.to_datetime(e.last_ts, utc=True, format="ISO8601")
start = pd.Timestamp("2026-01-28", tz="UTC")
bounds = [start + pd.Timedelta(days=7.5 * i) for i in range(5)]


def top1(H):
    d = dict(H.degree())
    hubs = set(sorted(d, key=d.get, reverse=True)[:max(1, round(0.01 * H.number_of_nodes()))])
    return sum(1 for u, v in H.edges() if u in hubs or v in hubs) / H.number_of_edges()


rows, labs = [], {}
for w in range(4):
    lo, hi = bounds[w], bounds[w + 1]
    H = nx.from_pandas_edgelist(e[((f >= lo) & (f < hi)) | ((l >= lo) & (l < hi))], "agent_a", "agent_b")
    nx.set_edge_attributes(H, 1.0, "weight")
    H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    r = {"week": w + 1, "from": str(lo.date()), "to": str((hi - pd.Timedelta(seconds=1)).date()),
         "nodes": H.number_of_nodes(), "edges": H.number_of_edges(),
         "mean_degree": 2 * H.number_of_edges() / H.number_of_nodes(),
         "assortativity": nx.degree_assortativity_coefficient(H), "top1pct_edge_share": top1(H)}
    for name, seeds in [("leiden", range(5)), ("louvain", range(5)), ("infomap", [0]), ("label_propagation", [0])]:
        ps = [A.ALGORITHMS[name][0](H, seed=s) for s in seeds]
        ir = [M.internal(H, p) for p in ps]
        r[f"{name}_Q"] = np.mean([x["modularity"] for x in ir])
        r[f"{name}_largest"] = np.mean([x["largest_share"] for x in ir])
        r[f"{name}_k10"] = np.mean([sum(len(c) >= 10 for c in p) for p in ps])
        if len(ps) > 1:
            nl = sorted(H.nodes())
            L = [[M.membership(p)[v] for v in nl] for p in ps]
            r[f"{name}_stability"] = np.mean([nmi(x, y) for x, y in itertools.combinations(L, 2)])
        if name == "leiden":
            labs[w] = M.membership(ps[0])
    rows.append(r)
cont = []
for w in range(3):
    common = sorted(set(labs[w]) & set(labs[w + 1]))
    cont.append({"weeks": f"{w+1}->{w+2}", "agents_in_both": len(common),
                 "nmi_leiden": nmi([labs[w][v] for v in common], [labs[w + 1][v] for v in common])})
pd.DataFrame(rows).to_csv(os.path.join(a.out, "summary_weekly.csv"), index=False)
pd.DataFrame(cont).to_csv(os.path.join(a.out, "summary_weekly_continuity.csv"), index=False)
print(pd.DataFrame(cont).round(3).to_string(index=False))
