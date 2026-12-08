"""Reproduces the CNM result of Hou & Ji on their released edge list (igraph fast-greedy on the
undirected, weight-summed graph), with and without weights.

Usage: python 33_cnm_reproduction.py --data path/to/moltbook_edges_clean.csv --out results/houji"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import os
import time

import igraph as ig
import pandas as pd


a = args(__doc__, "moltbook_edges_clean.csv", "results/houji", "houji")
raw = pd.read_csv(a.data, dtype={"src": str, "dst": str})
raw = raw[raw.src != raw.dst].groupby(["src", "dst"], as_index=False).weight.sum()
g = ig.Graph.TupleList(raw.itertuples(index=False), directed=True, edge_attrs=["weight"])
g = g.as_undirected(mode="collapse", combine_edges=dict(weight="sum"))
out = []
for setup, w in [("weighted (their setup)", "weight"), ("unweighted", None)]:
    t0 = time.time()
    cl = g.community_fastgreedy(weights=w).as_clustering()
    sz = sorted(cl.sizes(), reverse=True)
    out.append(dict(setup=setup, communities=len(sz), Q=round(g.modularity(cl.membership, weights=w), 4),
                    largest=sz[0], secs=round(time.time() - t0, 1)))
out.append(dict(setup="reported by Hou & Ji", communities=23, Q=0.372, largest=8414))
pd.DataFrame(out).to_csv(os.path.join(a.out, "cnm_reproduction.csv"), index=False)
print(pd.DataFrame(out).to_string(index=False))
