"""Tests the direction of snowball-sampling bias on MoltGraph: five breadth-first samples of
1,000, 2,000, 4,000 and 6,000 agents, each from a random start, compared with the full network.

Usage: python 32_snowball_bias.py --data data/moltgraph --out results/moltgraph"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import os
from collections import deque

import networkx as nx
import numpy as np
import pandas as pd

import algorithms as A
import pipeline as P

a = args(__doc__, "data/moltgraph", "results/moltgraph")
G = P.load(a.data, prefix=a.prefix)[0]["baseline"]
nodes = sorted(G.nodes())


def snowball(start, n):
    seen, q = {start}, deque([start])
    while q and len(seen) < n:
        for v in sorted(G.neighbors(q.popleft())):
            if v not in seen:
                seen.add(v)
                q.append(v)
                if len(seen) >= n:
                    break
    return G.subgraph(seen).copy()


def stats(H, tag, rep):
    H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    d = np.array([k for _, k in H.degree()])
    row = dict(sample=tag, rep=rep, nodes=H.number_of_nodes(), edges=H.number_of_edges(), mean_degree=d.mean(),
               assortativity=nx.degree_assortativity_coefficient(H),
               top1pct_degree_share=np.sort(d)[::-1][:max(1, len(d) // 100)].sum() / d.sum())
    for alg in ["leiden", "louvain", "infomap", "label_propagation"]:
        p = A.ALGORITHMS[alg][0](H, seed=0)
        row[f"{alg}_Q"] = nx.community.modularity(H, p, weight=None)
        row[f"{alg}_largest"] = max(map(len, p)) / H.number_of_nodes()
    return row


rows = [stats(G, "full", 0)]
for n in [1000, 2000, 4000, 6000]:
    for r in range(5):
        rng = np.random.default_rng(700 + 10 * n + r)
        rows.append(stats(snowball(nodes[rng.integers(len(nodes))], n), f"snowball_{n}", r))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "runs_snowball.csv"), index=False)
print(df.groupby("sample")[["nodes", "mean_degree", "leiden_Q", "infomap_Q"]].mean().round(3))
