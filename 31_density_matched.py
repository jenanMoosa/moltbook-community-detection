"""Thins the Bluesky network at random to MoltGraph's mean degree (five draws) and reruns
Leiden, Louvain, Infomap and label propagation (5 seeds each) and 3 degree-preserving
randomisations per draw.

Usage: python 31_density_matched.py --data data/bluesky --prefix bluesky --out results/bluesky"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import itertools
import os

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as nmi

import algorithms as A
import pipeline as P

a = args(__doc__, "data/bluesky", "results/bluesky", "bluesky")
G = P.load(a.data, prefix=a.prefix)[0]["baseline"]
target = 2 * 57315 / 8997                       # MoltGraph mean degree (giant component)
keep = target / (2 * G.number_of_edges() / G.number_of_nodes())
E = list(G.edges())
rows = []
for d in range(5):
    rng = np.random.default_rng(500 + d)
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    H.add_edges_from([E[i] for i in np.flatnonzero(rng.random(len(E)) < keep)], weight=1.0)
    H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    for alg in ["leiden", "louvain", "infomap", "label_propagation"]:
        fn = A.ALGORITHMS[alg][0]
        parts = [fn(H, seed=s) for s in range(5)]
        nodes = list(H.nodes())
        labs = [[{v: i for i, c in enumerate(p) for v in c}[v] for v in nodes] for p in parts]
        nq = [nx.community.modularity(R, fn(R, seed=0))
              for R in (P.rewire(H, 9000 + 100 * d + r, weighted=False) for r in range(3))]
        rows.append(dict(draw=d, nodes=H.number_of_nodes(), edges=H.number_of_edges(),
                         mean_degree=2 * H.number_of_edges() / H.number_of_nodes(), algorithm=alg,
                         Q=np.mean([nx.community.modularity(H, p) for p in parts]), null_Q=np.mean(nq),
                         stability=np.mean([nmi(x, y) for x, y in itertools.combinations(labs, 2)]),
                         largest=np.mean([max(len(c) for c in p) / len(nodes) for p in parts])))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(a.out, "density_matched.csv"), index=False)
print(out.groupby("algorithm")[["Q", "null_Q", "stability", "largest"]].mean().round(3))
