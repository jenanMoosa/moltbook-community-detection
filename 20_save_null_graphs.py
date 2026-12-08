"""Saves the degree-preserving randomisations of MoltGraph used for the block-model null
(the same graphs as in 10_run_algorithms.py, seeds 1000-1009), as integer edge lists that the
graph-tool environment can read.

Usage: python 20_save_null_graphs.py --data data/moltgraph --out results/moltgraph"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import os

import numpy as np

import pipeline as P

a = args(__doc__, "data/moltgraph", "results/moltgraph")
nets, _ = P.load(a.data, prefix=a.prefix)
d = os.path.join(a.out, "null_graphs")
os.makedirs(d, exist_ok=True)
for net in ["baseline", "strong"]:
    for r in range(10):
        H = P.rewire(nets[net], seed=1000 + r, weighted=False)
        pos = {v: i for i, v in enumerate(sorted(H.nodes()))}
        np.save(os.path.join(d, f"{net}_r{r}.npy"),
                np.array([(pos[u], pos[v]) for u, v in H.edges()], dtype=np.int32))
print("saved to", d)
