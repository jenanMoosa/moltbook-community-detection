"""Fits the degree-corrected, nested and planted-partition block models (graph-tool), in the
graph-tool environment. Seeds: 5 on MoltGraph, 3 on the other networks (--seeds 3).
With --nulls, also fits them to the saved randomisations of 20_save_null_graphs.py.

Usage: python 21_fit_block_models.py --data data/moltgraph --out results/moltgraph [--seeds 5] [--nulls]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import os
import time

import numpy as np
import pandas as pd

import graph_tool.all as gt

import sbm_runs as S

a = args(__doc__, "data/moltgraph", "results/moltgraph", extra=[
    ("--seeds", dict(type=int, default=5)), ("--nulls", dict(action="store_true"))])
S.moltbook(a.data, a.out, seeds=range(a.seeds), prefix=a.prefix)


def describe(edges, lab):
    n = lab.size
    deg = np.bincount(edges.ravel(), minlength=n)
    ld = np.log1p(deg)
    within = (lab[edges[:, 0]] == lab[edges[:, 1]]).mean()
    gm = pd.Series(ld).groupby(lab).transform("mean")
    x, y = deg[edges[:, 0]], deg[edges[:, 1]]
    return within, gm.var() / ld.var(), np.corrcoef(np.r_[x, y], np.r_[y, x])[0, 1]


if a.nulls:
    csv = os.path.join(a.out, "runs_sbm_null.csv")
    for net in ["strong", "baseline"]:
        for r in range(10):
            edges = np.load(os.path.join(a.out, "null_graphs", f"{net}_r{r}.npy"))
            g = gt.Graph(directed=False)
            g.add_vertex(edges.max() + 1)
            g.add_edge_list(edges)
            for model in ["dcsbm", "nested", "pp"]:
                if S.done(csv, network=net, null_seed=r, model=model):
                    continue
                t0 = time.perf_counter()
                lab, dl, levels = S.fit(g, model, 0)
                within, sep, assort = describe(edges, lab)
                S.append(csv, {"network": net, "null_seed": r, "model": model,
                               "runtime_s": time.perf_counter() - t0, "n_groups": int(lab.max() + 1),
                               "description_length": dl, "within_edge_share": within,
                               "degree_separation": sep, "degree_assortativity": assort,
                               "hierarchy_levels": "" if levels is None else "-".join(map(str, levels))})
