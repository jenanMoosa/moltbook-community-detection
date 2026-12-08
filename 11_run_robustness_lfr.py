"""MoltGraph only: hub removal (F), edge resampling (G), extended fixed-k checks (H) and the
LFR benchmark calibrated to MoltGraph (L). See experiments2.py. Run after 10_run_algorithms.py,
whose partitions part G compares against.

Usage: python 11_run_robustness_lfr.py --data data/moltgraph --out results/moltgraph"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import experiments2 as X
import pipeline as P

a = args(__doc__, "data/moltgraph", "results/moltgraph")
nets, agents = P.load(a.data, prefix=a.prefix)
X.part_f(nets, agents, a.out)
X.part_g(nets, agents, a.out)
X.part_h(nets, agents, a.out)
X.part_l(a.out)
