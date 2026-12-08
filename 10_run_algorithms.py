"""Runs every algorithm on one dataset: k-free methods (A), fixed-k methods (B), resolution
sweep (C), degree-preserving null models (D) and consensus clustering (E). See pipeline.py.
On MoltGraph all parts were run with 20 null models; on the sub-window, Hou & Ji and Bluesky,
parts A and D with 10 null models (--nulls 10 --parts AD),
and on Hou & Ji without CNM (--skip-cnm).

Usage: python 10_run_algorithms.py --data data/moltgraph --out results/moltgraph"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import pipeline as P

a = args(__doc__, "data/moltgraph", "results/moltgraph", extra=[
    ("--nulls", dict(type=int, default=20, help="number of null models")),
    ("--parts", dict(default="ABCDE", help="parts to run, e.g. AD")),
    ("--skip-cnm", dict(action="store_true", help="leave out CNM (slow on large networks)"))])
if a.skip_cnm:
    P.KFREE = [x for x in P.KFREE if "CNM" not in x]
nets, agents = P.load(a.data, prefix=a.prefix)
if "A" in a.parts: P.part_a(nets, agents, a.out)
if "B" in a.parts: P.part_b(nets, agents, a.out)
if "C" in a.parts: P.part_c(nets, agents, a.out)
if "D" in a.parts: P.part_d(nets, agents, a.out, n_null=a.nulls)
if "E" in a.parts: P.part_e(nets, agents, a.out)
