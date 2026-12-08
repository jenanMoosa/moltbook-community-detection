"""Converts the released edge list of Hou & Ji (moltbook_edges_clean.csv, columns src, dst,
weight; https://github.com/zji90/moltbook) to the format used here: self-loops removed,
directions collapsed, weights summed into n_interactions. Download the file from their
repository; it is not redistributed here.

Usage: python 02_prepare_houji.py --data path/to/moltbook_edges_clean.csv --out data/houji"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import numpy as np
import pandas as pd

import human_networks as HN

a = args(__doc__, "moltbook_edges_clean.csv", "data/houji", "houji")
e = pd.read_csv(a.data)
e = e[e.src != e.dst]
lo = np.where(e.src < e.dst, e.src, e.dst)
hi = np.where(e.src < e.dst, e.dst, e.src)
pairs = (pd.DataFrame({"agent_a": lo, "agent_b": hi, "w": e.weight.values})
         .groupby(["agent_a", "agent_b"]).w.sum().rename("n_interactions").reset_index())
pairs["first_ts"] = ""
pairs["last_ts"] = ""
HN.write_for_pipeline(pairs, a.out, name="houji")
print(len(pairs), "pairs written to", a.out)
