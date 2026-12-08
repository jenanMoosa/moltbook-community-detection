"""Builds the 17-26 February 2026 MoltGraph sub-window (pairs with a first or last interaction
in the window) in the same format as the full network."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import os
import shutil

import pandas as pd


a = args(__doc__, "data/moltgraph", "data/moltgraph_feb17_26")
e = pd.read_csv(os.path.join(a.data, "moltgraph_edges_30d.csv"))
f = pd.to_datetime(e.first_ts, utc=True, format="ISO8601")
l = pd.to_datetime(e.last_ts, utc=True, format="ISO8601")
lo, hi = pd.Timestamp("2026-02-17", tz="UTC"), pd.Timestamp("2026-02-27", tz="UTC")
e[((f >= lo) & (f < hi)) | ((l >= lo) & (l < hi))].to_csv(os.path.join(a.out, "moltgraph_edges_30d.csv"), index=False)
shutil.copy(os.path.join(a.data, "moltgraph_nodes_30d.csv"), a.out)
print("written to", a.out)
