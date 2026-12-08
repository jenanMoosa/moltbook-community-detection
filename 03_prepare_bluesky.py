"""Builds the Bluesky reply network from the collector's output (collect_bluesky.py)
with the same rules as MoltGraph.

Usage: python 03_prepare_bluesky.py --data folder_with_bluesky_edges.csv.gz_and_nodes --out data/bluesky"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from _common import args
import os

import human_networks as HN

a = args(__doc__, ".", "data/bluesky", "bluesky")
pairs, report = HN.bluesky_edges(os.path.join(a.data, "bluesky_edges.csv.gz"),
                                 os.path.join(a.data, "bluesky_nodes.csv.gz"))
HN.write_for_pipeline(pairs, a.out, name="bluesky")
print(report)
