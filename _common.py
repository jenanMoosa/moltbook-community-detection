"""Shared helpers: puts this folder on the import path and parses the usual arguments."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def args(description, data_default, out_default, prefix_default="moltgraph", extra=()):
    """extra: (flag, argparse keyword arguments) pairs for script-specific options."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, kw in extra:
        ap.add_argument(flag, **kw)
    ap.add_argument("--data", default=data_default, help="folder with <prefix>_edges_30d.csv and <prefix>_nodes_30d.csv")
    ap.add_argument("--prefix", default=prefix_default)
    ap.add_argument("--out", default=out_default, help="output folder for CSV files")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    return a
