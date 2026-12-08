"""
Build human comparison networks with the same rules as the MoltGraph networks, so that
pipeline.py and experiments2.py can run on them unchanged.

Bluesky input (from collect_bluesky.py):
  bluesky_edges.csv.gz  post_id, author, parent_author, parent_post, root_post, created_utc, self_reply
  bluesky_nodes.csv.gz  account, depth          (the accounts the snowball crawled)

Rules, matching MoltGraph's:
  - window [2026-01-28, 2026-02-27) UTC (already applied by the collector; re-checked here)
  - an edge joins the replier and the author of the post replied to; self-replies dropped
  - only accounts the snowball crawled are kept (edges to never-crawled accounts are cut,
    so the network is complete among its nodes)
  - collapsed to undirected; n_interactions = number of replies between the pair
  - giant component used for the analysis
The output edge table has the same columns as moltgraph_edges_30d.csv (agent_a, agent_b,
n_interactions, first_ts, last_ts), so pipeline.load-style code reads it unchanged.
"""
import numpy as np
import pandas as pd

START = pd.Timestamp("2026-01-28", tz="UTC").timestamp()
END = pd.Timestamp("2026-02-27", tz="UTC").timestamp()


def bluesky_edges(edges_path, nodes_path):
    e = pd.read_csv(edges_path, dtype={"author": str, "parent_author": str})
    n = pd.read_csv(nodes_path, dtype={"account": str})
    report = {"reply_records": len(e)}
    e = e[(e.created_utc >= START) & (e.created_utc < END)]
    e = e.dropna(subset=["author", "parent_author"])
    e = e[e.self_reply == 0]
    report["after_window_and_self_reply"] = len(e)
    crawled = set(n.account)
    inside = e.author.isin(crawled) & e.parent_author.isin(crawled)
    report["edges_to_uncrawled_dropped"] = int((~inside).sum())
    e = e[inside]
    a = np.where(e.author < e.parent_author, e.author, e.parent_author)
    b = np.where(e.author < e.parent_author, e.parent_author, e.author)
    pairs = (pd.DataFrame({"agent_a": a, "agent_b": b, "t": e.created_utc.values})
               .groupby(["agent_a", "agent_b"])
               .agg(n_interactions=("t", "size"), first_ts=("t", "min"), last_ts=("t", "max"))
               .reset_index())
    report.update({"crawled_accounts": len(crawled), "unique_pairs": len(pairs)})
    return pairs, report


def nodes_table(pairs):
    """Minimal node table so pipeline.load() works: no submolt/spam labels on Bluesky."""
    ids = pd.unique(pairs[["agent_a", "agent_b"]].values.ravel())
    return pd.DataFrame({"agent": ids, "n_posts": 1, "n_comments": 0, "n_spam": 0,
                         "main_submolt": np.nan})


def write_for_pipeline(pairs, out_dir, name="bluesky"):
    """Writes <out_dir>/<name>_edges_30d.csv and <name>_nodes_30d.csv in MoltGraph's format."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    pairs.to_csv(os.path.join(out_dir, f"{name}_edges_30d.csv"), index=False)
    nodes_table(pairs).to_csv(os.path.join(out_dir, f"{name}_nodes_30d.csv"), index=False)
