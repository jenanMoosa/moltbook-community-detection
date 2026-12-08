"""
Evaluation metrics for a partition (list of sets) of graph G.

Internal (no labels needed)
  modularity, coverage, mixing mu, mean conductance, #communities,
  singleton share, largest-community share, size Gini

External (using agents.csv)
  nmi_submolt / ari_submolt   agreement with each agent's main submolt
  owner_pair_recall           share of same-owner agent pairs put in the same
                              community, and owner_pair_lift = recall / chance
  spam_auc                    can an agent's community (spam rate of the OTHER
                              members) predict whether the agent is a spammer?
                              0.5 = no signal, 1.0 = communities isolate spam.

Stability is computed in the runner (pairwise NMI across seeds).
"""

import itertools

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score


def membership(parts):
    return {n: i for i, c in enumerate(parts) for n in c}


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def internal(G, parts):
    mem = membership(parts)
    total = internal_w = 0.0
    vol = {}
    cut = {}
    for u, v, d in G.edges(data=True):
        w = d.get("weight", 1.0)
        total += w
        cu, cv = mem[u], mem[v]
        vol[cu] = vol.get(cu, 0) + w
        vol[cv] = vol.get(cv, 0) + w
        if cu == cv:
            internal_w += w
        else:
            cut[cu] = cut.get(cu, 0) + w
            cut[cv] = cut.get(cv, 0) + w
    vol_total = 2 * total
    cond = []
    for c in range(len(parts)):
        vc = vol.get(c, 0)
        denom = min(vc, vol_total - vc)
        if denom > 0:
            cond.append(cut.get(c, 0) / denom)
    sizes = [len(c) for c in parts]
    n = G.number_of_nodes()
    return {
        "n_communities": len(parts),
        "modularity": nx.community.modularity(G, parts, weight="weight"),
        "coverage": internal_w / total if total else 0.0,
        "mixing_mu": 1 - internal_w / total if total else 0.0,
        "mean_conductance": float(np.mean(cond)) if cond else np.nan,
        "singleton_share": sum(s == 1 for s in sizes) / n,
        "largest_share": max(sizes) / n,
        "size_gini": gini(sizes),
    }


def _loo_auc(c, y):
    """AUC of the leave-one-out community spam rate (other members only) for labels y."""
    df = pd.DataFrame({"c": c, "y": y})
    g = df.groupby("c")["y"].agg(["sum", "count"])
    s_, c_ = g.loc[df["c"], "sum"].values, g.loc[df["c"], "count"].values
    loo = np.where(c_ > 1, (s_ - y) / np.maximum(c_ - 1, 1), y.mean())
    return roc_auc_score(y, loo)


def spam_auc(parts, spam, n_perm=100, seed=0):
    """spam: 0/1 Series indexed by agent. Returns the leave-one-out AUC, plus the mean and
    sd of the same statistic after shuffling the labels across agents (n_perm times).
    The leave-one-out rate is biased below 0.5 when communities are very unequal in size
    (removing a spammer lowers its own community's rate); the permutation null measures that
    bias for this exact partition, so 'excess' = auc - null_mean is the usable signal."""
    mem = membership(parts)
    sp = spam[[a in mem for a in spam.index]].astype(int)
    y = sp.values
    if not (0 < y.sum() < len(y)) or len(parts) < 2:
        return {}
    c = np.array([mem[a] for a in sp.index])
    auc = _loo_auc(c, y)
    rng = np.random.default_rng(seed)
    null = np.array([_loo_auc(c, rng.permutation(y)) for _ in range(n_perm)]) if n_perm else np.array([np.nan])
    return {"auc": auc, "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "excess": auc - float(null.mean()), "n_spam": int(y.sum())}


def external(parts, agents, spam_threshold=0.5):
    """agents: DataFrame indexed by agent name with columns submolt, owner, spam_frac."""
    mem = membership(parts)
    out = {}

    # --- submolt agreement
    if "submolt" in agents:
        s = agents["submolt"].dropna()
        keep = [a for a in s.index if a in mem]
        if len(keep) > 1:
            y, p = s.loc[keep].values, [mem[a] for a in keep]
            out["nmi_submolt"] = normalized_mutual_info_score(y, p)
            out["ari_submolt"] = adjusted_rand_score(y, p)

    # --- same-owner pairs
    if "owner" in agents:
        o = agents["owner"].dropna()
        o = o[[a in mem for a in o.index]]
        pairs = same = 0
        for _, grp in o.groupby(o):
            members = list(grp.index)
            if len(members) < 2:
                continue
            for a, b in itertools.combinations(members, 2):
                pairs += 1
                same += mem[a] == mem[b]
        if pairs:
            n = len(mem)
            chance = sum((len(c) / n) ** 2 for c in parts)   # P(random pair co-assigned)
            out["owner_pairs"] = pairs
            out["owner_pair_recall"] = same / pairs
            out["owner_pair_lift"] = (same / pairs) / chance if chance else np.nan

    # --- spam predictability from community (leave-one-out)
    if "spam_frac" in agents:
        sp = agents["spam_frac"].dropna()
        sp = sp[[a in mem for a in sp.index]]
        y = (sp >= spam_threshold).astype(int)
        # with one community the leave-one-out rate is meaningless (biased to AUC=0)
        if 0 < y.sum() < len(y) and len(parts) > 1:
            df = pd.DataFrame({"c": [mem[a] for a in y.index], "y": y.values})
            g = df.groupby("c")["y"].agg(["sum", "count"])
            s_, c_ = g.loc[df["c"], "sum"].values, g.loc[df["c"], "count"].values
            loo = np.where(c_ > 1, (s_ - df["y"].values) / np.maximum(c_ - 1, 1), y.mean())
            out["spam_auc"] = roc_auc_score(df["y"], loo)
            out["spam_agents"] = int(y.sum())
    return out


def stability(partitions, nodes):
    """Mean pairwise NMI between partitions from different seeds."""
    if len(partitions) < 2:
        return np.nan
    labs = []
    for p in partitions:
        m = membership(p)
        labs.append([m[n] for n in nodes])
    return float(np.mean([normalized_mutual_info_score(a, b) for a, b in itertools.combinations(labs, 2)]))
