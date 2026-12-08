"""
Main computation: every algorithm on every network version, tagged so that
comparison tables can be built afterwards for any grouping (weighted / unweighted,
k-free / fixed-k).

Parts (each writes its own CSV, appended row by row; a re-run skips finished rows):
  A  k-free methods, 10 seeds for stochastic ones          -> runs_kfree.csv
  B  fixed-k methods over the k grid                       -> runs_fixedk.csv
  C  resolution sweep, Louvain and Leiden                  -> runs_resolution.csv
  D  degree-preserving null models                         -> runs_null.csv
  E  consensus clustering (Lancichinetti & Fortunato 2012) -> runs_consensus.csv
Partitions of parts A and E are saved as label vectors in partitions/<part>/.

Network versions (giant component of each):
  baseline  unweighted, all edges
  weighted  same graph, weight = n_interactions
  strong    unweighted, only edges with n_interactions >= 2
"""
import os
import time

import networkx as nx
import numpy as np
import pandas as pd

import algorithms as A
import metrics as M

K_GRID = list(range(2, 31)) + list(range(35, 101, 5))
GAMMAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0]
SEEDS = list(range(10))

KFREE = ["greedy_modularity (CNM)", "louvain", "leiden", "label_propagation",
         "label_prop_semisync", "infomap", "walktrap", "leading_eigenvector"]


# ------------------------------------------------------------------ data ---
def load(data_dir, prefix="moltgraph"):
    """prefix='moltgraph' for MoltGraph; 'bluesky' etc. for human networks written by
    human_networks.write_for_pipeline (same columns, no submolt or spam labels)."""
    e = pd.read_csv(os.path.join(data_dir, f"{prefix}_edges_30d.csv"))

    def build(df, weighted):
        G = nx.Graph()
        for a, b, w in df[["agent_a", "agent_b", "n_interactions"]].itertuples(index=False):
            G.add_edge(a, b, weight=float(w) if weighted else 1.0)
        return G.subgraph(max(nx.connected_components(G), key=len)).copy()

    nets = {"baseline": build(e, False),
            "weighted": build(e, True),
            "strong": build(e[e.n_interactions >= 2], False)}

    n = pd.read_csv(os.path.join(data_dir, f"{prefix}_nodes_30d.csv")).set_index("agent")
    act = (n["n_posts"] + n["n_comments"]).replace(0, np.nan)
    agents = pd.DataFrame({
        "submolt": n["main_submolt"],
        "spam_any": (n["n_spam"] >= 1).astype(int),            # at least one spam item
        "spam_major": ((n["n_spam"] / act) >= 0.5).astype(int),  # >= half of items spam
    })
    return nets, agents


def weight_ok(algo, net):
    """Weight-ignoring methods are run on unweighted versions only (on 'weighted' they would
    just repeat 'baseline')."""
    return net != "weighted" or algo in A.USES_WEIGHTS


# ------------------------------------------------------------ evaluation ---
def evaluate(G, parts, agents, n_perm=100):
    r = M.internal(G, parts)
    sizes = sorted((len(c) for c in parts), reverse=True)
    n = G.number_of_nodes()
    r["n_comms_ge10"] = sum(s >= 10 for s in sizes)
    r["top3_share"] = sum(sizes[:3]) / n
    # modularity is always also reported on the unweighted graph, so weighted and
    # unweighted runs on the same agents can be put on one scale
    r["modularity_unweighted"] = nx.community.modularity(G, parts, weight=None)
    mem = M.membership(parts)
    from sklearn.metrics import normalized_mutual_info_score as nmi
    s = agents["submolt"].dropna()
    keep = [a for a in s.index if a in mem]
    keep2 = [a for a in keep if s[a] != "general"]
    # networks without forum labels (e.g. Bluesky) get NaN here
    r["nmi_submolt"] = nmi(s.loc[keep].values, [mem[a] for a in keep]) if len(keep) > 1 else np.nan
    r["nmi_submolt_excl_general"] = nmi(s.loc[keep2].values, [mem[a] for a in keep2]) if len(keep2) > 1 else np.nan
    for lab in ["spam_any", "spam_major"]:
        out = M.spam_auc(parts, agents[lab], n_perm=n_perm)
        for k_, v in out.items():
            r[f"{lab}_{k_}"] = v
    return r


class Writer:
    """Append rows to a CSV as they are produced; remember finished keys for resuming."""

    def __init__(self, path, keys):
        self.path, self.keys = path, keys
        self.done = set()
        if os.path.exists(path):
            d = pd.read_csv(path)
            self.done = set(map(tuple, d[keys].astype(str).values))

    def is_done(self, **kw):
        return tuple(str(kw[k]) for k in self.keys) in self.done

    def write(self, row):
        df = pd.DataFrame([row])
        if os.path.exists(self.path):
            cols = list(pd.read_csv(self.path, nrows=0).columns)
            new = [c for c in df.columns if c not in cols]
            if new:   # a new column: rewrite the file once with the union of columns
                old = pd.read_csv(self.path)
                for c in new:
                    old[c] = np.nan
                cols = cols + new
                old[cols].to_csv(self.path, index=False)
            df.reindex(columns=cols).to_csv(self.path, mode="a", header=False, index=False)
        else:
            df.to_csv(self.path, index=False)
        self.done.add(tuple(str(row[k]) for k in self.keys))


def save_labels(out_dir, part, net, name, seed, nodes, parts):
    d = os.path.join(out_dir, "partitions", part)
    os.makedirs(d, exist_ok=True)
    mem = M.membership(parts)
    fn = f"{net}__{name.replace(' ', '_').replace('(', '').replace(')', '')}__s{seed}.npy"
    np.save(os.path.join(d, fn), np.array([mem[v] for v in nodes], dtype=np.int32))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- part A ---
def part_a(nets, agents, out_dir):
    w = Writer(os.path.join(out_dir, "runs_kfree.csv"), ["network", "algorithm", "seed"])
    for net, G in nets.items():
        nodes = sorted(G.nodes())
        for name in KFREE:
            if not weight_ok(name, net):
                continue
            fn, stochastic, family = A.ALGORITHMS[name]
            for s in (SEEDS if stochastic else [0]):
                if w.is_done(network=net, algorithm=name, seed=s):
                    continue
                t0 = time.perf_counter()
                p = fn(G, seed=s)
                rt = time.perf_counter() - t0
                save_labels(out_dir, "kfree", net, name, s, nodes, p)
                row = {"network": net, "algorithm": name, "family": family,
                       "uses_weights": name in A.USES_WEIGHTS, "stochastic": stochastic,
                       "seed": s, "runtime_s": rt, **evaluate(G, p, agents)}
                w.write(row)
            log(f"A {net} {name} done")


# ---------------------------------------------------------------- part B ---
def part_b(nets, agents, out_dir):
    w = Writer(os.path.join(out_dir, "runs_fixedk.csv"), ["network", "algorithm", "k", "seed"])

    def rec(net, G, name, k, s, p, rt, stochastic):
        row = {"network": net, "algorithm": name, "k": k, "seed": s, "stochastic": stochastic,
               "k_achieved": len(p), "runtime_s": rt, **evaluate(G, p, agents, n_perm=0)}
        w.write(row)

    for net, G in nets.items():
        # spectral: one embedding per network, then cluster_qr and k-means for every k
        t0 = time.perf_counter()
        nodes, maps = A.spectral_embedding(G, kmax=max(K_GRID))
        t_emb = time.perf_counter() - t0
        log(f"B {net} embedding {t_emb:.0f}s")
        for k in K_GRID:
            if not w.is_done(network=net, algorithm="spectral_qr", k=k, seed=0):
                t0 = time.perf_counter()
                p = A.spectral_from_embedding(nodes, maps, k, "cluster_qr")
                rec(net, G, "spectral_qr", k, 0, p, time.perf_counter() - t0, False)
            for s in SEEDS:
                if not w.is_done(network=net, algorithm="spectral_kmeans", k=k, seed=s):
                    t0 = time.perf_counter()
                    p = A.spectral_from_embedding(nodes, maps, k, "kmeans", seed=s)
                    rec(net, G, "spectral_kmeans", k, s, p, time.perf_counter() - t0, True)
        log(f"B {net} spectral done")
        # walktrap: one merge tree per network, cut at every k
        wn, dendro = A.walktrap_dendrogram(G)
        for k in K_GRID:
            if not w.is_done(network=net, algorithm="walktrap_cut", k=k, seed=0):
                t0 = time.perf_counter()
                p = A.walktrap_cut(wn, dendro, k)
                rec(net, G, "walktrap_cut", k, 0, p, time.perf_counter() - t0, False)
        log(f"B {net} walktrap done")
        # leading eigenvector with cap k (it may stop earlier: k_achieved records that)
        for k in K_GRID:
            if not w.is_done(network=net, algorithm="leading_eigenvector_k", k=k, seed=0):
                t0 = time.perf_counter()
                p = A.leading_eigenvector_k(G, k=k)
                rec(net, G, "leading_eigenvector_k", k, 0, p, time.perf_counter() - t0, False)
        log(f"B {net} leading eigenvector done")
        # fluid: unweighted versions only
        if weight_ok("fluid", net):
            for k in K_GRID:
                for s in SEEDS:
                    if not w.is_done(network=net, algorithm="fluid", k=k, seed=s):
                        t0 = time.perf_counter()
                        p = A.fluid(G, seed=s, k=k)
                        rec(net, G, "fluid", k, s, p, time.perf_counter() - t0, True)
            log(f"B {net} fluid done")


# ---------------------------------------------------------------- part C ---
def part_c(nets, agents, out_dir):
    w = Writer(os.path.join(out_dir, "runs_resolution.csv"), ["network", "algorithm", "gamma", "seed"])
    fns = {"louvain": A.louvain, "leiden": A.leiden}
    for net, G in nets.items():
        nodes = sorted(G.nodes())
        for name, fn in fns.items():
            for g in GAMMAS:
                for s in SEEDS:
                    if w.is_done(network=net, algorithm=name, gamma=g, seed=s):
                        continue
                    t0 = time.perf_counter()
                    p = fn(G, seed=s, resolution=g)
                    rt = time.perf_counter() - t0
                    mem = M.membership(p)
                    row = {"network": net, "algorithm": name, "gamma": g, "seed": s, "runtime_s": rt,
                           "labels": " ".join(str(mem[v]) for v in nodes),   # for stability later
                           **evaluate(G, p, agents, n_perm=0)}
                    w.write(row)
                log(f"C {net} {name} gamma={g} done")


# ---------------------------------------------------------------- part D ---
NULL_ALGOS = ["louvain", "leiden", "label_propagation", "label_prop_semisync",
              "infomap", "walktrap", "leading_eigenvector"]   # CNM left out: ~3 min per run


def rewire(G, seed, weighted):
    """Degree-preserving rewiring (igraph, 10*m swaps, simple graph kept). For the weighted
    version, the original edge weights are then shuffled onto the rewired edges (keeps the
    degree sequence and the weight distribution, not node strengths)."""
    import igraph as ig
    import random
    random.seed(seed)
    g, nodes = A._to_igraph(G)
    g.rewire(n=10 * g.ecount(), mode="simple")
    H = nx.Graph()
    H.add_nodes_from(nodes)
    ws = np.array([d["weight"] for _, _, d in G.edges(data=True)])
    if weighted:
        ws = np.random.default_rng(seed).permutation(ws)
    for (u, v), wt in zip(g.get_edgelist(), ws):
        H.add_edge(nodes[u], nodes[v], weight=float(wt))
    return H


def part_d(nets, agents, out_dir, n_null=20):
    w = Writer(os.path.join(out_dir, "runs_null.csv"), ["network", "algorithm", "null_seed"])
    for net, G in nets.items():
        for r in range(n_null):
            H = None
            for name in NULL_ALGOS:
                if not weight_ok(name, net) or w.is_done(network=net, algorithm=name, null_seed=r):
                    continue
                if net == "weighted" and name == "leading_eigenvector" and r >= 7:
                    # ARPACK failed on 6 of the first 7 weighted null graphs (20 starts each,
                    # up to 11 min per graph); not attempted on the rest
                    w.write({"network": net, "algorithm": name, "null_seed": r,
                             "failed": "skipped: ARPACK failed on 6 of first 7 weighted null graphs"})
                    continue
                if H is None:
                    H = rewire(G, seed=1000 + r, weighted=(net == "weighted"))
                fn = A.ALGORITHMS[name][0]
                t0 = time.perf_counter()
                A.LE_MAX_TRIES = 20      # on null graphs, give up after 20 failed ARPACK starts
                try:
                    p = fn(H, seed=r)
                except RuntimeError as ex:
                    w.write({"network": net, "algorithm": name, "null_seed": r,
                             "runtime_s": time.perf_counter() - t0, "failed": str(ex)})
                    continue
                finally:
                    A.LE_MAX_TRIES = 500
                rt = time.perf_counter() - t0
                ir = M.internal(H, p)
                w.write({"network": net, "algorithm": name, "null_seed": r, "runtime_s": rt,
                         "n_communities": ir["n_communities"], "modularity": ir["modularity"],
                         "mean_conductance": ir["mean_conductance"], "largest_share": ir["largest_share"],
                         "failed": ""})
        log(f"D {net} done")


# ---------------------------------------------------------------- part E ---
def consensus(G, base_fn, n_p=10, tau=0.5, seed=0, max_iter=20):
    """Lancichinetti & Fortunato (2012) consensus clustering, sparse version: edge weights
    become the fraction of n_p runs that put both ends together; weights below tau are
    dropped; repeat on the consensus graph until every kept weight is 1 (all runs agree).
    Isolated nodes after thresholding become their own communities."""
    H = G.copy()
    for it in range(max_iter):
        runs = [M.membership(base_fn(H, seed=seed * 1000 + it * n_p + j)) for j in range(n_p)]
        C = nx.Graph()
        C.add_nodes_from(G.nodes())
        allone = True
        for u, v in H.edges():
            f = sum(m[u] == m[v] for m in runs) / n_p
            if f >= tau:
                C.add_edge(u, v, weight=f)
                if f < 1:
                    allone = False
        H = C
        if allone:
            break
    return [set(c) for c in nx.connected_components(H)], it + 1


def part_e(nets, agents, out_dir, reps=5):
    w = Writer(os.path.join(out_dir, "runs_consensus.csv"), ["network", "algorithm", "seed"])
    for net, G in nets.items():
        nodes = sorted(G.nodes())
        for name in ["louvain", "leiden"]:
            fn = A.ALGORITHMS[name][0]
            for s in range(reps):
                if w.is_done(network=net, algorithm=f"consensus_{name}", seed=s):
                    continue
                t0 = time.perf_counter()
                p, iters = consensus(G, fn, seed=s)
                rt = time.perf_counter() - t0
                save_labels(out_dir, "consensus", net, f"consensus_{name}", s, nodes, p)
                w.write({"network": net, "algorithm": f"consensus_{name}", "seed": s, "iterations": iters,
                         "runtime_s": rt, **evaluate(G, p, agents)})
            log(f"E {net} {name} done")
