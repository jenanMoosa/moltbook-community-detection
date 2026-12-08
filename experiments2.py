"""
Further experiments (robustness, fixed-k checks, LFR benchmark). Each part appends rows to its own CSV and
skips finished rows on a re-run, like pipeline.py.

  F  hub removal: drop the top 1% of agents by degree, rerun all k-free methods
     -> runs_hubremoval.csv
  G  edge resampling: keep 90/80/70% of edges (10 draws each), rerun k-free methods,
     compare with the full-network partitions        -> runs_edgesample.csv
  H  fixed-k loose ends: (i) 10 seeds at each method's Q-maximising k, partitions kept,
     for stability; (ii) k grid extended to 300 for spectral and Walktrap
     -> runs_fixedk_best.csv, runs_fixedk_ext.csv
  L  LFR synthetic benchmark calibrated to MoltGraph   -> runs_lfr.csv
"""
import glob
import itertools
import os
import time

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import normalized_mutual_info_score as nmi

import algorithms as A
import metrics as M
import pipeline as P

FAST_KFREE = ["louvain", "leiden", "label_propagation", "label_prop_semisync",
              "infomap", "walktrap", "leading_eigenvector"]          # CNM left out where costly
SEEDS = list(range(10))


def labels(parts, nodes):
    m = M.membership(parts)
    return np.array([m[v] for v in nodes])


def full_partitions(out_dir, net, name):
    """Label vectors of the 10 (or 1) full-network runs of part A, in sorted-node order."""
    tag = name.replace(" ", "_").replace("(", "").replace(")", "")
    return [np.load(f) for f in sorted(glob.glob(f"{out_dir}/partitions/kfree/{net}__{tag}__s*.npy"))]


# ------------------------------------------------------------- F: hubs ---
def part_f(nets, agents, out_dir, frac=0.01):
    w = P.Writer(os.path.join(out_dir, "runs_hubremoval.csv"), ["network", "algorithm", "seed"])
    for net, G in nets.items():
        deg = dict(G.degree())
        n_rm = int(round(frac * G.number_of_nodes()))
        hubs = sorted(deg, key=deg.get, reverse=True)[:n_rm]
        H = G.copy()
        H.remove_nodes_from(hubs)
        lost_edges = G.number_of_edges() - H.number_of_edges()
        H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
        for name in ["greedy_modularity (CNM)"] + FAST_KFREE:
            if not P.weight_ok(name, net):
                continue
            fn, stochastic, family = A.ALGORITHMS[name]
            for s in (SEEDS if stochastic else [0]):
                if w.is_done(network=net, algorithm=name, seed=s):
                    continue
                t0 = time.perf_counter()
                p = fn(H, seed=s)
                rt = time.perf_counter() - t0
                w.write({"network": net, "algorithm": name, "seed": s, "hubs_removed": n_rm,
                         "edges_lost": lost_edges, "gcc_nodes": H.number_of_nodes(),
                         "gcc_edges": H.number_of_edges(), "runtime_s": rt,
                         **P.evaluate(H, p, agents, n_perm=100)})
            P.log(f"F {net} {name} done")


# ------------------------------------------------- G: edge resampling ---
def part_g(nets, agents, out_dir, keeps=(0.9, 0.8, 0.7), draws=10):
    """For each draw, keep a random share of edges, take the giant component, run each
    method once (seed = draw), and compare with the method's full-network partitions on
    the agents present in both: mean NMI to the 10 full-network seeds (to_full), next to
    the method's own seed-to-seed NMI on the full network (from part A), so that the change
    caused by the missing edges can be read against the method's own run-to-run noise."""
    w = P.Writer(os.path.join(out_dir, "runs_edgesample.csv"), ["network", "algorithm", "keep", "draw"])
    for net, G in nets.items():
        nodes_full = sorted(G.nodes())
        pos = {v: i for i, v in enumerate(nodes_full)}
        edges = list(G.edges(data="weight"))
        for keep in keeps:
            for d in range(draws):
                rng = np.random.default_rng(10_000 + int(keep * 100) * 100 + d)
                idx = rng.choice(len(edges), size=int(round(keep * len(edges))), replace=False)
                H = nx.Graph()
                H.add_weighted_edges_from(edges[i] for i in idx)
                H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
                hn = sorted(H.nodes())
                ix = np.array([pos[v] for v in hn])
                for name in FAST_KFREE:
                    if not P.weight_ok(name, net) or w.is_done(network=net, algorithm=name, keep=keep, draw=d):
                        continue
                    fn = A.ALGORITHMS[name][0]
                    t0 = time.perf_counter()
                    A.LE_MAX_TRIES = 20          # as for the null graphs: give up after 20 starts
                    try:
                        p = fn(H, seed=d)
                    except RuntimeError as ex:
                        w.write({"network": net, "algorithm": name, "keep": keep, "draw": d,
                                 "runtime_s": time.perf_counter() - t0, "failed": str(ex)})
                        continue
                    finally:
                        A.LE_MAX_TRIES = 500
                    rt = time.perf_counter() - t0
                    lab = labels(p, hn)
                    full = full_partitions(out_dir, net, name)
                    to_full = [nmi(lab, f[ix]) for f in full]
                    ir = M.internal(H, p)
                    w.write({"network": net, "algorithm": name, "keep": keep, "draw": d,
                             "gcc_nodes": H.number_of_nodes(), "gcc_edges": H.number_of_edges(),
                             "runtime_s": rt, "nmi_to_full_mean": float(np.mean(to_full)),
                             "nmi_to_full_max": float(np.max(to_full)),
                             "n_communities": ir["n_communities"], "modularity": ir["modularity"],
                             "largest_share": ir["largest_share"]})
            P.log(f"G {net} keep={keep} done")


# ------------------------------------------------- H: fixed-k loose ends ---
def part_h(nets, agents, out_dir, k_ext=(120, 140, 160, 180, 200, 250, 300)):
    summ = pd.read_csv(os.path.join(out_dir, "summary_fixedk.csv"))
    best = summ.loc[summ.groupby(["network", "algorithm"]).Q.idxmax()]
    wb = P.Writer(os.path.join(out_dir, "runs_fixedk_best.csv"), ["network", "algorithm", "k", "seed"])
    we = P.Writer(os.path.join(out_dir, "runs_fixedk_ext.csv"), ["network", "algorithm", "k", "seed"])
    for net, G in nets.items():
        nodes = sorted(G.nodes())
        kmax = max(k_ext)
        en, maps = A.spectral_embedding(G, kmax=kmax)
        wn, dendro = A.walktrap_dendrogram(G)
        # (i) stability at the best k
        for alg in ["fluid", "spectral_kmeans"]:
            b = best[(best.network == net) & (best.algorithm == alg)]
            if b.empty:
                continue
            k = int(b.k.iloc[0])
            for s in SEEDS:
                if wb.is_done(network=net, algorithm=alg, k=k, seed=s):
                    continue
                p = A.fluid(G, seed=s, k=k) if alg == "fluid" else A.spectral_from_embedding(en, maps, k, "kmeans", seed=s)
                P.save_labels(out_dir, "fixedk_best", net, f"{alg}_k{k}", s, nodes, p)
                wb.write({"network": net, "algorithm": alg, "k": k, "seed": s,
                          **P.evaluate(G, p, agents, n_perm=100)})
        P.log(f"H {net} best-k seeds done")
        # (ii) larger k
        for k in k_ext:
            jobs = [("spectral_qr", 0), ("walktrap_cut", 0)] + [("spectral_kmeans", s) for s in SEEDS]
            for alg, s in jobs:
                if we.is_done(network=net, algorithm=alg, k=k, seed=s):
                    continue
                if alg == "spectral_qr":
                    p = A.spectral_from_embedding(en, maps, k, "cluster_qr")
                elif alg == "walktrap_cut":
                    p = A.walktrap_cut(wn, dendro, k)
                else:
                    p = A.spectral_from_embedding(en, maps, k, "kmeans", seed=s)
                we.write({"network": net, "algorithm": alg, "k": k, "seed": s, "k_achieved": len(p),
                          **P.evaluate(G, p, agents, n_perm=0)})
        P.log(f"H {net} k extension done")


# ------------------------------------------------------------- L: LFR ---
LFR_PARAMS = dict(n=5000, tau1=2.0, tau2=1.3, min_degree=2, max_degree=750,
                  min_community=10, max_community=1500)
LFR_MUS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8]
LFR_GRAPHS = 5
LFR_SEEDS = [0, 1, 2]     # algorithm seeds per graph, stochastic methods


def part_l(out_dir):
    """LFR graphs (Lancichinetti et al. 2008) calibrated to MoltGraph's baseline network:
    degree exponent 2.0 (MLE above degree 10), community-size exponent 1.3 (MLE on Leiden
    community sizes), minimum degree 2 (mean degree 13-14 vs 12.7), largest hub 15% of n,
    largest planted community at most 30% of n. Graph seed g gives the same degree and
    community sequences at every mu, so only the mixing changes along the mu axis.
    Every method is scored against the planted partition (NMI, ARI); fixed-k methods are
    given the true number of communities."""
    from networkx.generators.community import LFR_benchmark_graph
    w = P.Writer(os.path.join(out_dir, "runs_lfr.csv"), ["mu", "graph", "algorithm", "seed"])
    for mu in LFR_MUS:
        for gi in range(LFR_GRAPHS):
            G = LFR_benchmark_graph(mu=mu, seed=100 + gi, max_iters=1000, **LFR_PARAMS)
            G.remove_edges_from(nx.selfloop_edges(G))
            for u, v in G.edges():
                G[u][v]["weight"] = 1.0
            nodes = sorted(G.nodes())
            truth_sets = {frozenset(G.nodes[v]["community"]) for v in G}
            truth = labels([set(c) for c in truth_sets], nodes)
            k_true = len(truth_sets)
            q_true = nx.community.modularity(G, truth_sets)
            mu_real = M.internal(G, [set(c) for c in truth_sets])["mixing_mu"]
            graph_info = {"mu": mu, "graph": gi, "k_true": k_true, "q_planted": q_true,
                          "mu_realised": mu_real, "edges": G.number_of_edges()}
            runs = []
            for name in ["greedy_modularity (CNM)"] + FAST_KFREE:
                fn, stochastic, _ = A.ALGORITHMS[name]
                for s in (LFR_SEEDS if stochastic else [0]):
                    runs.append((name, s, (lambda fn=fn, s=s: fn(G, seed=s))))
            for s in LFR_SEEDS:
                runs.append(("fluid_true_k", s, (lambda s=s: A.fluid(G, seed=s, k=k_true))))
            emb = {}
            def spec(assign, s):
                if "e" not in emb:
                    emb["e"] = A.spectral_embedding(G, kmax=k_true)
                return A.spectral_from_embedding(*emb["e"], k_true, assign, seed=s)
            runs.append(("spectral_qr_true_k", 0, (lambda: spec("cluster_qr", 0))))
            for s in LFR_SEEDS:
                runs.append(("spectral_kmeans_true_k", s, (lambda s=s: spec("kmeans", s))))
            tree = {}
            def wcut():
                if "t" not in tree:
                    tree["t"] = A.walktrap_dendrogram(G)
                return A.walktrap_cut(*tree["t"], k_true)
            runs.append(("walktrap_cut_true_k", 0, wcut))
            for name, s, call in runs:
                if w.is_done(mu=mu, graph=gi, algorithm=name, seed=s):
                    continue
                t0 = time.perf_counter()
                try:
                    p = call()
                    err = ""
                except Exception as ex:          # e.g. ARPACK on leading eigenvector
                    p, err = None, f"{type(ex).__name__}: {str(ex)[:100]}"
                rt = time.perf_counter() - t0
                row = {**graph_info, "algorithm": name, "seed": s, "runtime_s": rt, "failed": err}
                if p is not None:
                    lab = labels(p, nodes)
                    ir = M.internal(G, p)
                    row.update({"nmi": nmi(truth, lab), "ari": ari(truth, lab),
                                "n_communities": ir["n_communities"],
                                "n_comms_ge10": int(sum(len(c) >= 10 for c in p)),
                                "modularity": ir["modularity"], "largest_share": ir["largest_share"]})
                w.write(row)
        P.log(f"L mu={mu} done")
