"""
Community-detection algorithm registry.

Every algorithm has the signature  f(G, seed, k) -> list[set]
  G    undirected weighted networkx graph (connected; use the giant component)
  seed random seed (ignored by deterministic methods)
  k    target number of communities, used only by methods that need it
       (spectral, fluid); the runner passes Louvain's count.

Pure networkx/scikit-learn methods always work. Leiden, Infomap, Walktrap and
leading-eigenvector need python-igraph (+ leidenalg for Leiden):
    pip install python-igraph leidenalg
They are skipped automatically if those packages are missing.
"""

import networkx as nx
import numpy as np
from networkx.algorithms import community as nxc

try:
    import igraph as ig
    HAS_IGRAPH = True
except ImportError:
    HAS_IGRAPH = False

try:
    import leidenalg
    HAS_LEIDEN = True
except ImportError:
    HAS_LEIDEN = False


# --------------------------------------------------------------- networkx ---

def greedy_modularity(G, seed=0, k=None):
    """Clauset-Newman-Moore greedy agglomeration (deterministic)."""
    return [set(c) for c in nxc.greedy_modularity_communities(G, weight="weight")]


def louvain(G, seed=0, k=None, resolution=1.0):
    return [set(c) for c in nxc.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)]


def label_propagation(G, seed=0, k=None):
    """Asynchronous LPA (Raghavan et al. 2007), weighted, seeded."""
    return [set(c) for c in nxc.asyn_lpa_communities(G, weight="weight", seed=seed)]


def label_propagation_semisync(G, seed=0, k=None):
    """Semi-synchronous LPA (Cordasco & Gargano 2010); deterministic, unweighted."""
    return [set(c) for c in nxc.label_propagation_communities(G)]


def girvan_newman(G, seed=0, k=None, max_nodes=600, patience=15, time_budget=300):
    """Edge-betweenness divisive method. O(m^2 n): only for small, sparse graphs/samples.
    Walks the dendrogram and keeps the level with the highest modularity,
    stopping after `patience` levels without improvement or after `time_budget`
    seconds (the result is then the best level reached so far)."""
    import time
    if G.number_of_nodes() > max_nodes:
        raise RuntimeError(f"skipped: {G.number_of_nodes()} nodes > max_nodes={max_nodes}")
    if G.number_of_edges() > 8 * max_nodes:
        raise RuntimeError(f"skipped: {G.number_of_edges()} edges is too dense for edge betweenness; "
                           "sample sparser (e.g. --min-weight 3) or use a random-walk sample")
    t0 = time.perf_counter()

    def most_central_edge(H):
        bc = nx.edge_betweenness_centrality(H, weight="weight")
        return max(bc, key=bc.get)

    best, best_q, since = [set(G.nodes())], -1.0, 0
    for part in nxc.girvan_newman(G, most_valuable_edge=most_central_edge):
        q = nxc.modularity(G, part, weight="weight")
        if q > best_q:
            best, best_q, since = [set(c) for c in part], q, 0
        else:
            since += 1
            if since >= patience:
                break
        if time.perf_counter() - t0 > time_budget:
            break
    return best


def fluid(G, seed=0, k=None):
    """Asynchronous fluid communities (Pares et al. 2017). Needs k; unweighted."""
    k = max(2, min(k or 10, G.number_of_nodes()))
    return [set(c) for c in nxc.asyn_fluidc(G, k, seed=seed)]


def spectral(G, seed=0, k=None):
    """Normalised spectral clustering on the weighted adjacency. Needs k."""
    from sklearn.cluster import SpectralClustering
    nodes = list(G.nodes())
    import scipy.sparse as sp
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", format="csr"))
    A.indices = A.indices.astype(np.int32)   # sklearn needs 32-bit indices
    A.indptr = A.indptr.astype(np.int32)
    k = max(2, min(k or 10, len(nodes) - 1))
    lab = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed,
                             assign_labels="cluster_qr").fit_predict(A)
    parts = {}
    for n, l in zip(nodes, lab):
        parts.setdefault(l, set()).add(n)
    return list(parts.values())


# ----------------------------------------------------------------- igraph ---

def _to_igraph(G):
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), edges=[(idx[u], idx[v]) for u, v in G.edges()])
    g.es["weight"] = [d.get("weight", 1.0) for _, _, d in G.edges(data=True)]
    return g, nodes


def _from_membership(nodes, membership):
    parts = {}
    for n, m in zip(nodes, membership):
        parts.setdefault(m, set()).add(n)
    return list(parts.values())


def leiden(G, seed=0, k=None, resolution=1.0):
    """Leiden (Traag et al. 2019) on RB-configuration modularity; resolution=1 is standard
    modularity. n_iterations=-1 iterates until the partition no longer changes."""
    g, nodes = _to_igraph(G)
    p = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, weights="weight",
                                 resolution_parameter=resolution, n_iterations=-1, seed=seed)
    return _from_membership(nodes, p.membership)


def infomap(G, seed=0, k=None):
    import random
    random.seed(seed)
    g, nodes = _to_igraph(G)
    return _from_membership(nodes, g.community_infomap(edge_weights="weight", trials=10).membership)


def walktrap(G, seed=0, k=None):
    g, nodes = _to_igraph(G)
    return _from_membership(nodes, g.community_walktrap(weights="weight", steps=4).as_clustering().membership)


def _arpack():
    """ARPACK settings for leading eigenvector: the library default failed to converge on
    the strong-ties network ('No eigenvalues to sufficient accuracy') from some random starts.
    Raising maxiter did not help and made each failure slow (up to ~8 min), so the default
    maxiter (3000) is kept and a failed start is simply retried from a new seeded start."""
    o = ig.ARPACKOptions()
    o.maxiter = 3000
    return o


LE_MAX_TRIES = 500   # the null-model runs lower this (see pipeline.part_d)


def _le_with_retry(g, seed, clusters=None, max_tries=None):
    max_tries = max_tries or LE_MAX_TRIES
    """igraph's ARPACK uses a random start vector (Python's random module). On the strong-ties
    network some starts fail with 'No eigenvalues to sufficient accuracy' and successful starts
    give slightly different partitions, so the method is seeded and treated as stochastic.
    Failed starts are retried with derived seeds; the number of tries is recorded."""
    import random
    for t in range(max_tries):
        random.seed(seed * 100003 + t)
        try:
            c = g.community_leading_eigenvector(clusters=clusters, weights="weight",
                                                arpack_options=_arpack())
            LE_TRIES.append(t + 1)
            return c.membership
        except ig.InternalError:
            continue
    raise RuntimeError(f"leading eigenvector: ARPACK failed {max_tries} times")


LE_TRIES = []   # tries needed per call, for the methods section


def leading_eigenvector(G, seed=0, k=None):
    g, nodes = _to_igraph(G)
    return _from_membership(nodes, _le_with_retry(g, seed))


# ------------------------------------------------------- fixed-k variants ---
# For the fixed-k comparison group. Expensive parts (embedding, dendrogram) are
# computed once per network and reused for every k.

def spectral_embedding(G, kmax=100, seed=0):
    """Normalised-Laplacian spectral embedding (as in sklearn SpectralClustering), kmax
    components, computed once. Returns (nodes, maps); maps[:, :k] is the k-dim embedding."""
    import scipy.sparse as sp
    from sklearn.manifold import spectral_embedding as _se
    nodes = list(G.nodes())
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", format="csr"))
    A.indices = A.indices.astype(np.int32)
    A.indptr = A.indptr.astype(np.int32)
    maps = _se(A, n_components=kmax, eigen_solver="arpack", random_state=seed, drop_first=False)
    return nodes, maps


def spectral_from_embedding(nodes, maps, k, assign="cluster_qr", seed=0):
    """Label assignment on the first k eigenvectors: 'cluster_qr' (deterministic, Damle et al.)
    or 'kmeans' (seeded, 10 inits) as in sklearn."""
    X = maps[:, :k]
    if assign == "cluster_qr":
        from sklearn.cluster._spectral import cluster_qr
        lab = cluster_qr(X)
    else:
        from sklearn.cluster import KMeans
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    return _from_membership(nodes, lab)


def walktrap_dendrogram(G, steps=4):
    g, nodes = _to_igraph(G)
    return nodes, g.community_walktrap(weights="weight", steps=steps)


def walktrap_cut(nodes, dendro, k):
    """Cut the Walktrap merge tree at exactly k communities."""
    return _from_membership(nodes, dendro.as_clustering(n=k).membership)


def leading_eigenvector_k(G, seed=0, k=None):
    """Leading eigenvector with at most k communities (igraph 'clusters' is an upper bound)."""
    g, nodes = _to_igraph(G)
    return _from_membership(nodes, _le_with_retry(g, seed, clusters=k))


# --------------------------------------------------------------- registry ---
# name: (function, stochastic?, family)
ALGORITHMS = {
    "greedy_modularity (CNM)": (greedy_modularity, False, "modularity"),
    "louvain":                 (louvain, True, "modularity"),
    "label_propagation":       (label_propagation, True, "propagation"),
    "label_prop_semisync":     (label_propagation_semisync, False, "propagation"),
    "girvan_newman":           (girvan_newman, False, "divisive"),
    "fluid":                   (fluid, True, "propagation"),
    "spectral":                (spectral, True, "spectral"),
}
if HAS_IGRAPH and HAS_LEIDEN:
    ALGORITHMS["leiden"] = (leiden, True, "modularity")
if HAS_IGRAPH:
    ALGORITHMS["infomap"] = (infomap, True, "flow")
    ALGORITHMS["walktrap"] = (walktrap, False, "random-walk")
    ALGORITHMS["leading_eigenvector"] = (leading_eigenvector, True, "spectral")  # ARPACK start is random


# Grouping flags used to build fair comparison groups.
# USES_WEIGHTS: the method reads the edge weight. NEEDS_K: the method needs k as input.
# CAN_TAKE_K: k-free methods that can also be run at a given k (fixed-k group).
USES_WEIGHTS = {"greedy_modularity (CNM)", "louvain", "leiden", "label_propagation",
                "girvan_newman", "spectral", "infomap", "walktrap", "leading_eigenvector"}
NEEDS_K = {"fluid", "spectral"}
CAN_TAKE_K = {"walktrap", "leading_eigenvector"}


def available():
    missing = []
    if not HAS_IGRAPH:
        missing += ["infomap", "walktrap", "leading_eigenvector"]
    if not (HAS_IGRAPH and HAS_LEIDEN):
        missing += ["leiden"]
    return list(ALGORITHMS), missing
