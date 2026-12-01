"""
Mapping of the multitype SIR process to weighted shortest paths.

In a realization, node i has a recovery time tau_i ~ Exp(gamma_i) and link
i -> j a transmission delay rho_ij ~ Exp(beta_i), drawn by the inverse Smirnov
transform (Eq. 1; Poissonian form Eq. 2). The link transmits, with weight
rho_ij, only if rho_ij <= tau_i. The infection time of a node is the length of
the shortest path from the seed over the transmitting links. Expectations are
averages over an ensemble of realizations (Eq. 3).

beta and gamma are scalars or vectors with one value per node. With one beta
and one gamma for all nodes the model is that of Tolic, Kleineberg and
Antulov-Fantulin, Sci. Rep. 8, 6562 (2018); equation numbers refer to that paper.

On a temporal network, link i -> j is created at time c_ij and transmits only
if c_ij <= t_i, where t_i is the infection time of node i. The infection times
are then the lengths of time-respecting shortest paths.

Links are directed; an undirected link is the pair i -> j and j -> i. Links
that do not transmit have infinite weight and are not stored.
"""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

__all__ = ["multitype_mapping", "sample_realization", "link_weights",
           "propagation_times", "propagation_times_temporal", "link_list",
           "ensemble", "DynamicSSSP"]


def link_list(A):
    """Links as index arrays: link k runs from node I[k] to node J[k]."""
    adjacency = sp.csr_matrix(A)
    if adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"Adjacency matrix must be square (got {adjacency.shape}).")
    links = adjacency.tocoo()
    return links.row.astype(np.intp), links.col.astype(np.intp), adjacency.shape[0]


def _is_symmetric(A) -> bool:
    adjacency = sp.csr_matrix(A)
    return (adjacency != adjacency.T).nnz == 0


def _rate_per_node(rate, n_nodes, name):
    """Rate as a vector with one value per node; a scalar applies to all nodes."""
    rate = np.asarray(rate, dtype=float)
    if rate.ndim == 0:
        return np.full(n_nodes, float(rate))
    if rate.shape != (n_nodes,):
        raise ValueError(f"{name} must be a scalar or a vector with one value per node "
                         f"({n_nodes} nodes; got shape {rate.shape}).")
    return rate


def _draw_exact(I, J, n_nodes, beta, gamma, rng):
    """
    Eq. 2, exact mapping: one recovery time per node and one transmission delay
    per link, at the rate beta[i] of the transmitting node i. The links out of a
    node share its recovery time, which correlates their weights.

    numpy's `exponential(scale=1/beta)` has mean 1/beta, as MATLAB's `exprnd`.
    """
    rho = rng.exponential(scale=1.0 / beta[I])
    if not gamma.any():
        return rho                                   # SI limit: no recovery
    tau_node = np.full(n_nodes, np.inf)              # no recovery where gamma = 0
    recovers = gamma > 0
    tau_node[recovers] = rng.exponential(scale=1.0 / gamma[recovers])
    return np.where(rho <= tau_node[I], rho, np.inf)


def _draw_meanfield(I, J, n_nodes, beta, gamma, rng, symmetric):
    """
    Eq. 2, mean-field mapping for a single type: the transmission delay and the
    recovery time are drawn independently for each link. Valid when
    beta >> gamma. On a symmetric network the two directions of an undirected
    link share one weight, so the ensemble is undirected, as in the paper.
    """
    if not symmetric:
        rho = rng.exponential(scale=1.0 / beta, size=I.size)
        if gamma == 0:
            return rho
        tau = rng.exponential(scale=1.0 / gamma, size=I.size)
        return np.where(rho <= tau, rho, np.inf)

    upper = I < J
    n_pairs = int(upper.sum())
    rho_pair = rng.exponential(scale=1.0 / beta, size=n_pairs)
    if gamma == 0:
        weight_pair = rho_pair
    else:
        tau_pair = rng.exponential(scale=1.0 / gamma, size=n_pairs)
        weight_pair = np.where(rho_pair <= tau_pair, rho_pair, np.inf)

    # One key per undirected link, so that both directions receive the same weight.
    key = np.minimum(I, J).astype(np.int64) * n_nodes + np.maximum(I, J)
    pair_key = key[upper]
    order = np.argsort(pair_key, kind="stable")
    return weight_pair[order][np.searchsorted(pair_key[order], key)]


def _draw_meanfield_multitype(I, beta, gamma, rng):
    """
    Mean-field mapping with node-specific rates: the transmission delay and the
    recovery time are drawn independently for each link, at the rates of its
    transmitting node. Valid when beta[i] >> gamma[i]. The two directions of an
    undirected link have different rates, so the ensemble is directed.
    """
    rho = rng.exponential(scale=1.0 / beta[I])
    tau = np.full(I.size, np.inf)                    # no recovery where gamma = 0
    recovers = gamma[I] > 0
    tau[recovers] = rng.exponential(scale=1.0 / gamma[I][recovers])
    return np.where(rho <= tau, rho, np.inf)


def _draw(A, I, J, n_nodes, beta, gamma, rng, mapping):
    """Weights of the links I -> J in one realization (see link_weights)."""
    rng = np.random.default_rng() if rng is None else rng

    beta = _rate_per_node(beta, n_nodes, "beta")
    gamma = _rate_per_node(gamma, n_nodes, "gamma")
    if np.any(beta <= 0):
        raise ValueError(f"beta must be positive (got {beta.min()}).")
    if np.any(gamma < 0):
        raise ValueError(f"gamma must be non-negative (got {gamma.min()}).")

    if mapping == "exact":
        return _draw_exact(I, J, n_nodes, beta, gamma, rng)
    if mapping == "meanfield":
        if np.ptp(beta) == 0 and np.ptp(gamma) == 0:     # single type
            return _draw_meanfield(I, J, n_nodes, beta[0], gamma[0], rng, _is_symmetric(A))
        return _draw_meanfield_multitype(I, beta, gamma, rng)
    raise ValueError(f"mapping must be 'exact' or 'meanfield' (got {mapping!r}).")


def link_weights(A, beta, gamma, rng=None, mapping="exact"):
    """
    Weight of every link in one realization (Eq. 1; Poissonian form Eq. 2), in
    the order of link_list(A): the transmission delay, or inf if the link does
    not transmit.

    beta and gamma are scalars or vectors with one value per node. For K types
    with rates beta_type and gamma_type, and node types k, use beta_type[k] and
    gamma_type[k].
    """
    I, J, n_nodes = link_list(A)
    return _draw(A, I, J, n_nodes, beta, gamma, rng, mapping)


def sample_realization(A, beta, gamma, rng=None, mapping="exact"):
    """
    One weighted network G_k of the ensemble (Eq. 1; Poissonian form Eq. 2).

    Returns a sparse matrix with the weights of the transmitting links. The
    other links are not stored.
    """
    I, J, n_nodes = link_list(A)
    weights = _draw(A, I, J, n_nodes, beta, gamma, rng, mapping)

    transmits = np.isfinite(weights)
    return sp.csr_matrix((weights[transmits], (I[transmits], J[transmits])),
                         shape=(n_nodes, n_nodes))


def propagation_times(W, source):
    """Infection times from the seed `source`; inf for nodes that are not infected."""
    return dijkstra(csgraph=W, directed=True, indices=source)


def propagation_times_temporal(A, weights, creation_time, source):
    """
    Infection times from the seed `source` on a temporal network; inf for nodes
    that are not infected.

    Link i -> j is created at time c_ij and transmits only if c_ij <= t_i, so that

        t_j = min_i [ t_i + rho_ij ]  over the links with c_ij <= t_i,   t_seed = 0.

    The infection times are the lengths of the time-respecting shortest paths
    from the seed. Dijkstra's algorithm solves these equations in one pass,
    because t_i is final when the links out of node i are examined.

    `weights` (rho_ij, from link_weights) and `creation_time` (c_ij) have one
    value per link, in the order of link_list(A). The seed is infected at
    time zero.
    """
    adjacency = sp.csr_matrix(A)
    n_nodes = adjacency.shape[0]
    first_link, head = adjacency.indptr, adjacency.indices
    weights = np.asarray(weights, dtype=float)
    creation_time = np.asarray(creation_time, dtype=float)
    if weights.shape != head.shape or creation_time.shape != head.shape:
        raise ValueError(f"weights and creation_time must have one value per link "
                         f"({head.size} links).")

    infection_time = np.full(n_nodes, np.inf)
    settled = np.zeros(n_nodes, dtype=bool)
    infection_time[source] = 0.0
    queue = [(0.0, int(source))]
    while queue:
        time, node = heappop(queue)
        if settled[node]:
            continue
        settled[node] = True
        for link in range(first_link[node], first_link[node + 1]):
            if creation_time[link] > time:
                continue                              # link not yet created
            neighbour = head[link]
            arrival = time + weights[link]
            if arrival < infection_time[neighbour]:
                infection_time[neighbour] = arrival
                heappush(queue, (arrival, int(neighbour)))
    return infection_time


class DynamicSSSP:
    """
    Shortest paths from one seed, updated after changes of the link weights.
    """

    def __init__(self, A, source: int):
        adjacency = sp.csr_matrix(A)
        self.n_nodes = adjacency.shape[0]
        self.source = int(source)
        self.first_out_link = adjacency.indptr
        self.head = adjacency.indices
        self.tail = np.repeat(np.arange(self.n_nodes, dtype=np.intp),
                              np.diff(adjacency.indptr))

        # Incoming links of each node.
        order = np.argsort(self.head, kind="stable")
        self.in_link = order.astype(np.intp)
        counts = np.bincount(self.head, minlength=self.n_nodes)
        self.first_in_link = np.concatenate(([0], np.cumsum(counts))).astype(np.intp)

        self.distance = np.full(self.n_nodes, np.inf)
        self.parent_link = np.full(self.n_nodes, -1, dtype=np.intp)

    def full(self, weights: np.ndarray) -> np.ndarray:
        """Distances and shortest-path tree for the given link weights."""
        distance = np.full(self.n_nodes, np.inf)
        parent_link = np.full(self.n_nodes, -1, dtype=np.intp)
        settled = np.zeros(self.n_nodes, dtype=bool)
        distance[self.source] = 0.0
        queue = [(0.0, self.source)]
        while queue:
            length, node = heappop(queue)
            if settled[node]:
                continue
            settled[node] = True
            for link in range(self.first_out_link[node], self.first_out_link[node + 1]):
                if not np.isfinite(weights[link]):
                    continue
                neighbour = self.head[link]
                new_length = length + weights[link]
                if new_length < distance[neighbour]:
                    distance[neighbour] = new_length
                    parent_link[neighbour] = link
                    heappush(queue, (new_length, int(neighbour)))
        self.distance, self.parent_link = distance, parent_link
        return distance

    def update(self, weights: np.ndarray, changed: np.ndarray) -> np.ndarray:
        """Distances after the weights of the links in `changed` have changed."""
        distance, parent_link = self.distance, self.parent_link
        changed = np.asarray(changed, dtype=np.intp)
        if changed.size == 0:
            return distance

        # Children of each node in the shortest-path tree.
        children = [[] for _ in range(self.n_nodes)]
        for node in range(self.n_nodes):
            link = parent_link[node]
            if link >= 0:
                children[self.tail[link]].append(node)

        # Reset the subtree below every changed link of the tree.
        reset = np.zeros(self.n_nodes, dtype=bool)
        stack = [self.head[link] for link in changed
                 if parent_link[self.head[link]] == link]
        while stack:
            node = stack.pop()
            if reset[node]:
                continue
            reset[node] = True
            distance[node] = np.inf
            parent_link[node] = -1
            stack.extend(children[node])

        # Start from the links that enter the reset subtrees, and from the changed
        # links that shorten a path outside them.
        queue: list[tuple[float, int]] = []
        for node in np.flatnonzero(reset):
            for entry in range(self.first_in_link[node], self.first_in_link[node + 1]):
                link = self.in_link[entry]
                tail = self.tail[link]
                if (reset[tail] or not np.isfinite(weights[link])
                        or not np.isfinite(distance[tail])):
                    continue
                new_length = distance[tail] + weights[link]
                if new_length < distance[node]:
                    distance[node] = new_length
                    parent_link[node] = link
                    heappush(queue, (new_length, int(node)))
        for link in changed:
            tail, head = self.tail[link], self.head[link]
            if (reset[tail] or not np.isfinite(weights[link])
                    or not np.isfinite(distance[tail])):
                continue
            new_length = distance[tail] + weights[link]
            if new_length < distance[head]:
                distance[head] = new_length
                parent_link[head] = link
                heappush(queue, (new_length, int(head)))

        settled = np.zeros(self.n_nodes, dtype=bool)
        while queue:
            length, node = heappop(queue)
            if settled[node] or length > distance[node]:
                continue
            settled[node] = True
            for link in range(self.first_out_link[node], self.first_out_link[node + 1]):
                if not np.isfinite(weights[link]):
                    continue
                neighbour = self.head[link]
                new_length = length + weights[link]
                if new_length < distance[neighbour]:
                    distance[neighbour] = new_length
                    parent_link[neighbour] = link
                    heappush(queue, (new_length, int(neighbour)))

        self.distance, self.parent_link = distance, parent_link
        return distance


def multitype_mapping(A, N=None, E=None, beta=None, gamma=None, source=None,
                      rng=None, mapping="exact", creation_time=None):
    """
    D = multitype_mapping(A, N, E, beta, gamma, source)

    INPUT   adjacency matrix A (unweighted), number of nodes N, number of links E,
            rates beta and gamma (scalars, or vectors with one value per node),
            index of the seed node
    OUTPUT  vector of the infection times of all nodes

    N and E are checked against A and may be None. Nodes are indexed from 0.
    For a temporal network, `creation_time` gives c_ij of every link, in the
    order of link_list(A).
    """
    if beta is None or gamma is None or source is None:
        raise ValueError("beta, gamma and source are required.")

    I, J, n_nodes = link_list(A)
    if N is not None and N != n_nodes:
        raise ValueError(f"N={N} does not match the {n_nodes} nodes in A.")
    if E is not None and E != I.size:
        raise ValueError(f"E={E} does not match the {I.size} links in A.")

    if creation_time is None:
        return propagation_times(sample_realization(A, beta, gamma, rng, mapping), source)
    return propagation_times_temporal(
        A, link_weights(A, beta, gamma, rng, mapping), creation_time, source
    )


def ensemble(A, beta, gamma, source, n_samples, rng=None, mapping="exact",
             creation_time=None):
    """
    Infection times in n_samples independent realizations, as an
    (n_samples, N) array. Averages over the rows estimate expectations (Eq. 3).
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1 (got {n_samples}).")
    rng = np.random.default_rng() if rng is None else rng
    n_nodes = sp.csr_matrix(A).shape[0]
    infection_times = np.empty((n_samples, n_nodes))
    for sample in range(n_samples):
        if creation_time is None:
            infection_times[sample] = propagation_times(
                sample_realization(A, beta, gamma, rng, mapping), source
            )
        else:
            infection_times[sample] = propagation_times_temporal(
                A, link_weights(A, beta, gamma, rng, mapping), creation_time, source
            )
    return infection_times
