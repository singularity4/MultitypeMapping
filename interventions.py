"""
Time-critical immunization strategies (Fig. 7).

An outbreak from a known seed is observed at time t0. A budget of m doses is
assigned at t0, and a dose protects its node only from t0 + Delta_t: a node
infected before t0 + Delta_t is not protected. Three strategies select the
nodes: random, hubs (in proportion to degree) and temporal (in proportion to
p_tilde, Eq. 10).

beta and gamma are scalars or vectors with one value per node, as in
multitype_mapping; p_tilde is then the probability in the multitype process.
"""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np
import scipy.sparse as sp

from multitype_mapping import ensemble, propagation_times, sample_realization

__all__ = [
    "immunization_probabilities",
    "susceptible_candidates",
    "strategy_random",
    "strategy_hubs",
    "strategy_temporal",
    "infection_times_with_delay",
    "outbreak_size",
    "outbreak_size_with_delay",
    "outbreak_curve",
    "compare_strategies",
]


# --------------------------------------------------------------------------
# Eq. 10
# --------------------------------------------------------------------------

def immunization_probabilities(A, beta, gamma, source, t0, Delta_t, n_samples,
                               rng=None, mapping="exact"):
    """
    Eq. 10: for each node, the estimated probability p_tilde that it is not
    infected before t0 + Delta_t. Nodes that are never infected are included.

    With Delta_t = 0 this is the probability of being susceptible at t0, which
    defines the candidates for immunization.
    """
    infection_times = ensemble(A, beta, gamma, source, n_samples, rng=rng, mapping=mapping)
    return (infection_times >= t0 + Delta_t).mean(axis=0)


def susceptible_candidates(p_susceptible_at_t0, source, threshold=0.5):
    """
    Candidates for immunization: the nodes that are susceptible at t0 in more
    than a fraction `threshold` of the realizations, without the seed.
    """
    candidates = np.flatnonzero(p_susceptible_at_t0 > threshold)
    return candidates[candidates != source]


# --------------------------------------------------------------------------
# The immunization strategies
# --------------------------------------------------------------------------

def _select(candidates, weights, m, rng, selection):
    """
    Select m of the candidates. 'proportional': sampled without replacement
    with probability proportional to the weights, as in the paper. 'top': the
    candidates with the m largest weights.
    """
    m = int(min(m, candidates.size))
    if m <= 0:
        return np.empty(0, dtype=np.intp)

    weights = np.asarray(weights, dtype=float)
    if selection == "top":
        return candidates[np.argsort(-weights, kind="stable")[:m]]
    if selection != "proportional":
        raise ValueError(f"selection must be 'proportional' or 'top' (got {selection!r}).")

    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        probability = np.full(candidates.size, 1.0 / candidates.size)
    else:
        probability = weights / total
    return rng.choice(candidates, size=m, replace=False, p=probability)


def strategy_random(A, beta, gamma, source, t0, m, n_samples,
                    rng=None, mapping="exact"):
    """
    immunized = strategy_random(A, beta, gamma, source, t0, m, n_samples)

    m nodes drawn uniformly from the nodes susceptible at t0.
    """
    rng = np.random.default_rng() if rng is None else rng
    p_susceptible = immunization_probabilities(A, beta, gamma, source, t0, 0.0,
                                               n_samples, rng, mapping)
    candidates = susceptible_candidates(p_susceptible, source)
    return _select(candidates, np.ones(candidates.size), m, rng, "proportional")


def strategy_hubs(A, source, m, rng=None, selection="proportional"):
    """
    immunized = strategy_hubs(A, source, m)

    m nodes selected in proportion to their degree (in-degree plus out-degree),
    among all nodes except the seed. The strategy uses the topology only. Hubs
    are infected early, so many of its doses go to nodes that are infected
    before t0 + Delta_t (Fig. 7).
    """
    rng = np.random.default_rng() if rng is None else rng
    adjacency = sp.csr_matrix(A)
    degree = (np.asarray(adjacency.sum(axis=1)).ravel()
              + np.asarray(adjacency.sum(axis=0)).ravel())
    nodes = np.arange(adjacency.shape[0])
    candidates = nodes[nodes != source]
    return _select(candidates, degree[candidates], m, rng, selection)


def strategy_temporal(A, beta, gamma, source, t0, Delta_t, m, n_samples,
                      rng=None, mapping="exact", selection="proportional"):
    """
    immunized = strategy_temporal(A, beta, gamma, source, t0, Delta_t, m, n_samples)

    m nodes selected in proportion to p_tilde (Eq. 10), among the nodes
    susceptible at t0.
    """
    rng = np.random.default_rng() if rng is None else rng
    p_susceptible = immunization_probabilities(A, beta, gamma, source, t0, 0.0,
                                               n_samples, rng, mapping)
    p_tilde = immunization_probabilities(A, beta, gamma, source, t0, Delta_t,
                                         n_samples, rng, mapping)
    candidates = susceptible_candidates(p_susceptible, source)
    return _select(candidates, p_tilde[candidates], m, rng, selection)


# --------------------------------------------------------------------------
# Outbreak with immunization
# --------------------------------------------------------------------------

def infection_times_with_delay(W, source, immunized, effective_from):
    """
    Infection times in one realization W when the immunized nodes are protected
    from the time `effective_from` (= t0 + Delta_t). An immunized node reached
    at or after that time is not infected and does not transmit.

    Dijkstra's algorithm gives the result in one pass, because the infection
    time of a node is final when the node is taken from the queue.
    """
    n_nodes = W.shape[0]
    first_link, head, delay = W.indptr, W.indices, W.data

    is_immunized = np.zeros(n_nodes, dtype=bool)
    is_immunized[np.asarray(immunized, dtype=np.intp)] = True

    infection_time = np.full(n_nodes, np.inf)
    earliest_arrival = np.full(n_nodes, np.inf)
    settled = np.zeros(n_nodes, dtype=bool)

    earliest_arrival[source] = 0.0
    queue = [(0.0, int(source))]
    while queue:
        time, node = heappop(queue)
        if settled[node]:
            continue
        settled[node] = True
        if is_immunized[node] and time >= effective_from:
            continue                                  # protected
        infection_time[node] = time
        for link in range(first_link[node], first_link[node + 1]):
            neighbour = head[link]
            if settled[neighbour]:
                continue
            arrival = time + delay[link]
            if arrival < earliest_arrival[neighbour]:
                earliest_arrival[neighbour] = arrival
                heappush(queue, (arrival, int(neighbour)))
    return infection_time


def outbreak_size(A, beta, gamma, source, immunized, n_samples,
                  rng=None, mapping="exact"):
    """
    infected = outbreak_size(A, beta, gamma, source, immunized, n_samples)

    Expected final number of infected nodes when the immunized nodes are
    protected immediately: they are removed from the network. This is the limit
    of outbreak_size_with_delay for t0 + Delta_t = 0.
    """
    rng = np.random.default_rng() if rng is None else rng
    remaining = sp.csr_matrix(A).tolil(copy=True)
    immunized = np.asarray(immunized, dtype=np.intp)
    remaining[immunized, :] = 0
    remaining[:, immunized] = 0
    remaining = remaining.tocsr()
    remaining.eliminate_zeros()

    total = 0.0
    for _ in range(n_samples):
        infection_times = propagation_times(
            sample_realization(remaining, beta, gamma, rng, mapping), source)
        total += float(np.isfinite(infection_times).sum())
    return total / n_samples


def outbreak_size_with_delay(A, beta, gamma, source, immunized, t0, Delta_t,
                             n_samples, rng=None, mapping="exact"):
    """
    Expected final number of infected nodes when the doses protect from
    t0 + Delta_t, as in Fig. 7.
    """
    rng = np.random.default_rng() if rng is None else rng
    total = 0.0
    for _ in range(n_samples):
        W = sample_realization(A, beta, gamma, rng, mapping)
        infection_time = infection_times_with_delay(W, source, immunized, t0 + Delta_t)
        total += float(np.isfinite(infection_time).sum())
    return total / n_samples


def outbreak_curve(A, beta, gamma, source, immunized, t0, Delta_t, times,
                   n_samples, rng=None, mapping="exact"):
    """
    Expected number of nodes infected up to each time in `times`, as in
    Fig. 7(b, c). Up to t0 + Delta_t the curve does not depend on the
    immunized nodes.
    """
    rng = np.random.default_rng() if rng is None else rng
    times = np.asarray(times, dtype=float)
    if not np.all(np.isfinite(times)):
        raise ValueError("times must be finite; use outbreak_size_with_delay "
                         "for the final size.")
    infected = np.zeros(times.size)
    for _ in range(n_samples):
        W = sample_realization(A, beta, gamma, rng, mapping)
        infection_time = infection_times_with_delay(W, source, immunized, t0 + Delta_t)
        infected += (infection_time[None, :] <= times[:, None]).sum(axis=1)
    return infected / n_samples


# --------------------------------------------------------------------------
# Fig. 7
# --------------------------------------------------------------------------

def compare_strategies(A, beta, gamma, source, t0, Delta_t, m, n_samples,
                       rng=None, mapping="exact", selection="proportional",
                       perfect_immunity=False, verbose=True):
    """
    size_random, size_hubs, size_temporal = compare_strategies(
        A, beta, gamma, source, t0, Delta_t, m, n_samples)

    Expected final number of infected nodes for the three strategies of Fig. 7.
    The nodes are selected and the outbreaks are evaluated on independent
    realizations. With perfect_immunity=True the immunized nodes are protected
    immediately.
    """
    rng = np.random.default_rng() if rng is None else rng

    if verbose:
        print("Selecting the nodes to immunize...")
    p_susceptible = immunization_probabilities(A, beta, gamma, source, t0, 0.0,
                                               n_samples, rng, mapping)
    p_tilde = immunization_probabilities(A, beta, gamma, source, t0, Delta_t,
                                         n_samples, rng, mapping)
    candidates = susceptible_candidates(p_susceptible, source)

    immunized_random = _select(candidates, np.ones(candidates.size), m, rng, "proportional")
    immunized_hubs = strategy_hubs(A, source, m, rng, selection)
    immunized_temporal = _select(candidates, p_tilde[candidates], m, rng, selection)

    if verbose:
        print("Simulating the outbreaks...")
    if perfect_immunity:
        def final_size(immunized):
            return outbreak_size(A, beta, gamma, source, immunized, n_samples, rng, mapping)
    else:
        def final_size(immunized):
            return outbreak_size_with_delay(A, beta, gamma, source, immunized, t0,
                                            Delta_t, n_samples, rng, mapping)

    size_random = final_size(immunized_random)
    size_hubs = final_size(immunized_hubs)
    size_temporal = final_size(immunized_temporal)

    if verbose:
        print("\n--- Immunization strategies (Fig. 7) ---")
        print(f"  Random   strategy: {size_random:.1f} nodes infected")
        print(f"  Hubs     strategy: {size_hubs:.1f} nodes infected")
        print(f"  Temporal strategy: {size_temporal:.1f} nodes infected")

    return size_random, size_hubs, size_temporal
