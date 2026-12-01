"""
Analytical metric for early superspreaders in the multitype SIR model.

S_T(i) is the number of nodes that the seed i infects up to the horizon T, the
seed not included. In a realization, a node is infected up to T if the shortest
path from i to it has length at most T, and paths of n links contribute at
order T^n and higher. The expectation over the realizations is

    <S_T>_i = k_i beta_i T + c_i T^2 + d_i T^3 + O(T^4),

with k_i the out-degree of node i. The coefficients are exact on any static
network, directed or undirected. Triangles first contribute at order T^3.

Superspreaders are the top 1% of nodes by <S_T>. To second order, the metric
requires the links and rates of a node and of its neighbours, and no
simulation; simulated_reach estimates <S_T> from realizations of the mapping.

The expansion is accurate at short horizons, kappa <beta> T < 1, with
kappa = <k^2>/<k> - 1 the mean excess degree, and (beta_i + gamma_i) T < 1.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from multitype_mapping import sample_realization

__all__ = [
    "reach_coefficients",
    "analytical_metric",
    "simulated_reach",
    "top_membership",
    "compare_superspreaders",
]


# --------------------------------------------------------------------------
# The metric
# --------------------------------------------------------------------------

def reach_coefficients(A, beta, gamma, order=2):
    """
    Coefficients of T, T^2 and T^3 in <S_T>_i, for every node i as the seed.
    With A_ij = 1 for a link i -> j and a_i = beta_i + gamma_i:

        k_i beta_i

        c_i = 1/2 [ beta_i sum_j A_ij (k_j - A_ji) beta_j
                    - k_i beta_i a_i ]

        d_i = 1/6 [ k_i beta_i a_i^2
                    - beta_i sum_j A_ij (k_j - A_ji) beta_j (a_i + a_j)
                    + beta_i sum_j A_ij beta_j sum_{l != i} A_jl beta_l (k_l - A_lj - A_li)
                    - 3 beta_i^2 sum_{j,l} A_ij A_il A_jl beta_j ]

    A link out of i transmits within T with probability
    p_i(T) = beta_i (1 - exp(-a_i T)) / a_i = beta_i T - beta_i a_i T^2 / 2 + beta_i a_i^2 T^3 / 6,
    which gives the first term of each coefficient. A path of two links
    i -> j -> l is completed within T with probability
    beta_i beta_j [T^2 / 2 - (a_i + a_j) T^3 / 6], and a path of three links
    i -> j -> l -> m with probability beta_i beta_j beta_l T^3 / 6. Paths do not
    revisit a node: l != i, m != i and m != j. The last term of d_i corrects
    for the nodes l that are reached both directly and through a neighbour j.

    Returns the first `order` coefficients (order = 1, 2 or 3), each a vector
    with one value per node. A must have no self-links.
    """
    if order not in (1, 2, 3):
        raise ValueError(f"order must be 1, 2 or 3 (got {order}).")

    adjacency = (sp.csr_matrix(A) != 0).astype(float).tocsr()
    n_nodes = adjacency.shape[0]
    beta = np.broadcast_to(np.asarray(beta, dtype=float), (n_nodes,))
    gamma = np.broadcast_to(np.asarray(gamma, dtype=float), (n_nodes,))
    out_degree = np.asarray(adjacency.sum(axis=1)).ravel()      # k_i
    rate_sum = beta + gamma                                     # a_i

    coefficients = [out_degree * beta]
    if order == 1:
        return tuple(coefficients)

    reciprocal = adjacency.multiply(adjacency.T).tocsr()        # A_ij A_ji

    def sum_over_neighbours(values):
        """sum_j A_ij (k_j - A_ji) values_j, for every node i."""
        return adjacency @ (out_degree * values) - reciprocal @ values

    coefficients.append(
        0.5 * (beta * sum_over_neighbours(beta) - out_degree * beta * rate_sum)
    )
    if order == 2:
        return tuple(coefficients)

    two_link_paths = (adjacency @ sp.diags(beta) @ adjacency).tocsr()   # sum_j A_ij beta_j A_jl
    three_link_paths = (
        adjacency @ (beta * sum_over_neighbours(beta))          # m != j
        - two_link_paths.multiply(adjacency.T) @ beta           # m != i
        - beta * (out_degree - 1) * (reciprocal @ beta)         # l != i
    )
    reached_twice = np.asarray(two_link_paths.multiply(adjacency).sum(axis=1)).ravel()
    coefficients.append((
        out_degree * beta * rate_sum ** 2
        - beta * (rate_sum * sum_over_neighbours(beta) + sum_over_neighbours(beta * rate_sum))
        + beta * three_link_paths
        - 3.0 * beta ** 2 * reached_twice
    ) / 6.0)
    return tuple(coefficients)


def analytical_metric(A, beta, gamma, T, order=2):
    """
    S = analytical_metric(A, beta, gamma, T)

    INPUT   adjacency matrix A (unweighted), rates beta and gamma (scalars, or
            vectors with one value per node), horizon T
    OUTPUT  vector of the expected number of nodes infected up to T, for every
            node as the seed (the seed not included)

    Expansion of <S_T> to the given order in T (second order by default). With a
    single type, the metric ranks the nodes by their degrees and those of their
    neighbours.
    """
    return sum(coefficient * T ** (power + 1)
               for power, coefficient in enumerate(reach_coefficients(A, beta, gamma, order)))


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

def simulated_reach(A, beta, gamma, horizons, n_samples, rng=None):
    """
    S = simulated_reach(A, beta, gamma, horizons, n_samples)

    Estimate of <S_T> for every node as the seed, from n_samples realizations:
    an (N, number of horizons) array with the mean number of nodes infected up
    to each horizon, the seed not included.

    In each realization, the shortest paths between all pairs of nodes give the
    infection times for all seeds.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1 (got {n_samples}).")
    rng = np.random.default_rng() if rng is None else rng
    horizons = np.atleast_1d(np.asarray(horizons, dtype=float))
    n_nodes = sp.csr_matrix(A).shape[0]

    reach = np.zeros((n_nodes, horizons.size))
    for _ in range(n_samples):
        infection_times = dijkstra(sample_realization(A, beta, gamma, rng), directed=True,
                                   limit=horizons.max())
        for column, horizon in enumerate(horizons):
            infected = np.isfinite(infection_times) & (infection_times <= horizon)
            reach[:, column] += infected.sum(axis=1) - 1
    return reach / n_samples


# --------------------------------------------------------------------------
# Simulated and analytical superspreaders
# --------------------------------------------------------------------------

def top_membership(values, fraction=0.01):
    """
    Indicator of the top `fraction` of nodes by `values` (superspreaders: top
    1%). Nodes tied at the threshold value share the remaining places equally,
    so their entries are fractions.
    """
    values = np.asarray(values, dtype=float)
    top = int(round(fraction * values.size))
    threshold = np.sort(values)[::-1][top - 1]
    above, tied = values > threshold, values == threshold
    membership = above.astype(float)
    membership[tied] = (top - above.sum()) / tied.sum()
    return membership


def compare_superspreaders(A, beta, gamma, T, n_samples, rng=None, order=2,
                           fraction=0.01, verbose=True):
    """
    found_multitype, found_single_type, top = compare_superspreaders(
        A, beta, gamma, T, n_samples)

    Number of simulated superspreaders found by the metric at the horizon T.
    The simulated superspreaders are the top 1% of nodes by <S_T> estimated
    from n_samples realizations. Returns how many of them are in the top 1% by
    the metric with the node-specific rates (multitype) and with the mean rates
    for all nodes (single type), and the number of nodes in the top 1%.
    """
    n_nodes = sp.csr_matrix(A).shape[0]
    beta = np.broadcast_to(np.asarray(beta, dtype=float), (n_nodes,))
    gamma = np.broadcast_to(np.asarray(gamma, dtype=float), (n_nodes,))

    simulated = top_membership(simulated_reach(A, beta, gamma, T, n_samples, rng)[:, 0], fraction)
    multitype = top_membership(analytical_metric(A, beta, gamma, T, order), fraction)
    single_type = top_membership(
        analytical_metric(A, beta.mean(), gamma.mean(), T, order), fraction)

    found_multitype = float((simulated * multitype).sum())
    found_single_type = float((simulated * single_type).sum())
    top = int(round(fraction * n_nodes))

    if verbose:
        print(f"\n--- Simulated and analytical superspreaders (T = {T:g}) ---")
        print(f"  Multitype metric:   {found_multitype:.1f} of {top} found")
        print(f"  Single-type metric: {found_single_type:.1f} of {top} found")

    return found_multitype, found_single_type, top
