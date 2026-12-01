"""
Rejection-free Gibbs sampler over the exact ensemble.

beta and gamma are scalars or vectors with one value per node, as in
multitype_mapping.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from multitype_mapping import DynamicSSSP

__all__ = ["mcmc_sir_exact"]


class _ExactChain:
    """State: one recovery time per node and one transmission delay per link."""

    def __init__(self, A, beta, gamma, rng):
        adjacency = sp.csr_matrix(A)
        self.n_nodes = adjacency.shape[0]
        self.first_link = adjacency.indptr      # links out of node i: first_link[i]:first_link[i+1]
        self.tail = np.repeat(np.arange(self.n_nodes, dtype=np.intp),
                              np.diff(adjacency.indptr))
        self.n_links = adjacency.indices.size

        beta = np.broadcast_to(np.asarray(beta, dtype=float), (self.n_nodes,))
        gamma = np.broadcast_to(np.asarray(gamma, dtype=float), (self.n_nodes,))
        if np.any(beta <= 0):
            raise ValueError(f"beta must be positive (got {beta.min()}).")
        if np.any(gamma < 0):
            raise ValueError(f"gamma must be non-negative (got {gamma.min()}).")
        self.beta, self.gamma, self.rng = beta, gamma, rng

        self.changed: set[int] = set()          # links changed since the last update of the paths
        self.tau_node = self._recovery(np.arange(self.n_nodes))
        self.rho = self._transmission(np.arange(self.n_links))
        self.weights = np.where(
            self.rho <= self.tau_node[self.tail], self.rho, np.inf
        )

    def _transmission(self, links):
        """Transmission delays of the given links."""
        return self.rng.exponential(scale=1.0 / self.beta[self.tail[links]])

    def _recovery(self, nodes):
        """Recovery times of the given nodes; inf where gamma = 0."""
        tau = np.full(len(nodes), np.inf)
        recovers = self.gamma[nodes] > 0
        tau[recovers] = self.rng.exponential(scale=1.0 / self.gamma[nodes][recovers])
        return tau

    def step(self):
        """Resample the recovery time of one node and the delays of its outgoing links."""
        node = self.rng.integers(self.n_nodes)
        self.tau_node[node] = self._recovery(np.array([node]))[0]
        first, last = self.first_link[node], self.first_link[node + 1]
        if first == last:
            return                                    # no outgoing links
        self.rho[first:last] = self._transmission(np.arange(first, last))
        self.weights[first:last] = np.where(
            self.rho[first:last] <= self.tau_node[node], self.rho[first:last], np.inf
        )
        self.changed.update(range(int(first), int(last)))


def mcmc_sir_exact(A, beta, gamma, source, num_samples, burn_in=0, thin=1, rng=None,
                   incremental=True):
    """
    samples = mcmc_sir_exact(A, beta, gamma, source, num_samples, burn_in, thin)

    Returns a (num_samples, N) array of infection times. Successive states
    differ in the outgoing links of one node, so the samples are correlated;
    `thin` should be of the order of the number of nodes.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1 (got {num_samples}).")
    if burn_in < 0:
        raise ValueError(f"burn_in must be non-negative (got {burn_in}).")
    if thin < 1:
        raise ValueError(f"thin must be at least 1 (got {thin}).")

    rng = np.random.default_rng() if rng is None else rng
    chain = _ExactChain(A, beta, gamma, rng)

    paths = DynamicSSSP(A, source)
    paths.full(chain.weights)
    chain.changed.clear()

    samples = np.empty((num_samples, chain.n_nodes))
    taken = 0
    for step in range(1, burn_in + num_samples * thin + 1):
        chain.step()
        if step > burn_in and (step - burn_in) % thin == 0:
            if incremental:
                samples[taken] = paths.update(
                    chain.weights, np.fromiter(chain.changed, dtype=np.intp))
            else:
                samples[taken] = paths.full(chain.weights)
            chain.changed.clear()
            taken += 1
    return samples
