"""
Rejection-free Gibbs sampler over the mean-field ensemble.

The transmission delay and the recovery time are drawn independently for each
link, which neglects the correlation between the links out of a node; valid
when beta >> gamma. On a symmetric network the two directions of an undirected
link share one weight, and the ensemble is undirected.

beta and gamma are scalars or vectors with one value per node. With rates that
differ between nodes, each link has its own weight, drawn at the rates of its
transmitting node, and the ensemble is directed.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from multitype_mapping import DynamicSSSP

__all__ = ["mcmc_sir_meanfield"]


class _MeanFieldChain:
    """
    State: independent weights, each from one pair (rho, tau). A weight belongs
    to one link, or to both directions of an undirected link.
    """

    def __init__(self, A, beta, gamma, rng):
        adjacency = sp.csr_matrix(A)
        self.n_nodes = adjacency.shape[0]
        self.head = adjacency.indices
        self.tail = np.repeat(np.arange(self.n_nodes, dtype=np.intp),
                              np.diff(adjacency.indptr))
        self.n_links = self.head.size

        beta = np.broadcast_to(np.asarray(beta, dtype=float), (self.n_nodes,))
        gamma = np.broadcast_to(np.asarray(gamma, dtype=float), (self.n_nodes,))
        if np.any(beta <= 0):
            raise ValueError(f"beta must be positive (got {beta.min()}).")
        if np.any(gamma < 0):
            raise ValueError(f"gamma must be non-negative (got {gamma.min()}).")
        self.beta, self.gamma, self.rng = beta, gamma, rng
        self.weights = np.full(self.n_links, np.inf)
        self.changed: set[int] = set()          # links changed since the last update of the paths

        single_type = np.ptp(beta) == 0 and np.ptp(gamma) == 0
        if single_type and (adjacency != adjacency.T).nnz == 0:
            # Undirected: the two directions of a link share one weight.
            key = (np.minimum(self.tail, self.head).astype(np.int64) * self.n_nodes
                   + np.maximum(self.tail, self.head))
            _, weight_of_link = np.unique(key, return_inverse=True)
            self.n_weights = int(weight_of_link.max()) + 1 if self.n_links else 0
            self.links_of_weight = [
                np.flatnonzero(weight_of_link == index) for index in range(self.n_weights)
            ]
        else:
            self.n_weights = self.n_links
            self.links_of_weight = [np.array([link]) for link in range(self.n_links)]

        for index in range(self.n_weights):
            self.weights[self.links_of_weight[index]] = self._draw_weight(index)

    def _draw_weight(self, index):
        node = self.tail[self.links_of_weight[index][0]]     # transmitting node
        rho = self.rng.exponential(scale=1.0 / self.beta[node])
        if self.gamma[node] == 0:
            return rho
        tau = self.rng.exponential(scale=1.0 / self.gamma[node])
        return rho if rho <= tau else np.inf

    def step(self):
        """Resample one weight, chosen at random."""
        index = self.rng.integers(self.n_weights)
        self.weights[self.links_of_weight[index]] = self._draw_weight(index)
        self.changed.update(int(link) for link in self.links_of_weight[index])


def mcmc_sir_meanfield(A, beta, gamma, source, num_samples, burn_in=0, thin=1, rng=None,
                       incremental=True):
    """
    samples = mcmc_sir_meanfield(A, beta, gamma, source, num_samples, burn_in, thin)

    Returns a (num_samples, N) array of infection times.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1 (got {num_samples}).")
    if burn_in < 0:
        raise ValueError(f"burn_in must be non-negative (got {burn_in}).")
    if thin < 1:
        raise ValueError(f"thin must be at least 1 (got {thin}).")

    rng = np.random.default_rng() if rng is None else rng
    chain = _MeanFieldChain(A, beta, gamma, rng)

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
