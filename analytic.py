"""
Analytical results used for validation.

  Eq. 5   transmissibility
  Eq. 7   p_{n,k}
  Fig. 3  toy network, and the probability that its destination is infected,
          in the exact and in the mean-field mapping

For the multitype model: the toy network with different rates for the seed and
for the chain nodes, and the exact expected number of infected nodes on a small
network with node-specific rates.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.special import betaln, gammaln

__all__ = [
    "transmissibility",
    "p_nk",
    "toy_chain_graph",
    "toy_exact",
    "toy_meanfield",
    "exact_reach",
]


def transmissibility(beta: float, gamma: float) -> float:
    """
    Eq. 5: probability that a node transmits along a link before it recovers.
    For the Poissonian process this is beta / (beta + gamma).
    """
    if beta < 0 or gamma < 0:
        raise ValueError(f"Rates must be non-negative (got beta={beta}, gamma={gamma}).")
    if beta == 0:
        return 0.0
    if gamma == 0:
        return 1.0                       # SI limit: every link transmits
    return beta / (beta + gamma)


def p_nk(n: int, k: int, beta: float, gamma: float) -> float:
    """
    Eq. 7: probability that exactly k of the n links out of a node transmit.

    The distribution is not binomial, because the n links share the recovery
    time of the node. The exact mapping keeps this correlation.
    """
    if not (0 <= k <= n):
        raise ValueError(f"Need 0 <= k <= n (got n={n}, k={k}).")
    if beta <= 0:
        raise ValueError(f"beta must be positive (got {beta}).")
    if gamma == 0:
        return 1.0 if k == n else 0.0    # SI limit: all n links transmit

    rate_ratio = gamma / beta
    log_probability = (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
                       + np.log(rate_ratio) + betaln(rate_ratio + n - k, k + 1))
    return float(np.exp(log_probability))


def toy_chain_graph(n_chains: int, length: int) -> np.ndarray:
    """
    Fig. 3(a): n_chains parallel chains of `length` nodes from the seed (node 0)
    to the destination (node 1). The network is directed and every chain node
    has out-degree one, so the analytical result contains p_{1,1}. Each chain
    has length + 1 links.
    """
    if n_chains < 1 or length < 1:
        raise ValueError("n_chains and length must both be at least 1.")

    n_nodes = 2 + n_chains * length
    A = np.zeros((n_nodes, n_nodes))
    for chain in range(n_chains):
        nodes = list(range(2 + chain * length, 2 + (chain + 1) * length))
        A[0, nodes[0]] = 1.0
        for node, next_node in zip(nodes, nodes[1:]):
            A[node, next_node] = 1.0
        A[nodes[-1], 1] = 1.0
    return A


def toy_exact(n_chains: int, length: int, beta: float, gamma: float,
              beta_chain: float | None = None, gamma_chain: float | None = None) -> float:
    """
    Fig. 3, exact mapping:  P = 1 - sum_j p_{n_c,j} (1 - p_{1,1}^l)^j

    The links out of the seed are correlated through its recovery time, which
    gives p_{n_c,j} instead of a binomial distribution. The links along a chain
    are independent, which gives p_{1,1}^l.

    With beta_chain and gamma_chain the chain nodes have these rates: p_{n_c,j}
    is evaluated with the rates of the seed and p_{1,1} with those of the chain
    nodes.
    """
    beta_chain = beta if beta_chain is None else beta_chain
    gamma_chain = gamma if gamma_chain is None else gamma_chain
    chain_blocked = 1.0 - p_nk(1, 1, beta_chain, gamma_chain) ** length
    all_blocked = sum(p_nk(n_chains, j, beta, gamma) * chain_blocked**j
                      for j in range(n_chains + 1))
    return 1.0 - all_blocked


def toy_meanfield(n_chains: int, length: int, beta: float, gamma: float,
                  beta_chain: float | None = None, gamma_chain: float | None = None) -> float:
    """
    Fig. 3, mean-field mapping, in which every link transmits independently with
    p = beta/(beta+gamma):   P = 1 - (1 - p^{l+1})^{n_c}

    With beta_chain and gamma_chain:   P = 1 - (1 - p p_chain^l)^{n_c}
    """
    beta_chain = beta if beta_chain is None else beta_chain
    gamma_chain = gamma if gamma_chain is None else gamma_chain
    p = transmissibility(beta, gamma)
    p_chain = transmissibility(beta_chain, gamma_chain)
    return 1.0 - (1.0 - p * p_chain ** length) ** n_chains


def exact_reach(A, beta, gamma, source: int, T: float) -> float:
    """
    Exact expected number of nodes infected up to time T from the seed `source`,
    the seed not included, with node-specific rates.

    The SIR process is a Markov chain on 3^N states (every node susceptible,
    infected or recovered). The state probabilities at time T are given by the
    matrix exponential of the generator, and the nodes infected up to T are
    those that are infected or recovered at T. Practical for N up to about 7.
    """
    adjacency = sp.csr_matrix(A).toarray() != 0
    n_nodes = adjacency.shape[0]
    beta = np.broadcast_to(np.asarray(beta, dtype=float), (n_nodes,))
    gamma = np.broadcast_to(np.asarray(gamma, dtype=float), (n_nodes,))
    SUSCEPTIBLE, INFECTED, RECOVERED = 0, 1, 2

    states = list(product((SUSCEPTIBLE, INFECTED, RECOVERED), repeat=n_nodes))
    index = {state: number for number, state in enumerate(states)}
    generator = np.zeros((len(states), len(states)))
    for state in states:
        row = index[state]
        for node in range(n_nodes):
            if state[node] != INFECTED:
                continue
            next_state = list(state)
            next_state[node] = RECOVERED
            generator[row, index[tuple(next_state)]] += gamma[node]
            for neighbour in np.flatnonzero(adjacency[node]):
                if state[neighbour] == SUSCEPTIBLE:
                    next_state = list(state)
                    next_state[neighbour] = INFECTED
                    generator[row, index[tuple(next_state)]] += beta[node]
        generator[row, row] = -generator[row].sum()

    initial_state = [SUSCEPTIBLE] * n_nodes
    initial_state[source] = INFECTED
    probability = expm(generator * T)[index[tuple(initial_state)]]
    n_infected = np.array(
        [sum(1 for status in state if status != SUSCEPTIBLE) - 1 for state in states],
        dtype=float)
    return float(probability @ n_infected)
