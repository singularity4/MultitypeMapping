"""
Validation against analytical results (analytic.py).

Tests 1 to 7 are those of the single-type model. Tests 8 to 13 cover the
multitype model, temporal networks and the analytical metric.

Run: pytest test_spreading.py
"""

from math import comb

import numpy as np
import pytest
import scipy.sparse as sp

from multitype_mapping import (
    ensemble,
    link_weights,
    propagation_times,
    propagation_times_temporal,
    sample_realization,
)
from analytic import (
    exact_reach,
    p_nk,
    toy_chain_graph,
    toy_exact,
    toy_meanfield,
    transmissibility,
)
from analytical_metric import (
    analytical_metric,
    compare_superspreaders,
    reach_coefficients,
    simulated_reach,
    top_membership,
)
from interventions import (
    immunization_probabilities,
    infection_times_with_delay,
    outbreak_size,
    outbreak_size_with_delay,
    strategy_hubs,
    strategy_random,
    strategy_temporal,
)
from comparison.mcmc_sir_exact import mcmc_sir_exact
from comparison.mcmc_sir_meanfield import mcmc_sir_meanfield


# --------------------------------------------------------------------------
# Setup for the immunization tests
# --------------------------------------------------------------------------

BETA, GAMMA, SEED_NODE, M_DOSES, T0, DELTA_T = 0.5, 0.2, 1, 40, 1.0, 2.0


@pytest.fixture(scope="module")
def network():
    """
    Barabási–Albert network with 200 nodes. Like the Petster network of the
    paper, it has hubs, which the epidemic reaches early.
    """
    nx = pytest.importorskip("networkx")
    graph = nx.barabasi_albert_graph(200, 2, seed=4)
    return nx.to_scipy_sparse_array(graph, format="csr", dtype=float)


@pytest.fixture(scope="module")
def strategies(network):
    """The immunized nodes of each strategy, selected once."""
    rng = np.random.default_rng(0)
    return {
        "temporal": strategy_temporal(network, BETA, GAMMA, SEED_NODE, T0, DELTA_T,
                                      M_DOSES, 600, rng),
        "random": strategy_random(network, BETA, GAMMA, SEED_NODE, T0, M_DOSES, 600, rng),
        "hubs": strategy_hubs(network, SEED_NODE, M_DOSES, rng),
    }


# --------------------------------------------------------------------------
# 1
# --------------------------------------------------------------------------

def test_eq7_is_normalized_and_not_binomial():
    """
    p_{n,k} is normalized, equals Eq. 5 for a single link, and is not binomial.
    A binomial distribution would mean no correlation between the links out of
    a node.
    """
    for beta, gamma in [(1.0, 1.0), (0.5, 2.0), (3.0, 0.7)]:
        for n in (1, 5, 20):
            assert sum(p_nk(n, k, beta, gamma)
                       for k in range(n + 1)) == pytest.approx(1.0)
        assert p_nk(1, 1, beta, gamma) == pytest.approx(transmissibility(beta, gamma))

    # For beta = gamma, p_{n,k} = 1/(n+1) for every k.
    for k in range(21):
        assert p_nk(20, k, 1.0, 1.0) == pytest.approx(1.0 / 21)

    n, p = 10, transmissibility(1.0, 1.0)
    assert not np.allclose(
        [p_nk(n, k, 1.0, 1.0) for k in range(n + 1)],
        [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)],
        atol=1e-3,
    )


# --------------------------------------------------------------------------
# 2
# --------------------------------------------------------------------------

def test_sampler_matches_fig3_for_both_mappings():
    """
    Toy network of Fig. 3. The probability that the destination is infected is
    known analytically and differs between the exact and the mean-field
    mapping, so the test distinguishes the two samplers and checks Eqs. 1-2 and
    the shortest paths.
    """
    n_chains, length, beta, gamma = 20, 3, 1.0, 1.0
    A = toy_chain_graph(n_chains, length)
    target_exact = toy_exact(n_chains, length, beta, gamma)
    target_meanfield = toy_meanfield(n_chains, length, beta, gamma)
    assert target_meanfield - target_exact > 0.05

    n_samples, tolerance = 15_000, 0.02     # about 6 standard errors; the targets differ by 0.083

    infection_times = ensemble(A, beta, gamma, 0, n_samples,
                               rng=np.random.default_rng(2), mapping="exact")
    assert np.isfinite(infection_times[:, 1]).mean() == pytest.approx(
        target_exact, abs=tolerance)

    infection_times = ensemble(A, beta, gamma, 0, n_samples,
                               rng=np.random.default_rng(3), mapping="meanfield")
    assert np.isfinite(infection_times[:, 1]).mean() == pytest.approx(
        target_meanfield, abs=tolerance)


# --------------------------------------------------------------------------
# 3
# --------------------------------------------------------------------------

def test_links_that_do_not_transmit_are_not_stored():
    """
    A link that does not transmit has infinite weight (Eq. 1) and is not stored.
    A stored zero would denote instantaneous transmission.
    """
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    rng = np.random.default_rng(0)
    for _ in range(200):
        W = sample_realization(A, beta=0.05, gamma=20.0, rng=rng)   # most links do not transmit
        assert np.all(W.data > 0.0)


# --------------------------------------------------------------------------
# 4
# --------------------------------------------------------------------------

def test_both_mcmc_chains_match_analytic():
    """
    Both Gibbs samplers have the stationary distribution of direct sampling:
    each reproduces the analytical probability of its mapping, and the two
    probabilities differ.
    """
    n_chains, length, beta, gamma = 8, 2, 1.0, 1.0
    A = toy_chain_graph(n_chains, length)
    tolerance = 0.03                              # the samples are correlated

    exact = np.isfinite(mcmc_sir_exact(
        A, beta, gamma, 0, 6000, 500, 20, np.random.default_rng(11))[:, 1]).mean()
    assert exact == pytest.approx(
        toy_exact(n_chains, length, beta, gamma), abs=tolerance)

    meanfield = np.isfinite(mcmc_sir_meanfield(
        A, beta, gamma, 0, 6000, 500, 30, np.random.default_rng(12))[:, 1]).mean()
    assert meanfield == pytest.approx(
        toy_meanfield(n_chains, length, beta, gamma), abs=tolerance)

    assert meanfield > exact

    # The incremental update gives the same infection times as the full shortest-path search.
    nx = pytest.importorskip("networkx")
    graph = nx.barabasi_albert_graph(150, 2, seed=1)
    B = nx.to_scipy_sparse_array(graph, format="csr", dtype=float)
    for chain in (mcmc_sir_exact, mcmc_sir_meanfield):
        updated = chain(B, 0.5, 0.2, 1, 60, 20, 7,
                        np.random.default_rng(4), incremental=True)
        full_search = chain(B, 0.5, 0.2, 1, 60, 20, 7,
                            np.random.default_rng(4), incremental=False)
        np.testing.assert_array_equal(updated, full_search)


# --------------------------------------------------------------------------
# 5
# --------------------------------------------------------------------------

def test_infection_times_with_delay_on_a_path():
    """
    Path 0 -> 1 -> 2 -> 3 with unit delays, for which the infection times are
    known. Cases: no immunization; protection effective before the infection;
    protection effective after it; protection effective exactly at the
    infection time (Theta in Eq. 10 includes equality); an immunized seed.
    """
    path = sp.csr_matrix(np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ]))
    without_immunization = [0.0, 1.0, 2.0, 3.0]

    np.testing.assert_allclose(
        infection_times_with_delay(path, 0, [], np.inf), without_immunization)

    # Node 1 would be infected at t = 1; protection from t = 0.5 prevents it.
    np.testing.assert_allclose(
        infection_times_with_delay(path, 0, [1], 0.5), [0.0, np.inf, np.inf, np.inf])

    # Protection from t = 2: node 1 is infected before, and the epidemic continues.
    np.testing.assert_allclose(
        infection_times_with_delay(path, 0, [1], 2.0), without_immunization)

    # Protection from t = 1, the infection time of node 1: the node is protected.
    assert np.isinf(infection_times_with_delay(path, 0, [1], 1.0)[1])

    # The seed is infected at t = 0 and cannot be protected.
    np.testing.assert_allclose(
        infection_times_with_delay(path, 0, [0], 0.5), without_immunization)


# --------------------------------------------------------------------------
# 6
# --------------------------------------------------------------------------

def test_outbreak_size_equals_outbreak_with_zero_delay(network, strategies):
    """
    `outbreak_size` removes the immunized nodes, and `outbreak_size_with_delay`
    with t0 = Delta_t = 0 protects them from the start. Both describe immediate
    protection and must agree.
    """
    immunized = strategies["random"]
    removed = outbreak_size(
        network, BETA, GAMMA, SEED_NODE, immunized, 1500, np.random.default_rng(3))
    zero_delay = outbreak_size_with_delay(
        network, BETA, GAMMA, SEED_NODE, immunized, 0.0, 0.0, 1500, np.random.default_rng(4))
    assert removed == pytest.approx(zero_delay, rel=0.03)


# --------------------------------------------------------------------------
# 7
# --------------------------------------------------------------------------

def test_fig7_strategies_with_and_without_delay(network, strategies):
    """
    Fig. 7. The hubs strategy gives the most doses to nodes that are infected
    before t0 + Delta_t. With immediate protection it leaves the smallest
    outbreak; with the delay it does not.
    """
    infection_times = ensemble(network, BETA, GAMMA, SEED_NODE, 400,
                               rng=np.random.default_rng(6))
    effective_doses = {
        name: float((infection_times[:, np.asarray(immunized)] >= T0 + DELTA_T)
                    .sum(axis=1).mean())
        for name, immunized in strategies.items()}
    assert effective_doses["temporal"] > effective_doses["random"] > effective_doses["hubs"]
    assert effective_doses["temporal"] - effective_doses["hubs"] > 3.0

    immediate = {name: outbreak_size(network, BETA, GAMMA, SEED_NODE, immunized, 250,
                                     np.random.default_rng(7))
                 for name, immunized in strategies.items()}
    assert immediate["hubs"] < immediate["random"]
    assert immediate["hubs"] < immediate["temporal"]

    delayed = {name: outbreak_size_with_delay(network, BETA, GAMMA, SEED_NODE, immunized,
                                              T0, DELTA_T, 600,
                                              np.random.default_rng(8))
               for name, immunized in strategies.items()}
    assert delayed["hubs"] > min(delayed["temporal"], delayed["random"])


# --------------------------------------------------------------------------
# Setup for the multitype tests
# --------------------------------------------------------------------------

# Two types on the toy network of Fig. 3: the seed and the chain nodes.
BETA_SEED, GAMMA_SEED, BETA_CHAIN, GAMMA_CHAIN = 1.0, 2.0, 3.0, 1.0
TWO_TYPES = (BETA_SEED, GAMMA_SEED, BETA_CHAIN, GAMMA_CHAIN)


def two_type_rates(A):
    """Rates of the toy network with two types; node 0 is the seed."""
    n_nodes = A.shape[0]
    beta, gamma = np.full(n_nodes, BETA_CHAIN), np.full(n_nodes, GAMMA_CHAIN)
    beta[0], gamma[0] = BETA_SEED, GAMMA_SEED
    return beta, gamma


# --------------------------------------------------------------------------
# 8
# --------------------------------------------------------------------------

def test_equal_rates_per_node_reproduce_the_single_type_model():
    """
    Vectors of equal rates define the single-type model. The realizations and
    the Gibbs samplers must then be identical to those obtained with scalar
    rates, for the same random numbers.
    """
    A = toy_chain_graph(6, 2)
    n_nodes = A.shape[0]
    beta, gamma = np.full(n_nodes, 0.7), np.full(n_nodes, 0.4)

    for mapping in ("exact", "meanfield"):
        np.testing.assert_array_equal(
            sample_realization(A, 0.7, 0.4, np.random.default_rng(1), mapping).toarray(),
            sample_realization(A, beta, gamma, np.random.default_rng(1), mapping).toarray())

    for chain in (mcmc_sir_exact, mcmc_sir_meanfield):
        np.testing.assert_array_equal(
            chain(A, 0.7, 0.4, 0, 40, 10, 3, np.random.default_rng(2)),
            chain(A, beta, gamma, 0, 40, 10, 3, np.random.default_rng(2)))


# --------------------------------------------------------------------------
# 9
# --------------------------------------------------------------------------

def test_sampler_matches_fig3_with_two_types():
    """
    Toy network of Fig. 3 with two types: the seed and the chain nodes. The
    probability that the destination is infected is known analytically. It
    differs between the two mappings and from the single-type values with
    either set of rates, so the test checks that the transmission delay of a
    link has the rate of its transmitting node.
    """
    n_chains, length = 20, 3
    A = toy_chain_graph(n_chains, length)
    beta, gamma = two_type_rates(A)
    target_exact = toy_exact(n_chains, length, *TWO_TYPES)
    target_meanfield = toy_meanfield(n_chains, length, *TWO_TYPES)
    assert target_meanfield - target_exact > 0.05
    for single_type in (toy_exact(n_chains, length, BETA_SEED, GAMMA_SEED),
                        toy_exact(n_chains, length, BETA_CHAIN, GAMMA_CHAIN)):
        assert abs(target_exact - single_type) > 0.05

    n_samples, tolerance = 15_000, 0.02

    infection_times = ensemble(A, beta, gamma, 0, n_samples,
                               rng=np.random.default_rng(2), mapping="exact")
    assert np.isfinite(infection_times[:, 1]).mean() == pytest.approx(
        target_exact, abs=tolerance)

    infection_times = ensemble(A, beta, gamma, 0, n_samples,
                               rng=np.random.default_rng(3), mapping="meanfield")
    assert np.isfinite(infection_times[:, 1]).mean() == pytest.approx(
        target_meanfield, abs=tolerance)


# --------------------------------------------------------------------------
# 10
# --------------------------------------------------------------------------

def test_both_mcmc_chains_match_analytic_with_two_types():
    """
    With two types, both Gibbs samplers reproduce the analytical probability of
    their mapping.
    """
    n_chains, length = 8, 2
    A = toy_chain_graph(n_chains, length)
    beta, gamma = two_type_rates(A)
    tolerance = 0.03                              # the samples are correlated

    exact = np.isfinite(mcmc_sir_exact(
        A, beta, gamma, 0, 6000, 500, 20, np.random.default_rng(11))[:, 1]).mean()
    assert exact == pytest.approx(toy_exact(n_chains, length, *TWO_TYPES), abs=tolerance)

    meanfield = np.isfinite(mcmc_sir_meanfield(
        A, beta, gamma, 0, 6000, 500, 30, np.random.default_rng(12))[:, 1]).mean()
    assert meanfield == pytest.approx(toy_meanfield(n_chains, length, *TWO_TYPES), abs=tolerance)

    assert meanfield > exact


# --------------------------------------------------------------------------
# 11
# --------------------------------------------------------------------------

def test_time_respecting_paths():
    """
    Links 0 -> 1 and 1 -> 2 with delay 1, and link 0 -> 2 with delay 5. Node 1
    is infected at t = 1, so link 1 -> 2 transmits only if it is created at or
    before t = 1; otherwise node 2 is infected through link 0 -> 2. A link out
    of the seed that is created after t = 0 does not transmit. When all links
    exist from the start, the infection times are the static shortest paths.
    """
    A = sp.csr_matrix(np.array([
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
    ]))
    delays = np.array([1.0, 5.0, 1.0])            # links 0 -> 1, 0 -> 2, 1 -> 2

    def infection_times(creation_time):
        return propagation_times_temporal(A, delays, creation_time, 0)

    np.testing.assert_allclose(infection_times([0.0, 0.0, 0.5]), [0.0, 1.0, 2.0])
    np.testing.assert_allclose(infection_times([0.0, 0.0, 1.0]), [0.0, 1.0, 2.0])
    np.testing.assert_allclose(infection_times([0.0, 0.0, 2.0]), [0.0, 1.0, 5.0])
    np.testing.assert_allclose(infection_times([0.1, 0.0, 0.0]), [0.0, np.inf, 5.0])

    nx = pytest.importorskip("networkx")
    graph = nx.barabasi_albert_graph(150, 2, seed=1)
    B = nx.to_scipy_sparse_array(graph, format="csr", dtype=float)
    beta = np.random.default_rng(5).choice([0.2, 1.0, 5.0], size=B.shape[0])
    for random_seed in range(5):
        weights = link_weights(B, beta, 0.3, np.random.default_rng(random_seed))
        static = propagation_times(
            sample_realization(B, beta, 0.3, np.random.default_rng(random_seed)), 3)
        np.testing.assert_array_equal(
            propagation_times_temporal(B, weights, np.full(weights.size, -np.inf), 3), static)


# --------------------------------------------------------------------------
# 12
# --------------------------------------------------------------------------

def test_metric_coefficients_are_exact():
    """
    On a small network <S_T> is known exactly (analytic.exact_reach). The
    remainder of the expansion to order n is of order T^(n+1), so halving T
    reduces it by a factor 4, 8 and 16 for n = 1, 2 and 3. The network is
    directed, with reciprocated links and triangles, and the rates are
    node-specific, so that every term of the coefficients contributes.
    """
    A = np.array([
        [0, 1, 1, 0, 1],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 1, 1],
        [1, 0, 0, 0, 1],
        [0, 0, 1, 1, 0],
    ], dtype=float)
    beta = np.array([0.6, 1.4, 0.9, 2.2, 0.4])
    gamma = np.array([0.5, 0.0, 1.3, 0.2, 0.8])
    T = 0.02

    def remainder(horizon, order):
        exact = np.array([exact_reach(A, beta, gamma, node, horizon) for node in range(5)])
        return np.abs(exact - analytical_metric(A, beta, gamma, horizon, order)).sum()

    for order in (1, 2, 3):
        ratio = remainder(T, order) / remainder(T / 2, order)
        assert ratio == pytest.approx(2.0 ** (order + 1), rel=0.1)

    # To first order and with a single beta, the metric is proportional to the out-degree.
    first_order = reach_coefficients(A, 1.0, 0.0, order=1)[0]
    np.testing.assert_allclose(first_order, A.sum(axis=1))


# --------------------------------------------------------------------------
# 13
# --------------------------------------------------------------------------

def test_metric_finds_the_simulated_superspreaders(network):
    """
    Three transmission classes assigned at random on a network with hubs. At a
    short horizon the simulated <S_T> agrees with the metric, and the metric
    with node-specific rates finds more of the simulated superspreaders than
    the single-type metric. The last part checks p_tilde (Eq. 10) with
    node-specific rates on two paths from the seed.
    """
    n_nodes = network.shape[0]
    classes = np.random.default_rng(1).permutation(np.arange(n_nodes) % 3)
    beta = np.array([0.03, 0.3, 3.0])[classes]
    gamma, T = 0.01, 0.05

    simulated = simulated_reach(network, beta, gamma, T, 2000, np.random.default_rng(2))[:, 0]
    assert simulated.sum() == pytest.approx(
        analytical_metric(network, beta, gamma, T).sum(), rel=0.05)

    found_multitype, found_single_type, top = compare_superspreaders(
        network, beta, gamma, T, 2000, np.random.default_rng(2), fraction=0.05, verbose=False)
    assert top == 10
    assert found_multitype > found_single_type
    assert found_multitype >= 8

    # Nodes tied at the threshold share the remaining places.
    np.testing.assert_allclose(
        top_membership([5.0, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], fraction=0.2),
        [1.0, 1 / 3, 1 / 3, 1 / 3, 0, 0, 0, 0, 0, 0])

    # Two paths from the seed: 0 -> 1 -> 2 with beta_1 = 10, and 0 -> 3 -> 4 with beta_3 = 0.1.
    paths = np.zeros((5, 5))
    paths[0, 1] = paths[1, 2] = paths[0, 3] = paths[3, 4] = 1.0
    beta_paths = np.array([1.0, 10.0, 1.0, 0.1, 1.0])
    p_tilde = immunization_probabilities(paths, beta_paths, 0.0, 0, 0.0, 2.0, 4000,
                                         np.random.default_rng(3))
    assert p_tilde[1] == pytest.approx(p_tilde[3], abs=0.03)     # nodes 1 and 3 are neighbours of the seed
    assert p_tilde[4] - p_tilde[2] > 0.3                        # node 4 is infected later than node 2
