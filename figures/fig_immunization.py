"""
Time-critical immunization in the multitype epidemic.

  fig_immunization_six_networks.pdf            six networks, beta = 0.03 (1, sqrt(10), 10)
  fig_immunization_six_networks_mean_beta.pdf  six networks, same ratios, mean beta = 0.03
  fig_immunization_highest_beta_on_hubs.pdf    Petster, highest beta on the hubs

In the first two figures, three transmission classes are assigned at random to
the nodes, with beta = 0.03 (1, sqrt(10), 10) and gamma = 0.01, or with the same
ratios and mean beta = 0.03 as in Ref. [1]. The seed is the node with the
highest degree, and m = 0.2 N nodes are immunized.

T0 and T0 + tau are the times at which the epidemic without immunization has
infected the same fractions of the nodes as in Fig. 7 of Ref. [1] at T0 = 3 and
T0 + tau = 13 (Petster, beta = 0.03, gamma = 0.01, seed node 10).

The strategies are those of Fig. 7: random, hubs and temporal, the last with
p_tilde (Eq. 10) of the multitype epidemic. Each panel shows the fraction of
nodes infected up to time t.

The third figure shows the Petster network with beta = 0.03 (1, sqrt(30), 30),
where the class with the highest beta is assigned to the nodes of highest
degree and the other two classes at random to the remaining nodes.

[1] D. Tolic, K.-K. Kleineberg and N. Antulov-Fantulin, Sci. Rep. 8, 6562 (2018).

usage: python3 fig_immunization.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from interventions import (outbreak_curve, strategy_hubs, strategy_random,
                           strategy_temporal)
from multitype_mapping import ensemble
from networks import read_edge_list, transmission_classes

DATA = HERE.parent / "data"
NETWORKS = [("synthetic_networks/erdos_renyi.csv", "Erdős–Rényi"),
            ("synthetic_networks/barabasi_albert.csv", "Barabási–Albert"),
            ("synthetic_networks/block_model.csv", "block model"),
            ("real_networks/petster.csv", "Petster"),
            ("real_networks/science_gallery.csv", "Science Gallery"),
            ("real_networks/email.csv", "email")]
GAMMA, SPREAD, IMMUNIZED_FRACTION, N_SAMPLES, RANDOM_SEED = 0.01, 10.0, 0.2, 600, 7
TIMES = np.logspace(-2, 3, 250)


def reference_fractions():
    """Fractions of the nodes infected at t = 3 and t = 13 in Fig. 7 of Ref. [1], without immunization."""
    A, index_of = read_edge_list(DATA / "real_networks/petster.csv")
    infected = outbreak_curve(A, 0.03, 0.01, index_of[10], [], 3.0, 10.0, [3.0, 13.0],
                              N_SAMPLES, np.random.default_rng(RANDOM_SEED))
    return infected / A.shape[0]


def times_of_fractions(A, beta, gamma, seed_node, fractions, rng):
    """Times at which the epidemic without immunization has infected, on average, the given fractions of the nodes."""
    infection_times = np.sort(ensemble(A, beta, gamma, seed_node, N_SAMPLES, rng).ravel())
    return [float(infection_times[int(np.ceil(fraction * infection_times.size)) - 1])
            for fraction in fractions]


def immunization_curves(file_name, mean_beta, fractions, spread=SPREAD, highest_beta_on_hubs=False):
    """T0, T0 + tau and, for every strategy, the fraction of nodes infected up to each time in TIMES."""
    A, _ = read_edge_list(DATA / file_name)
    n_nodes = A.shape[0]
    n_immunized = int(round(IMMUNIZED_FRACTION * n_nodes))
    degree = np.asarray(A.sum(axis=1)).ravel()
    seed_node = int(np.argmax(degree))
    _, beta = transmission_classes(n_nodes, spread, mean_beta=mean_beta,
                                   degree=degree if highest_beta_on_hubs else None)
    gamma = np.full(n_nodes, GAMMA)

    rng = np.random.default_rng(RANDOM_SEED)
    t0, t_effective = times_of_fractions(A, beta, gamma, seed_node, fractions, rng)
    delta_t = t_effective - t0
    immunized = {
        "none": np.empty(0, dtype=int),
        "random": strategy_random(A, beta, gamma, seed_node, t0, n_immunized, N_SAMPLES, rng),
        "hubs": strategy_hubs(A, seed_node, n_immunized, rng),
        "temporal": strategy_temporal(A, beta, gamma, seed_node, t0, delta_t, n_immunized,
                                      N_SAMPLES, rng),
    }
    # All strategies are evaluated on the same realizations, so the curves coincide up to T0 + tau.
    times = np.append(TIMES, 1e6)                    # the last point gives the final fraction
    curves = {strategy: outbreak_curve(A, beta, gamma, seed_node, nodes, t0, delta_t, times,
                                       N_SAMPLES, np.random.default_rng(RANDOM_SEED)) / n_nodes
              for strategy, nodes in immunized.items()}
    return t0, t_effective, curves


STYLE = {"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
         "xtick.color": "#666666", "ytick.color": "#666666",
         "axes.spines.top": False, "axes.spines.right": False}
COLOUR = {"none": "#4c72b0", "random": "#dd8452", "hubs": "#55a868", "temporal": "#c44e52"}


def draw_panel(axis, title, t0, t_effective, curves, first_time=0.1):
    """Curves of the four strategies from `first_time`, with dashed lines at T0 and T0 + tau."""
    print(f"{title}: T0 = {t0:.2f}, T0 + tau = {t_effective:.2f}; final fraction infected: "
          + ", ".join(f"{strategy} {curve[-1]:.3f}" for strategy, curve in curves.items()), flush=True)
    for strategy, curve in curves.items():
        axis.plot(TIMES, curve[:-1], color=COLOUR[strategy], lw=1.3, label=strategy)
    for marked_time in (t0, t_effective):
        axis.axvline(marked_time, color="grey", lw=0.8, ls="--")
    axis.set_xscale("log")
    axis.set_xlim(first_time, 1000)
    axis.set_ylim(0, 1)
    axis.set_xlabel(r"$t$")
    axis.set_ylabel("total infected")


def draw(mean_beta, fractions, output_name):
    """One panel per network, with the three classes assigned at random."""
    plt.rcParams.update(STYLE)
    figure, axes = plt.subplots(2, 3, figsize=(7.0, 4.4))
    for axis, (file_name, title), letter in zip(axes.flat, NETWORKS, "abcdef"):
        draw_panel(axis, title, *immunization_curves(file_name, mean_beta, fractions))
        axis.set_title(f"({letter}) {title}", fontsize=8.5, loc="left", color="#191919")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=4)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(HERE / output_name)
    plt.close(figure)


def draw_highest_beta_on_hubs(fractions, output_name):
    """Petster network with the class of highest beta on the nodes of highest degree."""
    plt.rcParams.update(STYLE)
    figure, axis = plt.subplots(figsize=(3.4, 2.8))
    draw_panel(axis, "Petster", *immunization_curves(
        "real_networks/petster.csv", None, fractions, spread=30.0, highest_beta_on_hubs=True),
        first_time=0.01)
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    figure.tight_layout()
    figure.savefig(HERE / output_name)
    plt.close(figure)


if __name__ == "__main__":
    fractions = reference_fractions()
    print(f"Fractions infected in Fig. 7 of Ref. [1] at t = 3 and 13: {fractions[0]:.3f}, {fractions[1]:.3f}")
    print("\nbeta = 0.03 (1, sqrt(10), 10)")
    draw(None, fractions, "fig_immunization_six_networks.pdf")
    print("\nmean beta = 0.03")
    draw(0.03, fractions, "fig_immunization_six_networks_mean_beta.pdf")
    print("\nbeta = 0.03 (1, sqrt(30), 30), highest beta on the nodes of highest degree")
    draw_highest_beta_on_hubs(fractions, "fig_immunization_highest_beta_on_hubs.pdf")
