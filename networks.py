"""
Networks and transmission classes of the experiments.

The networks are undirected edge lists in data/synthetic_networks and
data/real_networks. In the experiments, three transmission classes of equal
size are assigned to the nodes at random, with beta = beta_1 (1, sqrt(s), s).
In one immunization experiment the class with the highest beta is assigned to
the nodes of highest degree.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp

__all__ = ["read_edge_list", "transmission_classes"]


def read_edge_list(path: str | Path):
    """
    A, index_of = read_edge_list(path)

    Undirected network from an edge list with one link per line.

    Accepted formats: CSV with a `source,target` header; KONECT `out.*` files
    (comment lines starting with %, optional weight and timestamp columns);
    Network Repository `.edges` files; Matrix Market `.mtx`.

    Nodes are numbered 0..N-1 in the sorted order of their labels in the file.
    Self-links and repeated links are removed.

    Returns the adjacency matrix A (sparse, symmetric) and a dictionary from the
    node labels in the file to the node indices.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"edge list not found: {path}")

    links: list[tuple[int, int]] = []
    unread_lines: list[str] = []
    is_matrix_market = path.suffix.lower() == ".mtx"
    dimensions_read = False

    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith(("%", "#")):
                continue
            # CSV header.
            if line.replace(" ", "").lower().startswith("source,target"):
                continue
            # Matrix Market: the first line after the comments is "rows cols entries".
            if is_matrix_market and not dimensions_read:
                dimensions_read = True
                continue
            columns = line.replace(",", " ").split()
            if len(columns) < 2:
                if len(unread_lines) < 5:
                    unread_lines.append(line)
                continue
            try:
                first, second = int(columns[0]), int(columns[1])
            except ValueError:
                if len(unread_lines) < 5:
                    unread_lines.append(line)
                continue
            if first != second:                 # no self-links
                links.append((first, second))

    if not links:
        detail = "; ".join(repr(line) for line in unread_lines) or "file was empty"
        raise ValueError(f"no links read from {path}. First unread lines: {detail}")

    labels = sorted({label for link in links for label in link})
    index_of = {label: index for index, label in enumerate(labels)}

    # Both directions of every link, each pair of nodes once.
    pairs = set()
    for first, second in links:
        i, j = index_of[first], index_of[second]
        pairs.add((i, j))
        pairs.add((j, i))

    rows = np.fromiter((pair[0] for pair in pairs), dtype=int, count=len(pairs))
    columns = np.fromiter((pair[1] for pair in pairs), dtype=int, count=len(pairs))
    A = sp.csr_matrix(
        (np.ones(len(pairs)), (rows, columns)), shape=(len(labels), len(labels))
    )
    return A, index_of


def transmission_classes(n_nodes, spread, beta_1=0.03, mean_beta=None, random_seed=1,
                         degree=None):
    """
    classes, beta = transmission_classes(n_nodes, spread)

    Three classes of equal size assigned to the nodes at random, with
    beta = beta_1 (1, sqrt(spread), spread). With `mean_beta`, the three rates
    are rescaled so that the mean of beta over the nodes equals mean_beta.

    With `degree` (one value per node), the class with the highest beta is
    assigned to the nodes of highest degree, and the other two classes at
    random to the remaining nodes.

    Returns the class of every node (0, 1 or 2) and beta of every node.
    """
    counts = np.round(np.array((0.333, 0.333, 0.334)) * n_nodes).astype(int)
    counts[0] = n_nodes - counts[1:].sum()
    rng = np.random.default_rng(random_seed)
    if degree is None:
        classes = rng.permutation(np.repeat(np.arange(3), counts))
    else:
        by_degree = np.argsort(-np.asarray(degree, dtype=float), kind="stable")   # highest first
        classes = np.empty(n_nodes, dtype=int)
        classes[by_degree[:counts[2]]] = 2
        classes[by_degree[counts[2]:]] = rng.permutation(np.repeat(np.arange(2), counts[:2]))
    beta_class = beta_1 * np.array([1.0, np.sqrt(spread), spread])
    if mean_beta is not None:
        beta_class = beta_class * mean_beta / beta_class[classes].mean()
    return classes, beta_class[classes]
