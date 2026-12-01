# MultitypeMapping

Generalized spreading process on multitype networks via time-respecting weighted shortest
paths, and an analytical metric for early superspreaders.

> Tolić, D. (2026).
> *An Analytical Metric for Early Superspreaders in Multitype Networks* (2027)
> In preparation (see [NetSci2027 abstract](docs/NetSci2027abstract.pdf)).

![Multitype mapping](docs/MultitypeMapping.png)

The code in python generalizes SpreadingMapping, the implementation based on

> Tolic, D., Kleineberg, K-K. & Antulov-Fantulin, N. (2018).
> *Simulating SIR processes on networks using weighted shortest paths.*
> **Scientific Reports 8**, 6562. https://doi.org/10.1038/s41598-018-24648-w

Equation and figure numbers in the code (Eq. 1–10, Fig. 3, Fig. 7) are those of the SciRep paper.

Requires `numpy` and `scipy`; `networkx` for the tests; `matplotlib` for the figures.

## Files

| | |
|---|---|
| `multitype_mapping.py` | the mapping (Eq. 1–2) with node-specific rates and link creation times, shortest paths, direct sampling |
| `analytical_metric.py` | analytical metric for early superspreaders |
| `interventions.py` | time-critical immunization (Eq. 10, Fig. 7) |
| `analytic.py` | closed forms used as validation targets |
| `networks.py` | network input and transmission classes |
| `test_spreading.py` | validation suite |
| `comparison/` | Gibbs samplers over the exact and the mean-field ensemble, for comparison with direct sampling |
| `data/` | synthetic and real networks |
| `figures/` | figure scripts |

## Usage

```python
import numpy as np
from multitype_mapping import multitype_mapping, ensemble
from analytical_metric import analytical_metric, compare_superspreaders
from interventions import compare_strategies

# One realization: first-infection times from the seed, inf = never infected.
D = multitype_mapping(A, N, E, beta, gamma, source)

# Temporal network: creation_time holds c_ij of every link.
D = multitype_mapping(A, N, E, beta, gamma, source, creation_time=creation_time)

# An ensemble, for expectations (Eq. 3).
D = ensemble(A, beta, gamma, source, n_samples=10_000)

# Expected number of nodes infected up to T, for every node as the seed.
S = analytical_metric(A, beta, gamma, T)

# Simulated and analytical superspreaders (top 1%).
compare_superspreaders(A, beta, gamma, T, n_samples)

# Fig. 7: three immunization strategies.
compare_strategies(A, beta, gamma, source, t0, Delta_t, m, n_samples)
```

`beta` and `gamma` are scalars or vectors with one value per node. `source` is the
index of the seed; nodes are 0-indexed. With one `beta` and one `gamma` the results
are those of SpreadingMapping. Pass `mapping="meanfield"` for the mean-field mapping,
valid when β ≫ γ.

## Networks

| File | Network | Nodes | Links |
|---|---|---|---|
| `data/synthetic_networks/erdos_renyi.csv` | Erdős–Rényi | 2,000 | 16,063 |
| `data/synthetic_networks/barabasi_albert.csv` | Barabási–Albert | 2,000 | 15,936 |
| `data/synthetic_networks/block_model.csv` | stochastic block model, four blocks | 2,000 | 15,835 |
| `data/real_networks/petster.csv` | Petster | 2,000 | 16,098 |
| `data/real_networks/science_gallery.csv` | Science Gallery contacts | 417 | 2,841 |
| `data/real_networks/email.csv` | Rovira i Virgili email | 1,133 | 5,451 |

All networks are undirected and connected.

## Validation

`pytest test_spreading.py` includes 13 tests: the analytical results of the SciRep
paper (Eq. 7, Fig. 3) with one and with two node types, both Gibbs samplers,
time-respecting paths, the metric coefficients against the exact solution of the
master equation on a small network, and the immunization strategies.

---

Single-type implementation (python): https://github.com/singularity4/MultiScientist

Reference implementation (MATLAB): https://github.com/singularity4/SpreadingMapping
