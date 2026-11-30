# Claude-CCycleI-2-Result1 — Creation: Construction-Cycle 2, implemented

This repository implements the five documents of [`Ali-Al-Habsyi/Claude-CCycleI-2`](https://github.com/Ali-Al-Habsyi/Claude-CCycleI-2) (*Final proposal*, *Creation: Construction-Cycle 2*, *… PRIME*, *WormPropagation PRIME*, *CrossDL derivatives*) as a working, tested system and reports 22 experiments (E00–E20 and E07b) on a high-dimensional synthetic reality with a variable number of data nodes and variable interlinks.

* **13,215 lines of Python** (library 9,504, experiments 3,062, tests 649); everything — automatic differentiation included — is written from scratch on numpy.
* **Full report:** [REPORT.md](REPORT.md) · [REPORT.pdf](REPORT.pdf) · generated matrix algebra in [`docs/matrix_algebra/`](docs/matrix_algebra) · concept map in [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)

![architecture](figures/overview_architecture.png)

## Headline result: inference of a held-out data node

Each target data node is inferred on the test split from all other nodes (end-to-end tuned combinatoric integration). The Bayes floor is the irreducible error of the reality (factors no other node can see, plus observation noise), computed from the generative process.


| inference | test NMSE | Bayes floor | 95% CI |
|---|---|---|---|
| D1 ← D2 + D3 + D4 + D5 | 0.0316 | 0.0237 | [0.0299, 0.0334] |
| D2 ← D1 + D3 + D4 + D5 | 0.0081 | 0.0068 | [0.0079, 0.0084] |
| D3 ← D1 + D2 + D4 + D5 | 0.0171 | 0.0143 | [0.0165, 0.0177] |
| D4 ← D1 + D2 + D3 + D5 | 0.0030 | 0.0026 | [0.0029, 0.0031] |
| D5 ← D1 + D2 + D3 + D4 | 0.0032 | 0.0021 | [0.0030, 0.0034] |


![full integration vs floor](figures/e04_full_integration.png)

![inferred examples](figures/e04_inferred_examples.png)

## Results at a glance


| experiment | result |
|---|---|
| E02 intralinks | test reconstruction NMSE 0.0006–0.0015 for 512–1024-dimensional nodes through 16-dimensional codes |
| E03 interlink variability | best family **cnnrnn**; predictability asymmetry explained by floors (ρ = 0.988) |
| E04 combinatoric integration | 75 integrations; achieved errors follow the Bayes floors (Spearman ρ = 0.985) |
| E05 node count 3 → 32 | D1 test NMSE 1.032 (N = 3) → 0.0066 (N = 32), floor 0.0031 |
| E07 DLCosmos derivatives | adjoint vs finite differences 6.43e-11; InnerConvergence vs adjoint 9.04e-13 |
| E07b cosmos capacity | mean LOO code NMSE 0.6881 (document-exact ⊕ = concat, width 30) → 0.6161 (sum, width 30) |
| E09 ring merging | cross-ring data NMSE direct links (reference) 0.757, bridge-1 1.059, bridge-3 0.927, complete 0.756, figure-eight 1.128 (floor 0.713) |
| E10 cluster system | hidden hierarchy recovered, ARI clusters (8) 0.49, pairs (4) 1.00, quads (2) 1.00 |
| E11 loop-bootstrap system | OLS error at 20k samples: cyclic 0.0472 vs DAG 0.0049; FIML (cyclic) 0.0055 |
| E13 navigation DRL | synergy tasks solved optimally: greedy 0%, PPO 50%, Q-learning 100% |
| E14 hypersimplectic DRL | test NMSE (code) agent vs best single avenue: D1 0.0329/0.0353, D2 0.0182/0.0183, D3 0.0194/0.0202, D4 0.0090/0.0090, D5 0.0033/0.0039 |
| E15 optimal online exploration | 32 targets, budget 3: naive OOE optimal for 28%, greedy expansion for 100% |
| E19 star symmetry | invariant relabellings of S_5: 120 (symmetric) → 24 (target designated) → 1 (real data) |
| E20 parameter audit | 4657 tensors / 73,804,046 parameters; 0 unchanged; 99.983% of entries moved |


## Key findings

1. **A held-out data node is inferred with low error.** Integrating the other four nodes reaches test NMSE ≤ 0.0316 for every target (Bayes floors 0.0021–0.0237), whereas the best single source leaves NMSE ≥ 0.36.
2. **The networks find the informative combinations by themselves:** across all 75 combinatoric integrations the achieved error follows the Bayes floor (Spearman ρ = 0.985).
3. **Predictability between data nodes is directed**, and its asymmetry is explained by which latent factors each node sees (ρ = 0.988); interlink architecture matters (best: cnnrnn).
4. **WormPropagation converges to the exact gradient:** looped worms reach cosine 1.0000 with the implicit (adjoint) gradient at length 256, which itself matches finite differences to 6.43e-11; loopless worms cannot (they truncate the chain).
5. **The documents' DAG restriction (***) is necessary:** OLS on the cyclic star system stays biased (error 0.0472 at 20k samples) but is consistent on the DAG (0.0049); full-information ML with log|det(I − A)| repairs the cyclic case (0.0055).
6. **Navigation needs look-ahead:** on the 4 synergy tasks (node pairs that are only useful together) the myopic greedy walker is never optimal (0%), PPO is optimal in 50% and Q-learning in 100%. Unlocking a synergy means accepting a negative immediate reward.
7. **Naive Optimal Online Exploration picks redundant nodes:** over all 32 targets, ranking candidates by their single-node loss is optimal for only 28% of the targets (budget 3; mean regret 0.1985). Every failure covers fewer latent groups of the target than the oracle does, while greedy expansion is optimal for 100%.
8. **Consistency is not inference:** the all-towards-one consistency gradient of links into latent interlink nodes is exactly 4.57e-14 at the fixed point (it needs latent relaxation). Newton–Raphson lowers the consistency loss from 0.6230 to 0.5397, while the leave-one-out inference error rises from 1.0608 to 4.0752 and the fixed point stops converging.
9. **Sampled brains are one brain up to an affine map:** ten intralinks trained with different optimisers have CKA 0.984 and their affine interlinks compose with holonomy 0.0036.
10. **The cluster system recovers hidden structure:** the learned dataspace distance of 32 nodes recovers the latent hierarchy (ARI clusters (8) 0.49, pairs (4) 1.00, quads (2) 1.00).
11. **Graph theory of interlinking:** the vertex–edge swap of a CBG is again complete only for order 3; for order ≥ 4 interlink orders grow super-exponentially and for order 2 they die out — and (G, ▽) is a commutative monoid, not a group.

## Gallery

![E01 · the five data nodes](figures/e01_samples.png)

![E04 · all 75 combinatoric integrations](figures/e04_subsets.png)

![E03 · the learned DL-StarSystem](figures/e03_star_graph.png)

![E07 · WormPropagation → exact gradient](figures/e07_worm_gradients.png)

![E05 · node-count variability](figures/e05_nodecount.png)

![E10 · 32-node cluster system](figures/e10_cluster.png)

![E07b · cosmos capacity](figures/e07b_capacity.png)

![E08 · N-link, m-order cosmos](figures/e08_cosmos_general.png)

![E09 · ring merging](figures/e09_ring_merging.png)

![E13 · navigation DRL](figures/e13_walker.png)

![E14 · hypersimplectic DRL](figures/e14_hypersimplex.png)

![E15 · optimal online exploration](figures/e15_population.png)

![E19 · star symmetry](figures/e19_symmetry.png)

![E00 · calibration of the reality](figures/e00_calibration.png)

## What is implemented


| concept in the documents | implementation | experiments |
|---|---|---|
| DL-StarSystem of the n-th order (complete bidirectional graph of data nodes) | `creation.star.DLStarSystem`, `creation.graph.complete_bidirectional_graph` | E03, E04, E05 |
| intralinks (the datasets inside every data-node vertex; CNN, CNN-RNN) | `creation.star.intralink` | E02 |
| interlinks and their variability (no magic numbers, hyper-parameters) | `creation.star.interlink` (6 families) | E03 |
| combinatoric integration D1 ← (D2, D3), …, CombPer | `DLStarSystem.train_link`, `MaskedFusion`, `world.all_subsets` | E04, E05 |
| multi-hop inference D1 → D2 → D5 | `DLStarSystem.path_codes` | E04 |
| data-node-count variability, StarSystemExpansion | `WorldSpec.random`, `MaskedFusion` | E05 |
| interlink orders, (−1)-order nodes, vertex–edge swap, infinite interlinking | `creation.graph.interlink_hierarchy`, `star.orders` | E06, E18 |
| DLCosmos, x_F = (I − H)^(-1) G, OuterConvergence | `creation.cosmos.model.DLCosmos` | E07, E07b, E08 |
| all derivatives, InnerConvergence, SGD | `DLCosmos.implicit_gradient`, `jvp_fixed_point`, `creation.graph.symbolic` | E07 |
| WormPropagation (looped/loopless, finite/∞, multi-worm), StarPropagation | `creation.cosmos.worm`, `DLCosmos.relax_latents` | E07 |
| Newton–Raphson on the isolated matrix | `DLCosmos.gauss_newton_node`, `isolate_link_least_squares` | E07 |
| Cross-DL ring, Clock, StarShock, circular backpropagation, ring merging | `creation.crossdl.ring` | E09 |
| cross-backpropagation △(A,B,C), A ↦ [B:C], mean pooling | `creation.crossdl.triangle` | E09 |
| DLClusterSystem, 32 nodes, learning to the 6th order | `creation.crossdl.cluster` | E10 |
| FunctionalRegressionLoopBootstrapStarSystem, ▽-algebra | `creation.crossdl.functional_regression`, `graph.nabla` | E11 |
| DLStarSystemization (sampling brains), learning to the n-th order | `creation.star.starsystemization` | E12 |
| WalkerDRL / NavigatorDRL, PPO, SARSA(λ), exploring starts, Algorithms 1–3 | `creation.drl` | E13 |
| HypersimplecticDRL (scaled hypersimplex, shrink/expand/fluctuate) | `drl.HypersimplexEnv` | E14 |
| Optimal Online Exploration, CompletionExpansionDRL | `drl.ExpansionEnv` | E15 |
| lens construction by DRL (AlphaChip analogy), greedy feature-identifier selection | `drl.search` | E16 |
| obs-CNN decomposition, CombPer, loss configuration, data-point entanglement | `creation.lens.ObsCNN` | E17 |
| technicality checks (matrix exponentials, Jordan blocks, Fibonacci, ODEs) | `creation.mathcheck` | E18 |
| Star-Group-Invariant backpropagation | S_n relabelling of `DLCosmos` (`experiments/e19_symmetry.py`) | E19 |
| custom backpropagation | `creation.autodiff` (reverse + forward mode) | tests |


## Errata found in the source documents


| where | document says | verified |
|---|---|---|
| Final proposal, 'Four' | eigenvalues λ1 = φ and λ2 = φ; eigenvectors [+φ, 1], [−φ, 1] | λ1 = φ ≈ 1.618, λ2 = −1/φ ≈ −0.618; eigenvectors [φ, 1] and [−1/φ, 1] (equivalently [1−φ, 1]) |
| Final proposal, 'Four' | x(t) = c1 e^{φt}[φ 1] + c2 e^{−φt}[−φ 1] | the second mode is e^{−t/φ}[−1/φ, 1], not e^{−φt}[−φ, 1]; with x(0) = [1,0] (φ + 1/φ = √5): c1 = 1/√5, c2 = −1/√5, i.e. x(t) = (e^{φt}[φ,1] − e^{−t/φ}[−1/φ,1])/√5 (verified numerically) |
| Final proposal, 'Three' / matrix powers | A^k = [[λ^k, (k−1)λ^(k−1)],[0, λ^k]] (and induction step yielding nλ^n) | A^k = [[λ^k, k λ^(k−1)],[0, λ^k]]; induction: A^k A = [[λ^(k+1), (k+1)λ^k],[0, λ^(k+1)]] |
| Final proposal, matrix exponential of a Jordan block | e^{tA} has entries e^λ and (λ−1)/λ · e^λ | e^{t(λI+N)} = e^{λt}[[1, t],[0, 1]] for the 2×2 block (generally e^{λt} Σ_j t^j N^j / j!) |
| CREATION_CONSTRUCTION_CYCLE_2_PRIME, p. 2 | the vertex-edge-swap brings rise to dual CBG's of higher orders only if the original CBG is of order ≥ 3 | L(K_3) = K_3 is the only complete dual (constant size: infinite interlinking without growth); for n ≥ 4 L(K_n) is the triangular graph T(n) — (2n−4)-regular on n(n−1)/2 vertices, not complete — and the sizes grow super-exponentially; for n = 2 interlinking dies out after one order |
| WORMPROPAGATION_PRIME, p. 7 | the ▽-algebra … Now consider the Group (G, ▽) | commutative monoid (up to isomorphism), not a group — dim(A ▽ B) = dim A + dim B ≥ dim A, so no B can return a non-empty A to the identity |
| CROSSDL_DERIVATIVES, p. 2 | M = (M_AB, …, M_IE): 31 matrices | the equations use 36 matrices; M_FA, M_FB, M_FC, M_FD, M_FE are missing from the list |


## Code


| package | lines |
|---|---|
| `creation/analysis` | 150 |
| `creation/autodiff` | 1539 |
| `creation/cosmos` | 809 |
| `creation/crossdl` | 978 |
| `creation/drl` | 893 |
| `creation/graph` | 601 |
| `creation/lens` | 114 |
| `creation/mathcheck` | 165 |
| `creation/nn` | 592 |
| `creation/optim` | 368 |
| `creation/report` | 1482 |
| `creation/star` | 840 |
| `creation/utils` | 59 |
| `creation/viz` | 213 |
| `creation/world` | 701 |
| `experiments/` | 3062 |
| `tests/` | 649 |


## Reproduce

```bash
pip install numpy scipy matplotlib networkx reportlab pytest
python -m pytest -q tests
python experiments/run_all.py   # trains intralinks, runs E00–E20, builds the reports
```

Everything runs on CPU (numpy); the full suite takes a few hours on 4 cores. Trained intralink weights are stored in `artifacts/intralinks/` and re-used by the experiments.
