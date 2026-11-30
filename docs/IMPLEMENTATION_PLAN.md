# Implementation plan — Creation: Construction-Cycle 2 (DLStarSystem / DLCosmos)

This file maps every concept of the five source documents in
`Ali-Al-Habsyi/Claude-CCycleI-2` to code in this repository and lists the experiments.

Source documents:

* `FINAL_PROPOSAL__PRIME_FILE_.pdf` (proposal, Algorithms 1–3, DL-StarSystem of order 5, CombPer, lens construction, math checks)
* `CREATION__CONSTRUCTION_CYCLE_2.pdf` (DLClusterSystem, OOE, HypersimplecticDRL, CompletionExpansionDRL, 31/32-node 6th/7th-order learning)
* `CREATION_CONSTRUCTION_CYCLE_2_PRIME.pdf` (DLStarSystemization, combinatoric integration, (−1)-order systems, interlink orders, Cross-DL ring, cross-backpropagation, Clock/StarShock, ring merging, delegation-split)
* `WORMPROPAGATION_PRIME.pdf` (DLCosmos CBG of 3rd order, x_F = (I−H)^{-1}G, WormPropagation, StarPropagation, FunctionalRegressionLoopBootstrapStarSystem, ▽-algebra)
* `CROSSDL_DERIVATIVES.pdf` (3-node interlink-order-1 cosmos with terminal nodes G,H,I, all derivatives, InnerConvergence, OuterConvergence, SGD)

## Library: `creation/`

| Module | Concepts implemented |
|---|---|
| `autodiff/` | Reverse-mode autodiff (`Tensor`), all derivative rules incl. ⊕ (concatenation) and delegation-split (inverse concatenation), conv2d (im2col), conv-transpose, GRU, layer-norm, solve/logdet; forward-mode dual numbers; finite-difference gradient checks |
| `nn/` | Modules: Linear, MLP, Conv1d/2d, ConvTranspose2d, GRU, GLU, low-rank, residual; losses; initialisers |
| `optim/` | SGD/momentum/Nesterov, RMSProp, Adam, AdamW, Adagrad; LR schedules; clipping; generic trainer |
| `world/` | Synthetic *reality* D_f: shared latent factor groups seen through heterogeneous high-dimensional "lenses" (vision image, audio spectrogram, multichannel time series, vector, graph signal). Any node count, any coverage pattern, Sobol-based Bayes floors |
| `graph/` | Complete bidirectional graphs (CBG), vertex–edge swap (line graphs), interlink hierarchies (chain/ring/complete), H-tree, rings, ring merging, ▽-algebra; symbolic generator of cosmos equations and derivative recursions (LaTeX/Markdown) |
| `star/` | DLStarSystem: intralinks (CNN / CNN-RNN / MLP autoencoders), interlinks (linear/MLP/residual/gated/low-rank/CNNRNN families), combinatoric integration over all subsets (CombPer), path (multi-hop) inference, masked fusion for any node count, interlink orders (Y-merge/Y-split nodes), DLStarSystemization (brain sampling) |
| `cosmos/` | DLCosmos equilibrium model on arbitrary graphs (concat ⊕ or sum aggregation), OuterConvergence (fixed point), InnerConvergence (forward-mode sensitivities), adjoint implicit gradient, WormPropagation (random-walk BPTT; finite/∞, looped/loopless, multi-worm), StarPropagation, linear closed form (I−H)^{-1}G, Newton/Gauss–Newton isolated-matrix solver |
| `crossdl/` | Cross-DL ring (clock, StarShock, circular backprop, ring merge), cross-backpropagation schedules on △(A,B,C), DLClusterSystem (hierarchical, learned dataspace distance), FunctionalRegressionLoopBootstrapStarSystem (adjacency learning, loop bootstrap, OLS bias, ▽) |
| `drl/` | PPO, REINFORCE, Q-learning, SARSA(λ), Monte-Carlo exploring starts, exact DP; WalkerDRL/NavigatorDRL traversal env; HypersimplecticDRL; OOE + CompletionExpansionDRL; lens construction by sequential placement (AlphaChip analogy); hyperparametric configuror; Algorithms 1–3 pipeline |
| `lens/` | obs-CNN iterated decomposition, CombPer, entanglement/loss matrices |
| `mathcheck/` | Matrix exponentials, Jordan blocks, Fibonacci matrix, ODE solutions (document's "technicality check"), with errata |
| `analysis/` | NMSE, R², CKA, effective rank, ARI, SHD, MMD, bootstrap CIs, parameter audit |
| `viz/`, `report/` | Figures and README/REPORT/PDF generation |

## Experiments (`experiments/`)

| ID | Topic |
|---|---|
| E01 | World / data nodes, Sobol coverage, Bayes floors |
| E02 | Intralinks (CNN, CNN-RNN, MLP autoencoders) |
| E03 | Pairwise interlinks, link-family variability, asymmetry |
| E04 | Combinatoric integration (all subsets), synergy, multi-hop paths, end-to-end fine-tuning |
| E05 | Node-count variability (3 … 32 nodes) |
| E06 | Interlink orders (vertex–edge swap), few-shot target inference, graph growth |
| E07 | DLCosmos (doc-exact 9-node/36-matrix system): derivatives, WormPropagation, StarPropagation (with latent relaxation), closed form, Newton |
| E07b | DLCosmos capacity: interlink-node width × aggregator (⊕ = concat vs sum) |
| E08 | General N-node, m-order cosmos |
| E09 | Cross-DL ring, cross-backpropagation △, Clock/StarShock, ring merging (two rings of the hierarchical 32-node reality, vs Bayes floors) |
| E10 | DLClusterSystem with 32 nodes (learning to the 6th order) |
| E11 | Functional-regression loop-bootstrap star system, ▽-algebra |
| E12 | DLStarSystemization (brain sampling, learning to 2nd/3rd order) |
| E13 | WalkerDRL / NavigatorDRL (PPO, REINFORCE, Q, SARSA(λ), MC-ES vs exact DP), Algorithms 1–3 |
| E14 | HypersimplecticDRL |
| E15 | OOE + CompletionExpansionDRL: population study over all 32 targets (naive / greedy / exhaustive oracle) + DRL detail |
| E16 | Lens construction by DRL (chip-placement analogy) |
| E17 | obs-CNN entanglement / CombPer |
| E18 | Mathematical technicality checks |
| E19 | Star symmetry: which relabellings of S_5 leave the loss invariant (symmetric data, designated target, real data) |
| E20 | Parameter audit (all learned parameters moved away from start values) |
