# Creation: Construction-Cycle 2 — Implementation and Experimental Report

*Repository: Claude-CCycleI-2-Result1 · source documents: Claude-CCycleI-2 (five PDFs).*

## Abstract

The documents describe a programme of 'omni-observant' learning systems: data nodes observed through lenses, linked by learned intralinks and interlinks in a DL-StarSystem (a complete bidirectional graph), extended by interlink orders, cluster systems and rings, trained by backpropagation, InnerConvergence and WormPropagation over an equilibrium network (DLCosmos), and steered by deep reinforcement learning (Walker/Navigator, Hypersimplectic, Optimal Online Exploration, CompletionExpansion, lens construction). All of these components were implemented from first principles (a numpy autodiff engine included), verified (gradient checks, exact optima, Bayes floors) and evaluated on a synthetic reality with high-dimensional heterogeneous data nodes whose number and interlinks are variable. The headline result is that a held-out data node can be inferred from the others with low test error, close to the irreducible floor of the reality; the remaining experiments quantify every mechanism of the documents and correct several of their mathematical statements.

![Implemented architecture](figures/overview_architecture.png)

## Reading guide

* Errors are normalised mean squared errors, NMSE = Σ‖x̂ − x‖² / Σ‖x − x̄‖² (0 is perfect, 1 is predicting the mean), on held-out test data unless stated otherwise.
* The **Bayes floor** of an inference D_T ← S is the Sobol total-effect share of the latent factors of D_T that no node in S observes, plus the observation-noise share — no estimator can beat it.
* Every experiment is a script `experiments/eXX_*.py`; its numbers are in `results/eXX_*.json`.

## E00 · Learnability calibration of the synthetic reality

Before any experiment, the synthetic reality had to be made *learnable* without becoming trivial. The task D1 ← (D2, D5) (vision from sound + graph) was used as a probe; nine design iterations were measured:


| # | world design | codes / data | test NMSE | Bayes floor | observation |
|---|---|---|---|---|---|
| 1 | entangled lenses (2-layer nets, 3-d groups) | CNN AE (12k) | 0.8760 | 0.0120 | dense random tanh parameter nets entangle all groups; MLP interlink, 12k samples |
| 2 | per-object lenses (exchangeable objects) | PCA (20k) | 0.7550 | 0.0170 | each latent group drives one object, but objects are exchangeable (same parameter ranges) |
| 3 | identifiable objects (own band/region) | PCA (20k) | 0.5200 | 0.0250 | inverse map alone (D2+D5 → latent) improved from 0.240 to 0.065 |
| 4 | + injective parameter nets | MLP AE (20k) | 0.5680 | 0.0300 | train 0.245 vs. test 0.503 (latent): data-limited |
| 5 | deeper / longer link (20k) | MLP AE (20k) | 0.7950 | 0.0300 | memorisation: train 0.017, test 0.79 |
| 6 | 100k simulated samples (3-d groups) | MLP AE (100k) | 0.3150 | 0.0310 | data scaling 20k → 100k: 0.79 → 0.27 (latent) |
| 7 | 2-d groups (100k) | MLP AE (100k) | 0.1530 | 0.0470 |  |
| 8 | 1-d groups (100k) | MLP AE (100k) | 0.1410 | 0.1410 | reaches the Bayes floor (private factors 14 % of variance) |
| 9 | final: 1-d groups, private scale 0.03 | MLP AE (100k) | 0.0450 | 0.0245 | 4k-step link in 16 s; other targets: D2 0.0086/0.0066, D3 0.018/0.014, D4 0.0032/0.0026 |

![E00 · learnability calibration](figures/e00_calibration.png)

**Findings.** (i) Lenses whose objects are *exchangeable* make the inverse map multi-valued: the inverse regression error fell from 0.240 to 0.065 once every latent group owned its own region of the sensor. (ii) With 20k samples a deeper link memorises (train 0.017 vs test 0.79); 100k simulated samples cut the error from 0.79 to 0.27 — data, not capacity, was the bottleneck. (iii) The intrinsic dimension of the latent groups is the decisive knob: with scalar groups the pipeline reaches the Bayes floor (0.141 vs 0.141). The final world (scalar groups, private scale 0.03) brings D1 ← (D2, D5) to 0.045 against a floor of 0.0245.

## E01 · Reality D_f and the data nodes of the DL-StarSystem

The reality D_f has six scalar latent factor groups g0…g5. Each data node observes three of them through a nonlinear, high-dimensional lens (total observation dimension 3,584); every latent group drives one *object* of each sensor that sees it (a blob, a chirp, an oscillator, a graph source, a sub-network), and leaks into the other objects with entanglement ε = 0.25. Data: 20,000 raw training samples, 80,000 further simulated samples kept only as codes, 2,000 validation and 2,000 test samples.


| node | lens | shape | dimension | groups seen | private dim | noise | cost |
|---|---|---|---|---|---|---|---|
| D1 | image | 32×32 | 1,024 | g0, g1, g2 | 2 | 0.02 | 1.0 |
| D2 | spectrogram | 32×32 | 1,024 | g1, g3, g4 | 2 | 0.02 | 1.5 |
| D3 | timeseries | 64×8 | 512 | g0, g3, g5 | 2 | 0.02 | 1.0 |
| D4 | vector | 512 | 512 | g2, g4, g5 | 2 | 0.02 | 0.5 |
| D5 | graph | 512 | 512 | g0, g2, g4 | 2 | 0.02 | 2.5 |

![E01 · realisations of the five data nodes](figures/e01_samples.png)
Sobol total-effect shares of the latent groups (the sum exceeds 1 because objects interact):


| node | g0 | g1 | g2 | g3 | g4 | g5 | private |
|---|---|---|---|---|---|---|---|
| D1 | 0.468 | 0.538 | 0.671 |  |  |  | 0.023 |
| D2 |  | 0.238 |  | 0.409 | 0.490 |  | 0.006 |
| D3 | 0.586 |  |  | 0.340 |  | 0.583 | 0.014 |
| D4 |  |  | 0.280 |  | 0.373 | 0.338 | 0.002 |
| D5 | 0.356 |  | 0.365 |  | 0.777 |  | 0.002 |

![E01 · coverage and Sobol shares](figures/e01_coverage_sobol.png)
![E01 · Bayes floors of all 75 combinatoric integrations](figures/e01_floors.png)

**Findings.** No single node can be inferred well from any other single node: the best single-source floor per target is D1 0.542, D2 0.581, D3 0.788, D4 0.355, D5 0.351, whereas the floors of the full integration are D1 0.0237, D2 0.0068, D3 0.0143, D4 0.0026, D5 0.0021. Inference therefore *requires* combinatoric integration — the documents' D1 ← (D2, D3, …).

## E02 · Intralinks (CNN, CNN-RNN, MLP autoencoders)

Each data node is an intralink vertex: an autoencoder from the order −1 observation to an order-0 code (16 dimensions) and back. Vision and sound use convolutional encoders/transposed-convolution decoders, the time series a Conv1d → GRU encoder (CNN-RNN), vector and graph nodes dense networks.


| node | lens | architecture | input dim | code dim | parameters | test NMSE | p95 per-sample | code eff. rank | train s |
|---|---|---|---|---|---|---|---|---|---|
| D1 | image | cnn | 1,024 | 16 | 731,921 | 0.0015 | 0.0026 | 14.60 | 842 |
| D2 | spectrogram | cnn | 1,024 | 16 | 731,921 | 0.0013 | 0.0015 | 9.04 | 846 |
| D3 | timeseries | cnnrnn | 512 | 16 | 719,536 | 0.0009 | 0.0013 | 12.70 | 386 |
| D4 | vector | mlp | 512 | 16 | 799,760 | 0.0007 | 0.0008 | 8.31 | 100 |
| D5 | graph | mlp | 512 | 16 | 799,760 | 0.0006 | 0.0008 | 10.46 | 132 |

![E02 · intralink learning curves](figures/e02_curves.png)
![E02 · reconstructions on the test split](figures/e02_reconstructions.png)

**Findings.** All five intralinks compress 1024, 1024, 512, 512, 512-dimensional observations into 16-dimensional codes with test NMSE between 0.0006 and 0.0015. The codes use an effective rank of 8.3–14.6 of 16 dimensions, close to the 3 latent factors + 2 private factors each node sees. Parameter audit: 100 tensors, 3,782,898 parameters, 0 unchanged, 100.00% of entries moved.

## E03 · Interlinks and the variability of interlinks

All 20 directed links D_i → D_j were trained with six interlink families (the variability of interlinks).


| family | mean data NMSE | median | mean latent NMSE | mean gap to floor | parameters (20 links) | train s | Spearman vs floor |
|---|---|---|---|---|---|---|---|
| linear | 0.7891 | 0.8134 | 0.7292 | 0.0837 | 5,440 | 10 | 0.947 |
| mlp | 0.7555 | 0.7887 | 0.6826 | 0.0501 | 1,505,600 | 324 | 0.972 |
| resmlp | 0.7556 | 0.7889 | 0.6823 | 0.0502 | 10,706,240 | 1256 | 0.972 |
| gated | 0.7555 | 0.7889 | 0.6825 | 0.0502 | 2,888,000 | 246 | 0.972 |
| lowrank | 0.7576 | 0.7906 | 0.6874 | 0.0523 | 92,480 | 49 | 0.974 |
| cnnrnn | 0.7553 | 0.7889 | 0.6822 | 0.0500 | 2,525,120 | 497 | 0.969 |

Data-space test NMSE of the best family (**cnnrnn**), row → column:


| from \ to | D1 | D2 | D3 | D4 | D5 |
|---|---|---|---|---|---|
| D1 | – | 0.940 | 0.835 | 0.759 | 0.912 |
| D2 | 0.939 | – | 0.945 | 0.658 | 0.655 |
| D3 | 0.853 | 0.732 | – | 0.703 | 1.058 |
| D4 | 0.819 | 0.629 | 0.901 | – | 0.372 |
| D5 | 0.570 | 0.628 | 0.836 | 0.362 | – |

![E03 · pairwise NMSE for six interlink families](figures/e03_pairwise_families.png)
![E03 · achieved vs Bayes floor, and the asymmetry of predictability](figures/e03_floor_asymmetry.png)
![E03 · the DL-StarSystem of the 5th order coloured by link quality](figures/e03_star_graph.png)
![E03 · interlink families](figures/e03_families.png)

**Findings.** Predictability is strongly *directed*: the asymmetry NMSE(i→j) − NMSE(j→i) of the learned links follows the asymmetry of the Bayes floors (Spearman ρ = 0.988). Every family ranks the 20 links like the floors (ρ between 0.95 and 0.97). The linear family is clearly worst (0.7891): single links need nonlinear inverse-and-render maps. All nonlinear families end within 0.0023 of each other because single-source inference is limited by the floor, not by capacity — the low-rank family reaches this with 92,480 parameters versus 10,706,240 for the residual MLP.

## E04 · Combinatoric integration, paths and the headline inference errors

For every target node and every non-empty subset of the other four nodes a fusion interlink was trained (5 × 15 = 75 integrations, 100k training codes each), then the full integration of every target was tuned end-to-end through the target decoder on the data-space loss.

### Headline: full integration D_T ← (all other nodes), test split


| target | sources | NMSE before tuning | **test NMSE** | 95% CI | Bayes floor | ratio to floor | p95 per-sample |
|---|---|---|---|---|---|---|---|
| D1 | D2 + D3 + D4 + D5 | 0.0367 | 0.0316 | [0.0299, 0.0334] | 0.0237 | 1.34 | 0.1028 |
| D2 | D1 + D3 + D4 + D5 | 0.0084 | 0.0081 | [0.0079, 0.0084] | 0.0068 | 1.20 | 0.0203 |
| D3 | D1 + D2 + D4 + D5 | 0.0174 | 0.0171 | [0.0165, 0.0177] | 0.0143 | 1.19 | 0.0410 |
| D4 | D1 + D2 + D3 + D5 | 0.0032 | 0.0030 | [0.0029, 0.0031] | 0.0026 | 1.16 | 0.0056 |
| D5 | D1 + D2 + D3 + D4 | 0.0035 | 0.0032 | [0.0030, 0.0034] | 0.0021 | 1.52 | 0.0098 |

![E04 · full integration vs Bayes floor](figures/e04_full_integration.png)
![E04 · inferred data nodes (truth / full integration / single source)](figures/e04_inferred_examples.png)
### All 75 integrations


| nodes in S | models | mean test NMSE | median | mean floor | mean ratio to floor |
|---|---|---|---|---|---|
| 1 | 20 | 0.7552 | 0.7887 | 0.7054 | 1.07 |
| 2 | 30 | 0.4212 | 0.4057 | 0.3919 | 1.17 |
| 3 | 20 | 0.1425 | 0.0176 | 0.1309 | 1.37 |
| 4 | 5 | 0.0138 | 0.0084 | 0.0099 | 1.38 |

The eight best integrations:


| integration | test NMSE | floor | latent NMSE |
|---|---|---|---|
| D4<-D3+D5 | 0.0030 | 0.0026 | 0.0090 |
| D4<-D2+D3+D5 | 0.0031 | 0.0026 | 0.0091 |
| D4<-D1+D2+D3+D5 | 0.0032 | 0.0026 | 0.0092 |
| D4<-D1+D3+D5 | 0.0032 | 0.0026 | 0.0093 |
| D4<-D1+D2+D3 | 0.0034 | 0.0026 | 0.0096 |
| D5<-D1+D2+D3+D4 | 0.0035 | 0.0021 | 0.0039 |
| D5<-D3+D4 | 0.0035 | 0.0021 | 0.0039 |
| D5<-D1+D4 | 0.0035 | 0.0021 | 0.0041 |

![E04 · test NMSE and ratio to the floor for every integration](figures/e04_subsets.png)
![E04 · achieved vs floor](figures/e04_floor_scatter.png)
![E04 · pair synergy](figures/e04_synergy.png)
![E04 · multi-hop inference of D1](figures/e04_paths_D1.png)

**Findings.** (i) The achieved errors of all 75 integrations follow the Bayes floors (Spearman ρ = 0.985): the networks discover *which* combinations are informative. (ii) Full integration reaches test NMSE D1 0.0316, D2 0.0081, D3 0.0171, D4 0.0030, D5 0.0032 — within a factor 1.16–1.52 of the irreducible floor. (iii) 23 node pairs are complementary (synergy > 0.05) and 7 redundant (< −0.05). (iv) Multi-hop chains D_a → D_b → D_T beat the direct single link in 0% of the 60 cases, while fusing (D_a, D_b) is at least as good as both in 88% — inference should integrate, not relay.

## E05 · Variability of the data-node count (3 → 32)

A 32-node reality with random coverage (38 scalar groups, 256-dimensional vector/graph lenses) is grown node by node. For every system size one masked-fusion network — amortised over all 2^(N−1) − 1 subsets — infers three targets.


| N | target | test NMSE | Bayes floor | target groups covered | parameters | train s |
|---|---|---|---|---|---|---|
| 3 | D1 | 1.0320 | 0.9990 | 0.00 | 554,512 | 80 |
| 3 | D2 | 1.0240 | 0.9949 | 0.00 | 554,512 | 86 |
| 3 | D3 | 1.0285 | 1.0062 | 0.00 | 554,512 | 92 |
| 4 | D1 | 0.6957 | 0.6661 | 0.33 | 563,216 | 90 |
| 4 | D2 | 1.0241 | 0.9949 | 0.00 | 563,216 | 82 |
| 4 | D3 | 1.0272 | 1.0062 | 0.00 | 563,216 | 87 |
| 5 | D1 | 0.6960 | 0.6661 | 0.33 | 571,920 | 93 |
| 5 | D2 | 1.0235 | 0.9949 | 0.00 | 571,920 | 91 |
| 5 | D3 | 1.0277 | 1.0062 | 0.00 | 571,920 | 93 |
| 6 | D1 | 0.6960 | 0.6661 | 0.33 | 580,624 | 130 |
| 6 | D2 | 0.9311 | 0.9383 | 0.33 | 580,624 | 133 |
| 6 | D3 | 1.0280 | 1.0062 | 0.00 | 580,624 | 132 |
| 8 | D1 | 0.6957 | 0.6661 | 0.33 | 598,032 | 121 |
| 8 | D2 | 0.9315 | 0.9383 | 0.33 | 598,032 | 134 |
| 8 | D3 | 1.0287 | 1.0062 | 0.00 | 598,032 | 137 |
| 12 | D1 | 0.6990 | 0.6661 | 0.33 | 632,848 | 241 |
| 12 | D2 | 0.5411 | 0.5004 | 0.67 | 632,848 | 246 |
| 12 | D3 | 0.6742 | 0.6385 | 0.33 | 632,848 | 154 |
| 16 | D1 | 0.3855 | 0.3667 | 0.67 | 667,664 | 148 |
| 16 | D2 | 0.5504 | 0.5004 | 0.67 | 667,664 | 143 |
| 16 | D3 | 0.6744 | 0.6385 | 0.33 | 667,664 | 156 |
| 24 | D1 | 0.0066 | 0.0031 | 1.00 | 737,296 | 141 |
| 24 | D2 | 0.5439 | 0.5004 | 0.67 | 737,296 | 121 |
| 24 | D3 | 0.0046 | 0.0024 | 1.00 | 737,296 | 110 |
| 32 | D1 | 0.0066 | 0.0031 | 1.00 | 806,928 | 110 |
| 32 | D2 | 0.0137 | 0.0016 | 1.00 | 806,928 | 131 |
| 32 | D3 | 0.0040 | 0.0024 | 1.00 | 806,928 | 148 |

Amortised (masked) vs dedicated integration model on the full source set:


| N | target | masked fusion | dedicated MLP |
|---|---|---|---|
| 5 | D1 | 0.6960 | 0.6970 |
| 12 | D1 | 0.6990 | 0.7028 |

Combinatorial growth of the star system:


| N | directed links | subsets per target | simple paths per target | 1st-order interlink nodes | 2nd-order interlink nodes |
|---|---|---|---|---|---|
| 3 | 6 | 3 | 4 | 3 | 3 |
| 4 | 12 | 7 | 15 | 6 | 12 |
| 5 | 20 | 15 | 64 | 10 | 30 |
| 6 | 30 | 31 | 325 | 15 | 60 |
| 8 | 56 | 127 | 13,699 | 28 | 168 |
| 12 | 132 | 2,047 | 108,505,111 | 66 | 660 |
| 16 | 240 | 32,767 | 3,554,627,472,075 | 120 | 1,680 |
| 24 | 552 | 8,388,607 | 70,273,067,330,330,098,091,155 | 276 | 6,072 |
| 32 | 992 | 2,147,483,647 | 22,351,992,892,002,478,779,546,727,925,504,731 | 496 | 14,880 |

![E05 · error, combinatorics and cost vs data-node count](figures/e05_nodecount.png)

**Findings.** The error falls as nodes are added exactly when the new nodes cover more of the target's latent groups (D1: 1.032 at N = 3 → 0.0066 at N = 32); while coverage is unchanged the error stays flat, so adding uninformative nodes costs nothing. The mean gap to the Bayes floor is 0.0228; the largest is D2 at N = 16 (0.5504 vs 0.5004), where the one amortised network must serve 32,767 subsets. On the full source set the amortised network matches dedicated models (N = 5: 0.6960 vs 0.6970, N = 12: 0.6990 vs 0.7028). One network replaces up to 2,147,483,647 subset-specific models, which makes combinatoric integration feasible for large star systems.

## E06 · Interlink orders (vertex–edge swap)

Interlink nodes [a ↔ b] (Y-merge/Y-split autoencoders) are built on top of the order-0 codes of {D2, D3, D4, D5}, order after order, with chain, ring or complete (vertex–edge swap) pairing — without any target labels. D1 is then inferred from all nodes up to order K with few labelled samples.


| topology | labelled samples | order ≤ 0 | ≤ 1 | ≤ 2 | ≤ 3 |
|---|---|---|---|---|---|
| chain | 100 | 0.8610 | 0.9141 | 0.8994 | 0.8602 |
| chain | 1,000 | 0.4051 | 0.4055 | 0.3960 | 0.3947 |
| chain | 100,000 | 0.0473 | 0.0480 | 0.0476 | 0.0448 |
| ring | 100 | 0.8610 | 0.9035 | 0.8824 | 0.8933 |
| ring | 1,000 | 0.4051 | 0.4062 | 0.3878 | 0.3784 |
| ring | 100,000 | 0.0473 | 0.0479 | 0.0469 | 0.0436 |
| complete | 100 | 0.8610 | 0.8789 | 0.8811 | 0.8661 |
| complete | 1,000 | 0.4051 | 0.3998 | 0.3746 | 0.3605 |
| complete | 100,000 | 0.0473 | 0.0438 | 0.0411 | 0.0424 |


| topology | nodes per order | parent reconstruction NMSE by order | fit s |
|---|---|---|---|
| chain | 4, 3, 2, 1 | 1: 0.010, 2: 0.012, 3: 0.011 | 48 |
| ring | 4, 4, 4, 4 | 1: 0.009, 2: 0.012, 3: 0.011 | 89 |
| complete | 4, 6, 12, 24 | 1: 0.009, 2: 0.012, 3: 0.010 | 262 |

Vertices of the k-th vertex–edge swap L^k(K_n) of a CBG of order n (exact):


| CBG | k=0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| K2 | 2 | 1 | 0 |  |  |  |
| K3 | 3 | 3 | 3 | 3 | 3 | 3 |
| K4 | 4 | 6 | 12 | 36 | 180 | 1,620 |
| K5 | 5 | 10 | 30 | 150 | 1,350 | 22,950 |
| K6 | 6 | 15 | 60 | 420 | 5,460 | 136,500 |
| K7 | 7 | 21 | 105 | 945 | 16,065 | 530,145 |

![E06 · few-shot inference with interlink orders](figures/e06_orders_fewshot.png)
![E06 · growth of interlink orders and retained information](figures/e06_growth.png)

**Findings.** Graph theory: only K3 is its own dual (constant width — infinite interlinking without growth); for n ≥ 4 the k-th order has super-exponentially many interlink nodes, and for n = 2 interlinking dies out. Learning: with 100 labelled samples the best configuration is chain up to order 3 (NMSE 0.8602 vs 0.8610 with order-0 codes only); with 1,000 labelled samples the best configuration is complete up to order 3 (NMSE 0.3605 vs 0.4051 with order-0 codes only); with 100,000 labelled samples the best configuration is complete up to order 2 (NMSE 0.0411 vs 0.0473 with order-0 codes only).

## E07 · DLCosmos, InnerConvergence, WormPropagation, StarPropagation

The exact system of CROSSDL_DERIVATIVES: data nodes A, C, E (codes of D1, D2, D5), latent first-order interlink nodes B, D, F, terminal (order −1) views G, H, I; 36 link matrices (the document lists 31 and omits M_FA … M_FE). Unobserved nodes are the fixed point x_U = F_U(x_U, x_O) (OuterConvergence).

### Derivatives


| check | value |
|---|---|
| adjoint implicit gradient vs finite differences (max abs error) | 6.43e-11 |
| largest gradient entry | 0.0086 |
| forward-mode InnerConvergence vs adjoint (directional derivative) | 9.04e-13 |
| OuterConvergence iterations / adjoint iterations / InnerConvergence iterations | 29 / 26 / 28 |
| spectral radius of ∂F_U/∂x_U at the fixed point | 0.400 |

WormPropagation gradients compared with the exact implicit gradient:


| worm | length | cosine to implicit gradient | relative error |
|---|---|---|---|
| looped | 2 | 0.91480 | 0.4024 |
| looped | 4 | 0.91809 | 0.3950 |
| looped | 8 | 0.95469 | 0.2908 |
| looped | 16 | 0.98434 | 0.1629 |
| looped | 32 | 0.99652 | 0.0700 |
| looped | 64 | 0.99842 | 0.0347 |
| looped | 128 | 0.99995 | 0.0068 |
| looped | 256 | 1.00000 | 0.0002 |
| loopless | 2 | 0.91480 | 0.4024 |
| loopless | 4 | 0.92563 | 0.3760 |
| loopless | 8 | 0.94919 | 0.2927 |
| loopless | 16 | 0.94919 | 0.2927 |
| loopless | 32 | 0.94919 | 0.2927 |
| loopless | 64 | 0.94919 | 0.2927 |
| loopless | 128 | 0.94919 | 0.2927 |
| loopless | 256 | 0.94919 | 0.2927 |

![E07 · WormPropagation converges to the exact gradient](figures/e07_worm_gradients.png)
Consistency gradients of the links into the latent nodes, at the latent fixed point (0 relaxation steps) and after energy relaxation of the latent states:


| relaxation steps | consistency energy | ‖∇ M_{·→latent}‖ | ‖∇ M_{·→data}‖ |
|---|---|---|---|
| 0 | 1.8445 | 4.57e-14 | 0.3035 |
| 1 | 1.7840 | 0.0166 | 0.3008 |
| 3 | 1.7497 | 0.0330 | 0.3016 |
| 10 | 1.7370 | 0.0457 | 0.3040 |
| 30 | 1.7359 | 0.0482 | 0.3049 |

### Training methods (1500 steps each, random observation masks)


| aggregator / method | mean LOO code NMSE | D1 ← (D2, D5) data | D2 ← (D1, D5) data | D5 ← (D1, D2) data | s | worm fallbacks | final ρ | parameters |
|---|---|---|---|---|---|---|---|---|
| concat/implicit | 0.6880 | 0.6903 | 0.5160 | 0.4982 | 116 | 0 | 0.898 | 4,458 |
| concat/worm | 0.6836 | 0.6918 | 0.5149 | 0.4869 | 40 | 0 | 0.956 | 4,458 |
| concat/worm_loopless | 0.7299 | 0.7884 | 0.5570 | 0.5455 | 22 | 0 | 0.974 | 4,458 |
| concat/unrolled | 0.6863 | 0.6892 | 0.5179 | 0.4913 | 26 | 0 | 0.976 | 4,458 |
| concat/starprop | 1.0779 | 1.2158 | 0.8225 | 0.8901 | 106 | 0 | 1.018 | 4,458 |
| concat/consistency | 1.0755 | 1.2152 | 0.8226 | 0.8786 | 159 | 0 | 1.005 | 4,458 |
| sum/implicit | 0.6052 | 0.5566 | 0.4725 | 0.4116 | 276 | 416 | 0.839 | 18,090 |
| sum/worm | 0.6184 | 0.5968 | 0.4731 | 0.4184 | 32 | 0 | 0.968 | 18,090 |
| sum/consistency | 1.4576 | 1.8006 | 1.3133 | 1.2558 | 74 | 0 | 1.013 | 18,090 |
| direct fusion (E04, MLP) | – | 0.0406 | 0.4411 | 0.0043 |  |  |  |  |

![E07 · training curves, wall-clock and spectral radius](figures/e07_training.png)
![E07 · leave-one-out inference through the cosmos fixed point](figures/e07_inference.png)
Gauss–Newton on the consistency objective (1024 fully observed samples per iteration):


| iteration | consistency loss | val LOO code NMSE | fixed point converged |
|---|---|---|---|
| 0 | – | 1.0608 | – |
| 1 | 0.6230 | 1.2062 | 1.00 |
| 2 | 0.5740 | 1.5182 | 0.67 |
| 3 | 0.5682 | 2.0881 | 0.00 |
| 4 | 0.5545 | 2.9807 | 0.00 |
| 5 | 0.5557 | 3.4017 | 0.00 |
| 6 | 0.5397 | 4.0752 | 0.00 |

Linear cosmos: closed form x_U = (I − H)^(-1) G vs iteration, max abs difference 1.74e-12; its LOO code NMSE 0.8724.

### Matrix algebra (generated, see `docs/matrix_algebra/`)


| system | nodes | matrices | sensitivity equations | terms |
|---|---|---|---|---|
| doc_exact | 9 | 36 | 324 | 1,296 |
| first_order_n3 | 6 | 30 | 180 | 900 |
| first_order_n4 | 10 | 90 | 900 | 8,100 |
| first_order_n5 | 15 | 210 | 3,150 | 44,100 |
| first_order_n6 | 21 | 420 | 8,820 | 176,400 |
| first_order_n7 | 28 | 756 | 21,168 | 571,536 |
| second_order_n3 | 9 | 72 | 648 | 5,184 |


**Findings.** Three independent derivative computations agree to machine precision (finite differences 6.43e-11, forward-mode vs adjoint 9.04e-13). At length 256 the looped worm's gradient has cosine 1.0000 to the exact implicit gradient, the loopless worm only 0.9492: a loopless worm visits each node once, so it truncates the chain of dependencies. The documents' 'infinite loopless converges' therefore holds only for looped worms. Consistency training (the all-towards-one regression behind StarPropagation and Newton–Raphson) gives the links *into* the latent interlink nodes a gradient of exactly 4.57e-14 when the latent states sit at their fixed point, because their residual vanishes identically. Relaxing the latent states on the consistency energy (0 → 30 steps lowers it from 1.8445 to 1.7359) makes that gradient 0.0482, so every matrix learns. Both methods use this relaxation here. The best training method is sum/implicit (mean LOO code NMSE 0.6052). Methods that fit the consistency (pseudo-likelihood) objective infer worse than methods that differentiate through the fixed point (concat/starprop 1.0779, concat/consistency 1.0755, sum/consistency 1.4576 vs concat/implicit 0.6880, concat/worm 0.6836, concat/unrolled 0.6863). Making every node predictable from its neighbours is not the same as making the fixed point reproduce a held-out node. Summing messages beats the document's concatenation (implicit: 0.6052 vs 0.6880). Under ⊕ = concatenation, each in-neighbour writes only its own block of a node's state, so each source gets only a few tanh units of an interlink node. Gauss–Newton (Newton–Raphson on isolated matrices) lowers the consistency loss from 0.6230 to 0.5397, but the leave-one-out inference error rises from 1.0608 to 4.0752 and the fixed point converges for only 0.00 of the observation patterns. The consistency optimum is not the inference optimum: fitting each node to its neighbours ignores the stability of the joint fixed point. Even the best equilibrium network, whose links are single matrices, stays well above the direct MLP fusion of E04. E07b measures how much of that gap is capacity.

## E07b · Capacity of the DLCosmos: interlink width × aggregator

The document-exact cosmos of E07 (A, C, E + B, D, F + G, H, I; 36 matrices) with varied interlink-node width (⊕ = concat: w ∈ {30, 64, 128}; ⊕ = sum: w ∈ {16, 30, 64}), trained 1500 steps (batch 128) with the implicit gradient. A summing node receives a full matrix from every in-neighbour, a concatenating node only a block, so the two aggregators are compared at equal parameter counts.


| ⊕ | interlink width | parameters | mean LOO code NMSE | D1 data | D2 data | D5 data | final ρ | worm fallbacks | s |
|---|---|---|---|---|---|---|---|---|---|
| concat | 30 | 4,458 | 0.6881 | 0.6987 | 0.5110 | 0.4851 | 0.946 | 1 | 144 |
| concat | 64 | 10,152 | 0.6829 | 0.6866 | 0.5186 | 0.4788 | 0.980 | 92 | 177 |
| concat | 128 | 28,440 | 0.6777 | 0.6638 | 0.5060 | 0.4861 | 0.998 | 230 | 267 |
| sum | 16 | 10,152 | 0.6269 | 0.6094 | 0.4704 | 0.4225 | 0.844 | 68 | 142 |
| sum | 30 | 18,090 | 0.6161 | 0.6034 | 0.4724 | 0.3888 | 0.963 | 160 | 191 |
| sum | 64 | 47,160 | 0.6196 | 0.5964 | 0.4732 | 0.4186 | 0.966 | 380 | 261 |
| direct fusion (E04) | – | – | – | 0.0406 | 0.4411 | 0.0043 |  |  |  |

![E07b · cosmos capacity vs interlink width and aggregator](figures/e07b_capacity.png)

**Findings.** With ⊕ = concat, widening the interlink nodes from 30 to 128 (4,458 → 28,440 parameters) changes the mean LOO code NMSE only from 0.6881 to 0.6777, while the final spectral radius rises from 0.946 to 0.998 and the WormPropagation fallbacks from 1 to 230. With ⊕ = sum, widening the interlink nodes from 16 to 64 (10,152 → 47,160 parameters) changes the mean LOO code NMSE only from 0.6269 to 0.6196, while the final spectral radius rises from 0.844 to 0.966 and the WormPropagation fallbacks from 68 to 380. At equal size (10,152 parameters) summing beats concatenating (0.6269 vs 0.6829): the delegation split, not the parameter count, is what costs accuracy. The best configuration (sum, w = 30) reaches data NMSE D1 0.6034 (14.9× the direct fusion), D2 0.4724 (1.1× the direct fusion), D5 0.3888 (90.5× the direct fusion). Training drives the equilibrium towards the edge of contraction (final ρ between 0.844 and 0.998, highest for the widest nodes), so the gain of each node, not the width, bounds what the equilibrium can represent. More parameters only make the fixed point harder to reach. Closing the gap to MLP fusion would need richer links, not wider nodes.

## E08 · General N-link DLCosmos of the m-th interlink order

The N-link DLCosmos of the m-th interlink order is built and trained for N ∈ {3, 4, 5} and m ∈ {0, 1, 2} (implicit gradient with WormPropagation fallback; leave-one-out inference of every data node).


| N | m | connectivity | nodes | matrices | parameters | LOO code NMSE | solver iters | converged | fallbacks | final ρ | sensitivity eqs | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0 | complete | 3 | 6 | 1,584 | 0.6412 | 2.0 | 1.00 | 0 | 0.839 | 18 | 6 |
| 3 | 1 | complete | 6 | 30 | 7,776 | 0.6230 | 202.3 | 0.67 | 57 | 0.792 | 180 | 51 |
| 3 | 2 | hierarchical | 9 | 42 | 10,896 | 0.6239 | 215.7 | 0.67 | 79 | 0.798 | 378 | 99 |
| 4 | 0 | complete | 4 | 12 | 3,136 | 0.3566 | 2.0 | 1.00 | 10 | 0.957 | 48 | 13 |
| 4 | 1 | complete | 10 | 90 | 23,200 | 0.3158 | 154.2 | 1.00 | 114 | 0.959 | 900 | 308 |
| 4 | 2 | hierarchical | 22 | 180 | 46,432 | 0.3203 | 400.0 | 0.00 | 167 | 0.810 | 3,960 | 864 |
| 5 | 0 | complete | 5 | 20 | 5,200 | 0.3540 | 2.0 | 1.00 | 26 | 0.927 | 100 | 27 |
| 5 | 1 | complete | 15 | 210 | 54,000 | 0.3144 | 106.6 | 1.00 | 410 | 1.028 | 3,150 | 672 |
| 5 | 2 | hierarchical | 45 | 540 | 138,960 | 0.3456 | 115.0 | 1.00 | 772 | 1.162 | 24,300 | 1818 |

![E08 · general N-link, m-order cosmos](figures/e08_cosmos_general.png)

**Findings.** The general construction works for every N and m without hand-derived algebra; the sensitivity equations grow from 18 to 24,300. More data nodes help most: the order-0 cosmos goes from LOO NMSE 0.641 (N = 3) to 0.357 (N = 4) and 0.354 (N = 5). First-order interlink nodes lower the error for every N (N = 3: 0.641 → 0.623, N = 4: 0.357 → 0.316, N = 5: 0.354 → 0.314). Second-order interlink nodes bring no further gain (N = 3: 0.624, N = 4: 0.320, N = 5: 0.346) at 2.5× the training time. The deeper latent hierarchy also makes the fixed point harder to reach: N = 3, m = 2 converges for 0.67 of the evaluation patterns with 79 WormPropagation fallbacks during training, N = 4, m = 2 converges for 0.00 of the evaluation patterns with 167 WormPropagation fallbacks during training, N = 5, m = 2 converges for 1.00 of the evaluation patterns with 772 WormPropagation fallbacks during training. The worm fallback is exercised exactly as the documents intend ('WormPropagation as constant back-up for when things go wrong'). Training can leave the contraction regime (final spectral radius 1.03 for N = 5, m = 1, 1.16 for N = 5, m = 2), where a unique fixed point is no longer guaranteed.

## E09 · Cross-DL ring, cross-backpropagation, ring merging

A. The Cross-DL ring D1 → D2 → D3 → D4 → D5 → D1 with four training schedules and equal per-link budgets:


| schedule | mean link NMSE (test) |
|---|---|
| joint | 0.6650 |
| clock | 0.6652 |
| starshock | 0.6651 |
| circular | 0.7403 |

B. Cross-backpropagation on △(D1, D2, D5): mean test NMSE over the directed pairs each solution covers:


| solution | mean pair NMSE |
|---|---|
| joint | 0.6784 |
| cycle | 0.6790 |
| split_A | 0.6703 |
| split_B | 0.6719 |
| split_C | 0.6962 |
| circular | 0.7449 |
| pool | 0.6811 |

C. Merging two pre-trained 6-node rings of the hierarchical 32-node reality (ring A: clusters 0–1, ring B: clusters 2–3; figure eight: ring B' shares node C1N1 with ring A). Inference from 4 nodes of ring A to 4 nodes of ring B, decoded to data space:


| merge | cross-ring reachable | new links | cross-ring data NMSE | gap to Bayes floor | mean hops |
|---|---|---|---|---|---|
| direct links (reference) | yes | 16 | 0.7574 | 0.0441 | 1.00 |
| separate | no | – | – (mean predictor: 1.0) | – | – |
| bridge-1 | yes | 2 | 1.0586 | 0.3453 | 4.50 |
| bridge-3 | yes | 6 | 0.9268 | 0.2135 | 2.62 |
| complete | yes | 68 | 0.7564 | 0.0431 | 1.00 |
| figure-eight | yes | 0 | 1.1282 | 0.4149 | 4.00 |

![E09 · ring schedules, two-way inference, triangle solutions](figures/e09_ring_triangle.png)
![E09 · ring merging](figures/e09_ring_merging.png)

**Findings.** Combining the clockwise and counter-clockwise arcs is worse than the better single arc by 0.0201 NMSE on average: in this reality the longer arc adds more error than independent information, so two-way inference should weight the arcs instead of averaging them. The best ring schedule is joint (0.6650; code-space link errors, bounded below by the information two neighbouring nodes share). Circular back-propagation, which trains every link through the whole loop, gives 0.7403 against 0.6650 for joint per-link training. Composing a link with the rest of the ring adds the error of every other link to its training signal. On the triangle, mean pooling gives 0.6811 against 0.6703 for the best single solution. Merging rings: the information shared across the two rings is small (mean Bayes floor 0.7133). The best merge is complete (0.7564 at 1.0 hops); the worst is figure-eight (1.1282 at 4.0 hops). Direct cross-ring links reach 0.7574. Long multi-hop paths through rings trained for other pairs lose the weak shared signal, and a single bridge can be worse than predicting the mean. Merging must lay interlinks densely enough to keep the hop count near one.

## E10 · DLClusterSystem: learning to the 6th order with 32 nodes

32 data nodes in 8 clusters with a hidden hierarchy (cluster, pair, quad and global latent groups). The dataspace distance is learned from mutual predictability; agglomerative clustering yields the merge tree. With 32 = 2^5 data nodes a balanced H-tree has five merge levels above the intralinks. Counting the intralink (observation → code) as the first 'learning', its root is the documents' 'learning to the 6th order'.


| level | adjusted Rand index |
|---|---|
| clusters (8) | 0.494 |
| pairs (4) | 1.000 |
| quads (2) | 1.000 |

Information retained by interlink nodes of the k-th order (NMSE of reconstructing a leaf code from its k-th ancestor):


| order k | learned tree | balanced H-tree |
|---|---|---|
| 1 | 0.0140 | 0.0114 |
| 2 | 0.0412 | 0.0300 |
| 3 | 0.0988 | 0.0756 |
| 4 | 0.1745 | 0.1675 |
| 5 | 0.2414 | 0.3764 |
| 6 | 0.3310 | – |
| 7 | 0.3895 | – |
| 8 | 0.4691 | – |

Inferring a node from three others (ridge, test R²):


| sources | mean R² |
|---|---|
| cluster_mates | 0.798 |
| pair_mates | 0.421 |
| random_far | 0.203 |
| all_others | 0.820 |

![E10 · learned dataspace distance, recovered tree, retention by order](figures/e10_cluster.png)
![E10 · neighbourhoods](figures/e10_neighbourhoods.png)

**Findings.** The learned dataspace distance recovers the hidden hierarchy (ARI clusters (8) 0.49, pairs (4) 1.00, quads (2) 1.00). Three cluster-mates predict a node far better than three distant nodes, so the cluster system tells the inference where to look. Information decays with the interlink order but is not lost at once: learning up to order 8 on the learned tree.

## E11 · Functional-regression loop-bootstrap star system and the ▽-algebra

The cyclic system X1 = f1(X5, X4, ε1), …, X6 = f6(X4, X5, ε6) of WORMPROPAGATION_PRIME is sampled at its equilibrium ("loop until convergence in the graph").


| structure learning | value |
|---|---|
| threshold | 0.032 |
| precision | 0.500 |
| recall | 1.000 |
| f1 | 0.667 |
| shd | 11 |
| auroc | 0.804 |


| generator | MMD² to real data | relative covariance error |
|---|---|---|
| structural loop (learned graph) | diverged | – |
| structural loop (true graph) | 0.0048 | 0.6182 |
| naive loop (full conditionals, fixed noise) | 0.1112 | 5.0685 |
| dependency-network Gibbs | 0.0011 | 0.1154 |
| independent marginals | 0.0048 | 0.6583 |
| diagonal Gaussian | 0.0049 | 0.6861 |
| real vs real (reference) | 0.0009 |  |


| loop-gain analysis | value |
|---|---|
| spectral radius, true loop map (mean / max) | 0.546 / 0.563 |
| spectral radius, regression-fitted structural loop | 0.698 / 0.738 |
| DAG-restricted structural loop: MMD² / real-vs-real | 0.0011 / 0.0008 |

OLS vs full-information maximum likelihood (mean |Â − A| on the support):


| system | samples | OLS | FIML |
|---|---|---|---|
| cyclic (document graph) | 200 | 0.0802 | – |
| cyclic (document graph) | 1,000 | 0.0557 | 0.0294 |
| cyclic (document graph) | 5,000 | 0.0489 | – |
| cyclic (document graph) | 20,000 | 0.0472 | 0.0055 |
| DAG (j > i) | 200 | 0.0594 | – |
| DAG (j > i) | 1,000 | 0.0247 | 0.0247 |
| DAG (j > i) | 5,000 | 0.0119 | – |
| DAG (j > i) | 20,000 | 0.0049 | 0.0049 |


| ▽-algebra | result |
|---|---|
| associative | yes |
| commutative up to permutation similarity | yes |
| identity | the empty 0×0 system |
| inverses | no |
| structure | commutative monoid (up to isomorphism), not a group |
| max ∣solve(A1 ▽ A2) − solve(A1) ⊕ solve(A2)∣ | 1.78e-15 |

![E11 · learned StarSystemGraph and simultaneity bias](figures/e11_functional.png)
![E11 · loop-bootstrap generators](figures/e11_bootstrap.png)

**Findings.** (i) Regression-based structure learning recovers every true edge (recall 1.00) but also the Markov-blanket edges of the cycle (precision 0.50). (ii) In the cyclic system OLS is biased and does not improve with more data, while under the documents' restriction j > i (a DAG) it is consistent — exactly the remark (***); FIML with log|det(I − A)| removes the bias in the cyclic case. (iii) Loop bootstrap: with the true parents, the regression-fitted structural loop is contractive but its gain is inflated (spectral radius 0.70 vs 0.55 for the real system) and its equilibrium distribution is biased (MMD² 0.0048 vs 0.0009 between two real samples); with the learned graph (which contains the Markov-blanket edges) the loop map is expansive (spectral radius 1.17 > 1) and diverges. Under the DAG restriction the structural loop is accurate (MMD² 0.0011 vs 0.0008). Ordered Gibbs sampling of the full conditionals reproduces the cyclic equilibrium (MMD² 0.0011). (iv) (G, ▽) is a commutative monoid, not a group.

## E12 · DLStarSystemization: sampling brains

Ten brains (intralinks of D4) trained on the same data with different optimisers, learning rates and seeds.


| optimiser | lr | seed | test NMSE |
|---|---|---|---|
| adam | 0.0015 | 0 | 0.0010 |
| adam | 0.004 | 1 | 0.0008 |
| adamw | 0.0015 | 2 | 0.0009 |
| rmsprop | 0.0005 | 3 | 0.0021 |
| momentum | 0.02 | 4 | 0.0168 |
| nesterov | 0.01 | 5 | 0.0170 |
| adagrad | 0.01 | 6 | 0.0032 |
| lion | 0.0002 | 7 | 0.0032 |
| sgd | 0.05 | 8 | 0.0283 |
| adam | 0.0015 | 9 | 0.0010 |


| order | quantity | value |
|---|---|---|
| 1 | mean / min CKA between brains | 0.984 / 0.970 |
| 2 | mean / min R² of affine interlinks brain → brain | 0.9884 / 0.9713 |
| 3 | composition error T_bc∘T_ab vs T_ac (mean NMSE) | 0.0036 |
| 3 | loop error T_ca∘T_bc∘T_ab vs identity (mean NMSE) | 0.0095 |
| – | Spearman(parameter distance, CKA) | 0.279 |

![E12 · CKA, inter-brain interlinks and parameter distance](figures/e12_brains.png)

**Findings.** Brains that are far apart in parameter space compute nearly the same function up to an affine map (mean CKA 0.984). Distance in parameter space barely predicts functional similarity (Spearman ρ = 0.28): the brains differ by symmetries and flat directions of the loss, not by what they compute. Learning learning (order 2) is almost linear (affine R² ≥ 0.971), and learning learning learning (order 3) is consistent: composing two inter-brain maps differs from the direct map by 0.0036 NMSE, and a three-brain loop returns to the identity within 0.0095. Even the least precise brain (sgd, test NMSE 0.0283, 37× the best) has CKA ≥ 0.970 with every other brain: it has learned the same representation, only less precisely.

## E13 · WalkerDRL / NavigatorDRL and Algorithms 1–3

WalkerDRL/NavigatorDRL: the agent hops over data nodes; reward = validation loss reduction minus acquisition cost (weight w). A task counts as solved when the agent's return is within 0.002 of the exhaustive optimum.


| agent | optimal (all tasks) | optimal on the 4 synergy tasks | mean regret |
|---|---|---|---|
| greedy | 0.84 | 0.00 | 0.0092 |
| PPO | 0.88 | 0.50 | 0.0025 |
| REINFORCE | 0.72 | 0.50 | 0.0159 |
| Q-learning | 1.00 | 1.00 | 8.41e-05 |
| SARSA(λ) | 0.84 | 0.50 | 0.0033 |
| MC exploring starts | 1.00 | 1.00 | 4.01e-05 |


| target | w | optimum | optimal set | greedy | PPO | Q | SARSA(λ) | MC-ES | REINFORCE | synergy |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 0.0 | 0.9629 | D2 + D3 + D4 + D5 | 0.9629 | 0.9629 | 0.9629 | 0.9629 | 0.9629 | 0.9629 |  |
| D1 | 0.01 | 0.9306 | D2 + D3 + D4 | 0.9184 | 0.9184 | 0.9306 | 0.9184 | 0.9306 | 0.9079 | yes |
| D1 | 0.03 | 0.8706 | D2 + D3 + D4 | 0.8384 | 0.8384 | 0.8706 | 0.8384 | 0.8706 | 0.7979 | yes |
| D1 | 0.06 | 0.7806 | D2 + D3 + D4 | 0.7184 | 0.7806 | 0.7806 | 0.7806 | 0.7806 | 0.7806 | yes |
| D1 | 0.12 | 0.6006 | D2 + D3 + D4 | 0.4784 | 0.6006 | 0.6006 | 0.6006 | 0.6006 | 0.6006 | yes |
| D2 | 0.0 | 0.9918 | D1 + D3 + D4 | 0.9918 | 0.9917 | 0.9918 | 0.9918 | 0.9918 | 0.9917 |  |
| D2 | 0.01 | 0.9668 | D1 + D3 + D4 | 0.9668 | 0.9668 | 0.9668 | 0.9464 | 0.9668 | 0.9464 |  |
| D2 | 0.03 | 0.9168 | D1 + D3 + D4 | 0.9168 | 0.9168 | 0.9168 | 0.9168 | 0.9168 | 0.8564 |  |
| D2 | 0.06 | 0.8418 | D1 + D3 + D4 | 0.8418 | 0.8418 | 0.8418 | 0.8418 | 0.8418 | 0.7214 |  |
| D2 | 0.12 | 0.6918 | D1 + D3 + D4 | 0.6918 | 0.6918 | 0.6918 | 0.6918 | 0.6918 | 0.6918 |  |
| D3 | 0.0 | 0.9828 | D1 + D2 + D4 + D5 | 0.9828 | 0.9828 | 0.9828 | 0.9828 | 0.9828 | 0.9828 |  |
| D3 | 0.01 | 0.9526 | D1 + D2 + D4 | 0.9526 | 0.9372 | 0.9526 | 0.9372 | 0.9526 | 0.9278 |  |
| D3 | 0.03 | 0.8926 | D1 + D2 + D4 | 0.8926 | 0.8926 | 0.8926 | 0.8926 | 0.8926 | 0.8178 |  |
| D3 | 0.06 | 0.8026 | D1 + D2 + D4 | 0.8026 | 0.8026 | 0.8026 | 0.8026 | 0.8026 | 0.8026 |  |
| D3 | 0.12 | 0.6226 | D1 + D2 + D4 | 0.6226 | 0.6226 | 0.6226 | 0.6226 | 0.6226 | 0.6226 |  |
| D4 | 0.0 | 0.9970 | D3 + D5 | 0.9970 | 0.9968 | 0.9968 | 0.9970 | 0.9970 | 0.9968 |  |
| D4 | 0.01 | 0.9620 | D3 + D5 | 0.9620 | 0.9616 | 0.9616 | 0.9620 | 0.9620 | 0.9616 |  |
| D4 | 0.03 | 0.8920 | D3 + D5 | 0.8920 | 0.8920 | 0.8916 | 0.8920 | 0.8916 | 0.8916 |  |
| D4 | 0.06 | 0.7870 | D3 + D5 | 0.7870 | 0.7866 | 0.7866 | 0.7866 | 0.7866 | 0.7866 |  |
| D4 | 0.12 | 0.5770 | D3 + D5 | 0.5770 | 0.5766 | 0.5766 | 0.5766 | 0.5766 | 0.5766 |  |
| D5 | 0.0 | 0.9969 | D3 + D4 | 0.9969 | 0.9968 | 0.9968 | 0.9968 | 0.9969 | 0.9968 |  |
| D5 | 0.01 | 0.9819 | D3 + D4 | 0.9819 | 0.9818 | 0.9818 | 0.9819 | 0.9819 | 0.9819 |  |
| D5 | 0.03 | 0.9519 | D3 + D4 | 0.9519 | 0.9518 | 0.9518 | 0.9518 | 0.9519 | 0.9519 |  |
| D5 | 0.06 | 0.9069 | D3 + D4 | 0.9069 | 0.9068 | 0.9068 | 0.9068 | 0.9069 | 0.9069 |  |
| D5 | 0.12 | 0.8169 | D3 + D4 | 0.8169 | 0.8169 | 0.8168 | 0.8168 | 0.8169 | 0.8169 |  |

Algorithm 3 — UCB configuror over the loss configurations of the navigator: improvement: mean 0.7806 (5 pulls), negated: mean -0.0173 (1 pulls), terminal: mean 0.7806 (5 pulls), shaped: mean 0.7806 (5 pulls).

Algorithms 1–2 — Environment Learning by exploring starts → Navigation Learning (PPO) → Generation:


| exploring starts | subsets observed | chosen integration | objective | optimum | generation test NMSE |
|---|---|---|---|---|---|
| 4 | 8 | D2 + D3 + D4 | 0.7806 | 0.7806 | 0.0382 |
| 6 | 8 | D2 + D3 + D4 | 0.7806 | 0.7806 | 0.0382 |
| 8 | 13 | D2 + D5 | 0.7184 | 0.7806 | 0.0406 |
| 12 | 14 | D2 + D3 + D4 | 0.7806 | 0.7806 | 0.0382 |

An 11-source instance of the 32-node reality (target D1; subsets of at most 5 sources: 1,024) with the amortised masked fusion:


| w | subsets | informative | optimum | optimal set | greedy | PPO | Q-learning |
|---|---|---|---|---|---|---|---|
| 0.01 | 1,024 | D4 + D14 + D19 | 0.9426 | D4 + D14 + D19 | 0.9426 | 0.9426 | 0.9426 |
| 0.03 | 1,024 | D4 + D14 + D19 | 0.8596 | D4 + D14 + D19 | 0.8596 | 0.8596 | 0.8596 |

![E13 · navigation agents, PPO learning curves, Algorithm 3](figures/e13_walker.png)

**Findings.** 4 of the 25 tasks are *synergy tasks*, where the myopic greedy navigator ends more than 0.002 below the optimum. All of them are D1 with an acquisition cost: D1's latent groups are covered only by pairs of nodes, so the first node of the pair brings no immediate gain. Greedy solves 0% of them, PPO 50%, REINFORCE 50%, SARSA(λ) 50%; Q-learning and MC exploring starts solve all of them (mean regret greedy 0.0092, PPO 0.0025, REINFORCE 0.0159, Q-learning 8.41e-05, SARSA(λ) 0.0033, MC exploring starts 4.01e-05). To unlock the synergy an agent must accept a negative immediate reward. The split follows on- vs off-policy evaluation rather than tabular vs neural: Q-learning and MC exploring starts evaluate the greedy policy and solve every synergy task, whereas PPO, REINFORCE and SARSA(λ) evaluate their own exploring (stochastic) policy, under which the first step towards a pair looks costly because exploration may never complete the pair. This is the cliff-walking effect of on-policy learning. In the 11-source pool (3 informative nodes, 8 distractors, 1,024 admissible subsets of at most 5 sources) greedy, PPO and Q-learning all reach the optimum: hardness comes from synergy, not from the size of the pool. The Algorithm 3 configuror drops the wrong-signed configuration r̂ = L_new − L_old after a single pull (mean objective -0.0173 against 0.7806 for the other configurations). In Algorithms 1–2, 8 exploring starts led to the integration D2 + D5 (objective 0.7184 vs optimum 0.7806). More exploring starts do not guarantee a better environment model when the navigator is trained on the model's estimates.

## E14 · HypersimplecticDRL

The K avenues (all integrations with |S| ≥ 2) are mixed with weights on the hypersimplex; the agent expands, shrinks or fluctuates the weights (or stays) and is rewarded by the validation loss reduction. The policy is checkpointed on its greedy-rollout validation loss; the test split is never used for selection.


| target | K | best single (code) | uniform | hypersimplectic DRL | oracle stacking | best single (data) | DRL mix (data) | selected iteration | last-iteration val | selected val |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 11 | 0.0353 | 0.1501 | 0.0329 | 0.0312 | 0.0367 | 0.0346 | 55 | 0.0584 | 0.0333 |
| D2 | 11 | 0.0183 | 0.1103 | 0.0182 | 0.0177 | 0.0084 | 0.0084 | 5 | 0.0257 | 0.0184 |
| D3 | 11 | 0.0202 | 0.1683 | 0.0194 | 0.0192 | 0.0174 | 0.0166 | 80 | 0.0200 | 0.0194 |
| D4 | 11 | 0.0090 | 0.0590 | 0.0090 | 0.0086 | 0.0030 | 0.0031 | 20 | 0.0092 | 0.0090 |
| D5 | 11 | 0.0039 | 0.0220 | 0.0033 | 0.0031 | 0.0035 | 0.0030 | 135 | 0.0035 | 0.0033 |

![E14 · hypersimplex mixing](figures/e14_hypersimplex.png)

**Findings.** Uniform mixing is 6.2× worse than the best single avenue, so the avenues are far from exchangeable. The hypersimplectic agent matches or beats the best single avenue for 80% of the targets and lands on average 4.3% above the convex-stacking optimum. For D1, D2, D5 the last-iteration policy is worse than the selected checkpoint: PPO collapses onto zero-reward moves late in training, and checkpoint selection on the validation reward is needed. The agent's points are concentrated (effective number of avenues 1/Σw² = D1 1.8, D2 1.0, D3 1.9, D4 1.4, D5 2.0) where the stacking oracle spreads its weight (D1 4.3, D2 3.0, D3 3.0, D4 5.0, D5 7.6). On these targets, most of the oracle's remaining gain comes from mixing many nearly redundant avenues.

## E15 · Optimal Online Exploration and CompletionExpansionDRL

A. Population study: every one of the 32 nodes of the 32-node reality is the target once; the pool holds the other 31 nodes. Subset losses come from one random-feature ridge probe on order-0 codes whose Gram blocks are computed once (2049 features, 285572 subset solves). A selection is *optimal* when its validation loss is within 0.005 of the exhaustive oracle (465 subsets per target for k = 2, 4 495 for k = 3).


| budget k | method | fraction of targets optimal | mean regret | max regret | target groups covered |
|---|---|---|---|---|---|
| 2 | naive OOE (rank by L_i) | 0.56 | 0.1223 | 0.3187 | 0.59 |
| 2 | greedy expansion | 1.00 | 0.0000 | 0.0000 | 0.74 |
| 2 | random set | 1.87e-03 | 0.5681 | 0.8862 | – |
| 2 | exhaustive oracle | 1.00 | 0 | 0 | 0.74 |
| 3 | naive OOE (rank by L_i) | 0.28 | 0.1985 | 0.6138 | 0.71 |
| 3 | greedy expansion | 1.00 | 7.30e-06 | 0.0002 | 1.00 |
| 3 | random set | 1.25e-03 | 0.6705 | 0.8471 | – |
| 3 | exhaustive oracle | 1.00 | 0 | 0 | 1.00 |

![E15 · OOE population study over 32 targets](figures/e15_population.png)
B. Detail for D1 and the targets where naive OOE fails worst (budgets 2–4; exhaustive oracles up to 31 465 subsets):


| target | k | method | selected nodes | test NMSE | val regret | groups covered |
|---|---|---|---|---|---|---|
| D1 | 2 | naive ooe | D19 + D14 | 0.3365 | 0.0000 | 0.67 |
| D1 | 2 | ucb online | D19 + D14 | 0.3365 | 0.0000 | 0.67 |
| D1 | 2 | greedy expansion | D19 + D14 | 0.3365 | 0.0000 | 0.67 |
| D1 | 2 | completion expansion drl | D14 + D19 | 0.3365 | 0.0000 | 0.67 |
| D1 | 2 | oracle | D14 + D19 | 0.3365 | 0.0000 | 0.67 |
| D1 | 3 | naive ooe | D19 + D14 + D4 | 0.0664 | 0.0000 | 1.00 |
| D1 | 3 | ucb online | D19 + D14 + D4 | 0.0664 | 0.0000 | 1.00 |
| D1 | 3 | greedy expansion | D19 + D14 + D4 | 0.0664 | 0.0000 | 1.00 |
| D1 | 3 | completion expansion drl | D4 + D14 + D19 | 0.0664 | 0.0000 | 1.00 |
| D1 | 3 | oracle | D4 + D14 + D19 | 0.0664 | 0.0000 | 1.00 |
| D1 | 4 | naive ooe | D19 + D14 + D4 + D21 | 0.0665 | 0.0015 | 1.00 |
| D1 | 4 | ucb online | D4 + D19 + D14 + D23 | 0.0651 | 0.0000 | 1.00 |
| D1 | 4 | greedy expansion | D19 + D14 + D4 + D23 | 0.0651 | 0.0000 | 1.00 |
| D1 | 4 | completion expansion drl | D4 + D14 + D19 + D23 | 0.0651 | 0.0000 | 1.00 |
| D1 | 4 | oracle | D4 + D14 + D19 + D23 | 0.0651 | 0.0000 | 1.00 |
| D3 | 2 | naive ooe | D25 + D21 | 0.6729 | 0.3187 | 0.33 |
| D3 | 2 | ucb online | D28 + D21 | 0.3834 | 0.0279 | 0.67 |
| D3 | 2 | greedy expansion | D25 + D11 | 0.3488 | 0.0000 | 0.67 |
| D3 | 2 | completion expansion drl | D21 + D28 | 0.3834 | 0.0279 | 0.67 |
| D3 | 2 | oracle | D11 + D25 | 0.3488 | 0.0000 | 0.67 |
| D3 | 3 | naive ooe | D25 + D21 + D17 | 0.6734 | 0.6138 | 0.33 |
| D3 | 3 | ucb online | D30 + D11 + D28 | 0.0652 | 0.0088 | 1.00 |
| D3 | 3 | greedy expansion | D25 + D11 + D28 | 0.0569 | 0.0002 | 1.00 |
| D3 | 3 | completion expansion drl | D11 + D24 + D25 | 0.0582 | 0.0017 | 1.00 |
| D3 | 3 | oracle | D11 + D21 + D28 | 0.0566 | 0.0000 | 1.00 |
| D3 | 4 | naive ooe | D25 + D21 + D17 + D30 | 0.6743 | 0.6192 | 0.33 |
| D3 | 4 | ucb online | D30 + D11 + D28 + D21 | 0.0561 | 0.0039 | 1.00 |
| D3 | 4 | greedy expansion | D25 + D11 + D28 + D24 | 0.0526 | 0.0003 | 1.00 |
| D3 | 4 | completion expansion drl | D11 + D14 + D25 + D28 | 0.0568 | 0.0043 | 1.00 |
| D3 | 4 | oracle | D11 + D21 + D24 + D28 | 0.0524 | 0.0000 | 1.00 |
| D11 | 2 | naive ooe | D3 + D23 | 0.6535 | 0.3110 | 0.33 |
| D11 | 2 | ucb online | D3 + D9 | 0.3426 | 0.0000 | 0.67 |
| D11 | 2 | greedy expansion | D3 + D9 | 0.3426 | 0.0000 | 0.67 |
| D11 | 2 | completion expansion drl | D9 + D23 | 0.3444 | 0.0006 | 0.67 |
| D11 | 2 | oracle | D3 + D9 | 0.3426 | 0.0000 | 0.67 |
| D11 | 3 | naive ooe | D3 + D23 + D14 | 0.6544 | 0.5982 | 0.33 |
| D11 | 3 | ucb online | D14 + D9 + D26 | 0.0756 | 0.0153 | 1.00 |
| D11 | 3 | greedy expansion | D3 + D9 + D26 | 0.0589 | 0.0000 | 1.00 |
| D11 | 3 | completion expansion drl | D9 + D22 + D26 | 0.1189 | 0.0621 | 1.00 |
| D11 | 3 | oracle | D3 + D9 + D26 | 0.0589 | 0.0000 | 1.00 |
| D11 | 4 | naive ooe | D3 + D23 + D14 + D9 | 0.3423 | 0.2863 | 0.67 |
| D11 | 4 | ucb online | D23 + D9 + D26 + D3 | 0.0584 | 0.0001 | 1.00 |
| D11 | 4 | greedy expansion | D3 + D9 + D26 + D14 | 0.0582 | 0.0000 | 1.00 |
| D11 | 4 | completion expansion drl | D3 + D9 + D26 + D31 | 0.0582 | 0.0003 | 1.00 |
| D11 | 4 | oracle | D3 + D9 + D14 + D26 | 0.0582 | 0.0000 | 1.00 |
| D31 | 2 | naive ooe | D14 + D26 | 0.6694 | 0.2922 | 0.33 |
| D31 | 2 | ucb online | D26 + D29 | 0.3870 | 0.0021 | 0.67 |
| D31 | 2 | greedy expansion | D14 + D29 | 0.3857 | 0.0000 | 0.67 |
| D31 | 2 | completion expansion drl | D8 + D29 | 0.3877 | 0.0024 | 0.67 |
| D31 | 2 | oracle | D14 + D29 | 0.3857 | 0.0000 | 0.67 |
| D31 | 3 | naive ooe | D14 + D26 + D8 | 0.6681 | 0.5849 | 0.33 |
| D31 | 3 | ucb online | D26 + D29 + D7 | 0.0892 | 0.0024 | 1.00 |
| D31 | 3 | greedy expansion | D14 + D29 + D7 | 0.0867 | 0.0000 | 1.00 |
| D31 | 3 | completion expansion drl | D7 + D14 + D29 | 0.0867 | 0.0000 | 1.00 |
| D31 | 3 | oracle | D7 + D14 + D29 | 0.0867 | 0.0000 | 1.00 |
| D31 | 4 | naive ooe | D14 + D26 + D8 + D29 | 0.3805 | 0.2916 | 0.67 |
| D31 | 4 | ucb online | D8 + D29 + D7 + D14 | 0.0834 | 0.0003 | 1.00 |
| D31 | 4 | greedy expansion | D14 + D29 + D7 + D26 | 0.0829 | 0.0000 | 1.00 |
| D31 | 4 | completion expansion drl | D7 + D14 + D28 + D29 | 0.0864 | 0.0036 | 1.00 |
| D31 | 4 | oracle | D7 + D14 + D26 + D29 | 0.0829 | 0.0000 | 1.00 |

![E15 · OOE vs CompletionExpansionDRL](figures/e15_ooe.png)

**Findings.** Ranking candidates by their single-node loss L_i = loss(D_T, D_i) is optimal for only 56% of the targets at k = 2 and 28% at k = 3 (mean regret 0.1985, worst 0.6138 for D3). All 23 naive failures at k = 3 are *redundant picks*: the top-ranked nodes see the same latent groups of the target, so the set covers fewer target groups than the oracle's (mean coverage 0.71 vs 1.00). Greedy expansion by marginal improvement is optimal for 100% of the targets: the probe losses of this reality are close to a coverage function, for which greedy selection is near-optimal. In the detail runs the PPO CompletionExpansionDRL agent is optimal in 83% and the UCB online explorer in 75% of the cases.

## E16 · Lens construction by sequential placement

Feature identification: recover D1's three latent factors from its images. Design space: 819 architectures (up to three stride-2 conv layers, K ∈ {1,3,5}, C_o ∈ {4,8,16}).


| method | best validation NMSE | evaluations |
|---|---|---|
| greedy construction (documents) | 0.0301 | 27 |
| random search | 0.0981 | 30 |
| REINFORCE placement (AlphaChip analogy) | 0.0663 | 30 |


| lens | architecture (K×K/C_o per layer) | test NMSE after longer training |
|---|---|---|
| greedy | 5×5/16 → 5×5/16 → 5×5/16 | 0.0059 |
| random | 1×1/4 → 1×1/8 → 5×5/8 | 0.0598 |
| reinforce | 1×1/4 → 3×3/16 → 5×5/8 | 0.0230 |
| minimal 1×(3,4) | 3×3/4 | 0.5385 |
| largest 3×(5,16) | 5×5/16 → 5×5/16 → 5×5/16 | 0.0059 |

![E16 · lens construction](figures/e16_lens.png)

**Findings.** Greedy construction needed 27 evaluations to reach 0.0301; random search reached 0.0981 and the REINFORCE placement policy 0.0663 with 30 samples each. After longer training the best constructed lens identifies the latent factors with test NMSE 0.0059.

## E17 · obs-CNN, CombPer and data-point entanglement

The obs-CNN (one convolutional layer) is applied iteratively: 4 → 16 → 64 maps (CombPer index tuples); the loss configuration L_ij compares maps pairwise.


| obs-CNN | entanglement per level | stop level (threshold 0.6) | maps per level | state dim | R² state → latent factors |
|---|---|---|---|---|---|
| learned (D1 intralink) | 0.901, 0.828, 0.846 | 3.00 | 4, 16, 64 | 126 | 0.769 |
| gabor | 0.728, 0.944, 0.990 | 3.00 | 4, 16, 64 | 126 | 0.744 |
| random | 0.549, 0.919, 0.992 | 1.50 | 4, 16, 64 | 126 | 0.847 |

![E17 · obs-CNN decomposition and loss configuration](figures/e17_obscnn.png)

**Findings.** Data-point entanglement depends on the decomposition level, and its trend depends on the filters: it falls for the learned (D1 intralink) obs-CNN (0.90 → 0.85), rises for the gabor obs-CNN (0.73 → 0.99), rises for the random obs-CNN (0.55 → 0.99). So the documents' stopping rule (stop once entanglement crosses a threshold) stops at different levels for different lenses: earliest for random (mean level 1.5). The loss-configuration states carry information about the latent world (learned (D1 intralink) R² 0.769, gabor R² 0.744, random R² 0.847), so they can serve as NavigatorDRL states. The most informative state comes from the random filters, not the learned ones: entanglement-based stopping and information retention measure different things.

## E18 · Mathematical technicality checks and errata

All mathematical statements of the proposal's technicality check were implemented and verified numerically.


| check | max error |
|---|---|
| x(t)=e^{tA}x0, modal form | 3.11e-15 |
| x(t)=e^{tA}x0, RK4 integration | 1.67e-15 |
| e^{tA} by eigen-decomposition | 2.66e-15 |
| y''−y=0: e^{tC} vs cosh/sinh | 6.66e-16 |
| [[λ,1],[0,λ]]^2 = [[λ^k, kλ^(k−1)],[0, λ^k]] | 0.0000 |
| [[λ,1],[0,λ]]^5 = [[λ^k, kλ^(k−1)],[0, λ^k]] | 8.88e-16 |
| [[λ,1],[0,λ]]^9 = [[λ^k, kλ^(k−1)],[0, λ^k]] | 4.44e-16 |
| e^(t(λI+N)) closed form, n=2 | 2.22e-16 |
| (λI+N)^7 binomial form, n=2 | 8.88e-16 |
| e^(t(λI+N)) closed form, n=4 | 2.22e-16 |
| (λI+N)^7 binomial form, n=4 | 8.88e-16 |
| e^(t(λI+N)) closed form, n=6 | 2.22e-16 |
| (λI+N)^7 binomial form, n=6 | 3.55e-15 |
| [[1,1],[1,0]]^10 = [[F(n+1),F(n)],[F(n),F(n−1)]] (exact integers) | 0.0000 |
| [[1,1],[1,0]]^34 = [[F(n+1),F(n)],[F(n),F(n−1)]] (exact integers) | 0.0000 |
| [[1,1],[1,0]]^80 = [[F(n+1),F(n)],[F(n),F(n−1)]] (exact integers) | 0.0000 |
| eigenvalues of [[1,1],[1,0]] are φ and −1/φ | 0.0000 |
| Binet formula F(n) = (φ^n − (−1/φ)^n)/√5, n<30 | 4.66e-10 |
| x(t)=c1 e^{φt}[φ,1] + c2 e^{−t/φ}[−1/φ,1] solves x'=Fx, x(0)=[1,0] | 2.22e-16 |

### Errata of the source documents


| where | document says | verified |
|---|---|---|
| Final proposal, 'Four' | eigenvalues λ1 = φ and λ2 = φ; eigenvectors [+φ, 1], [−φ, 1] | λ1 = φ ≈ 1.618, λ2 = −1/φ ≈ −0.618; eigenvectors [φ, 1] and [−1/φ, 1] (equivalently [1−φ, 1]) |
| Final proposal, 'Four' | x(t) = c1 e^{φt}[φ 1] + c2 e^{−φt}[−φ 1] | the second mode is e^{−t/φ}[−1/φ, 1], not e^{−φt}[−φ, 1]; with x(0) = [1,0] (φ + 1/φ = √5): c1 = 1/√5, c2 = −1/√5, i.e. x(t) = (e^{φt}[φ,1] − e^{−t/φ}[−1/φ,1])/√5 (verified numerically) |
| Final proposal, 'Three' / matrix powers | A^k = [[λ^k, (k−1)λ^(k−1)],[0, λ^k]] (and induction step yielding nλ^n) | A^k = [[λ^k, k λ^(k−1)],[0, λ^k]]; induction: A^k A = [[λ^(k+1), (k+1)λ^k],[0, λ^(k+1)]] |
| Final proposal, matrix exponential of a Jordan block | e^{tA} has entries e^λ and (λ−1)/λ · e^λ | e^{t(λI+N)} = e^{λt}[[1, t],[0, 1]] for the 2×2 block (generally e^{λt} Σ_j t^j N^j / j!) |
| CREATION_CONSTRUCTION_CYCLE_2_PRIME, p. 2 | the vertex-edge-swap brings rise to dual CBG's of higher orders only if the original CBG is of order ≥ 3 | L(K_3) = K_3 is the only complete dual (constant size: infinite interlinking without growth); for n ≥ 4 L(K_n) is the triangular graph T(n) — (2n−4)-regular on n(n−1)/2 vertices, not complete — and the sizes grow super-exponentially; for n = 2 interlinking dies out after one order |
| WORMPROPAGATION_PRIME, p. 7 | the ▽-algebra … Now consider the Group (G, ▽) | commutative monoid (up to isomorphism), not a group — dim(A ▽ B) = dim A + dim B ≥ dim A, so no B can return a non-empty A to the identity |
| CROSSDL_DERIVATIVES, p. 2 | M = (M_AB, …, M_IE): 31 matrices | the equations use 36 matrices; M_FA, M_FB, M_FC, M_FD, M_FE are missing from the list |

![E18 · technicality checks](figures/e18_math.png)

**Findings.** The numerical checks pass to machine precision once the corrections in the errata table are applied.

## E19 · Star symmetry of backpropagation

S_5 acts on a 5-node DLCosmos (identical node dimensions) by relabelling nodes, θ ↦ πθ. The gradient map is S_5-equivariant exactly where the loss is invariant, L(πθ) = L(θ). For all 120 relabellings the loss is evaluated under four learning problems:


| data / objective | invariant relabellings | symmetry group | mean relative loss change (others) |
|---|---|---|---|
| identical node data, consistency over all nodes | 120 / 120 | S_5 | – |
| identical node data, infer D1 from the others | 24 / 120 | S_4 (stabiliser of D1) | 0.1586 |
| star data (codes of D1…D5), consistency over all nodes | 1 / 120 | trivial (identity only) | 0.0300 |
| star data, infer D1 from the others | 1 / 120 | trivial (identity only) | 0.0639 |


| quantity | value |
|---|---|
| max gradient-equivariance error where the loss is invariant | 2.78e-17 |
| equivariance checks | 144 |
| asymmetry index of the learned predictability matrix (E03) | 0.103 |

![E19 · star symmetry](figures/e19_symmetry.png)

**Findings.** Backpropagation over a star is 'Star-Group-Invariant' only as far as the problem allows. With exchangeable node data and a symmetric objective all 120 relabellings leave the loss invariant, and the gradients are equivariant to 2.78e-17. Designating a target cuts the symmetry group to the 24 relabellings that fix it, the stabiliser S_4; moving the target changes the loss by 15.9% on average. With the real star data only the identity survives, even for the symmetric objective (3.0% mean change). The learned links inherit this: their predictability matrix has asymmetry index 0.10. Symmetry is a property of the data and the objective, not of the star architecture.

## E20 · Parameter audit

Every learned parameter tensor is compared with its initial value.


| models | tensors | parameters | unchanged tensors | % entries moved | min rel. change | median rel. change |
|---|---|---|---|---|---|---|
| intralinks/star5 | 100 | 3,782,898 | 0 | 99.999 | 0.0027 | 0.2284 |
| intralinks/random32 | 640 | 17,195,520 | 0 | 99.999 | 0.0110 | 0.1986 |
| intralinks/cluster32 | 640 | 17,195,520 | 0 | 99.999 | 0.0124 | 0.2617 |
| e02_intralinks | 100 | 3,782,898 | 0 | 99.999 | 0.0027 | 0.2284 |
| e03_interlinks | 1120 | 17,722,880 | 0 | 99.999 | 0.0016 | 0.4110 |
| e04_combinatorics | 400 | 3,175,040 | 0 | 100.000 | 0.0151 | 0.5096 |
| e07_cosmos | 450 | 85,476 | 0 | 99.999 | 0.0103 | 1.1551 |
| e07b_cosmos_capacity | 270 | 118,452 | 0 | 100.000 | 0.0116 | 1.1191 |
| e12_starsystemization | 200 | 7,997,600 | 0 | 99.998 | 0.0014 | 0.1123 |
| e13_walker | 550 | 1,792,250 | 0 | 99.999 | 0.0172 | 0.1744 |
| e14_hypersimplex | 55 | 213,240 | 0 | 99.999 | 0.0053 | 0.0849 |
| e15_ooe | 132 | 742,272 | 0 | 98.344 | 0.0327 | 0.1857 |

![E20 · parameter audit](figures/e20_audit.png)

**Findings.** 4657 parameter tensors with 73,804,046 parameters were audited; 0 tensors kept their start values and 99.983% of all entries moved (smallest relative change 0.0014).

## Conclusions

1. The DL-StarSystem works as an inference machine: integrating several data nodes infers a held-out node with errors close to the Bayes floor, while no single node suffices.
2. Variability of interlinks and of data-node count is supported end-to-end; an amortised integration network replaces the exponentially many subset-specific models.
3. The derivative machinery of the documents (implicit/adjoint gradients, InnerConvergence, WormPropagation) is correct and mutually consistent; looped worms converge to the exact gradient.
4. Reinforcement learning is useful exactly where the documents place it: navigation with synergies, mixing of inference avenues, exploration of candidate nodes and lens construction.
5. Several statements of the documents are corrected (see E18): the eigen-decomposition of the Fibonacci matrix, Jordan powers and exponentials, the completeness of dual CBGs, the group structure of ▽ and the parameter list of the derivatives document.
6. Some prescriptions of the documents fail in measurable ways. Consistency (all-towards-one) training cannot reach the links into latent interlink nodes without relaxing their states, and its Newton–Raphson optimum destabilises inference (E07). Circular back-propagation around a ring is worse than per-link training (E09). Ranking candidate nodes by single-node loss picks redundant nodes (E15).
7. Symmetry is a property of data and objective: the S_n symmetry of the star shrinks to the target's stabiliser and then to the identity (E19).

## Limitations

* The reality is synthetic. It was calibrated to be learnable (E00); with entangled, exchangeable objects and three-dimensional groups the same pipeline was data-limited.
* All training ran on CPU; budgets per model are modest and some comparisons (E06, E16) are single-seed.
* The DLCosmos uses single-matrix links as specified, which limits its capacity compared with MLP fusion (E07b quantifies the gap as a function of interlink width).
* Cross-ring inference in the cluster reality is bounded by high Bayes floors (little information is shared across clusters), so E09-C compares merge topologies in a low-signal regime.

## Appendix — code statistics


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
| **total** | 13215 |

