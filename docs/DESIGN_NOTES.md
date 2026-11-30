# Design notes

## Interpretation of the source documents

The five PDFs of `Claude-CCycleI-2` are research notes rather than specifications.  They name
mechanisms (DL-StarSystem, intralinks/interlinks, interlink orders, DLCosmos, WormPropagation,
StarPropagation, InnerConvergence, Cross-DL ring, DLClusterSystem, DLStarSystemization,
WalkerDRL/NavigatorDRL, HypersimplecticDRL, OOE, CompletionExpansionDRL, lens construction by DRL,
obs-CNN, ▽-algebra, …) and give equations for some of them (most explicitly the DLCosmos and its
derivatives).  Every named mechanism was turned into code with the most literal reading that is
mathematically well defined; where the documents are inconsistent, the inconsistency is reported
(see the errata tables in the README and REPORT).

* **Data nodes and lenses.**  No data accompany the documents, so a synthetic reality D_f was built
  whose data nodes are heterogeneous, high-dimensional observations (vision 32×32, sound 32×32,
  multichannel time series 64×8, vectors and graph signals with 512 entries; 256 in the 32-node
  realities).  Because the generative process is known, Bayes floors (irreducible errors) can be
  computed for every inference — this makes "low test error" a verifiable statement.
* **Intralinks** are the networks inside a data-node vertex (order −1 observation ↔ order-0 code).
* **Interlinks** map codes between nodes; their architecture is a hyper-parameter (six families).
* **Combinatoric integration** "D1 ← (D2, D3) …" is a fusion interlink from the concatenated codes of a
  subset (⊕) to the target code; the amortised masked fusion handles any subset with one network.
* **Interlink orders** follow the documents' `D^(1)_1 := [D^(0)_1 ↔ D^(0)_2]`: Y-merge/Y-split
  autoencoders over pairs, with chain, ring or complete (vertex–edge swap) pairing.
* **DLCosmos** follows WORMPROPAGATION_PRIME eq. (0.1)–(0.9) literally: x_v = σ(⊕_u M_uv x_u + b_v)
  with ⊕ the concatenation (block delegation), unobserved nodes at the fixed point.  The derivative
  recursions of CROSSDL_DERIVATIVES are the forward-mode sensitivities (InnerConvergence); the adjoint
  form gives the same gradients far more cheaply; WormPropagation is BPTT along random walks.

## Calibration of the reality (E00)

The first world design entangled all latent groups through dense random networks and rendered
*exchangeable* objects; cross-node inference was then not learnable (test NMSE 0.88 for D1 ← (D2, D5)
while the naive floor estimate was 0.012).  Diagnosis and fixes, in order:

1. exchangeable objects make the inverse map multi-valued → every latent group drives one object that
   lives in its own region of each sensor (band, frequency band, strip): inverse error 0.24 → 0.065;
2. dense two-layer parameter networks can fold → single-layer injective parameter nets;
3. data-limited regime (train 0.017 vs test 0.79 with 20k samples) → 80k additional simulated
   samples stored only as codes ("data capture in virtual space is near automatic");
4. intrinsic dimension → scalar latent groups: the pipeline then reaches the Bayes floor.

The final reality keeps everything that makes the problem non-trivial (heterogeneous high-dimensional
lenses, nonlinear rendering, entanglement ε = 0.25, private factors, noise, partial coverage that
forces integration of several nodes) while being learnable to low error.

## Corrections made after the first full run

The first complete run exposed several experiment designs whose outcome was trivial or whose
measurement did not test the claim.  Each was redesigned and rerun:

* **Consistency training of the cosmos (E07).** With the latent interlink nodes imputed at their fixed
  point, their consistency residual is identically zero, so the links *into* them received no gradient
  and kept their start values (24 tensors in the first audit).  `DLCosmos.relax_latents` now relaxes the
  latent states on the consistency energy (exact gradient, step halving) before the consistency step;
  StarPropagation and consistency training use it, and E07 reports the gradient before/after.
* **Gauss–Newton (E07)** is reported together with its inference trajectory: it lowers the consistency
  loss while the leave-one-out error rises and the fixed point stops converging.
* **Cosmos capacity (E07b)** was added because the document-exact cosmos stayed far above direct fusion.
* **Ring merging (E09-C)** first used two rings of the random 32-node reality without shared latent
  factors, so no merge could transfer information.  It now uses the hierarchical cluster reality, where
  the two rings share quad-level and global factors, and compares data-space errors against Bayes floors
  and direct links.
* **Navigation (E13)** first counted a task as solved only on exact equality, and its 12-node pool
  contained one informative node.  Tasks are now solved within a regret tolerance, the agents get larger
  budgets, the pool holds the informative nodes and distractors, and the synergy tasks are analysed
  separately.
* **Hypersimplex agent (E14)** first had a STOP action and collapsed onto it; the action became a no-op,
  and the policy is checkpointed on its validation loss (late PPO collapse is reported).
* **OOE (E15)** first studied one target, for which every method chose the same nodes.  It is now a
  population study over all 32 targets with exhaustive oracles, made cheap by a Gram-cached ridge probe.
* **Star symmetry (E19)** first relabelled the target together with the system, which only re-tested
  equivariance.  It now counts the relabellings that leave the loss invariant for symmetric data,
  a designated target and the real star data.
