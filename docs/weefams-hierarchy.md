# Towards a hierarchical clustering of MGnify windows

The goal (2026-12-04): a full hierarchy over all MGnify proteins, with a profile HMM at every node and nodes merged
greedily, highest-scoring first. The current weefams method (`weefams.md`, `weefams-fullscale.md`) is the test-bed:
it explores the protein space and trials the pieces this needs. This document records:
- what the target costs;
- which known optimisations make it workable;
- what the current method already does;
- the changes that move it towards the target, each with the test that decides it.

## The target

- **Leaves:** windows (50 columns, step 25) of sequence groups.
- **Edges:** scores of one node's model against another node's member cores.
- **Merging:** highest score first. Each merged node gets a model, and its model is scored against other nodes so it
  can find partners neither child had.
- **Masking:** a residue belongs to at most one node at a level, so neighbouring windows of one protein never merge
  out of phase.
- **Selection afterwards:** every node records its evidence (self-recall, `loo_bits`, size). The release is a set of
  non-overlapping nodes chosen from the tree by rules that can be rerun (Stage C).

## What it costs

Measured units (laptop, 8 workers):

| unit | value | source |
| --- | ---: | --- |
| one model, with the self-recall test: FAMSA, hmmbuild, held-out fragments | 0.035 CPU-s (dark m25), 0.15 (pfam m25) | WBUILD batch 0 of dark (12.6 CPU-s, about 360 models); batch 1 of pfam (582 CPU-s, about 4,000) |
| search, kfpfam r999 then HMMER | about 10⁻⁸ CPU-s per profile per residue | 691 profiles × 10⁵ MGnify90 representatives (mean 150 aa), 107.5 CPU-s |
| one model against all of MGnify (1.07 × 10¹² residues) | about 3 CPU-h | the line above |
| pfam m25 vertical tree | 507,560 windows, 87.0 M edges, 378,872 merges below height 1 (335,849 below the 0.95 cut) | `vtree.pkl` |
| groups of windows joined below height 1 (pfam m25) | 136,142; largest 31,696 windows; the 10 largest hold 21% | the same |

- **A model at every node is affordable.** On pfam m25 it means about 880,000 models (windows plus merges) against
  about 440,000 that WBUILD builds now (extrapolated from build batches 0–3). That is about 37 CPU-h against 18,
  while SEARCH took 281. Per million windows, at about 0.75 merges a window: 7–31 CPU-h.
- **Searching again after every merge is not.** That search is what lets a merged model find partners neither child
  had:
  - A global search per merge costs about 3 CPU-h, with 10⁷–10⁹ merges at full scale.
  - Strict greedy order is serial. Pfam's largest group (32k windows) would take about an hour; at full scale a
    superfamily-sized group (10⁷ windows) would take weeks.
- **The leaves can't be all proteins.** Windows of every protein would be about 4 × 10¹⁰ leaves with
  all-against-all edges. MGnify's own clusterings (Linclust and cascaded MMseqs2) already collapse 5.74 × 10⁹
  proteins to 1.66 × 10⁹ at 90% and 636 M at 30%. Those are the bottom of the hierarchy:
  - Leaves are windows of clusters above a minimum size. 5.15 M clusters have ≥ 25 members, about 36 M windows.
  - Singletons and small clusters join as recruits (search hits), as Stage B does, not as leaves.
  - Where a tree is wanted below 30% rather than flat clusters, kfp's k-mer spanning tree (`tree-index-plan.md`)
    gives one over all of MGnify, with no HMMs. Its plan estimates a few hundred to 1,000 core-h, reaching about
    60–70% identity.

## Optimisations, and what the current method already has

| optimisation | literature | current method |
| --- | --- | --- |
| Cluster on a sparse graph: only pairs with a hit, edges below a floor dropped | ProtoNet (average linkage on BLAST hits, all of SwissProt); ParHAC and TeraHAC ("Hierarchical Agglomerative Clustering of Trillion-Edge Graphs") | **Yes.** VTREE's `segjoin` keeps edges above `FLOOR`, from bottom-k protein samples |
| Exact average linkage by nearest-neighbour chain: O(n) memory, any order of mutual-nearest merges gives the same tree | Murtagh; Müllner, "Modern hierarchical, agglomerative clustering algorithms" | **Yes.** `segjoin::average_linkage` |
| Merge all mutually best pairs in parallel rounds | RAC ("Scaling Hierarchical Agglomerative Clustering to Billion-sized Datasets"); affinity clustering (Borůvka rounds) | No. Not needed at subset scale; a candidate for full-scale VTREE |
| Collapse near-identical sequences first; compare only k-mer-sharing pairs | Linclust, cascaded MMseqs2 | **Yes.** Profiles come from 30% clusters, and SEARCH is kfpfam's k-mer prefilter |
| Mask neighbouring windows | constrained clustering ("cannot-link") | **Yes.** A vertical edge needs windows of different profiles overlapping ≥ `vov` of the shorter span |
| Split into independent groups | connected components | Partly. WBUILD batches candidates; VTREE runs as one process |
| Rebuild the model at merges | SCI-PHY (agglomerative, profile per node, one family at a time) | Top-down only. Models are built at candidates (maximal nodes below 0.95), and children only after a failure or `MERGE_CMP` |
| Score nodes against each other's models | HMM-HMM all-against-all (e.g. AGNOSTOS), prefiltered | Partly. TILE scores up to 5 covering weefams on each covered weefam's held-out fragments, in one direction only |
| Search again with merged models | iterative profile search (PSI-BLAST, jackhmmer) | Once (Stage B); R7 measures a second round |
| A score that needs no search | MDL or information criteria (SCI-PHY, BETE) | Recorded but not used. `loo_bits` predicts self-recall at AUC 0.85–0.96 (R8) |

### Two cautions

- **Profiles break the property that makes parallel merging exact.** Nearest-neighbour chains and parallel rounds of
  mutually best merges give the exact greedy tree only when merging two groups never raises their score against a
  third above both parts' scores. Rebuilt profiles break this by design: the merged model is more sensitive. So:
  - Rounds over rebuilt models are an approximation of greedy order.
  - The tree can have inversions (a parent higher than its child).
  - Selection must not assume heights only go one way.
- **Rescoring only a merged node's neighbours is cheap.** Score the new model against the cores of the nodes either
  child is linked to:
  - pfam m25 averages about 170 links a window. At about 5 µs a Viterbi (50 columns × 75 aa, an estimate) and 10
    cores a node, that is about 10 ms a merge, far below the build.
  - It catches the common gain: a weak partner of one child that the merged model now scores well.
  - Partners neither child was linked to need a global search, run in batches over many nodes per round.

### Which apply to the current method now

| optimisation | now | where |
| --- | --- | --- |
| 1. pairs with a hit only (sparse graph) | in use | VTREE |
| 2. parallel rounds of mutually best merges | not needed at subset scale (VTREE 9 min; its 103.5 GB is the join, not the linkage) | H7, if full-scale linkage is too slow |
| 3. rescore only a merged node's neighbours | yes, as the merge step of a level built from the bottom up | H3 (TILE's pairs are the neighbours) |
| 4. rebuild only when the model changes | yes, in Stage B: a weefam's recruits are its own hits, so they can be placed by `hmmalign` on its model instead of FAMSA, then `hmmbuild`. FAMSA is 43–50% of WBUILD's CPU (H4), so this is worth a trial | R7 |
| 5. global search in batched rounds; node models against node cores | partly: Stage B is one round over proteins. Merging alone needs only cores (B3); recruiting needs proteins, sampled | H5, H6 |
| 6. independent connected groups | in use in WBUILD (batches of candidates), H3 (groups median 3) | H7 for VTREE |
| 7. a score without a search; select afterwards | yes: a Stage C floor on `loo_bits` (provisional weefams especially). As a pre-test triage it saves little: the search is 4–23% of WBUILD (H4) | Stage C |

## Selecting from the tree after the run (2026-12-05)

The tree's value is that it can be interrogated afterwards: different ways of choosing weefams, tried in minutes on
recorded data rather than by generating new sets. That needs each node's member sequences, not its model. Models,
cuts, self-recall and any cross-node scores can all be computed afterwards for the nodes a rule asks about.

**The current run already records this.**
- VTREE's `vtree.pkl` holds the whole average-linkage tree over the windows, every merge up to height 1. With it,
  `wsample.npz` holds each window's sample threshold.
- WEXTRACT's `wocc_*.npz` hold each window's sampled members as occurrences (window, protein, first and last
  residue). The sequences come from the proteins FASTA. WBUILD still reads `wmembers_*_*.pkl` (the same members with
  their segments), but those need not be kept.
- A node's members are its windows' members (the bottom-k of their union), exactly as WBUILD takes them. The
  training/held-out split is a fixed hash of the protein, so the tests are reproducible.

**Check (`explore/node_build.py`, dark m25):**
- It rebuilt 294 nodes WBUILD had built (batch 0). The recall was identical in every one.
- It built and tested 20 random nodes above the 0.95 cut, which WBUILD never builds: 3–112 windows, recall 0–0.88,
  median 0.06 CPU-s a node.
- Loading the members of 709 windows took 6 s.

**What to keep, per rung.** Today these are symlinks into `work/`, outside the bring-back list (now added in
`weefams-hpc-plan.md`):

| file | dark m25 | pfam m25 |
| --- | ---: | ---: |
| `vtree.pkl` + `wsample.npz` | 4 MB | 27 MB |
| `wmembers_*_*.pkl` (members with sequence segments; not kept) | 0.78 GB | about 18 GB (0.91 GB for 10 of 200 batches) |
| `wocc_*.npz` (members as occurrences; kept) | | about 0.9 GB (47 MB for the same 10 batches) |

**Occurrences only (`wocc_*.npz`, trialled on pfam m25 r6, 2026-12-05).**
- 10,070,003 occurrences from 10 of 200 build batches: 910 MB as `wmembers`, 47 MB as `wocc`. That is 19× smaller,
  4.9 B an occurrence (compressed).
- Writing them took 6.6 s over 11 shards, negligible next to WEXTRACT.
- `node_build.py --fasta` rebuilt batch 0's 1,227 nodes from `wocc` and the proteins FASTA. Recall was identical in
  every one. It took 10.1 s against 9.3 s from `wmembers`: reading the FASTA adds about 1 s.
- So the record per rung is `vtree.pkl`, `wsample.npz`, `wocc_*.npz` and the proteins FASTA. At full scale that is
  of the order of 50 GB per pfam-like rung, plus the FASTA, which is kept anyway.

**What can't be done afterwards:**
- Members come from the initial profiles' search. A node's model can't recruit proteins that search didn't find.
  Stage B's search does that, and its tree over the weefams is the next level, recorded the same way.
- Selection across rungs and Stage B needs each run's record.

**What a selection rule can use, per node:**
- from the tree: height, windows, profiles, members;
- computed on demand:
  - the model and its cut;
  - self-recall and `loo_bits`;
  - scores of its model on any other node's held-out fragments, which give TILE-style cover, parents against
    children, and so on.
- At 0.03–0.2 CPU-s a node, a rule that examines 10⁵ nodes costs a few CPU-hours, locally.

## From the current method to the hierarchy

The ladder and Stage B are already two levels of it:
- **Level 0:** 30% clusters (given).
- **Level 1:** VTREE's average-linkage tree over SEARCH's window graph, with models built top-down at candidates.
- **Level 2:** Stage B, where weefams search again and a second tree merges them.

The hierarchy is these levels repeated, with three changes:
- models at every node, built bottom-up;
- edges scored by models rather than by shared proteins;
- neighbouring windows masked as they merge, rather than tiled afterwards.

### Evidence that model-scored edges are the missing piece

Pfam m25, from TILE's existing hits (`tile_hits.npz`, 2026-12-04):
- 322,119 pairs: a covered weefam and one of its ≤ 5 coverers, scored on the covered weefam's ≤ 50 held-out
  fragments.
- The coverer finds ≥ 0.5 of the covered weefam's fragments in 31.5% of pairs, and ≥ 0.8 in 9.7%. The median is
  half of what the weefam finds itself.
- Joining pairs at ≥ 0.5 gives 9,682 groups of 74,738 weefams: median 3, largest 20,166.
  - That largest group is single linkage chaining through one big family.
  - Average linkage and a merge test would split it.

These are R4's homologous windows of different clusters: the shared-protein tree never joined them (median height
0.998), and TILE currently drops one of each pair. Their scores are computed already, in one direction, at no extra
search. Scored in both directions, they are the edges of the next level.

## Changes, in order

Each step is a trial on the subsets. A step changes the method only if its test favours it.

### H1. Record every built node (small; ready)

- **Change:** WBUILD's `merges_<b>.tsv` becomes a Nextflow output, and WCOLLECT concatenates it into
  `weefams.merges.tsv`.
- **Then:** every node built in the tree has a row with its recall and the information columns. A level-1 tree with
  evidence at each built node is the record Stage C selects from.
- **Check:** WCOLLECT's other outputs are unchanged.
- **Done (2026-12-04):**
  - The output is `merges_<b>.tsv` in WBUILD and `weefams.merges.tsv` in WCOLLECT (`nextflow/weefams.nf`).
  - On dark m25 build batches 0–3, `weefams.tsv` is byte-identical to the batches joined by hand, and
    `weefams.merges.tsv` holds the 144 rows of the four batch files.
  - Needs the next image.

### H2. TILE in both directions (small; ready)

- **Change:** TILE also scores each coverer's held-out fragments (≤ 50) with the covered weefam's model, and records
  both directions in `tile_hits.npz`. Decisions stay as now.
- **Cost:** about twice TILE's 2.4 minutes on pfam m25, plus TILE_FRAGS for the coverers' fragments.
- **Then:** each pair has a symmetric cross-recall: the share of each one's fragments the other finds at its own
  cut.
- **Done (2026-12-04), pfam m25:**
  - TILE_PLAN now also takes held-out members for coverers that aren't candidates: 13,378 more weefams, and 3.54 M
    fragments in all.
  - TILE writes `tile_rev.npz` (47,436 coverers' fragments, each scored by the candidates it covers; `who` holds
    the row ids). It is a TILE output in `weefams.nf`.
  - `tile_hits.npz` is identical to before. `tile.tsv` is identical to the `--miss 0.1` run.
  - Time: TILE 3.3 min against 2.4 (10 cores), TILE_PLAN 60 s, TILE_FRAGS 31 s.

### H3. WMERGE trial: the first bottom-up level (`explore/` script first, then a stage)

On pfam m25's TILE outputs, after H2:
1. Build the tree: average linkage over 1 − cross-recall (the mean of both directions). Each group of joined
   weefams is small (median 3), so a dense linkage per group (`segtree.linkage`) is enough.
2. Merge from the bottom up, highest first:
   - Build the merged model from both nodes' training members, in FAMSA with context, as WBUILD does.
   - Accept the merge if, at its own cut, it finds at least as many of the union of the children's held-out
     fragments as the children together (the reverse of `MERGE_CMP`).
   - If it fails, keep the children and stop climbing above them.
3. **Masking:** only pairs TILE links are candidates. Their training cores overlap ≥ half on the same proteins, so
   the members align in phase.
4. **Compare with TILE's drop:**
   - held-out fragments found;
   - model count and redundancy (5.84 now, 3.15 after TILE);
   - CPU;
   - how often a merged model beats its children;
   - inversions (a merge scoring above its parent).
5. **Decides:** whether WMERGE replaces or follows TILE. It is also the first measurement of "rebuild and compare at
   every node" at scale.

**Run (2026-12-04, `explore/wmerge_trial.py`, pfam m25 after H2, 2,000 groups sampled, seed 0):**
- **Scores:** 322,119 pairs scored both ways; 28% have a mean cross-recall ≥ 0.5.
- **Groups** are components of pairs above 1 − H. Every merge below H has such a pair between its sides, so no merge
  is lost.
  - At H 0.5: 10,643 groups of 70,631 weefams, median 3, largest 6,972.
  - At H 0.7: 7,331 groups, largest 45,628, too large for the dense linkage.
- **Tolerance T:** a merge is accepted if it finds at least as many of the union's fragments as its two children
  together, less T of the union.
- **Coverage:** found means a held-out fragment found by any kept model of its group. These are groups of ≤ 30
  weefams, scored on all the group's fragments.

| H, T | merges accepted | final models, from | found: all weefams / TILE's kept / WMERGE's | models: TILE / WMERGE |
| --- | ---: | --- | --- | --- |
| 0.5, 0 | 1,707 of 4,372 (39%) | 10,189 from 11,896 | 0.859 / 0.834 / **0.860** | 4,530 / 6,496 |
| 0.5, 0.05 | 71% of pairs | | 0.859 / 0.834 / 0.854 | 4,530 / 5,454 |
| 0.5, 0.1 | 90% of pairs | | 0.859 / 0.834 / 0.842 | 4,530 / 4,730 |
| 0.7, 0.1 | 5,627 of 6,691 (84%) | 7,769 from 13,396 | 0.869 / 0.859 / 0.855 | 5,836 / **5,251** |

- **A merged model seldom finds more than its two children together.**
  - The difference is a median −0.02 of the union's fragments (p10 −0.10, p90 0.00) at every setting.
  - These pairs already overlap on the same proteins' residues, so at this level merging compresses rather than
    gains sensitivity.
  - Any gain should show in recruiting: a merged model searched again (Stage B, H5).
- **At a matched loss, merging and tiling are close.**
  - At H 0.7, T 0.1: 10% fewer models than TILE, finding 0.004 less.
  - At H 0.5, T 0.1: 4% more models, finding 0.008 more.
  - Merging keeps each model's members (more of them) and records the tree. Tiling keeps the original models and
    drops some.
- **Cost:** about 0.05 CPU-s a merged build, 0.10–0.11 CPU-h for the sample (4,372–6,691 builds), and under a
  minute's wall time on 10 cores.
- **These groups were wrong, and so was this comparison.**
  - Grouping by components of strong pairs is single linkage: it chained 45,628 weefams into one group at H 0.7.
  - Counting fragments inside a group misses TILE's coverers outside it.
  - The run below replaces both.

**Rerun with sparse linkage and a global comparison (2026-12-05, every subtree, T 0.1):**
- **The linkage:** `segjoin.linkage` (exposed from the Rust NN-chain VTREE uses: memory follows the edges) over all
  96,171 scored weefams and 322,119 pairs takes 0.3 s.
- **The jobs:** each subtree below H is independent. Below 0.5 there are 22,581 subtrees, median 2 weefams, max 9;
  below 0.7, 24,456, max 12.
- **The measure:** every scored weefam's own held-out fragments (3.54 M), found by the models each method keeps for
  it. TILE's are the weefam itself if kept, and its kept coverers. WMERGE's is its final model.

| | models | fragments found | CPU |
| --- | ---: | ---: | ---: |
| every weefam, untiled | 96,171 | 0.730 | |
| **TILE** (`--miss` 0.1) | **52,124** | **0.757** | 0.5 h (both directions) |
| WMERGE, H 0.5 | 71,965 | 0.720 | 0.50 h (27,066 builds; 24,206 accepted) |
| WMERGE, H 0.7 | 65,140 | 0.715 | 0.72 h (37,544 builds; 31,031 accepted) |

- **TILE is better on both counts:** fewer models, and more found than even the untiled weefams. Its coverers find
  fragments that the covered weefam misses.
- **Why WMERGE loses:**
  - Its pairs are symmetric (mean cross-recall). TILE's are containment: a large coverer finding a small weefam's
    fragments, whatever the small one finds of the large.
  - Each merged model loses a median 2–3% of its children's fragments (p10 −11 to −14%).
- **Verdict: WMERGE is not adopted; TILE stays.**
- **For the hierarchy:** at this level the right operation is absorption (a containing node keeps its model and takes
  the contained node's members as recruits), not a symmetric merge with a rebuilt model. That is what TILE plus
  Stage B's recruitment already do.

### H4. `loo_bits` as a pre-test triage in WBUILD (measure first)

- **Measure:** WBUILD's CPU split three ways: FAMSA, hmmbuild, the self-recall search. The FAMSA share also decides
  whether Stage B should place recruits with `hmmalign` on the existing model instead (optimisation 4).
- **If the search is half or more:** skip it when `loo_bits` < 0.5 and treat the node as failed (its children are
  tried). That loses 0–1% of passes (R8).
- **Measured (2026-12-04, `explore/wbuild_timing.py`, process CPU time of each call in every worker):**

  | WBUILD batch | timed CPU-s | FAMSA | hmmbuild | self-recall search | information columns |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | pfam m25, batch 1 (2,455 tested, 1,597 merges replaced) | 495 | 50% | 21% | 23% | 6% |
  | dark m25, batch 0 | 12 | 48% | 46% | 4% | 2% |
  | dark m25, batch 1 | 10 | 43% | 47% | 8% | 2% |

  - The untimed rest (gathering members, cutting fragments) is about 15% of pfam's 582 CPU-s.
  - **The search triage is not worth doing.** The search is 4–23% of WBUILD, and the triage would skip it on a
    fraction of nodes.
  - **Building is the cost:** FAMSA and hmmbuild together take 70–95%. So the optimisations that pay are building
    fewer models, and placing members without FAMSA:
    - In Stage B, a weefam's recruits are its own hits. Placing them with `hmmalign` on its model would replace about
      half of each build's CPU. Trial it with the R7 run.
  - The information columns cost 6% on pfam, more than the 2% measured on dark. Their leave-one-out is
    O(members × columns).
- **In the hierarchy:** every node gets `loo_bits`, and only nodes Stage C might select get the search.

### H5. R7's second round of Stage B (planned)

- **Measures:** the share of weefams that change in a second round. This is how many rounds of "rebuild, search
  again, merge" the hierarchy needs.
- **If round 2 changes little:** the hierarchy needs global searches only at a few levels, and local rescoring
  between them.

### H6. Model-scored edges in VTREE (B3; after H3)

- **Change:** score window models against other windows' member cores (short against short, kfpfam's best case) and
  add those edges beside the shared-protein edges.
- **Reaches:** pairs that no shared core links, which TILE's edges can't.
- **H3 showed merged models don't beat dropping (TILE).** So these edges would serve absorption: TILE's coverer
  relation for pairs that share no cores. They wouldn't serve symmetric merges.
- **Cost:** pessimistically, extrapolated from the unit above: profiles × cores × residues × 10⁻⁸ CPU-s. Measure on
  the 1 M test's rung-1 library first, as `weefams-hpc-plan.md` B3 says.

### H7. VTREE at full scale (A4's numbers)

- **Now:** pfam m25's VTREE took 9 minutes and 103.5 GB for 507k windows.
- **Options if memory grows past a node:**
  - run the linkage per connected group (the groups are small: largest 6% of windows);
  - the join's buckets are already bounded by `SEGJOIN_MAX_BYTES`;
  - RAC-style parallel rounds.
- **Decide from:** the 10% ladder trial's VTREE memory.
- **The linkage itself is not the problem** (synthetic graphs, `segjoin.linkage`, 3.4 edges a node, one core): 10⁵
  nodes 0.2 s / 0.1 GB, 10⁶ 3.1 s / 0.5 GB, 10⁷ 42 s / 3.5 GB; 10⁶ nodes at 20 edges a node 11 s / 2.9 GB. It is
  linear, so 10⁸ nodes would take about 7 minutes and 35 GB. VTREE's 103.5 GB is the join (finding the pairs), not
  the linkage.

## Scaling to full scale (local measurements, 2026-12-05)

**How many weefams.**
- The subsets are 5.0 M MGnify90 representatives each: whole 30% groups, about 0.3% of the 1.66 × 10⁹.
- Each gives about 10⁵ weefams: pfam m25 99,650 (55,603 after TILE), dark 106,135 over three rungs.
- Scaled linearly, full scale is about 3 × 10⁷ weefams before tiling. That is an upper bound: across all of MGnify,
  homologous families meet, and TILE and Stage B fold them together.
- So the range is 10⁶–3 × 10⁷.

**Cost per 10⁶ weefams, measured on pfam m25:**

| stage | per 10⁶ weefams | memory | how it scales | at 3 × 10⁷ |
| --- | --- | --- | --- | --- |
| WBUILD (FAMSA, hmmbuild, test, information columns) | about 320 CPU-h (pfam; one batch extrapolated) | per batch | linear, parallel | about 10⁴ CPU-h |
| TILE_PLAN (`cover_by` over every training core) | 0.2 CPU-h | 2.5 GB for 28.7 M member rows (about 88 B a row): **25 GB per 10⁶ weefams in one process** | linear; now split by protein hash | 8 parts: 0.85–1.04 GB each on pfam m25 (3.4 GB in one) |
| TILE_FRAGS + TILE, both directions | about 5 CPU-h | small | linear, parallel | about 150 CPU-h |
| WMERGE, had it been adopted | about 7.5 CPU-h | small | linear: subtrees ≤ 12 weefams | about 230 CPU-h |
| sparse linkage over the scored pairs | seconds | about 0.35 GB per 10⁶ | linear | minutes, 10 GB |

**For scale:** SEARCH took 281 CPU-h on pfam m25 and 0.6 on dark. Scaled linearly by 330, that is 10⁵ and 200
CPU-h. The search's real cost follows hits, so the ladder's exclusions and `--sample` decide it (`weefams-fullscale.md`).

**Suitable for full scale:**
- **TILE: yes, now that TILE_PLAN is split (2026-12-05).**
  - `cover_by` compares cores on one protein, so it splits by protein hash.
  - Stages, all in `weefams.nf`:
    - `tile-rank`: training cores per weefam, file by file.
    - `tile-cover --part i --of P`: proteins with hash mod P = i. Writes the cores covered per weefam, the cores
      per (weefam, coverer), and each weefam's 50 lowest-hash held-out members in the part.
    - `tile-plan`: sums the parts, folding the held-out members in part by part. With no parts it runs one part
      itself.
  - The parts are hash modulo, not hash ranges. Members are a bottom-k sample by this same hash, so ranges put 62%
    of the cores in the first part.
  - **Check, pfam m25:** one part and 8 parts each give a `tile_plan.npz` identical to the unsplit code's.
  - **Memory:** each of 8 parts takes 0.85–1.04 GB (1.8 M training cores each), and the sum 1.2 GB, against 3.4 GB
    in one process.
  - The parts read WBUILD's per-batch chain files one at a time. A part's floor is one file's columns plus its share
    of the cores.
- **The information columns and `weefams.merges.tsv`: yes.** They add 2–6% to WBUILD and one file.
- **TILE in both directions: yes.** It adds about 40% to TILE's search, which is small. It is kept as the record of
  the pairs, since WMERGE isn't adopted.
- **WMERGE: no.** It is cheap enough and scales linearly, but it loses to TILE on quality (H3).
- **Sparse linkage:** fits any size here; VTREE's join is the part to watch (H7).

### Not adopted

- **Strict global greedy order** with a search after each merge: serial, and 10⁶–10⁹ times the cost of a round.
- **Proteins as leaves:** MGnify's clusterings already do that level for free.
- **WMERGE, a symmetric bottom-up merge of TILE's pairs with rebuilt models (H3):** it keeps more models than TILE
  and finds less (0.715–0.720 against 0.757).
- **`merge_js` to decide rebuilds:** R8 found it doesn't identify merges that give way to their children. A
  doubling rule (rebuild when a node has doubled in members) is the alternative, if rebuilds ever dominate.
