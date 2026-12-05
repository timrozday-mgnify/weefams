# Weefams: method now and intended design

*Window-Extracted Elementary families.* This document describes the method as it stands on 2026-11-23, and the design it is meant to reach when fully built. The evidence behind each choice is in the exploration notes (phase4.md, kept privately and not in this repo; cited below by section), and the dated decisions are in [progress.md](progress.md).

## 1. Purpose

Weefams are short protein profile HMMs (40–100 columns), one per conserved stretch of sequence. They are built automatically from MGnify proteins, and their job is to profile metagenomes with [kfpfam](https://github.com/timrozday-mgnify/kfpfam) (k-mer prefilter, then HMMER).

- **One region per profile.** A weefam covers one conserved stretch: a window of the initial profiles and its conserved context, up to 100 columns. Reads hit them partially, so the cut and the information per column are set so that any read length scores without extra penalty (§3.7).
- **Own cut score.** Each weefam carries a cut score (a GA): the score at which 0.01 false positives are expected over 10⁹ targets, from its own calibration.
- **Families are built from weefams, not the reverse.** Larger units (domains, architectures, higher-order families) are meant to be assembled from weefams afterwards.
- **Pfam is a reference, not a target.** It is the answer key for recall, boundaries and short families. Matching Pfam's families isn't the goal.

## 2. The idea in one paragraph

1. Cut every initial profile (for example, profiles of 30% protein clusters) into overlapping windows of 50 columns, step 25.
2. Search the initial profiles against all proteins once. Each hit places its windows on the proteins' residues, and each placement is an occurrence.
3. Merge windows of different profiles that cover the same residues on the same proteins (vertical merging, homology only), using a sparse average-linkage tree.
4. Each node of that tree is a candidate weefam. Its members are the union of its windows' occurrences (the pseudo-merge), so no profile is built to decide most merges.
5. A real weefam is built only at chosen nodes, from its members plus 25 residues of context on each side. It keeps the conserved segment of the members' alignment, 40–100 columns, weighted to a fixed information per column.
6. Each weefam is given its cut score and tested on read-length fragments of held-out members.

Neighbouring windows of one profile never merge, and a weefam reaches at most 25 residues past its window, so it can't fuse two domains. Larger structure is left to a separate, later step.

```
initial profiles ──► windows (50 / step 25) ──┐
proteins ──► kfpfam filter + HMMER (once) ────┴─► occurrences (window, protein, residue range)
                                                        │
                                       vertical tree (segjoin: other profile, same residues)
                                                        │
                           pseudo-merge members ──► chosen nodes ──► weefam build (40–100 columns)
                                                        │
                                  E-bound cut ──► self-recall on reads ──► weefam library
                                                        │
                                  (intended) horizontal trees, higher-order profiles, kfpfam index
```

## 3. The method as it stands

The weefam workflow is production code:
- `phase4/weefams.py` holds the method;
- `phase4/stages.py` runs it as the stages `vtree`, `wextract`, `wbuild` and `wcollect`, or all in order with `weefams-local`;
- `nextflow/weefams.nf` runs the same stages under Nextflow.

The method was validated in the `explore/` scripts. Section 4 is what isn't built yet.

### 3.1 Inputs

- **Proteins:** MGnify protein sequences. The tests use the first 1 M MGnify90 representatives (`data/scale/`) and a 213 k-protein Pfam-annotated test set (`data/phase4/`).
- **Initial profiles:** MMseqs2 30% identity clusters with ≥ 25 members, built with FAMSA and hmmbuild. On the 1 M set that gives 691 profiles (`phase4/costs.py build`; in the workflow, `weefams.nf --clusters`). The design also allows a cascade of Pfam plus clusters with > 50 / 25 / 10 / 5 members (plan.md §9.1).

### 3.2 Search: kfpfam prefilter, then HMMER (`phase4/segpipe.py`, `phase4/stages.py`)

- **kfpfam's Rust filter in its r999 mode** (since 2026-11-26): the spaced seed `10110001` with a T per profile, the highest at which a 50-residue stretch scoring 30 bits holds no seed with probability under e^−6.4 (θ 6.4; every profile's cut at Z ≥ 10⁶ is above 30 bits, where the seed table caps a threshold, so the index doesn't depend on Z); bar 17, gate 16.5, a band of 15 around each diagonal at the bar until one passes. It runs in 100 k-protein blocks, with AVX-512, AVX2, SSE4.1 or NEON chosen at run time.
- **Hand-off:** pairs with gapped score ≥ 23.25 go to HMMER.
- **HMMER:** each profile's candidates are searched (domain E ≤ 1e-3 at Z = all proteins). Best domain only. Until 2026-11-23 `stages.py` used Z = 10⁶ whatever the input, so a run on 10⁹ proteins would have called hits at E ≤ 1.
- **Earlier settings' recall:** on 50,000 proteins the prefilter kept .9960 of hits at Z 10⁶ (.9931 before), and .9987 of the hits and of the window occurrences that count at Z 10⁹ (.9982 and .9983 before).
- **r999 against the earlier settings** (T 7, bar 22, gate 18, hand-off 30 + log2(Z / 10⁶)), on 691 initial profiles × 100,000 MGnify90 representatives, E ≤ 10⁻³ at Z 10⁹ (`hmmsearch`: 182 CPU-s, 63,923 hits): r999 107.5 CPU-s for 99.94% of the hits, the earlier settings 79.1 for 99.82%. On the 1 M test, rung 1 of the ladder (profiles from clusters of ≥ 25): 6,162 weefams against 6,206.
- **Earlier settings' cost:** 0.53–0.69× the filter of before 2026-11-23 on the same laptop. They handed on 5.0 random candidates per 10⁶ pairs at Z 10⁹, against 46 at the old hand-off of 30 (phase4.md, "The pre-filter after kfpfam's November changes").

### 3.3 Windows and occurrences (`phase4/segtree.py`)

- **Windows:** W 50, step 25, the defaults (env `SEG_W`, `SEG_STEP`). A profile with M ≥ W gets windows 1–50, 26–75, …, plus one ending at M. A profile shorter than W is one window of its own length.
- **Occurrences:** a hit occurs in a window if its alignment spans at least `need(window length, protein length)` = max(20, 0.7 × min(window length, protein length)) of the window's columns. That is 70% of the window or of the protein, whichever is shorter, with a 20-residue floor, so short proteins and fragments can be members.
- **Record:** (window, protein, first residue, last residue) matched inside the window.
- **Why both rules matter:** 19% of sample proteins are < 50 aa, and 9% of Pfam models are < 50 columns. Before these rules, both were silently dropped.

### 3.4 Vertical tree (`segjoin/`, Rust; `explore/vertical.py` is the dense reference)

- **Similarity of two windows:** occurrences on proteins where the two windows come from different profiles and their residue ranges overlap by ≥ 75% of the shorter range, divided by the union of the two windows' occurrence counts (Jaccard).
- **No within-profile edges,** so neighbouring windows never merge vertically.
- **Linkage:** exact sparse average linkage by nearest-neighbour chain over a bucketed inverted index (protein → windows). Memory is bounded by `max_bytes`, and runs are reproducible because the hasher has a fixed key.
- **Call:** `segjoin.tree(seg, prot, n, lo=, hi=, prof_of_seg=, vov=0.75)`, C `sj_tree_vertical`. Run it exact (no protein sampling), floor 0.05.
- **Check:** on 10,051 windows (691 profiles, 4.1 M occurrences) it reproduces the dense tree at every cut (ARI 1.000) in 0.3 s and 0.6 GB. Protein sampling degrades it (ARI .71–.97).
- **Stage:** `stages.py vtree` builds it from all round-0 occurrences and writes the candidate weefams. These are the maximal nodes below height 0.95, plus windows under none.

### 3.5 Candidate weefams and the pseudo-merge

- **Candidates:** nodes of the vertical tree below height 0.95.
- **Count:** on the full-scale test set, a cut at 0.95 leaves 0.65 candidates per window (9.4 per initial profile), and 79% are single windows.
- **Pseudo-merge** (no profile built): a node's members are the union of its windows' occurrences, grouped per protein when they overlap. Each member's position is the median centre of its occurrences, giving 50 residues around it.
- **Registration isn't needed:** putting windows in a shared frame by offsets changed nothing, since offset spreads are ≤ 14 residues.

### 3.6 Building a weefam (`weefams.build_trim(..., width=(40, 100), ere=1.1)`)

1. **Split members.** Members are split by protein hash into training and held-out halves (`train()`). The split is independent of the sampling hash.
2. **Sample.** Up to 300 training members are taken in coordinated hash order (the same proteins for every node).
3. **Align.** The members' hull regions (the union of each member's occurrences), plus 25 residues of context on each side (`CONTEXT`), are aligned with FAMSA, with refinement off. pyfamsa 0.7.0 segfaults intermittently in refinement (§3.10). Without context, nothing can make a profile longer than its window (the free-length hull is 50 columns too).
4. **Choose columns.** Match columns are those with ≥ 50% occupancy (as hmmbuild's symfrac 0.5). Each column's information is occupancy × relative entropy to background, in bits. The weefam keeps the best segment of (information − 0.59 bits), widened to 40 or cut to 100 columns (`WIDTH`), as the most informative run of that length. Below about 40 columns, members don't reach a ~31-bit cut reliably.
5. **Build.** hmmbuild runs with the hand architecture, using the RF line from step 4, and with a per-column information target of 1.1 bits (`ERE`, hmmbuild `--ere`). HMMER's default holds a model's total near 55–59 bits whatever its length, which thins long models (0.59 bits per column at 100) so that short reads on them score less. HMMER's E-value calibration comes with the build.

Result on the 1 M run: median 97 columns for single windows (p10–p90 71–100) and 100 for merged nodes. 0.4% are shorter than 50.

Alternatives tested and rejected:
- **Occupancy-chosen columns:** worse on large nodes (.68 vs .80).
- **40-residue cuts aligned on their own:** ragged ends align badly.
- **Count-merge of column-aligned child profiles without re-alignment:** columns blur; .79 on small nodes, .20 on large.
- **Slices of the original profiles:** .38.
- **Padding 40-residue windows out to 50:** same recall, but 13% of hits cross a Pfam boundary against 4%.
- **Fixed 50 columns** (production until 2026-11-12): fewer reads found at 33, 50 and 83 aa (§3.7).

### 3.7 Cut score: the E bound (`weefams.e_cut`)

The cut is the score at which 0.01 false positives are expected over Z = 10⁹ targets, from the weefam's own calibration: t = τ + ln(Z / 0.01) / λ, about 31 bits (median 30.6).

- **Any read length.** HMMER's local-alignment tail doesn't depend on alignment length, so neither does the cut. A shorter read still scores less because it carries less information, but there's no penalty beyond that. Together with the fixed information per column (§3.6), this is what lets long weefams help reads of every length.
- **The read-level test** (phase4.md, "Read-level test"; 100,000 reads from held-out proteins; found / true share of hits):

  | Read length | fixed 50, balanced cut (earlier production) | adopted: 40–100 columns, E cut, 1.1 bits per column |
  | --- | --- | --- |
  | 33 aa | .534 / .940 | .554 / .954 |
  | 50 aa | .767 / .932 | .793 / .920 |
  | 83 aa | .892 / .919 | .920 / .884 |

  The adopted library finds more reads at every length. Its true share of hits is higher at 33 aa, and lower at 50 aa (.920 against .932) and 83 aa (.884 against .919). The extra hits are wrong-family hits (24 against 7 per 1,000 reads at 50 aa) and no-truth hits (16 against 9). Truth is incomplete and reversed decoys never pass, so some of these may be real homologs.
- **The earlier balanced cut** (`weefams.balanced_cut`, still used by `explore/`) minimised missed members + c × expected false positives, with c = 10. On whole members it rises with profile length (to 44 bits at 100 columns), because members score higher on longer profiles, so reads can't reach it.
- **Decoys:** they never moved a cut (reversed proteins, reversed member regions, reversed reads). Calibration sets the cut, and decoys are an audit (§4.1).

### 3.8 Self-recall test

- **Test:** score one 50-aa fragment of each held-out member (`read_fragments`: centred at a point of its span chosen from the sequence) against the weefam. Recall is the share found at its own cut, with the hit covering ≥ 50% of the fragment. Scoring whole members instead lets long profiles with context pass nearly everything (104–177 rejected against 539), because members score far above the cut; read-length fragments restore the separation.
- **Merge decision:** low recall means the node is not a family. Accept a merge's weefam only if it recovers most held-out members. Otherwise keep the children.
- **On the 40-residue tree** it separated non-families (large nodes of profile-end windows: .27) from Pfam nodes (.83).
- **On the 50-residue tree** the separation is weaker (.62 vs .74), which is why a direct measure of non-families is open (§5).

### 3.9 The production pipeline (`phase4/stages.py`, `nextflow/`)

**Weefam workflow** (`nextflow/weefams.nf`, or `stages.py weefams-local`):
1. **shard-proteins:** equal shards (`--shards`), or shards of a fixed size in one pass (`--per`, for full scale). Input is plain or gzip FASTA, any line wrapping. Protein ids are int64, so every MGnify protein (5.7 × 10⁹) can be searched; the vertical tree's protein sample is renumbered for segjoin when an id reaches 2³². `--sample F` keeps the proteins whose name hashes below F: the same set whatever the input order or sharding, for trial runs.
2. **Round 0 only:** split-profiles, then prep-chunk and search per chunk and shard. Search also writes the occurrences, with residue ranges, of the protein sample: hash < `SEG_FRAC` (Nextflow `--frac`).
3. **vtree:** one job. It builds the vertical tree from the protein sample, exact at `--frac 1`, and chooses the candidate weefams. It also sets each window's member-sample threshold (`wsample.npz`):
   - if the protein sample holds ≥ 600 of the window's proteins, the 600th smallest hash among them. The sample is the lowest hashes, so this is the exact global bottom-600.
   - otherwise, a threshold for about 1,200 expected members, from the sampled count;
   - with no sampled proteins, everything.
4. **wextract:** per protein shard. It keeps each window's occurrences below its threshold, plus each kept protein's sequence around them, padded by 25. It writes one file per build batch, and filters each occurrence file as it reads it.
5. **wbuild:** per batch of candidates, in a process pool. Each candidate:
   - takes its node's bottom-k members, below the smallest threshold of its windows, split into training and held-out by an independent hash bit. Each of these sets is a uniform sample, so the KMV member count holds; with fewer than 600 members it is count / threshold.
   - builds a 40–100-column weefam from training members with context (§3.6);
   - sets the E-bound cut (Z 10⁹; Nextflow `--wee_z`);
   - scores read-length fragments of the held-out members;
   - keeps the weefam if held-out recall at the cut is ≥ 0.5. Otherwise its two children are tried, recursively.
   - The cut is written as the HMM's GA line.
6. **wcollect:** writes `weefams.hmm` and `weefams.tsv`. The table has per candidate tested: node, windows, profiles, estimated members (KMV), training and held-out counts, length, cut, expected false positives, recall and accepted; `provisional` and `lowc`; and the information columns
   `re_pos`, `neff`, `loo_bits` and `merge_js` (weefams-review.md, R8). WBUILD also writes `merges_<batch>.tsv`, the
   merges replaced by their children (failed or given way), joined by WCOLLECT into `weefams.merges.tsv`.
7. **Chaining data** (`weefams.chain.npz`, from wbuild and wcollect): everything a later chaining, trimming or seed-refinement step needs, for the accepted weefams.
   - **members:** `wee` (node id, the HMM's name without "wee"), `protein` (global id, its position in the input FASTA), `lo`–`hi` (the member's residues from the occurrences), `core_lo`–`core_hi` (training members: the residues aligned to the weefam's first and last column; −1 for held-out), `train`, and `score` (held-out: best bits on its read fragment).
   - **windows:** `win_wee`, `window`, `profile`, and `col_lo`–`col_hi` (the window's columns in its initial profile; split-profiles now records profile lengths).
   - **Why it's enough for chaining:** member samples come from one hash order, so neighbouring weefams share proteins (median 57 training proteins for weefams holding consecutive windows of one initial profile, 1 M run). Their offsets on those proteins are consistent (median absolute deviation 0 residues), and with about 97 columns over windows 25 apart, neighbours overlap by a median of about 72 residues.
   - **Checks:** core span / weefam length median 1.00 (p10 0.86, p90 1.04); the weefam's own alignment covers ≥ 80% of the saved core on 97% of 2,000 training members.
   - **Size:** 8.8 MB for 6,196 weefams (1.06 M member rows). At full scale, about 1.5 KB per weefam compressed.
   - **Also stored:** each member's protein length (`plen`), so chaining needs no sequences. Integer columns are int32, the protein int64.
   - **Not stored:** the member alignments; FAMSA on the saved members reproduces them (refinement off, deterministic).
8. **CHAIN** (post-processing, `phase4/chaining.py`): neighbouring weefams merged by co-occurrence into a greedy tree (`weefams.chaintree.npz`), and the chains at merge score ≥ 0.9 (`weefams.chains.tsv`: chain, weefam, position in the chain's frame). On the 1 M run it takes 1.5 s and 0.3 GB, giving 2,226 chains from 6,196 weefams. The method and its evaluation are in phase4.md, "Chaining weefams".

**Run with the new pre-filter (2026-11-23):** the same inputs. 718,140 hits (716,614 before) and 4.15 M occurrences; 6,984 candidates tested, **6,206 weefams accepted** (6,196 before), median self-recall 0.90, median cut 30.6 bits. The weefams don't depend on the last 0.3% of hits: at T 6.5 and bar 20, with 720,260 hits, 6,186 are accepted.

**Run with the adopted method (2026-11-12):** 691 initial profiles × 1 M proteins; 4 shards, 2 chunks, 2 batches. 6,973 candidates tested, **6,196 weefams accepted**:
- **single windows:** 4,874; median 97 columns; about 103 members; self-recall 0.91; cut 30.6 bits;
- **merged nodes:** 1,322; median 100 columns; about 290 members; self-recall 0.84; cut 30.7 bits;
- **rejected:** 771 single windows (self-recall 0.34, median 78 columns), plus 6 with too few members;
- **run time:** 190 s locally, 1.4 GB peak.

**First run (2026-11-11, fixed 50 columns, balanced cut):** the same input and split.
- **Tree:** 10,051 windows and 4.1 M occurrences gave 6,527 candidates (5,128 single windows).
- **Testing:** 6,671 were tested, counting children tried after a rejected merge, and **6,126 weefams were accepted**:
  - **single windows:** 4,777; about 104 members each; length 50 (23% shorter, where the alignment has fewer than 50 match columns); self-recall 0.89; cut 35.5 bits;
  - **merged nodes:** 1,349; 2 to 109 windows; about 288 members each; self-recall 0.90; cut 27.2 bits;
  - **rejected:** 539, all single windows (self-recall 0.32), which have no children to fall back to, plus 6 with too few members.
- **Run time:** 164 s locally, 219 s with Nextflow (20 tasks), with a 1.4 GB peak.
- **Same output both ways:** `weefams.tsv` is byte-identical, and `weefams.hmm` is identical apart from HMMER's DATE and COM header lines.

**Earlier pipeline** (`nextflow/main.nf`, `stages.py local`; kept for comparison):
- the protein-rule segment tree over all windows;
- a real (hull, free-length) profile built at low-overlap merges (children's Jaccard < 0.5, joining new profiles) and at large nodes (≥ 20 profiles, then each doubling);
- the new profiles searched again for two rounds.

**Distributed run:**
- proteins are sharded and profiles chunked, using global IDs;
- each round runs filter → search → reconcile (tree) → extract → build;
- the reconciled result is exact: the Nextflow and local trees are identical;
- Nextflow DSL2 with docker, apptainer, singularity and slurm profiles, plus a container (`container/Dockerfile`, Rust builds of segjoin and the kfpfam filter). `weefams:0.8` (2026-11-26) has kfpfam r999, initial profiles from clusters and int64 protein ids.

**Rerun on 2026-11-11** at W 50 with the short-input rules: 691 profiles × 1 M proteins. Round 0 gave 10,051 windows and 111 nodes selected. Nextflow took 316 s and the local run 248 s, each peaking at 1.4 GB, with identical trees.

### 3.9a Why HMMs at all

Weefams are windows that generalise across orthologues, with their members. The HMM is one representation, derived from the members (phase4.md, "Do weefams need HMMs?"):
- **kfpfam uses only the HMM's scoring matrix** for its k-mer index, and HMMER for the final call.
- **The matrix is what generalises.** On 50-aa reads at zero decoy hits, exact member 5- or 6-mers find .23–.36, kfpfam's filter on the matrix finds .70, and HMMER finds .85.
- **The HMM build is cheap and supplies calibration:** a length-free cut per weefam. A k-mer-only library would need its own null per window.
- **Members and coordinates are kept** (`weefams.chain.npz`), so profiles can be rebuilt, chained, trimmed or refined later without re-searching.

### 3.10 Robustness

- **FAMSA refinement off.** pyfamsa 0.7.0 segfaults intermittently in `CFAMSA::RefineAlignment` (macOS crash reports).
- **Pools fail loudly.** Pools are `concurrent.futures.ProcessPoolExecutor`s, which raise if a worker dies; `multiprocessing.Pool` hung instead, and that was the cause of every build-stage stall.
- **Retries.** Nextflow retries a failed task twice.
- **Reproducibility.** segjoin's linkage uses a fixed-key hasher, and inputs are sorted, so runs give the same tree.

### 3.11 What the evidence says so far

Numbers are held-out recall at the weefam's own cut unless stated (phase4.md, "Weefams"). They were measured with fixed 50-column weefams and the balanced cut, before the 2026-11-12 change; the read-level test (§3.7) is the measure of the adopted method.

| Question | Answer |
| --- | --- |
| Do 50-column weefams find a Pfam node's members? | .93 / .89 / .74 on small / mid / large nodes (50-residue tree), equal to free-length hull profiles on small and mid nodes (.93 / .92). The 8 large nodes are the gap. |
| Do they stay inside domains? | 4% of hits run ≥ 10 residues past the Pfam envelope (hull profiles 11%); second-domain overlap is at the floor of overlapping annotations. |
| Longer than 50? | 60 / 80 columns gain recall from shared flanks, but 12% / 36% of hits cross domain boundaries, and at 80 the self-recall test no longer separates non-families. |
| Short Pfam families (< 50 columns)? | 50-column weefams find .65 / .73 / .81 of members (families ≤ 25 / 26–35 / 36–49 columns), against .02 / .31 / .67 for Pfam's own models at a 10⁹-protein cut. They gain by including conserved flanking context, so they label "short family + context". |
| Short proteins? | Members < 35 aa: .51; 35–49 aa: .73; ≥ 100 aa: .69. |
| Off-target hits? | About 0.01–0.02 per member, no higher than hull profiles. |

### 3.12 Cost

Per weefam (single process, fixed 50 columns): align 0.015–0.018 CPU-s, build 0.011, self-recall 0.012–0.028, decoys (if kept) 0.014. That is 0.04–0.07 CPU-s in all. The adopted build aligns regions 50 residues longer and no longer scores training members: the 1 M run took 190 s against 164 s.

Full scale, 10⁹ proteins:

| Stage | 10⁵ initial profiles | 10⁶ |
| --- | --- | --- |
| Search (filter join about 1,500 / 15,000; HMMER and extraction about 200 / 2,000) | 1,700 CPU-h | 17,000 |
| Vertical tree (exact) | < 1 | ~1.5 |
| Weefam builds (about 2 × 10⁶ / 2 × 10⁷ builds) | 35 | 350 |
| **Total** | **≈ 1.7 × 10³ CPU-h** | **≈ 1.7 × 10⁴** |

- **The search rows (2026-11-23)** scale the earlier estimate (2,670 + 412 CPU-h) by what changed: the join's CPU by 0.53–0.6, and HMMER's random candidates from 1.2 × 10⁻⁵ to 5.0 × 10⁻⁶ a pair. Laptop CPU-h (M-series), not Codon's.
- **On x86 the earlier figure was too low.** The 2026-11-12 image ran kfpfam's unfused SSE4.1 kernel: on Codon, for read ORFs against Pfam, that build took 1,053 core-s where the current AVX-512 one takes 121. Whole proteins haven't been timed on x86.

- **Compared with the current pipeline,** which has re-search rounds: 3.9 × 10³ / 3.9 × 10⁴ CPU-h.
- **Memory (corrected 2026-11-12):** the earlier 11 GB / 112 GB for the exact vertical tree scaled only the profiles, with the protein set kept at 1 M. At 10⁹ proteins, all occurrences come to about 0.1 to several TB on disk. The production tree therefore uses a protein sample (`--frac`). At 2 × 10⁻³ (about 2 M proteins), its occurrences are about 2× those of the exact 1 M test × the profile factor: about 20 GB at 10⁵ profiles.
- **Storage:** SEARCH's occurrence files are the large item (see `hpc/weefams/README.md`). They are unmeasured at scale.

## 4. The intended method, fully built

### 4.1 Pipeline

1. **Shard proteins and chunk profiles,** as now.
2. **One search** of the initial profiles. There are no re-search rounds: weefam members come from these occurrences.
3. **Vertical tree, exact and sharded.**
   - Each protein shard emits (window pair, shared count) and window occurrence counts.
   - Reconcile sums them, then forms the Jaccard and runs segjoin's sparse average linkage.
   - Counts add over proteins, so this is exact with per-node memory bounded by a shard. It needs a counts-output entry point in segjoin.
4. **Choose weefams by walking the tree bottom-up.**
   - Every merge is first a pseudo-merge.
   - A weefam is built at a node when the pseudo-merge evidence is uncertain (low child overlap, or the node is large).
   - The merge is accepted if the built weefam passes the self-recall test; otherwise the children stay separate weefams.
   - Each leaf window that survives gets its own rebuilt weefam.
   - This is about two builds per final weefam.
5. **Members at constant cost.** While streaming occurrences, keep per window the lowest-hash 300 training and ≤ 1,000 held-out proteins, so per-weefam cost doesn't grow with database size.
6. **Build and cut** as §3.6–3.7. Single-window weefams may train on ≤ 100 members.
7. **Pooled decoy audit, instead of per-weefam decoys.**
   - Search all weefams once, through the kfpfam filter, against a shared composition-biased decoy set: reversed and low-complexity proteins. That is about 3 CPU-h at 10⁶ weefams.
   - Weefams with decoy hits above their cut get their cut raised or are flagged.
8. **Annotate each weefam:**
   - Pfam overlap (the family, or "family + context" for short families), for reference only;
   - its node in the vertical tree;
   - its origin profiles;
   - its member count and its cut at the chosen Z.
9. **Output:**
   - a weefam HMM library with GA lines;
   - member lists;
   - the vertical tree;
   - a kfpfam index of the weefams.

### 4.2 Higher-order structure, after weefams

- **Chaining (explored, `explore/chain.py`; phase4.md, "Chaining weefams").**
  - **Candidates:** neighbouring weefams on shared proteins at a consistent offset.
  - **Score:** min containment, measured within the samples' common hash range.
  - **Tree:** a greedy Kruskal merge tree, saved with each weefam's position in its chain's frame.
  - **Stop for profile reduction:** 0.9, giving 2,226 chains from 6,196 weefams, with 80% of merges within one Pfam domain.
  - **Domain boundaries:** containment hardly sees them, because a weefam's other architectures live in other subfamilies' weefams. Family-level containment across homologous weefams is the signal. At 1 M proteins even perfect homology (Pfam as oracle) gains only .78 → .80 within one domain, and HMM search of member cores recovers ≤ 12% of oracle links at 4–35% precision. Revisit at full scale, starting with the oracle's gain there.
- **Horizontal trees.** Over weefams, adjacency on the same proteins (consecutive along the protein, little overlap) gives domain extents and then architectures. Vertical-then-horizontal is already tested in explore/vertical.py: the two trees are separate and incremental, at about 63 edge updates per vertical merge. Cutting horizontal trees well needs a per-lineage boundary rule, which is open (a 1-D detector along each profile's window chain is the next idea).
- **Higher-order profiles.** Ancestors in the vertical tree (and horizontal groups) give coarser profiles. Reads would be searched against these first, and then against the weefams under the nodes they hit (two-level read profiling).
- **Extension.** A weefam can seed a full-length family by extending from its members, when a full family is wanted.

### 4.3 Use in kfpfam

- **Search.** Reads or contig ORFs are searched through kfpfam's k-mer filter, then HMMER, against the weefam library.
- **Cut.** Z is the number of query sequences, not 10⁹, so each weefam's cut can be recomputed from its calibration (λ, τ) with the run's Z. That needs no re-search.
- **Partial hits.** Most reads cover part of a weefam. The length-free cut and fixed information per column make that part score the same whatever the weefam's length (§3.6–3.7).

- **With the pre-filter (2026-11-23, `explore/readfilter.py`).** 100,000 held-out reads against the 6,206 weefams; the share of HMMER's calls that the filter loses, at the weefams' own cuts and 12 bits below (about a cut for 10⁵ reads):

  | setting | 50 aa: CPU-s (hmmsearch 116) | candidates a read | lost at the cut | lost 12 bits below | 33 aa: lost at the cut | 83 aa: lost at the cut |
  | --- | --- | --- | --- | --- | --- | --- |
  | Mode A, the filter of 2026-11-12 | 9.3 | 4.06 | 0.008% | 0.117% | 0.000% | 0.005% |
  | Mode A, the current filter | 6.0 | 4.08 | 0.008% | 0.117% | 0.000% | 0.005% |
  | **`10110001`, T 7, bar 20, gate 18, hand-off 26.25, band 15, any** | **2.8** | **1.11** | **0.026%** | 0.661% | 0.004% | 0.055% |
  | r999: a T per weefam, theta 6.4, bar 17, hand-off 23.25 | 4.5 | 2.02 | 0.008% | 0.130% | 0.000% | 0.003% |
  | top: theta 9, bar 15, hand-off 21.25 | 13.8 | 4.43 | 0.000% | 0.011% | 0.000% | 0.000% |
  | r99: theta 3.4, bar 20 | 1.5 | 1.08 | 0.165% | 1.481% | 0.084% | 0.205% |

  Weefams carry more bits a column than Pfam's models, and their cut is high (31 bits), so a cheap setting loses little. At the weefams' own cuts use T 7 and bar 20; for a run's own lower Z, r999. Still error-free fragments in the coding frame.

## 5. Open questions and known gaps

- **Not built yet:**
  - the exact sharded vertical join, for 10⁶ profiles (§4.1 step 3);
  - the pooled decoy audit;
  - annotation of the library (Pfam overlap, origin profiles);
  - the kfpfam index as a workflow output (`explore/readfilter.py` builds and tests one);
  - choosing builds by uncertainty: today every candidate is built and tested, and children only after a rejection.
- **Width beyond 100 columns** needs more stored context (wextract stores 25 residues per side). Whether more helps is untested.
- **Read errors and frames:** the read test used error-free fragments in the coding frame, with HMMER alone and (§4.3) behind kfpfam's pre-filter.
- **Single windows that fail self-recall** (9% of candidates) are dropped. Whether some of them are real but low-information regions is untested.
- **Large Pfam nodes** (> 20 windows): .74 recall against .91 for hull profiles, on 8 nodes, with fixed 50 columns. Not yet re-measured with the adopted widths.
- **A direct non-family measure:** on the 50-residue tree, nodes of profile-end windows pass self-recall more often (.62). These need measuring from the members' Pfam coverage, or another sequence-only signal, rather than window labels.
- **Choosing Z and the expected false positives** (10⁹, 0.01) is a user decision.
- **Weighting by seed count** for cascaded inputs (a Pfam profile next to a 5-member cluster) is untested.
- **Read-level evaluation end to end** (simulated nucleotide reads with errors, through kfpfam's filter) hasn't been done.
- **Searching all weefams against all proteins** to find new members isn't part of building, and its cost is unmeasured: roughly one more search if the filter's per-pair cost scales with profile length.
- **Cost estimates** extrapolate from 1 M proteins and 691 profiles.
- **The sampled vertical tree** (`--frac` < 1) is untested at scale. Its sample is twice the exact 1 M test's, but on a larger, more diverse protein set.
- **The full-scale initial profiles** don't exist yet: MMseqs2 clusters of all proteins, each built with FAMSA and hmmbuild (§3.1). `hpc/weefams/full` takes them as `PROFILES`.

## 6. Parameters

| Parameter | Value | Where |
| --- | --- | --- |
| Window W, step | 50, 25 | `segtree.W`, `STEP` (env `SEG_W`, `SEG_STEP`) |
| Occurrence span | max(20, 0.7 × min(window, protein)) | `segtree.need` |
| Vertical overlap | ≥ 0.75 of the shorter range; other profile | `segjoin.tree(vov=0.75)` |
| Tree sampling, floor | exact (frac 1) at 1 M proteins; 2 × 10⁻³ at 10⁹; floor 0.05 | env `SEG_FRAC` (`--frac`), `segpipe.FLOOR` |
| Candidate height | < 0.95 | `fixedlen.HMAX` |
| Training members | ≤ 300 (coordinated hash), held-out half by hash | `fixedlen.MAX_MEMBERS`, `train()` |
| Weefam length | best segment of (information − 0.59 bits), 40–100 match columns (symfrac 0.5) | `weefams.WIDTH`, `RE_T` |
| Training context | 25 residues each side | `weefams.CONTEXT` |
| Information per column | 1.1 bits (hmmbuild `--ere`) | `weefams.ERE` |
| Cut | 0.01 false positives expected over Z 10⁹ | `weefams.e_cut`, `E_CUT`, `Z_CUT` |
| Self-recall | ≥ 0.5 of held-out members, one 50-aa fragment each | `weefams.SELF_MIN`, `READ` |
| Search | kfpfam filter seed `10110001`, T 7, bar 22, gate 18, band 15 (any diagonal), hand-off 30 + log2(Z / 10⁶); HMMER domain E ≤ 1e-3 at Z = all proteins | `segpipe.SHAPE, T, BAR, GATE, BAND, handoff(), E` |

## 7. Code map

| Piece | File |
| --- | --- |
| Windows, occurrence rule, dense linkage (reference) | `phase4/segtree.py` |
| Weefam method (members, build, cut, self-recall scoring) | `phase4/weefams.py` (self-check: `uv run python phase4/weefams.py`) |
| Search, policy, cost estimate | `phase4/segpipe.py` |
| Distributed stages (weefam and earlier pipelines) | `phase4/stages.py` |
| Chaining (post-processing) | `phase4/chaining.py` (self-check: `--selftest`); evaluation against Pfam: `explore/chain.py` |
| Workflows | `nextflow/weefams.nf` (weefams), `nextflow/main.nf` (earlier), `round.nf`, `nextflow.config` |
| Container | `container/Dockerfile`, `build.sh` |
| HPC runs (Slurm, Singularity) | `hpc/weefams/` (README: layout, test-1m, sample10, full) |
| Sparse join and linkage, vertical mode, annotation | `segjoin/src/lib.rs`, `segjoin/segjoin.py` (self-test: `uv run python segjoin/segjoin.py`) |
| Vertical then horizontal trees | `explore/vertical.py`, `explore/hcut.py` |
| Weefam build, cut, tests | `explore/fixedlen.py` |
| Short families and proteins | `explore/shortfams.py` |
| Per-weefam cost, decoy options | `explore/weecost.py` |
| Read-level test of widths, cuts and weighting | `explore/readtest.py` |
| Pre-filter settings: sweep on 50,000 proteins; the weefams as a read library | `explore/prefilter2.py`; `explore/readfilter.py` |
| Shared aligner (FAMSA, refinement off) | `phase4/boundaries.py: aligner()` |
