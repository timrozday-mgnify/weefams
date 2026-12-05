# Initial clusters from chopped sequences

The ladder's initial profiles come from MGnify's whole-sequence 30% clusters (MMseqs2, 30% identity, 80% coverage of
both). A multi-domain protein then clusters only with proteins of the same architecture, so a domain's copies are
spread over many clusters of mixed architectures. Review R3/R4 found the effect downstream: on pfam m25, 97% of
weefams of one domain came from different initial profiles. This note asks whether clustering pieces of proteins
instead gives better initial clusters, and with which tool.

## Trial (`explore/piece_cluster.py`, pfam subset, 2026-12-05)

- **Input:** proteins sampled from the pfam subset by hash, each cut into pieces of 100 residues every 50. The last
  piece ends at the protein's end, and proteins shorter than 100 are one piece. That is about 3.8 pieces a protein,
  and each residue is in about 2 pieces.
- **Clustered:** whole proteins as MGnify's 30% clusters were made, and pieces with MMseqs2 2.0 (20-ae60e) and
  DIAMOND 2.2.9 at 30% identity.
- **Scored on the sample's Pfam domains.** A domain is held by its protein's cluster, or by the cluster of the piece
  overlapping it most.
  - **Reach:** the share of domains held by a cluster of ≥ m members, which would become an initial profile.
  - **Purity:** the share whose cluster's most common family is theirs. For whole proteins it is understated: a
    cluster of two-domain proteins scores at most 0.5 a domain.
  - **Together:** the chance two copies of one region share a cluster. Copies are two proteins carrying the family
    (whole), or two pieces over the same 50 HMM columns of the family (pieces).

**100,000 proteins** (376,791 pieces; 103,465 domains of 2,692 families; 12 threads, M-series laptop):

| run | clusters | together | reach m5 | pure m5 | reach m10 | CPU s | RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole proteins, MMseqs2 `-c 0.8` (as now) | 57,136 | 0.004 | 0.502 | 0.655 | 0.386 | 103 | 1.0 |
| pieces, MMseqs2 `-c 0.8` | 124,322 | 0.008 | 0.710 | 0.841 | 0.607 | 174 | 1.0 |
| pieces, MMseqs2 `-c 0.6` | 84,769 | 0.011 | 0.819 | 0.833 | 0.738 | 129 | 1.0 |
| pieces, MMseqs2 `-c 0.6 -s 7.5` | 74,418 | 0.014 | 0.854 | 0.827 | 0.786 | 295 | 1.0 |
| pieces, DIAMOND `--member-cover 80` | 117,649 | 0.008 | 0.740 | 0.842 | 0.635 | 181 | 1.0 |
| pieces, DIAMOND `--member-cover 60`, sensitive steps | 79,696 | 0.013 | 0.834 | 0.830 | 0.755 | 108 | 0.8 |

DIAMOND's sensitive steps are `--cluster-steps faster_lin fast default sensitive`.

**400,000 proteins** (1,509,545 pieces; 414,083 domains of 4,306 families):

| run | reach m5 | pure m5 | reach m10 | CPU s | RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| whole proteins (as now) | 0.639 | 0.670 | 0.539 | 389 | 1.2 |
| pieces, MMseqs2 `-c 0.6` | 0.900 | 0.829 | 0.851 | 487 | 2.0 |
| pieces, DIAMOND 60%, sensitive steps | 0.907 | 0.831 | 0.859 | 505 | 3.0 |

**What it shows:**
- **Pieces put far more domains into a usable cluster.** At 400,000 proteins, 90% of domains reach a cluster of ≥ 5,
  against 64% for whole proteins. The clusters are purer: 0.83, against 0.67 understated.
- **60% coverage is better than 80%.** Pieces of two homologues are out of phase by up to half the step (25
  residues), so 80% of both often fails. Purity barely moves.
- **The cost is about the same as whole proteins.** Pieces double the residues, but the alignments are short. CPU
  grew 3.8–4.7× for 4× the input, close to linear.
- **MMseqs2 and DIAMOND give the same clusters at these settings.** MMseqs2 `-s 7.5` adds a little reach for 2.3×
  the CPU.
- **30% identity doesn't join a family, whole or in pieces.** Two copies of one region share a cluster about 1% of the
  time, because Pfam families are far broader than 30%. The initial clusters are seeds. The profile search and the
  vertical tree do the joining, and pieces give them more seeds that are purer.

## Which tool

- **DIAMOND `cluster`, at 30% identity, 60% member cover, with the sensitive cascade.**
  - It is as good as MMseqs2 here, at the same cost.
  - It is built for this scale. DeepClust clustered 19 × 10⁹ proteins in 18 days on 27 HPC nodes (Buchfink et al.,
    Nature Methods 2026).
  - It runs across nodes and resumes (`diamond recover`).
- **MMseqs2** gives the same clusters. Its linear-time mode (Linclust) loses sensitivity below about 50% identity, so
  30% needs the full workflow (`cluster`, not `linclust`), which is harder to run at 10⁹–10¹⁰ sequences.
- **kfpfam's filter** matches HMM k-mers against sequences, not sequences against sequences, so it doesn't cluster
  pieces. Its place is the step after: search the pieces with profiles built from the first piece clusters. That is
  the pipeline's SEARCH, with kfpfam and HMMER, as it stands.
- **Published precedent:** DPCfam clusters local alignment regions of UniRef50 (about 23 M sequences) into
  domain-level families. About 81% of medium-to-large Pfam families map to one of its clusters. It needed a
  purpose-built pipeline at that size, so it is a design reference rather than a tool for MGnify's scale.

## Full scale

- **Size:** MGnify90's 1.66 × 10⁹ representatives make about 6.3 × 10⁹ pieces.
- **Cost:** at the trial's rate of 3.3 × 10⁻⁴ CPU-s a piece, that is about 600 CPU-h if linear. Allowing for the
  growth seen here (about 1.2× per 4× input, compounded over about 6 such steps), a few thousand CPU-h, of the order
  of one rung's SEARCH.
- **Memory:** DIAMOND's multi-node mode is the way to bound it.
- **Cheaper alternatives:**
  - Cluster pieces of MGnify50 representatives only, then assign the rest to the nearest centroid
    (`diamond reassign`).
  - For rungs after the first, cluster only the pieces not covered by accepted weefams (the ladder's exclusion,
    applied per piece).

## What changing to pieces would need

- **CLUSTERS:** members are pieces (`MGYP…_start`) instead of proteins. PCLUSTERS and PBUILD cut each member's piece
  before aligning. An initial profile is then about 100 columns, 2–3 windows at `SEG_W` 50.
- **EXCLUDE / COVERED:** count cover per piece, not per protein. A partly covered protein then keeps its uncovered
  pieces for the next rung, where today the whole protein stays in or out.
- **The test that decides it:** a pfam-subset rung m25 from piece clusters against the current one. Compare the
  proteins and residues matched, weefams per Pfam family (R3/R4's redundancy), purity, and cost.
- **Not tried yet:** other piece sizes. 60 every 30 is closer to the windows, and 150 every 75 to whole domains.

## An identity ladder over pieces (`explore/piece_ladder.py`, 2026-12-05)

Each rung clusters the previous rung's representatives at a lower identity, then a profile round goes below 30%.
- **Rungs:** an identity, run with linclust (k-mers only) at or above `--linclust`, otherwise with `cluster`.
- **Representatives passed on:** the cluster's representative piece, or its consensus. The consensus comes from
  `result2profile` and `profile2consensus` over the members aligned to the representative. It has the
  representative's length and frame, and is built from the previous rung's consensus sequences.
- **The profile round (`p`):** each cluster's profile is searched against the representatives (E ≤ 10⁻³, the same
  coverage), and the hits are clustered by set cover.

### Coverage for pieces in fixed frames

Pieces are 100 residues every 50.
- **In theory:** for two homologous proteins, some pair of their pieces is out of phase by at most 25 residues, so
  overlaps by at least 75%.
- **Neighbouring pieces of one protein** overlap by exactly 50%. Coverage must stay above 0.5, or a protein's pieces
  chain domain into domain.

Measured on 5,000 proteins (all-against-all MMseqs2, no coverage filter, pairs ≥ 30% identity from different
proteins):

| phase offset | pairs | median coverage (lower of the two) | ≥ 0.6 | ≥ 0.75 |
| --- | ---: | ---: | ---: | ---: |
| 0–10 | 65,908 | 0.85 | 0.85 | 0.68 |
| 10–25 | 61,316 | 0.73 | 0.75 | 0.45 |
| 25–40 | 46,231 | 0.60 | 0.54 | 0.01 |
| 40–60 | 54,704 | 0.46 | 0.01 | 0.00 |

- **Protein pairs:** for a homologous protein pair, the best piece pair reaches 0.6 in 77% of cases, 0.75 in 53% and
  0.8 in 43%. At 30% identity the local alignment stops short of the overlap's ends, so the theoretical 75% isn't
  reached.
- **So 0.6:** it keeps most in-phase pairs and rejects the half-step ones.
- **At 0.5 it chains:** with a profile round, purity at ≥ 5 falls from 0.81 to 0.78 and clusters from 71,548 to
  42,124. At 0.7, "together" is a little higher (0.027 against 0.025) and reach lower (0.83 against 0.86), for 16%
  more CPU.

### Results (100,000 proteins, as the single clusterings above)

| run | clusters | together | reach m5 | pure m5 | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| whole proteins (as now) | 57,136 | 0.004 | 0.50 | 0.66 | 101 |
| pieces, DIAMOND 60% sensitive (single) | 79,696 | 0.013 | 0.83 | 0.83 | 108 |
| 90, 70, 50, 30; representatives | 85,510 | 0.009 | 0.82 | 0.82 | 319 |
| 90, 70, 50, 30; consensus | 84,753 | 0.014 | 0.82 | 0.82 | 399 |
| 90, 70, 50, 30, p; representatives | 72,543 | 0.018 | 0.86 | 0.82 | 411 |
| 90, 70, 50, 30, p; consensus | 71,548 | 0.025 | 0.86 | 0.81 | 497 |
| 50 linclust, 30, p; consensus | 72,990 | 0.026 | 0.86 | 0.82 | 287 |
| 50 linclust, 30, p; representatives | 73,416 | 0.020 | 0.86 | 0.82 | 257 |
| 50 linclust, 30 at `-s 2`, p; consensus | 77,012 | 0.022 | 0.84 | 0.82 | 304 |
| 70, 50 linclust, 30, p; consensus | 73,129 | 0.023 | 0.86 | 0.81 | 362 |
| **50 linclust, 30, p, p; consensus** | 69,212 | **0.039** | **0.87** | 0.81 | 374 |
| 95 (fragment rung), 50, 30, p, p; consensus | 68,663 | 0.038 | 0.87 | 0.81 | 449 |
| 95, 50, 30, p, p; consensus | 69,497 | 0.035 | 0.87 | 0.82 | 428 |

**400,000 proteins:**

| run | clusters | together | reach m5 | pure m5 | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| pieces, DIAMOND 60% sensitive (single) | 206,732 | 0.010 | 0.91 | 0.83 | 516 |
| 50 linclust, 30, p, p; consensus | 176,606 | 0.034 | 0.93 | 0.81 | 1,331 |
| 90, 70, 50 linclust, 30, p, p; consensus | 177,346 | 0.030 | 0.93 | 0.81 | 1,854 |

**What it shows:**
- **The profile rounds are the gain in quality.** Each costs about 1× a single clustering. Two rounds put copies
  of a region in one cluster 3–3.5× as often as a single clustering, with more reach (0.93 against 0.91 at 400k).
  Purity is 0.81 against 0.83.
- **Consensus representatives help the joining.** With the profile round, they lift "together" from 0.020 to 0.026
  for about 30 CPU-s. Built from the previous rung's consensus sequences, they cost little.
- **Cheap high-identity rungs don't pay on these samples.** At 100k, 90% and 70% rungs cost about 115 CPU-s and only
  take 377k pieces to 229k. MMseqs2's `cluster` already cascades internally, so external rungs repeat its work.
  - Linclust at 50% then `cluster` at 30% is the cheapest start.
  - Lowering the 30% rung's sensitivity costs more, because the profile round then has more clusters to search.
  - The profile round's cost follows the number of clusters entering it: 396 CPU-s straight after linclust at 50%
    (171k clusters), against 117 after the 30% rung (92k).
- **The ladder closes on a single clustering as the sample grows.** At 100k it costs 3.5× DIAMOND's CPU; at 400k,
  2.6×. Its cost grew 3.6× for 4× the input, against DIAMOND's 4.8×.

**Recommended:** linclust at 50%, `cluster` at 30% (`-s 4`), two profile rounds, consensus representatives,
coverage 0.6 of both.

## Starting from MGnify90 representatives

The pipeline's proteins are already MGnify90 representatives, and the current 30% clusters are clusters of them. So
chopping representatives keeps counts as they are: `min_members` counts representatives.

**How MGnify90 is made:** MMseqs2 Linclust at 90% identity and 90% coverage (the MGnify Proteins page).
- **If coverage is of both sequences** (MMseqs2's default; MGnify's mode is not stated): a member matches its
  representative at ≥ 90% over ≥ 90% of both. Its pieces are the representative's pieces shifted by a fixed
  offset, with at most 10% overhang at the ends.
- **Rebuilding members' pieces afterwards:**
  - **Offsets:** MGnify publishes membership, not alignments. At ≥ 90% identity, a shared exact k-mer gives the
    diagonal, or MMseqs2 `align` over the membership gives the alignment.
  - **Cost:** the trial's alignments cost about 7 × 10⁻⁵ CPU-s per pair of 100-aa pieces, roughly 2 × 10⁻⁴ for a
    protein. Over about 4 × 10⁹ members (5.7 × 10⁹ proteins less 1.66 × 10⁹ representatives), that is a few hundred
    CPU-h.
  - **The pieces:** a member's pieces are its representative's piece clusters shifted by its offset. Its overhang
    beyond the representative (≤ 10%) is left unassigned.
- **The same offsets transfer weefam occurrences.** A hit on a representative at [lo, hi] lands on each member,
  shifted. Weefams can run on representatives only and still be reported per protein. Abundance weights, if wanted,
  come from each representative's member count.

**Fragments.** In the first 1 M MGnify90 representatives (`data/scale/sub1m.faa`), 785,716 (79%) are flagged as
fragments (FL=0).

| | count | median length | shorter than 100 aa |
| --- | ---: | ---: | ---: |
| fragments (FL=0) | 785,716 | 96 | 51% |
| full length (FL=1) | 214,284 | 212 | 25% |

- **Why it matters:** at 90% coverage of both, a fragment can't join the full-length protein it came from, so it
  becomes a representative of its own. MGnify90 is therefore more redundant over regions than over proteins.
- **A fragment rung (`0.95f`)** requires the member covered (75%, `--cov-mode 1`) instead of both, so a fragment folds
  into the piece containing it. It is safe only at high identity.

Linclust alone, on the 1 M sample's 2,974,306 pieces:

| first rung | representatives left | collapsed | CPU s |
| --- | ---: | ---: | ---: |
| 95%, 0.6 of both | 2,487,858 | 16.4% | 341 |
| 95%, fragment (0.75 of member) | 2,648,530 | 11.0% | 285 |
| 90%, 0.6 of both | 2,459,662 | 17.3% | 403 |
| 90%, fragment | 2,625,677 | 11.7% | 329 |

- **Phase matters more than fragments here.** The fragment rung collapses less, because it rejects full pieces out
  of phase by more than 25, which 0.6 of both accepts. That outweighs the fragments it admits.
- **The redundancy depends on density.** A fragment's full-length relative is rarely in the same 1 M of 1.66 × 10⁹.
  At full scale, high-identity rungs will collapse much more than 16%, and then they pay. Both conditions can be had
  with two cheap rungs: 95% at 0.6 of both, then 95% fragment.

**To check on the HPC before relying on this:**
- MGnify's coverage mode;
- members' lengths and offsets against their representatives;
- the fragment share across the release;
- how much a 95% rung collapses on a dense sample: a whole 30% group, or a chunk in which every member of each
  representative is present.

## A custom search for fixed-frame pieces (`explore/piece_seeds.py`, 2026-12-05)

Every piece is 100 residues, cut every 50. That fixes what any accepted pair can look like, so much of a general
search's work can be skipped. Measured on the 100k sample's 376,791 pieces, against MMseqs2 run on all of them against
themselves: prefilter at `-s 4`, then align at 30% identity and 0.6 coverage of both.

**Where MMseqs2's time goes:** prefilter 105 CPU-s and align 656 CPU-s. Gapped local alignment is 86% of the time.
- 50.0 M candidates, 133 a piece.
- 21.8 M accepted pairs from different proteins, 58 a piece.

**What fixed frames allow:**
- **Offsets are bounded.** Coverage 0.6 of two 100-residue pieces means their start offset is at most 40, and it
  never exceeded 40. 17% of MMseqs2's candidates lie outside ±45 diagonals and can be dropped before any alignment.
- **Indels are few, and fewer at high identity:**

  | identity | pairs | no net indel | ≤ 4 | ≤ 8 | ≤ 12 | 99% within |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 30–40% | 4,419,200 | 0.443 | 0.846 | 0.939 | 0.973 | 18 |
  | 40–50% | 7,017,885 | 0.556 | 0.912 | 0.971 | 0.990 | 12 |
  | 50–70% | 7,649,406 | 0.744 | 0.960 | 0.990 | 0.996 | 9 |
  | 70–90% | 2,207,322 | 0.921 | 0.988 | 0.997 | 0.999 | 5 |
  | 90–100% | 384,590 | 0.989 | 0.999 | 1.000 | 1.000 | 1 |

  Net indel = the change of diagonal from the alignment's start to its end.
- **So the alignment can be banded along the seed's diagonal, global over the two pieces' overlap.** Full local
  alignment is not needed. A half-width of 12 covers 99% of pairs at 30–50% identity, 8 at 50–70%, 4 at 70–90%. At
  ≥ 90%, the identity along the diagonal decides it with no DP at all.
  - About 2,500 cells a pair at ±12, against about 10,000 for two 100-aa pieces: 4× fewer, and 12× fewer at ±4.
  - Equal lengths let pairs be aligned side by side in SIMD lanes with no padding. MMseqs2's striped alignment
    vectorises within one pair.
- **Seeds can be indexed per protein, not per piece.** Each residue is in two pieces, so indexing pieces doubles the
  index. A hit between two proteins on one diagonal belongs to the piece pairs covering it, which are fixed by
  arithmetic.

**Seed rules** (10-letter Murphy alphabet, spaced seeds, matches only on diagonals ≤ 45; 20,000 true pairs, 200,000
random pairs from different proteins):

| seed | weight | rule | MMseqs2 pairs kept | random pairs passed |
| --- | ---: | --- | ---: | ---: |
| 110111 | 5 | one hit | 0.995 | 3.9 × 10⁻¹ |
| 110111 | 5 | two hits, diagonals within 12 | 0.973 | 6.9 × 10⁻² |
| 110111 | 5 | hits in two of the three thirds | 0.882 | 3.0 × 10⁻² |
| 110111 | 5 | two hits + ungapped ≥ 45 | 0.935 | 1.2 × 10⁻³ |
| 110111 | 5 | two hits + ungapped ≥ 55 | 0.926 | 9.1 × 10⁻⁴ |
| 1110111 | 6 | two hits | 0.891 | 6.7 × 10⁻³ |
| 1110111 | 6 | hits in two of the three thirds | 0.715 | 1.7 × 10⁻³ |
| 1110111 | 6 | two hits + ungapped ≥ 45 | 0.878 | 7.3 × 10⁻⁴ |

The thirds rule requires seed matches in at least two of the query piece's thirds (0–32, 33–65, 66–99), on diagonals
within 12 of each other. "Ungapped" is the best ungapped BLOSUM62 run (raw score) on the two hits' diagonal.
- **The thirds rule** cuts random pairs 2–4× against two hits, but loses 9–18% of true pairs: a 30%-identity pair
  often has no seed in one third.
  - What it is after is a span. An alignment covering ≥ 0.6 of a piece must cross two thirds. The ungapped run along
    the two hits' diagonal measures that span directly, and costs ≤ 100 cells.
  - It does better at both: 0.935 kept at 1.2 × 10⁻³, against 0.882 at 3.0 × 10⁻².
- **The random rate levels off near 6 × 10⁻⁴**, however high the ungapped bar. The subset is rich in a few Pfam
  families, so many "random" pairs are real homologues that MMseqs2 capped out. True pairs alone are 1.5 × 10⁻⁴ of
  all pairs.
- **Best cheap filter:** weight-5 spaced seeds, two hits on nearby diagonals, then an ungapped run ≥ 45. It keeps 93%
  of MMseqs2's pairs with about 3× the candidates MMseqs2's prefilter passes (133 a piece).

**Estimate of the gain, all against all on these pieces:**
- Alignment: banded, side-by-side SIMD over equal lengths, at roughly 4× fewer cells and about 2× from the lanes. 656
  CPU-s → about 80.
- Prefilter: an index per protein, and diagonals ≤ 45 only. 105 → about 50.
- In all, about 5× MMseqs2 on the same task. This is an estimate from cell counts, not a measured implementation.

**Scaling caveat:** an all-against-all filter passes (random rate) × N candidates a piece. At 6 × 10⁹ pieces even
10⁻⁵ is 6 × 10⁴ a piece, so all against all is out at full scale, however good the seeds.
- The way through is Linclust's: each piece picks a few minimizers, pieces sharing one are grouped, and each is
  compared only with its group's centre. That is linear in N.
- Fixed frames make that comparison cheap. The shared k-mer gives the diagonal, so it is an ungapped identity at ≥ 90%,
  and a banded alignment of half-width 4–8 at 50–90%.
- So a custom piece clusterer would be:
  - minimizer grouping (Linclust);
  - fixed-diagonal ungapped or banded scoring;
  - the ladder's consensus representatives between rungs;
  - kfpfam's filter (profile k-mers, diagonal bar, banded gapped) for the profile rounds, which are the costliest
    and most useful part. Those profiles are fixed 100-column models searched against 100-residue consensus
    sequences, with the same ±45 diagonal bound.

### Expected speed-up of a pieces-optimised Linclust, then a pieces-optimised step to 30%

The baseline is MMseqs2's per-step timings on the 100k sample (12 threads). Each step a pieces-optimised method would
change gets the measured ratios; the rest stays as it is.

**MMseqs2 today:**

| stage | CPU s | time spent on |
| --- | ---: | --- |
| Linclust 50%, 376,791 pieces | 54 | k-mer grouping ~35%, alignment to centres ~60%, bookkeeping ~5% |
| cluster 30%, on the 50% representatives | 98 | its own Linclust pass ~19%, three seeding passes of rising sensitivity ~55%, alignment ~18%, clustering and I/O ~8% |

In clustering, alignment is not the main cost at 30%; finding candidates is. All against all, alignment was 86%.

**Gains by step:**
- **Linclust's alignment to centres.** The shared k-mer fixes the diagonal.
  - At ≥ 90% identity, an ungapped identity along it replaces the DP.
  - At 50–90%, a banded global alignment of half-width 8 is about 6× fewer cells than a local alignment of two 100-aa
    pieces, and about 2× more from aligning equal-length pairs side by side in SIMD lanes.
  - Pairs off ±45 diagonals (17% of candidates) are dropped.
  - About 8–12× on this step.
- **Linclust's k-mer grouping.** Hashing per protein instead of per piece halves the k-mers hashed. The sort of
  (k-mer, piece) entries is unchanged, so about 1.3–2× on this step.
- **Seeding to 30%.**
  - Diagonals ≤ 45 only: random seed hits spread over 199 diagonals, so about half are dropped before any diagonal
    scoring.
  - kfpfam-style spaced seeds on a reduced alphabet, two hits and an ungapped bar (93% of MMseqs2's pairs kept),
    instead of MMseqs2's neighbourhood k-mers.
  - About 2–3× on this step. This is the least certain estimate: it depends on how fast the filter's SIMD join is.
- **Alignment at 30%.** Banded, half-width 12, about 4× fewer cells, and about 2× from SIMD lanes: about 8×.
  - Not available at stage 2: the per-protein index. After the first rung the sequences are consensus sequences,
    not pieces of proteins.

**Totals (Amdahl, unchanged steps kept):**

| stage | share of MMseqs2's time left | speed-up |
| --- | ---: | ---: |
| Linclust 50% | 0.35/1.3–2 + 0.60/8–12 + 0.05 ≈ 0.28–0.38 | 2.6–3.6× |
| cluster 30% | 0.55/2–3 + 0.18/8 + 0.19/2.6–3.6 + 0.08 ≈ 0.34–0.45 | 2.2–2.9× |
| both sequence stages (54 + 98 CPU-s) | | about 2.3–3.2× |

- **Against DIAMOND** (108 CPU-s for one 30% clustering here, about MMseqs2's cost): about the same factor.
- **The profile rounds** (about 100 CPU-s each at 100k) aren't in this. With kfpfam's filter in place of MMseqs2's
  profile search, they get their own gain, still unmeasured. Until then, the whole ladder (two sequence stages plus two
  profile rounds) gains about 1.5–2×.
- **Bigger factors come from fewer pieces, and apply to any tool:**
  - **Mask what's already covered.** Pfam, or accepted weefams for later rungs. MGnifams' masking left 235 M regions
    of ≥ 100 aa from 718 M sequences.
  - **Collapse fragments with the 95% rungs.** Dense data should collapse far more than the 1 M sample's 16%.
  - **Step 66 instead of 50:** 1.5× the residues instead of 2×, 25% fewer pieces. The worst phase offset becomes 33
    instead of 25, so the coverage cut has to be checked against the phase table above.

## Fewer pieces (`explore/piece_reduce.py`, 2026-12-05)

Three ways to start with fewer pieces. They multiply, and they help any clustering tool.

### 1. Mask what's already covered

The pfam subset's Pfam envelopes were masked, and only unmasked stretches were chopped (5,001,103 proteins,
1.06 × 10⁹ residues):
- 39% of residues are unmasked.
- Stretches of ≥ 60 aa give 5,236,517 pieces, 0.28 of the 18,850,497 from whole proteins. At ≥ 100 aa: 4,383,308,
  0.23.
- The subset was chosen for its Pfam families, so this overstates the saving for MGnify as a whole. MGnifams' masking
  left 235 M regions of ≥ 100 aa from 718 M sequences.
- For later rungs, masking accepted weefams instead (the ladder's exclusion, per piece) does the same and stacks with
  it.

### 2. High-identity first rungs, against density

Linclust on nested hash samples of the subset. The subset is whole 30% groups, so at 1 it is as dense as the full data
for its families.

| share of the subset | proteins | pieces | left after 95% | after 95% + fragment rung | after 90% + fragment rung | CPU s (95% + fragment) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/32 | 156,416 | 589,989 | 0.762 | 0.761 | 0.733 | 135 |
| 1/8 | 624,793 | 2,358,230 | 0.711 | 0.708 | 0.662 | 671 |
| 1/2 | 2,500,578 | 9,427,046 | 0.633 | 0.627 | 0.560 | 3,367 |

The whole subset (18.9 M pieces) filled the laptop's disk at the 90% rung.

- **The collapse grows with density,** about 5–8 points per 4× more proteins. Extrapolated to the whole subset, which
  is full density for these families: about 0.59 left after 95%, and about 0.5 after 90% + fragment rung.
- **The fragment rung adds almost nothing** on top of a plain 95% rung (0.633 → 0.627). In these families, fragments
  that fold into a containing piece are rare once 95% at 0.6 of both has run.
- **Cost:** MMseqs2's Linclust at 95% costs about 360 CPU-s per 10⁶ pieces. The rest of the ladder (Linclust 50%,
  30%, two profile rounds) costs about 900 per 10⁶ pieces (1,331 CPU-s for 1.5 M pieces at 400k).
  - So with MMseqs2, removing 37% of pieces saves about what the rung costs.
  - A pieces-optimised rung pays clearly: at ≥ 90% an ungapped identity on the shared k-mer's diagonal replaces the
    alignment, about 60% of Linclust's time.

### 3. A longer step

DIAMOND, 60% coverage of both, the 100k sample:

| step | pieces | residues chopped per residue | together | reach m5 | pure m5 | CPU s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 376,791 | 2.0 | 0.013 | 0.834 | 0.830 | 108 |
| 66 | 321,410 (−15%) | 1.5 | 0.014 | 0.826 | 0.829 | 84 |
| 75 | 299,385 (−21%) | 1.33 | 0.015 | 0.818 | 0.829 | 76 |

MMseqs2 `-c 0.6` gives the same pattern: reach 0.819, 0.809, 0.799 at steps 50, 66, 75.

- **Step 75 loses 1.6 points of reach, keeps purity and joining, and saves 30% of the CPU.** Pieces fall less than
  residues, because the last piece of each protein and proteins under 100 aa are unchanged.
- **The phase bound loosens:** the worst offset becomes 37.5, against 25. At 0.6 coverage of both, pairs out of
  phase by more than 40 fail. The measured coverage table above is for step 50, and should be remeasured at 75.

### Together

Steps 2 and 3 alone (95% rung, step 75) leave about 0.6 × 0.79 ≈ 0.47 of the pieces. Masking covered regions takes
that to about 0.15–0.3, depending on how much of MGnify Pfam and earlier rungs cover. At full scale that is
6.3 × 10⁹ pieces down to roughly 1–2 × 10⁹ entering the 50% and 30% rungs.

## Pieces of different lengths

Pieces are cut at exactly 100, with the last piece ending at the protein's (or unmasked stretch's) end. So only
sequences shorter than 100 give short pieces:
- **The pfam subset's 100k sample:** 5.6% of pieces are shorter than 100, 2.3% shorter than 60, 1.0% shorter than 40.
- **The first 1 M MGnify90 representatives:** 15.3%, 8.7% and 4.2%.
- Masking adds some: an unmasked stretch of 60–99 aa is one piece.

How the fixed-frame savings hold:
- **Offset bound:** with coverage c of both, the aligned stretch is at least c × the longer length. The diagonal
  window is Lq + Lt − 2c·max(Lq, Lt) wide (±40 for two 100s). It is per pair, and a pair whose length ratio is below
  c can't pass at all, a free length filter.
- **Banded alignment on the seed's diagonal:** holds at any length. Indels accumulate with length, so the band scales
  with it; for pieces ≤ 100 the measured widths stand.
- **Side-by-side SIMD over equal lengths:** needs equal lengths. With 85–95% of pieces at exactly 100, binning the
  rest by length (as SWIPE does) keeps most of it. Free-length cuts, such as domain boundaries, would lose much of it.
- **Seeds indexed per protein, and the phase bound:** hold for any regular grid, whatever each stretch's start.
- **Linclust's grouping and consensus representatives:** don't depend on length. Linclust's longest-first centres
  suit short pieces contained in long ones.

**The real limit is short pieces at low identity.**
- At 0.6 of both, a piece under 60 can't join a 100.
- Covering only the short one would let a 100-aa centre gather members that each cover a different part of it. That is
  the chaining the coverage rule prevents.
- So short pieces fold in only at the high-identity fragment rung. Below that, they stay as they are, and they are
  still found later by the weefams' own searches.

## Piece size (`explore/piece_cluster.py --piece --step`, `explore/piece_ladder.py`, 2026-12-05)

The 100k sample, with half-piece steps (60/40 is the one exception). Coverage is 0.6 of both throughout: neighbouring
pieces still overlap by half, so chaining is still stopped, and the worst phase offset is step/2.

**One clustering:** DIAMOND at 30% identity and 60% cover, with the sensitive steps.

| piece / step | pieces | clusters | together | reach m5 | pure m5 | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 / 50 | 376,791 | 79,696 | 0.013 | 0.834 | 0.830 | 108 |
| 80 / 40 | 480,215 | 113,163 | 0.010 | 0.819 | 0.841 | 114 |
| 60 / 40 | 526,294 | 157,782 | 0.008 | 0.756 | 0.847 | 98 |
| 60 / 30 | 652,818 | 185,631 | 0.006 | 0.780 | 0.845 | 132 |

**The best ladder:** 50% Linclust, then 30%, then two profile rounds, using consensus reps.

| piece / step | clusters | together | reach m5 | pure m5 | CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 / 50 | 69,212 | 0.039 | 0.87 | 0.81 | 374 |
| 80 / 40 | 97,564 | 0.028 | 0.86 | 0.83 | 417 |
| 60 / 30 | 160,740 | 0.019 | 0.82 | 0.84 | 502 |

**By Pfam domain length** (one DIAMOND clustering, reach m5 / pure m5):

| piece / step | domains < 80 aa (20,577) | 80–150 aa (38,215) | ≥ 150 aa (44,673) |
| --- | --- | --- | --- |
| 100 / 50 | 0.753 / 0.884 | 0.863 / 0.870 | 0.848 / 0.813 |
| 80 / 40 | 0.762 / 0.918 | 0.845 / 0.877 | 0.822 / 0.813 |
| 60 / 30 | 0.751 / 0.940 | 0.794 / 0.881 | 0.781 / 0.808 |

**What it shows:**
- **Shorter pieces are worse on every measure except purity.** At 60 aa:
  - a 30% match scores too little to be found, so homologous pieces fall into more, smaller clusters (2.3× as many);
  - joining halves;
  - there are 1.7× as many pieces.
  The profile rounds don't recover this.
- **The purity gain is in short domains.** For domains under 80 aa, purity rises from 0.88 to 0.94 with no loss of
  reach, because a 100-aa piece over a short domain also carries its neighbour. Reach for longer domains falls by
  7 points.
- **So keep 100 / 50.** 80 / 40 is a reasonable middle choice if short-domain purity matters more than joining. The
  short domains are better served later, when the weefams' own profile searches split mixed pieces, than by halving
  every piece's signal.
