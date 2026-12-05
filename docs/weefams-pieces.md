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
