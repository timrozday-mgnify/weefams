# Weefams at full scale: the process

The method for the full MGnify run, from the subset reviews (`docs/weefams-review.md`, R1–R6). It is built to be
run once at full scale and examined afterwards, because the full-scale case can't be iterated on. The ladder and
Stage B are also the first levels of a longer-term target: a hierarchy with a model at every node
(`docs/weefams-hierarchy.md`), which the subsets are used to trial.

## The principle: generate generously, record the evidence, select afterwards

At full scale every run is expensive, and nobody knows its real distribution of families, sizes and biases. So the
run itself makes as few judgements as it can and records the evidence for each one. The final set of weefams is
chosen afterwards, from those records, by rules that can be rerun cheaply.

- **In the run:** only decisions that save large costs or that later steps need. These are: which candidates are
  built, which proteins later rungs skip, and which weefams go on to recruit.
- **After the run:** every threshold that only filters what was built. These are: the recall needed, how much
  overlap tiling removes, and how chains are cut.

Everything is one operation, the **rung**, applied twice in different roles. A rung takes profiles, searches the
proteins, joins windows that share proteins into candidates, builds and tests each candidate, and tiles the result.
This is `weefams.nf` as it stands.

```
 0. Seeds           proteins cut into pieces (100 aa every 50) -> 30% clusters of pieces (docs/weefams-pieces.md)
                                    |
 A. Ladder          rung(clusters >= 1000) -> rung(>= 100) -> ... -> rung(>= 3)
    (generate)        each: weefams + provisional; proteins its accepted weefams cover are skipped by the next
                                    |
 B. Recruit         rung(profiles = every weefam and provisional from A; all proteins, or a hash sample)
    (one round)       weefams recruit members; homologous weefams from different clusters and rungs merge
                                    |
 C. Select          local, from B's tables: recall threshold, tiling, chains -> the release set and its report
```

## 0. The seeds: 30% clusters of pieces

The ladder's initial clusters are 30% clusters of protein pieces, not MGnify's whole-protein 30% clusters
(`docs/weefams-pieces.md`). A whole-protein cluster holds one domain architecture, so a domain's copies were spread
over many mixed clusters: on pfam m25, 97% of weefams of one domain came from different initial profiles (R3, R4).
- **Pieces:** each protein (an MGnify90 representative) cut into 100 residues every 50, the last piece ending at the
  protein's end; a protein under 100 aa is one piece. A piece is named `<protein>_<start>` (0-based).
- **Clustering:** 30% identity, coverage 0.6 of both. Coverage stays above 0.5, so neighbouring pieces of one protein
  (which overlap by half) never chain one domain into the next. `weefams-pieces.md` compares the ways to make it: a
  single DIAMOND clustering, or the MMseqs2 ladder with profile rounds, which joins copies of a region 3× as often.
- **What it changes downstream:**
  - 90% of the sample's Pfam domains reach a cluster of ≥ 5, against 64% for whole proteins, and the clusters are
    purer (0.83 against 0.67).
  - `min_members` counts pieces of representatives.
  - An initial profile is about 100 columns: 3 windows at `SEG_W` 50.
  - PEXTRACT cuts each member's piece from its protein before PBUILD aligns it (`profile-clusters` reads piece
    members by their name).
- **It still doesn't join a family.** Two copies of one region share a piece cluster 1–4% of the time. The search,
  the vertical tree and Stage B do the joining, as before; pieces give them more seeds, and purer ones.

## A. The ladder (generate)

Each rung runs on the piece clusters with at least m members not yet covered. The rungs go from m ≥ 1,000 down to
m ≥ 3, and each is sized by its search cost.

- **As now:**
  - search: kfpfam r99, the Viterbi call, then HMMER;
  - windows of 50 columns, step 25;
  - the vertical tree: k 1,000, `vov` 0.75, cut 0.95;
  - WBUILD's self-recall test at the 10⁹ cut, with weak merges compared with their children (`MERGE_CMP` 0.8);
  - TILE.
- **Exclusion counts accepted weefams only, per protein.**
  - COVERED takes only the occurrences of windows inside accepted weefams, so it no longer drops proteins that no
    weefam matches. Before, that lost 9% of dark's proteins by m3.
  - A protein is left out once accepted weefams cover ≥ `cover` of it, and with it all its pieces. A partly covered
    protein keeps all its pieces, its covered ones too, so a later rung may rebuild a region already covered; TILE and
    Stage B absorb that redundancy. Exclusion per piece would save the cost (`weefams-pieces.md`, "Fewer pieces");
    it is not built.
  - Provisional weefams never count, so a weak model can't remove proteins.
- **Provisional weefams are written, not discarded:** `weefams.provisional.hmm` and their rows in `weefams.tsv`.
  - Near-misses: built and rejected, with recall 0.2–0.5.
  - Candidates with too few members to test: fewer than 5 training members, or no held-out ones. They are built on
    all their members. These are finding 1's small clusters, the bulk of m5's and m3's gain.
  - Neither kind is kept if most of its member regions are compositionally biased (entropy < 3.3 bits).
    Finding 2 showed those never improve.
  - The same rule drops an initial profile's cluster in PROFILE_BUILD, before the search: at least half its pieces
    biased. Their hits are composition, and the kfpfam Viterbi call accepts most of them without HMMER's null2.
- **Stop the ladder** when a rung's newly matched proteins per CPU-hour fall below a set rate. Record that rate for
  every rung either way.

This replaces two earlier proposals, which Stage B makes unnecessary:
- **Leave-one-out for small candidates:** instead, they are built untested and tested in B on their recruited
  members.
- **Masking biased regions before the search:** that loss came through COVERED, which now counts accepted weefams
  only; and a biased candidate never becomes provisional.

## B. Recruit (one round)

One more rung, run on everything Stage A produced, with nothing excluded.

- **Profiles:** every rung's tiled weefams plus its provisional ones.
- **One window per profile.** Weefams are 40–100 columns, so `SEG_W` 100 makes each a single window and it isn't
  cut up again.
- **What it does, all with the existing stages:**
  - **Recruits members.** Each weefam's members become its own hits, instead of its cluster's members. Provisional
    ones are now tested on their held-out recruits, like any candidate.
  - **Merges what the ladder couldn't.** In A, homologous windows of different clusters stayed apart because their
    member sets differed (R3, R4). In B, two homologous weefams hit the same proteins, so the tree joins them. The
    merge test (and `MERGE_CMP`) decides whether the joint model is better.
  - **Works across rungs.** Weefams from different rungs meet in one tree, chain together (B3) and are tiled
    together.
- **The test stays honest.** A weefam is tested on the held-out half of its recruits: 50-aa fragments, at a cut
  calibrated for 10⁹ proteins. The question is the same as in A: do reads of the proteins this family's search finds
  score above the cut?
  - False positives are held by the E-value cut, not by how members were chosen. That is why a provisional weefam
    from 3 proteins can't pass on junk recruits.
- **One round, not a loop.** On the subsets, measure what a second round would change (R7). Only if it changes much
  is B repeated at full scale; the measure is the share of weefams whose member set or model changed.

### Its cost, and how to bound it

- **B's search costs about as much as a rung over all proteins.** It has fewer, shorter models than the clusters,
  but the cost follows hits: pfam's m25 search took 281 CPU-h against dark's 0.6, on subsets of similar size.
- **The bound is one knob: search a hash sample of the proteins** (`--sample` f, which already exists).
  - WBUILD uses at most 600 members a node, and the tree only a protein sample, so a large family loses nothing by
    sampling.
  - A small family recruits f of its members, so f is set from R7: the smallest sample at which provisional weefams
    still recruit enough to be tested.
- **No new code paths.** B is `weefams.nf --profiles <A's weefams and provisional> --sample f`, with `SEG_W` 100
  and no `--exclude`.

## C. Select (post-process)

Local, cheap, and rerunnable on Stage B's outputs. Each threshold is read from a recorded table, not re-derived.

| choice | default | recorded in | rerun cost |
| --- | --- | --- | --- |
| self-recall needed | 0.5 | `weefams.tsv` (`recall`), `weefams.chain.npz` (each held-out member's score) | none: a filter |
| tiling: share of a candidate's fragments its coverers may miss | 0.1 | `tile_plan.npz`, the fragments | TILE only (minutes on pfam) |
| chain cut | 0.9 | `weefams.chaintree.npz` | CHAIN's cut only |
| low-complexity weefams | drop | entropy of their member regions | none |
| information floor (provisional weefams especially) | none yet | `weefams.tsv` (`loo_bits`, `neff`; review R8) | none: a filter |

The release set is the weefams passing these rules, and the counting unit is their chains. Each release weefam is
traceable back through its B node's windows, then the A weefams they came from, then those weefams' initial
clusters (`pclusters.tsv`), and finally the Pfam domains its members carry. The report states, for the full
release:

- proteins and residues matched;
- the shares of residues a release weefam matches, a dropped weefam matches, and no weefam matches;
- weefams and chains;
- Pfam purity, and the share of weefams across two domains;
- redundancy;
- the cost of each stage.

## Code changes (done, image 0.14)

1. **COVERED from accepted weefams:** `covered --windows weefams.chain.npz` counts only the occurrences of windows
   inside accepted weefams. COVERED now waits for WCOLLECT.
2. **WBUILD writes provisional weefams** to `weefams.provisional.hmm`, flagged `provisional` in `weefams.tsv`.
   - Kinds: rejected single windows with recall ≥ `PROV_MIN` 0.2, and single windows too small to test (≥
     `PROV_MEMBERS` 3 members, built on all of them, untested).
   - Not if half their member regions are below `LOWC_BITS` 3.3 bits.
   - Every row records `lowc`, the share of its member regions below that, for C.
   - Dark m25 build batches 0–3: 867 weefams and 324 provisional (248 untested, 76 near-misses). Accepted weefams
     are unchanged.
3. **`--seg_w`** (default 50) sets `SEG_W` for every stage, and is left out of the command when it is 50, so earlier
   runs keep their cache. At 100, a profile of ≤ 100 columns is one window.
4. **TILE keeps `tile_hits.npz`.** In a directory holding it (with `tile_plan.npz`, `weefams.hmm` and
   `weefams.tsv`), `stages.py tile --miss f` decides again without searching. On pfam m25 that took 16 s against
   2.4 min, and at `--miss` 0.05 it kept 64,770 against 55,603.
5. **Piece members:** `profile-clusters` takes a member named `<protein>_<start>` as that protein's piece (`--piece`,
   100); its protein's number stands for it in the exclusion and the sample. PEXTRACT cuts the piece, so PBUILD
   aligns pieces. Whole-protein names work as before. In image 0.16.
6. **Image 0.14** carries 1–4, with TILE and `MERGE_CMP`; `propose/run.sh` no longer binds the repository's
   report scripts. `vov/run.sh` stays on 0.13, the image its rungs ran on.

Stage B is then:
`weefams.nf --profiles '<rung dirs>/results/{tile/weefams.tiled,wcollect/weefams.provisional}.hmm' --seg_w 100
--sample f --prefix wee_b_` (with `--proteins` as the ladder's first rung, and no `--clusters` or `--exclude`).

## Before full scale: R7, the whole process on the subsets

Make piece clusters of the dark and pfam subsets (stage 0), then run A then B on them: each is a few CPU-hours,
except pfam's search. The first R7 attempt, on whole-protein clusters, gave B about 1.15 M profiles on dark,
more than kfpfam's index takes in one chunk; `recruit/run.sh` now makes one chunk per 50,000.
Then read:

- **Seeds:** the ladder on piece clusters against R1–R6's on whole-protein clusters: weefams per Pfam family
  (redundancy), purity, proteins and residues matched, and cost.
- **Cost:** B's search against the ladder's, at `--sample` 1, 0.2 and 0.05, and B's profile count by kind.
- **Recruitment:** provisional weefams that pass in B, by kind (near-miss, untestable small), and the proteins they
  add.
- **Merging:** A weefams joined in B, and their Pfam purity. Joined weefams must stay within one family.
- **Redundancy, chains across rungs, and matched proteins:** A alone against A + B.
- **A second round of B:** the share of weefams that change. This decides whether full scale needs one round
  or two.

**TILE_PLAN is split by protein hash (done, 2026-12-05).** It held every training core in one process, about 25 GB
per 10⁶ weefams, against an estimated 10⁶–3 × 10⁷ weefams at full scale. Now TILE_RANK, then TILE_COVER × `--tile_parts`
(default 8), then TILE_PLAN; each reads WBUILD's per-batch chain files one at a time. Every other stage measured in
weefams-hierarchy.md ("Scaling to full scale") scales linearly and in parallel; WCOLLECT's joined
`weefams.chain.npz` (for CHAIN and COVERED) is still made in one process.

R7 settles the settings full scale needs: B's sample fraction, the number of B rounds, and whether the provisional
weefams are worth what they add to B's search. Everything else is
already measured or post-processed.
