# Weefam generation reviewed against the subsets' ladders (2026-12-04)

A review of each step of [weefams.md](weefams.md) against the `ladder-dark` and `ladder-pfam` rungs (m25, m10, m5
on the `dark` and `pfam` subsets, 5.0 M proteins each) and Part C (C6). It ends with the method proposed for full
scale and the results still needed. Numbers come from each rung's `weefams.tsv`, `weefams.chain.npz`, chains and
`trace.tsv`, plus two local reruns:
- `explore/wbuild_review.py` (R1) reruns WBUILD on chosen candidates from the dark rungs' WBUILD inputs. It
  reproduces production's recall to within 0.01.
- `explore/pfam_review.py` (R2) places pfam m25's training cores against the release's Pfam envelopes.

## What the dark ladder shows

| | m25 | m10 | m5 |
| --- | ---: | ---: | ---: |
| candidates tested | 70,794 | 169,725 | 379,225 |
| never built (fewer than 5 training members) | 27% | 64% | **94%** |
| their share of the candidates' members (est.) | 3% | 40% | **82%** |
| built candidates accepted | 79% | 79% | 74% |
| accepted weefams | 41,023 | 48,899 | 16,213 |
| proteins matched, cumulative | 6.8% | 12.1% | 14.3% |
| single-window candidates | 97.5% | 98.8% | 99.4% |
| training-core residues over covered residues (redundancy) | 2.81 | 2.06 | 1.55 |
| CPU-h (SEARCH, PBUILD, WBUILD) | 1.5 | 1.5 | 2.1 |

The pfam subset's m25 rung: 266,252 candidates, 33% never built, 99,650 accepted, 66% single windows, redundancy
5.84. Its m10 and m5 rungs never built 70% and 92% of their candidates.

## Findings

1. **Small candidates fail because of the member split, and a leave-one-out test would build most of them.**
   - The rule: a candidate needs 5 training members, and half its members are held out, so it needs about 10
     members to be built at all.
   - The cost: at m5, 94% of candidates (82% of the members) were never built. Of those built, 74–79% pass at every
     rung.
   - R1: leave-one-out (build from all members but one, score the left-out member's 50-residue fragment, repeat
     for each member) passes 78% of 3,000 never-built m5 single windows. By size: 72% at 5 members, 83% at 6–7 and
     92% at 8–9.
   - Calibration on 1,500 built m25 windows: leave-one-out on only 8 of a window's members, at ≥ 0.5, keeps 85% of
     the windows the full test accepts and 22% of those it rejects (84% agreement).
   - Gain: 47,000 m5 profiles have such windows and no accepted weefam, with about 6 members each. 79% would gain at
     least one weefam, which is about 0.23 M proteins (+4.7 points: 14.3% to about 19%), twice what the m5 rung gave.
   - Cost: about 0.1 CPU-s a candidate, so about 3.6 CPU-h for m5's 125,000 eligible windows, against the rung's
     2.1 CPU-h. Capping leave-one-out at 5 builds bounds it.
2. **The large failures are compositionally biased windows, and rejecting them is right.**
   - Scope: R1 reran all 579 m25 single windows with more than 99 held-out members (365 rejected in production).
   - 87% of the rejected have member regions of low compositional entropy (< 3.3 bits). Only 11% of the accepted
     do.
   - Their models can't find their own training members (median recall 0), and score held-out members no better on
     whole regions (0.07) than on fragments.
   - Median pairwise identity in their alignments is 0.16, near random.
   - Splitting the members into 2, 4 or 8 subgroups (k-medoids on identity) lifts only 4–8% of them past 0.5.
   - These are composition-driven hits (HMMER's null2 removes them from the fragment scores), not diverse families.
     They hold 65% of the large candidates' members.
   - The 47 rejected large windows that are not biased are a real but small loss: subgroups pass 38% of them.
3. **Weefams respect Pfam domains.** On pfam m25 (14.4 M training cores of 99,650 weefams):
   - 61% of cores lie inside one Pfam envelope, 16% overlap one partly, 4% span two distinct domains, and 20% are
     on no envelope.
   - 79% of weefams have a Pfam family; their median purity is 1.00 (77% are ≥ 0.9 pure).
   - Only 1.6% have most of their cores across two domains.
   - 40% of weefams are mostly off Pfam envelopes: single windows on regions of the subset's proteins that Pfam
     doesn't annotate.
4. **The redundancy has two sources, and on pfam the larger is unmerged homologous windows.**
   - Measure: pairs of training cores on one protein overlapping by at least half the shorter one.
   - Dark m25: 68% of such pairs come from the same initial profile (neighbouring windows, step 25).
   - Pfam m25: 97% come from different initial profiles. Different 30% clusters' windows of the same domain stay
     separate weefams over the same residues.
   - The result is up to 24,837 weefams for one family, and a median of 3 cores per protein (90th percentile 17).
   - R3 (pfam m25's VTREE outputs) traced it to the tree; R4 then showed loosening the overlap rule doesn't help:
     - 15,887 of 33,420 candidate merges failed self-recall (median 3 windows), and 38% of accepted weefams come from
       under a failed merge. That accounts for 24% of the overlapping cross-cluster pairs.
     - The other 76% were never in one candidate. The tree joins them only above the cut, at a median height of 0.998
       (a similarity near zero).
     - The windows do share proteins (member Jaccard median 0.105, on 1,500 sampled pairs), but on those proteins
       their member spans overlap a median 60% of the shorter span, and only 38% reach the 75% a vertical edge
       needs (`vov` 0.75). Each profile is cut at its own offsets (50 columns, step 25), so a window of one cluster
       typically half-overlaps two windows of another, and neither counts.
     - `weefams.tsv` doesn't record failed merges; the counts came from comparing `wnodes.npy` with it.
5. **Chains mostly stay within one family.** Pfam m25 has 69,382 chains, 9,557 of them with ≥ 2 weefams; 84% of those
   have one Pfam family. A family spans a median of 3 chains (90th percentile 20, at most 20,506), which is the same
   unmerged redundancy seen from the chain side.
6. **The search is cheap at subset scale, and the rungs add less each time.** On dark each rung took 1.5–2.1 CPU-h;
   exclusion removed only 7.5% and 14% of the proteins from later rungs; the newly matched share fell from 6.8 to
   5.3 to 2.2 points.

## Each step

### Initial profiles and the ladder (multiple rungs, or one at m5 or m3?)

- **On a subset, one rung at the smallest size would do as well.** The ladder searches fewer proteins in later rungs,
  and on dark that saved little (7.5% and 14%). One rung at m5 searches the same profiles, and the tree sees a small
  cluster beside the large homologous clusters. In the ladder, an earlier rung has already excluded those proteins.
- **At full scale the ladder is still needed, for cost.** 5.15 M clusters have ≥ 25 members, of 636 M in all. The
  ladder starts high (≥ 1,000 was the earlier estimate) and steps down while newly matched proteins per CPU-h stay
  above a set rate.
- **m5 is worth it only with finding 1's build.** It would then add about twice what it adds now.
- **m3 pays with leave-one-out** (an m3 rung on dark after m5, 2026-12-04):
  - The rung took 3.2 CPU-h: PBUILD 1.5, SEARCH 1.4.
  - It tested 686,294 candidates and built 0.7% of them, giving 2,405 weefams. 353,344 candidates have at most
    2 members, which no test can use.
  - Leave-one-out on 3,000 of the never-built candidates with ≥ 3 members passes 71% (68% at 3 members, 81% at 4),
    with models at the 40-column floor.
  - Estimate: 134,432 profiles with such windows and no accepted weefam, 3.4 members each, 71% passing. That is about
    0.33 M proteins (+6.6 points).
  - With m5's +4.7 points, the dark subset would go from 14.3% to roughly a quarter of its proteins matched. That is
    an upper estimate: m3's pool shrinks once m5 builds its small windows.
  - Adopt it with two checks: leave-one-out's cost on m3's 319,301 eligible windows (3–4 builds each), and whether
    weefams of 3 proteins find reads (B1).
- **COVERED must count accepted weefams only: it is the ladder's biggest loss.** It counts every SEARCH occurrence,
  including those of candidates never built or rejected. On dark (`STEP=ladder` with m3):

  | after | searched next | matched | excluded but not matched |
  | --- | ---: | ---: | ---: |
  | m25 | 0.925 | 0.068 | 0.007 |
  | m10 | 0.858 | 0.121 | 0.021 |
  | m5 | 0.767 | 0.143 | 0.090 |
  | m3 | | 0.149 | |

  By m3, 9% of the proteins (about 450 k) had been left out of the search without any weefam matching them. Most
  of that came at m5, whose candidates were 94% never built. Those proteins are the members of the small clusters
  that finding 1's build would have used. m3 as built added 0.6 points.

### Scoring candidates: the tree and self-recall

- **Self-recall at the 10⁹ cut is the right test.** It rejects the compositionally biased windows, which no split
  rescues.
- **For single windows, use leave-one-out up to some size, and the held-out half above it.** Where that size should be
  is set by cost: leave-one-out costs one build a member, so cap it (for example, at most 5 left-out members, chosen
  by hash) and use it below about 20 members.
- **Mask compositional bias before the search, or reject it cheaply before the build.** Finding 2's windows cost
  SEARCH hits, occurrences, builds and (through COVERED) exclusions. A segmasker-style mask on the proteins, or an
  entropy check on a window's member regions before FAMSA, removes them early.
- **The tree's overlap rule is not the lever (R4).** R3 found out-of-phase windows of different profiles overlapping
  a median 60%, under `vov` 0.75. Rerunning pfam m25 from VTREE at `vov` 0.5 (2026-12-04) changed almost nothing:

  | pfam m25 | `vov` 0.75 | `vov` 0.5 |
  | --- | ---: | ---: |
  | candidates tested / built / accepted | 266,252 / 177,827 / 99,650 | 260,954 / 172,790 / 95,538 |
  | proteins with a training core | 1,288,144 | 1,265,693 |
  | redundancy (core residues over covered residues) | 5.84 | 5.90 |
  | overlapping cross-profile weefam pairs (same 5,000 proteins) | 347,923 | 353,670 |
  | accepted weefams spanning ≥ 2 profiles | 0.340 | 0.308 |
  | cores inside one domain / across two | 0.606 / 0.041 | 0.621 / 0.041 |
  | weefams ≥ 0.9 pure / mostly across two domains | 0.771 / 0.016 | 0.778 / 0.014 |
  | candidate windows p99 / max | 17 / 1,237 | 17 / 1,281 |
  | chains of ≥ 2 weefams in one family | 0.836 | 0.853 |
  | VTREE time / peak memory | 9 m / 103.5 GB | 12 m / 103.5 GB |

  - Out-of-phase windows didn't chain into long nodes (candidate size unchanged), and purity held.
  - But the homologous windows stay apart: the tree joins them, if at all, above the 0.95 cut (R3: median height
    0.998). Their member sets are too different (member Jaccard median 0.105) for one candidate, at either `vov`.
  - Keep `vov` 0.75 (cheaper VTREE). The redundancy is removed after acceptance instead (Tiling, below).
  - The rerun's SEARCH didn't come from the cache (110 tasks ran again); its results match the rung's.
- **Failed merges are the second cause** (24% of the overlapping pairs). One option is to accept a merge that finds
  its children's held-out members as well as the children do; it matters less once tiling removes the overlap.

### Keeping sub-par weefams provisionally, to recruit more members

Worth doing, but only for the class that can improve, and only with a recruiting step that doesn't exist yet.
- **Recruitment needs a search of the weefam itself.** Members come from the initial profiles' one search, so a kept
  candidate gains nothing unless weefams are searched again (B5, or Part C's global runs). C5 supports the idea: in
  small groups, candidates that failed the in-group gate made weefams that passed after the global search about as
  often as those that passed it (84–89% against 96%).
- **Which candidates could improve:**

  | rejected, built | recall 0 | (0, 0.2) | [0.2, 0.5) | held-out members, [0.2, 0.5) |
  | --- | ---: | ---: | ---: | ---: |
  | dark m25 (11,039) | 31% | 25% | 44% | median 11 |
  | dark m10 (12,727) | 41% | 11% | 48% | 5 |
  | dark m5 (5,820) | 65% | 7% | 27% | 5 |
  | pfam m25 (78,177) | 21% | 24% | 54% | 290 |

  - The never-built small candidates are finding 1's, which leave-one-out handles without recruiting.
  - Near-misses with few held-out members (dark, recall 0.2–0.5, median 5–11) are where more members could change
    the verdict: about 12,500 candidates on dark.
  - Pfam's near-misses already have hundreds of held-out members, so more members won't change their recall.
    They are diverse homologues that the tree doesn't merge (R4); tiling handles their overlap.
  - Recall 0 with a biased composition (finding 2) never improves; drop it.
- **Rules if done:**
  - A provisional weefam joins the next search as a profile, so it recruits.
  - It never enters COVERED or the mask, so it can't exclude proteins on its own weak hits.
  - It is tested at the end like any other.
  - It is dropped if it still fails.
- **Cheap to try:** the near-misses are short models, kfpfam's best case, and about 12,500 on dark against 41,023
  accepted.

### Merging (the vertical tree's candidates and the merge test)

How it works: candidates are the maximal tree nodes below height 0.95, plus windows under none. A candidate that
spans more than one window is a merge. It is built and accepted if it recalls ≥ 0.5 of its held-out fragments; if
not, its two children are tried in its place, and so on down. An accepted merge's children are never built.

| | dark m25 | pfam m25 |
| --- | ---: | ---: |
| candidates that are merges | 5.9% (3,907) | 19.5% (33,420) |
| candidate merges accepted directly | 40% | 52% |
| accepted merges: windows p50 / p90 | 2 / 4 | 3 / 13 |
| accepted merges: recall p50, share at 0.5–0.7 | 0.79, 35% | 0.67, 55% |
| accepted single windows: recall p50, share at 0.5–0.7 | 0.99, 12% | 0.82, 36% |

Test (`explore/merge_review.py`, dark m25, 2026-12-04): 300 accepted and 292 failed candidate merges, each rebuilt
with its two children as WBUILD would (merge recall reproduced exactly). On the merge's held-out fragments:

| | accepted merges | failed merges |
| --- | ---: | ---: |
| the merge's recall (by member) | 0.788 | 0.117 |
| its accepted children's together | 0.818 | 0.074 |
| children better by ≥ 0.1 / merge better by ≥ 0.1 | 11% / 7% | 9% / 27% |
| children accepted: none / one / both | 1% / 20% / 79% | 67% / 30% / 3% |

- **Failing a merge is right.** Failed merges recall a median 0.11 (90th percentile 0.41), and two thirds have no
  passing child either: the same signal-less or biased windows as finding 2. The descent rescues the one child in
  a third.
- **Accepting a merge costs little on dark.** Its children would find 0.03 more of its held-out fragments (best of
  the two per merge: 0.833 against 0.788). The loss sits in the weak merges: of those under 0.7 recall (30%), the
  children do ≥ 0.1 better in 24%; above 0.7, in 6%.
- **R6, pfam m25 (2026-12-04):** the same test on 300 accepted and 279 failed merges from build batches 0–9
  (windows p50 3, p90 12; recall reproduced exactly) gives the same picture:

  | pfam m25 | accepted merges | failed merges |
  | --- | ---: | ---: |
  | the merge's recall (by member) | 0.760 | 0.217 |
  | its accepted children's together | 0.797 | 0.174 |
  | children accepted: none / one / both | 0% / 16% / 84% | 68% / 25% / 6% |

  By the merge's own recall, the children do ≥ 0.1 better in 19% of merges under 0.6, 13–14% at 0.6–0.8, and none
  at ≥ 0.8; keeping the better of the two would gain 0.05–0.06 below 0.8 and 0.02 above.
- **Proposed: compare weak merges with their children.** When a merge passes with recall < 0.8, build its children
  too and keep whichever (the merge, or its accepted children) finds more of the merge's held-out fragments.
  - Gain on accepted merges' members: 0.032 on pfam, 0.033 on dark (comparing every merge: 0.040, 0.041; at < 0.7:
    0.021, 0.022).
  - Cost: two builds for each weak merge, 56% of pfam's (dark 45%): about 38,000 builds on pfam against 178,000
    now (+21% WBUILD).
  - TILE then removes whatever overlap the kept children add.
- **Implemented in WBUILD** (`MERGE_CMP` 0.8 in `phase4/weefams.py`): a merge passing below it builds its two
  children; if those accepted on their own held-out members together find more of its held-out fragments, it gives
  way and they are tried in its place, as after a failure (so a child that is itself a weak merge is compared in
  turn). The merge leaves no row; WBUILD's log counts them.
  - Check on dark m25 build batches 0–3 (old code against new): the old reproduces production exactly; every row
    outside the replaced merges is identical; 12 merges (recall 0.50–0.77) gave way, and their children added 40
    accepted weefams (median recall 0.85).
- **Otherwise fit for purpose.** The height cut and the absolute test sort merges well; the tree's weakness is
  the merges it never proposes (R3, R4), which TILE now handles from the other side.

### Trimming and extending (40–100 columns, 25 residues of context)

- **Acceptance rises with length:** at m25, 47% for models at the 40-column floor and 96% at the 100-column cap; at
  m10, 66% and 99%. Floor models were widened from a short informative segment.
- **The 100-column cap is set by the stored context** (a 50-column window plus 25 residues a side). Raising it would
  add more redundancy than recall.
- **Keep the rule.** Report floor-widened models as a class (they fail twice as often); leave-one-out's small
  candidates are mostly at the floor (median M 40), so check their reads (B1) before relying on them.

### Chaining

- **Chains are the counting unit.** 84% of multi-weefam chains on pfam stay within one family. They join one
  profile's neighbouring windows (dark's main redundancy) but not homologous windows of different profiles: that is
  the vertical tree's job, and finding 4 is the tree's shortfall, not CHAIN's.
- **Tile across all accepted weefams, not per chain.** Chains hold one profile's neighbouring windows (dark's main
  redundancy) but not the homologous windows of different profiles (pfam's), and R4 shows the tree won't join those.
  - Rule tried on pfam m25 at `vov` 0.5 (50,000 sampled proteins): a training core is redundant if a core of a weefam
    with more cores covers at least half of it.
  - Only 15.7% of cores survive (the inverse of redundancy 5.9). Of the weefams seen, 18% keep at least half their
    sampled cores and 65% keep none.
  - So tiling would drop roughly four fifths of pfam's weefams. R5 measured what that costs.
- **R5: tiling by cover alone loses recall; tiling with a check doesn't** (pfam m25, `explore/tile_review.py`).
  - Of 53,364 weefams seen on ≥ 3 sampled cores, 46,721 (88%) are dropped by the cover rule.
  - For 300 of those, 50 held-out members each were cut to WBUILD's 50-aa fragments and scored, at each weefam's
    own cut, by the weefam and by its 5 most frequent coverers:

    | held-out fragments found by | share (by member) |
    | --- | ---: |
    | the dropped weefam | 0.670 |
    | its coverers | 0.624 |
    | either | 0.728 |
    | only the dropped weefam | 0.105 |

  - Dropping all of them would lose about a seventh of what they find (0.105 of 0.728). The loss is concentrated:
    a fifth find nothing their coverers miss, and 17% have ≥ 0.2 only they find.
  - **Rule: drop a covered weefam only if its coverers miss < 10% of its held-out fragments.** That drops 59% of
    the covered weefams (about half of all weefams) and loses 1.8% of their held-out members; at < 5%, 44% and
    0.7%. The coverers were capped at 5, so these losses are upper bounds.
  - The check costs one search of each covered weefam's held-out fragments (≤ 50) by ≤ 5 HMMs, the size of
    WBUILD's self-recall test.
- **TILE, the stage** (`weefams.nf` after WCOLLECT: TILE_PLAN, TILE_FRAGS per shard, TILE; `--tile_miss` 0.1):
  - Candidates are weefams with ≥ half their training cores covered (a core of a weefam with more cores over ≥ half
    of it), checked on ≤ 50 held-out members (lowest hash) against their ≤ 5 most frequent coverers.
  - Decided largest first, so a candidate counts only coverers that are kept. Outputs `weefams.tiled.hmm` and
    `tile.tsv` (every candidate: held-out members, kept coverers, its recall, theirs, the share only it finds).
  - On pfam m25 (run locally, 2026-12-04):
    - 82,793 of 99,650 weefams were candidates, all checked; 44,047 (44%) dropped, 55,603 kept.
    - The dropped weefams' held-out fragments: they found 0.720, their kept coverers 0.743, and only they 0.032.
    - Redundancy (training-core residues over covered residues) fell from 5.84 to 3.15.
    - Time: 4 minutes in all (TILE_PLAN 78 s at 2.9 GB, TILE_FRAGS 30 s, TILE 2.4 min on 10 cores).
    - Training cores of the kept weefams cover 11% fewer residues. Training cores are a sample (≤ 600 members a
      weefam), so that isn't lost recall; the held-out check is the measure.
- **Cost:** CHAIN in parts (≤ 10 GB) is ready for the next image.
- **Across rungs,** chains can't link (later rungs exclude the proteins); that waits for B3, as planned.

### Pfam splits (C1: Pfam models cut into windows)

- **Not run yet.** The pfam subset says what to expect from windows of homologous profiles: weefams stay inside
  domains (finding 3), so crude 50-column windows with context don't need smarter cut points to respect boundaries.
- **The risk is redundancy, not boundaries.** Pfam windows on top of 30% clusters' windows would stack further
  homologous windows over the same residues (finding 4). The tree won't merge them (R4), so C1 needs tiling first.
- **Large diverse families pass** when not biased (finding 2), so C1 needn't fear the large-candidate failure seen
  before R1.

### Part C

Settled by C6: no C2 alongside the ladder; weefam groups only after the last rung. Most dark residues are in
singletons (2.77 M of 3.35 M groups), which only recruitment by weefams built elsewhere or residue clustering (C3d)
reaches.

### Information columns (R8, 2026-12-04)

The question: does a cheap measure of the information a candidate's members share predict self-recall? Self-recall
is a held-out information test already (a 50-aa fragment must reach a ~31-bit cut, about 0.6 bits a residue), but it
needs hmmbuild and a HMMER search. WBUILD now records four columns in `weefams.tsv`, from what it computes anyway:
- `re_pos`: the built model's mean relative entropy per match column. hmmbuild's entropy weighting only lowers
  the effective sequence count, so `ERE` 1.1 is a ceiling: a group holding less keeps its own lower value.
- `neff`: that effective count over the training members. Below 1 means hmmbuild had to cut the group down, so it
  held more than 1.1 bits a column.
- `loo_bits`: from the FAMSA alignment's weefam columns alone, each training member's mean bits per residue against
  the counts without it (Henikoff weights, 2 pseudocounts), with the members' own composition as background (so a
  biased composition scores about 0); the median over members.
- `merge_js`: for a merge, the mean over columns of the Jensen-Shannon divergence between its two children's members
  (each member on the side its occurrences' windows are), in bits.

WBUILD also writes `merges_<batch>.tsv`: every merge replaced by its children, failed or given way; WCOLLECT
joins them into `weefams.merges.tsv` (H1, weefams-hierarchy.md).
Run on dark m25 build batches 0–3 against the code before (`explore/info_review.py`): every earlier
column of `weefams.tsv` and every chaining file is identical, and WBUILD's CPU rose about 2%. Pfam m25 batches 0–3
from R6's inputs.

| AUC for passing self-recall (rank correlation with recall) | dark, single windows (1,047) | dark, merges (175) | pfam, single windows (4,442) | pfam, merges (4,296) |
| --- | ---: | ---: | ---: | ---: |
| `loo_bits` | **.861** (+.55) | **.960** (+.81) | **.849** (+.69) | **.883** (+.71) |
| `neff` (low predicts a pass) | .899 (+.65) | .902 (+.81) | .844 (+.68) | .835 (+.69) |
| `re_pos` | .417 | .822 | .645 | .819 |
| length M | .740 | .493 | .723 | .695 |
| `merge_js` (low predicts a pass) | | .725 | | .697 |

- **`loo_bits` is the best single predictor,** and a low value is close to certain failure:

  | `loo_bits` < 0.5 | dark, single | dark, merges | pfam, single | pfam, merges |
  | --- | ---: | ---: | ---: | ---: |
  | share of built candidates | .099 | .451 | .084 | .056 |
  | failures it catches | .45 | .71 | .29 | .18 |
  | passes it loses | .010 | .000 | .003 | .001 |

  At 1.0 it catches 56–88% of failures but loses 2.5–25% of passes, so it ranks and triages; it doesn't replace
  the test.
- **`neff` at 1.0 marks a diverse group, not a bad one.** On pfam, 31% of single windows have `neff` ≥ 0.9, and
  41% of those still pass: diverse homologues whose columns hold less than 1.1 bits.
- **`re_pos` is mostly the setting,** as expected: median 1.1 in every class.
- **`merge_js` doesn't find the merges that give way.** Failed merges diverge most (pfam median 0.044 bits a
  column), but merges that gave way to their children diverge *less* than kept ones (0.019 against 0.037). It
  can't replace `MERGE_CMP`'s builds.
- **Untested provisional weefams** (too small to test): `loo_bits` median 2.33 on dark (p10 1.10) and 1.78 on pfam
  (p10 0.26). Most look like families on this measure; it is the only one they have until Stage B tests them.
- **Cost, measured later (H4, weefams-hierarchy.md):** the columns take 2% of WBUILD's CPU on dark and 6% on pfam.
  The self-recall search is only 4–23% of WBUILD (FAMSA 43–50%, hmmbuild 21–47%), so a `loo_bits` floor that
  skips the test saves little.
- One pfam batch failed once in a worker and ran clean three times after; the traceback was lost.

## The method proposed for full scale

Now its own document, [weefams-fullscale.md](weefams-fullscale.md). In short:
- **A, the ladder** generates weefams, as now plus TILE and `MERGE_CMP`. Exclusion counts accepted weefams only,
  and near-misses and untestable small candidates are kept as provisional weefams.
- **B, one recruit round** is the same pipeline on A's weefams and provisional ones, one window each: members are
  recruited, homologous weefams merge across clusters and rungs, and provisional ones are tested.
- **C, selection** post-processes B's recorded evidence (recall, tiling, chains) into the release set.

Leave-one-out and masking are no longer needed: B tests small candidates, and accepted-only exclusion removes the
loss that biased windows caused. R7 runs A + B on the subsets first.

## Results needed

R1–R6, R8 (information columns), TILE and the m3 trial are done (above). Next: R7 (weefams-fullscale.md), then B1 (reads) on the kept weefams. The longer-term target, a hierarchy with a
model at every node, and the trials towards it (H1–H7: TILE in both directions, a bottom-up WMERGE level) are in
weefams-hierarchy.md. TILE runs on a finished rung by
resuming it (the stages before are cached) with the repository's `phase4/` mounted over image 0.13's, until 0.14.
