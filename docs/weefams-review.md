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
   - R3 (pfam m25's VTREE outputs) shows the tree's overlap rule is the main cause:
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
- **The tree's overlap rule misses out-of-phase homologous windows (R3).** Bottom-k at k 1,000 doesn't change the
  weefams (k 4,000: +0.2%). The loss is `vov` 0.75: windows of different profiles overlap by 50–75% when their cut
  offsets differ, and those pairs give no edge. Proposed: `vov` 0.5, so a window links to the out-of-phase windows of
  another profile. Within-profile edges stay excluded, and the build's 40–100-column trim sets the weefam's extent.
  This is R4.
- **Failed merges are the second cause** (24% of the overlapping pairs). Once out-of-phase windows merge, measure
  again before changing the merge test. One option is to accept a merge that finds its children's held-out members
  as well as the children do.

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
    They are diverse homologues: R4's merges, and then the merge test, are what serve them.
  - Recall 0 with a biased composition (finding 2) never improves; drop it.
- **Rules if done:**
  - A provisional weefam joins the next search as a profile, so it recruits.
  - It never enters COVERED or the mask, so it can't exclude proteins on its own weak hits.
  - It is tested at the end like any other.
  - It is dropped if it still fails.
- **Cheap to try:** the near-misses are short models, kfpfam's best case, and about 12,500 on dark against 41,023
  accepted.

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
- **Tile along chains:** keep a non-redundant set of weefams per chain. On dark that removes most of the redundancy
  (68% same-profile); on pfam the tree's fix (`vov` 0.5, R4) does.
- **Cost:** CHAIN in parts (≤ 10 GB) is ready for the next image.
- **Across rungs,** chains can't link (later rungs exclude the proteins); that waits for B3, as planned.

### Pfam splits (C1: Pfam models cut into windows)

- **Not run yet.** The pfam subset says what to expect from windows of homologous profiles: weefams stay inside
  domains (finding 3), so crude 50-column windows with context don't need smarter cut points to respect boundaries.
- **The risk is redundancy, not boundaries.** Pfam windows on top of 30% clusters' windows would stack further
  homologous windows over the same residues (finding 4). Fix the tree's overlap rule (R4) before C1.
- **Large diverse families pass** when not biased (finding 2), so C1 needn't fear the large-candidate failure seen
  before R1.

### Part C

Settled by C6: no C2 alongside the ladder; weefam groups only after the last rung. Most dark residues are in
singletons (2.77 M of 3.35 M groups), which only recruitment by weefams built elsewhere or residue clustering (C3d)
reaches.

## The method proposed for full scale

1. **Profiles:** 30% clusters in a ladder by size, from ≥ 1,000 down to ≥ 3, each rung sized
   by its search cost; Pfam windows (C1) as rung 0 after R4.
2. **Mask** compositionally biased regions before the search.
3. **Exclusion:** proteins half covered by accepted weefams' occurrences only.
4. **Search:** unchanged (kfpfam r999, the Viterbi call, HMMER).
5. **Tree:** bottom-k at k 1,000, vertical overlap `vov` 0.5 (R4).
6. **Build:** single windows of fewer than about 20 members tested by leave-one-out (at most 5 builds), larger ones by
   the held-out half; merges as now; near-misses with few members kept provisionally if a recruiting search
   is added.
7. **Tile:** per chain, a non-redundant set of weefams; chains are the counting unit.
8. **Stop:** a rung, or a Part C level, when newly matched proteins per CPU-h fall below a set rate.

## Results needed

R1–R3 and the m3 trial are done (above). Next:

**R4. The tree at `vov` 0.5 on `ladder-pfam` rung m25.**
- VTREE now takes `--vov` (Nextflow `--vov`, default 0.75).
- `hpc/weefams/vov/run.sh` reruns a finished rung from VTREE in its own directory, reusing the rung's Nextflow cache
  and `work/`. It mounts the repository's `phase4/` over the image's, until image 0.14.
- Read:
  - weefams and their redundancy;
  - the share of overlapping cross-cluster pairs left;
  - Pfam purity and the share across two domains, which must stay low;
  - candidate size in windows: out-of-phase windows can chain one profile's neighbouring windows into one node;
  - VTREE's time and memory.
