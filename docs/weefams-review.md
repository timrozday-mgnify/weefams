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
   - Either the tree doesn't join these windows, or their merges fail self-recall and fall back to the children.
     `weefams.tsv` doesn't record rejected merges, so it can't tell which (R3).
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
- **m3 needs a trial first.** With leave-one-out, 3 members build from 2, and 5-member windows pass 72% while the
  smallest group measured is 5. Run one m3 rung on dark after the change and read its gain in proteins per CPU-h
  before adopting it.
- **COVERED should count accepted weefams only.** It counts every SEARCH occurrence, so 0.7% of the dark proteins
  (about 35 k) were excluded from later rungs on rejected weefams' hits. Finding 2's compositionally biased windows
  are the likely source: they hit many proteins and are all rejected.

### Scoring candidates: the tree and self-recall

- **Self-recall at the 10⁹ cut is the right test.** It rejects the compositionally biased windows, which no split
  rescues.
- **For single windows, use leave-one-out up to some size, and the held-out half above it.** Where that size should be
  is set by cost: leave-one-out costs one build a member, so cap it (for example, at most 5 left-out members, chosen
  by hash) and use it below about 20 members.
- **Mask compositional bias before the search, or reject it cheaply before the build.** Finding 2's windows cost
  SEARCH hits, occurrences, builds and (through COVERED) exclusions. A segmasker-style mask on the proteins, or an
  entropy check on a window's member regions before FAMSA, removes them early.
- **The tree on stacked families needs R3.** Bottom-k at k 1,000 doesn't change the weefams (k 4,000: +0.2%), but
  finding 4 shows homologous windows of different clusters left apart. If the merges fail self-recall, the test is too
  strict for merges of diverse homologues (for example, accept a merge whose children's held-out members it finds as
  well as the children do). If the tree doesn't propose them, the 0.95 height cut or the Jaccard over bottom-k
  samples is the cause.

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
    They are diverse homologues, and R3 decides whether a looser merge rule or subgroups serve them better.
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
  (68% same-profile); on pfam only R3's fix does.
- **Cost:** CHAIN in parts (≤ 10 GB) is ready for the next image.
- **Across rungs,** chains can't link (later rungs exclude the proteins); that waits for B3, as planned.

### Pfam splits (C1: Pfam models cut into windows)

- **Not run yet.** The pfam subset says what to expect from windows of homologous profiles: weefams stay inside
  domains (finding 3), so crude 50-column windows with context don't need smarter cut points to respect boundaries.
- **The risk is redundancy, not boundaries.** Pfam windows on top of 30% clusters' windows would stack further
  homologous windows over the same residues (finding 4). Settle R3 before C1.
- **Large diverse families pass** when not biased (finding 2), so C1 needn't fear the large-candidate failure seen
  before R1.

### Part C

Settled by C6: no C2 alongside the ladder; weefam groups only after the last rung. Most dark residues are in
singletons (2.77 M of 3.35 M groups), which only recruitment by weefams built elsewhere or residue clustering (C3d)
reaches.

## The method proposed for full scale

1. **Profiles:** 30% clusters in a ladder by size, from ≥ 1,000 down to ≥ 5 (≥ 3 if the trial pays), each rung sized
   by its search cost; Pfam windows (C1) as rung 0 after R3.
2. **Mask** compositionally biased regions before the search.
3. **Exclusion:** proteins half covered by accepted weefams' occurrences only.
4. **Search:** unchanged (kfpfam r999, the Viterbi call, HMMER).
5. **Tree:** bottom-k at k 1,000, with the merge rule settled by R3.
6. **Build:** single windows of fewer than about 20 members tested by leave-one-out (at most 5 builds), larger ones by
   the held-out half; merges as R3 decides; near-misses with few members kept provisionally if a recruiting search
   is added.
7. **Tile:** per chain, a non-redundant set of weefams; chains are the counting unit.
8. **Stop:** a rung, or a Part C level, when newly matched proteins per CPU-h fall below a set rate.

## Results needed

**R3. Why homologous windows of different clusters stay apart (`ladder-pfam`, rung m25).** VTREE's outputs, to find
which candidates were merges that failed self-recall, and the tree's heights between the windows of one family:

```bash
cd <runs>/weefams/ladder-pfam && find rung_m25/work -mindepth 3 -maxdepth 3 -type f \( -name vtree.pkl -o -name wnodes.npy -o -name wsample.npz \) | xargs ls -la
```

```bash
cd <runs>/weefams/ladder-pfam && tar czf vtree-pfam.tar.gz $(find rung_m25/work -mindepth 3 -maxdepth 3 -type f \( -name vtree.pkl -o -name wnodes.npy -o -name wsample.npz \))
```

If the listing shows two runs (k 1,000 and k 4,000), the tar takes both; the local check tells them apart.
