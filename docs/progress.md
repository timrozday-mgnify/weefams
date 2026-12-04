# Progress log

What was built and measured, newest last. The method is [weefams.md](weefams.md); the HPC plan is
[weefams-hpc-plan.md](weefams-hpc-plan.md). Work before 2026-11-26 was done in a private exploration repository, whose
notes (`phase4.md`) the method cites by section; this log keeps its results.

## The segment tree (2026-11-11)

- **One merge type.** Initial profiles are cut into windows, and windows are merged by the Jaccard of the proteins they
  cover on overlapping residues (`phase4/segtree.py`). Homology comes free: 80–82% of windows join the same family from
  other profiles. Sampling for pool caps must be random, not the top hits (junction AUC .44 against .73).
- **No all-vs-all.** Occurrences come from each profile's hits; similarities from an inverted index (protein → windows)
  over a coordinated hash sample of proteins (a 4.8% sample: 20× less work, ρ .97 to exact).
- **`segjoin/` (Rust):** a sampled, bucketed inverted-index join and exact sparse average linkage (nearest-neighbour
  chain); trees identical at 1–92 buckets. Its vertical mode (`sj_tree_vertical`: other profile, overlapping residues)
  reproduces the dense vertical tree exactly on 10,051 windows (ARI 1.000, 0.3 s, 0.6 GB); protein sampling degrades it
  (ARI .71–.97), so it runs exact on a protein sample.
- **Cost:** on the first 1 M MGnify90 representatives, MMseqs2 30% clusters gave 691 with ≥ 25 members (`phase4/costs.py`).
  At full scale the search dominates the join and tree by 10⁴–10⁵×; kfpfam's prefilter is the lever
  (`phase4/prefilter.py`: .993 of hits at E ≤ 10⁻³, 13× cheaper per pair than `hmmsearch`'s scan on full proteins).
- **Pseudo-merges:** a merge's members are the union of its children's hits; it recovered a median .998 of a rebuilt
  model's hits, and safety is predicted by the children's hit overlap (AUC .83), not by seed size (.56).
- **Pipeline:** `phase4/segpipe.py`, then file-in, file-out stages (`phase4/stages.py`) under Nextflow (`nextflow/`), with
  identical trees sharded or not; a container (`container/`) for Apptainer or Singularity.
- **Vertical, then horizontal:** a homology-only tree never merges a profile's two domains; horizontal trees at its cuts
  give domain nodes, cheaply updated (about 63 edge updates per vertical merge). Boundary detection along a profile's
  window chain is open.

## Weefams (2026-11-11 to 2026-11-12)

- **Fixed-length merges.** A profile from a vertical node's members, trimmed to its most informative contiguous columns,
  recalls as many held-out members as the growing hull (`explore/fixedlen.py`). Named **weefams**.
- **Short proteins and families** (`explore/shortfams.py`): a short profile is one window of its own length; a hit
  occurs if it spans 70% of the window or of the protein (≥ 20 residues). Weefams of short Pfam families recall
  .65–.81 at a 10⁹-protein cut, through their conserved context.
- **Cut and decoys** (`explore/weecost.py`): reversed decoys never moved a cut off HMMER's calibration, so a pooled
  decoy audit replaces per-weefam decoys. About 9–11 weefams per initial profile, 0.04–0.07 CPU-s each.
- **Width, adopted 40–100 columns** (`explore/readtest.py`): with 25 residues of context, the best segment of
  (information − 0.59 bits), `hmmbuild` at 1.1 bits per column and a length-free cut (E 0.01 over 10⁹), reads found are
  .560 / .801 / .928 at 33 / 50 / 83 aa, against .534 / .767 / .892 for fixed 50 columns.
- **Production workflow** (`nextflow/weefams.nf`; stages `vtree`, `wextract`, `wbuild`, `wcollect`): 1 M proteins × 691
  profiles gave 6,196 weefams (median self-recall .91 / .84, cut 30.6 bits) in 190 s. Local and Nextflow outputs are
  identical.
- **Why HMMs** (`explore/kmertest.py`): reads at matched decoy rates: HMMER .845–.895, kfpfam's filter alone .700–.854,
  exact member 5-/6-mers .23–.52.
- **Chaining** (`explore/chain.py`, `phase4/chaining.py`, CHAIN): neighbouring weefams merged by co-occurrence at a
  constant offset; 2,226 chains from 6,196 weefams at 0.9, with .78–.80 of merges within one Pfam domain. Homology links
  between weefams (HMM search of member cores) found at most 12% of the oracle's links; deferred to full scale.
- **HPC preparation:** `hpc/weefams/` (00-container, test-1m, sample10, full), protein subsampling by name hash.

## kfpfam's filter updated (2026-11-23)

- `explore/prefilter2.py`, `explore/readfilter.py`: seed `10110001`, T 7, bar 22, gate 18, band 15 at any diagonal,
  hand-off 30 + log2(Z / 10⁶): .9987 of hits at Z 10⁹, for 0.53–0.69× the CPU. Fixed: the search used Z = 10⁶ whatever the
  number of proteins. 1 M run: 6,206 weefams. As a read library behind the filter: 0.026% of HMMER's calls lost, 2.8 CPU-s
  against `hmmsearch`'s 116.

## kfpfam's role, and the HPC plan (2026-11-26)

- **The build's search** (691 initial profiles × 100,000 MGnify90 representatives, E ≤ 10⁻³ at Z 10⁹; `hmmsearch` 182
  CPU-s, 63,923 hits): the 2026-11-23 settings 79.1 CPU-s for 99.82%; kfpfam top 152.5 for 99.98%; top's method at each
  profile's own cut 111.8 for 99.97%. HMMER on the true hits is most of the cost.
- **Chopping proteins** into 50-residue pieces (step 25) for the search keeps only 73% of hits and 72% of profile pairs
  sharing a protein (the merge evidence); 100-residue pieces 95% for more CPU. Proteins are searched whole.
- **Where kfpfam helps:** short models against short sequences. With Pfam models of 40–100 columns as weefam stand-ins:
  14× `hmmsearch` on 309,149 read ORFs, 2.6× on whole proteins (1.15× for models over 200 columns), and on 50-residue
  pieces exactly `hmmsearch`'s hits for about 7× less. So: reads, the decoy audit, links between weefams, and any
  recruiting against chopped proteins.

## r999, initial profiles from clusters, the ladder, int64 protein ids (2026-11-26)

- **Search: kfpfam's r999 mode** (`segpipe.kfpfam_index`): a T per profile from θ 6.4 (at 30 bits, the seed table's cap,
  below every profile's cut at Z ≥ 10⁶), bar 17, gate 16.5, hand-off 23.25: 99.94% of `hmmsearch`'s hits for 107.5 CPU-s
  on the test above.
- **Initial profiles in the workflow** (`weefams.nf --clusters --min_members`; stages `profile-clusters`,
  `profile-extract`, `profile-build`): clusters with enough members left, ≤ 500 members by name hash, FAMSA and
  `hmmbuild --fast`. On the 1 M sample's 30% clusters at ≥ 25: the same 691 clusters as `costs.py build`.
- **The ladder** (`hpc/weefams/ladder/run.sh`, default `50 25 10 5`): proteins covered by half or more of their residues
  (`covered`, `exclude`: a compressed bitmap over MGYP numbers) are left out of later rungs. Laptop, 1 M representatives:

  | rung | proteins searched | initial profiles | weefams (tested) | median self-recall | newly covered |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | ≥ 25 | 1,000,000 | 691 | 6,162 (6,955) | 0.90 | 139,376 |
  | ≥ 10 | 860,624 | 1,068 | 8,305 (11,398) | 0.85 | 77,182 |

- **Protein ids are int64** in occurrence files (`.npz`, 20 bytes an occurrence), members and chaining data, so every
  MGnify protein (5.7 × 10⁹) can be searched; segjoin (u32 ids) gets the tree's protein sample renumbered when an id
  reaches 2³² (the same tree, checked).
- **Image 0.3** (Rust 1.91 for kfpfam's AVX-512 code). End to end in the image on a 2% sample. Fixed: the exclusion count
  expanded the bitmap eightfold (10 GB); now about 2.6 GB at most.
- **Moved** to this repository from the private exploration repository (its commits `bed2695`, `ce06dd7`).

## PCLUSTERS fixed for trials and scale (2026-11-27)

- The HPC table (MGnify90 representatives' 30% clusters): 636 M clusters of 1.66 × 10⁹ members; 83,239 of ≥ 1000,
  1.37 M of ≥ 100, 2.68 M of ≥ 50, 5.15 M of ≥ 25. The ladder's default first rung (≥ 50) is 27× the 10⁵ profiles the
  full run's sizes were set for, so a full ladder should start near ≥ 1000.
- `profile-clusters --sample` (`weefams.nf` passes `--sample`): a trial counts and picks only the members its shards
  keep, so its rungs are sized by its own proteins (before, its ≥ 50 rung took the full table's 2.7 M clusters). A
  trial with `SAMPLE=0.1` and the ladder divided by 10 picks about full scale's clusters. Members as 8-byte arrays, not
  Python ints (killed at 32 GB on the trial). Image 0.4.

## Sharding in parallel, and in Rust (2026-11-27)

- The trial's SHARD_PROTEINS read the release at about 2.7 µs a protein in one Python task: some 4–5 h a rung, every
  rung. Now `weefams.nf` shards each input file in its own task (SHARD_PART, then SHARD_INDEX numbers the shards into
  `proteins.json`: protein ids are the same however the tasks run), and later ladder rungs shard the previous rung's
  shards (published as symlinks), not the whole input.
- `shardfa/` (Rust): shard-proteins compiled, gzip decompressed on its own thread. Byte-identical shards to the
  Python stage on 24 cases (plain, gzip in two members, wrapped CRLF lines with blanks and descriptions; sample,
  exclusion past the bitmap's end, both; `--per` and `--shards`). 5 M proteins (gzip): 2.5 s against Python's 12.4 s and
  `gzip -dc`'s 2.0 s, so decompression is now the floor. Image 0.5.
- Fixed: EXCLUDE wrote its `exclude.npz` through the staged previous bitmap of the same name (a symlink), so every
  rung's published bitmap was overwritten by the next rung's, and a resume could rerun tasks. Found by a local
  two-rung test: rung 1 from one file and from two files (plain and gzip, a glob) gave identical weefams, candidates and
  bitmaps (5,390 weefams, 30,997 covered); rung 2 from rung 1's shards: 1,652 weefams, 41,217 excluded in all.

## SEARCH's memory (2026-11-27)

- The trial's SEARCH tasks (5 M proteins a shard, 16 workers) were killed at 32 GB. The forked workers read the shard's
  sequences as Python objects, so their reference counts were written and each worker copied, over a search, most of
  the shard's pages. Now the shard is two flat buffers (names, sequences) with offsets; each worker makes sequence
  objects for its job's candidates only, and candidates are one int64 a pair (not Python sets). On the 1 M test (691
  profiles, 6 workers): peak RSS summed over processes 6.6 → 3.8 GB (shared buffers counted in every process), the
  parent 1.0 → 0.6 GB, the same occurrences in the same order, the same HMMER time (185 s). Image 0.6.
- The trial on 0.5 (`trace.tsv`): 92 SEARCH tasks finished inside 32 GB and 166 were killed, so the real peak sits near
  32 GB; Nextflow's `peak_rss` (80–122 GB) sums the RSS of the parent and 16 workers, counting shared pages in each.
  One task (2.0 M proteins, a chunk of the m100 rung's profiles): 96 M candidates, 11.3 M hits, 77 M occurrences;
  filter join 709 s, HMMER 2,996 s, both on 16 threads.
- Measured per worker (USS, 1 M test): ~1 KB per candidate sequence and 5–8 KB per hit (a job's TopHits keeps every
  hit's domains and alignments until it ends). A job was one profile's candidates, the biggest first, so 16 workers
  held the 16 biggest profiles' hits at once. Now a job is at most 10,000 candidates (`SEARCH_BATCH`), about 80 MB a
  worker. Same occurrences (another order), same HMMER time; a two-shard workflow with batches of 200 gave identical
  weefams, chains and exclusion. Image 0.7.

## Development subsets (2026-11-27)

- The 10% trial's SEARCH tasks (2 M proteins × a tenth of 80,000 profiles) take about an hour on 16 CPUs each, too
  slow for development. `phase4/subset.py` (`hpc/weefams/subset`): whole 30% groups, `pfam` (groups whose main family
  is one of 200 families, each the main family of ≥ 50 groups) and `dark` (no member with a Pfam hit), each drawn at
  random to about 5 M proteins. Checked on the mini release fixture against an independent computation (whole groups,
  sequences, families, no Pfam in `dark`). DuckDB in the image: 0.8. SEARCH back to 64 GB.

## SEARCH: the Viterbi call, confident mode removed (2026-11-28)

- kfpfam's filter makes the call (kfpfam eff54e4, `filter-span`): a banded Plan7 Viterbi per pair, SIMD (NEON, AVX2,
  SSE; 31.6 µs a pair from 56), an E-value from each profile's Viterbi calibration over Z; a hit under HMMER's cut by
  `VIT_MARGIN` orders, dropped above it by as much, HMMER for the rest. Tests pass on amd64 under emulation.
- Confident mode (decoy cuts) made exactly the same calls with the Viterbi on, in the same time, and cost a decoy join
  per chunk: removed. `path_windows` on every call at once: 1.84 → 0.2 s of an 11 s task.
- 1 M test against main: join + HMMER 0.27× (46 + 22 s against 68 + 183); 6,277 weefams against 6,197, median
  self-recall 0.905 against 0.900; 94% matched to a main weefam at member Jaccard ≥ 0.8; covered proteins recall .970,
  precision .988. Image 0.9.

## Part C: profiles from uncovered regions (2026-11-28, laptop)

The plan is Part C of `weefams-hpc-plan.md`; the measurements, in full, are its C5. On the 1 M sample, masked by the
1 M test's accepted weefams (`explore/propose*.py`):
- **Two ways of proposing:** the group's FAMSA alignment, or 50-residue pieces with every pair aligned (pyopal, about
  2.3 µs a pair) and components of the piece graph. Inside 30% groups they cover the same (13% of uncovered
  residues each, half of it different); in groups of a weefam's proteins (median 20 clusters a group) pieces cover
  5.6× the alignment's, at 2× its cost.
- **K-mer prefilters on pieces** are a constant 5–20× (two 3-mers on one diagonal: 85% of edges, 4.6% of pairs), and
  lose no candidates: they raise the yield by splitting over-merged components. Edges 5 bits over E ≤ 1 do the same
  (+22%). For groups too big for all pairs, MMseqs2's prefilter rather than a new pseudo-aligner.
- **The in-group gate** (the build's self-recall test inside the group) rejects candidates that make weefams: in 30%
  groups its failures cover twice what its passes do. With no rejection, 80–91% of candidates feed an accepted
  weefam; three runs cover 4.5% of the uncovered residues, 60–70% of it in proteins outside the candidates' groups.
- **No rejection doesn't swell SEARCH:** about one candidate a group, 70 columns, a fifth of a ladder profile's
  columns. At most 9–20% of candidates could be dropped; the lite gate kept is "region recall 0 with ≥ 10 held-out
  members". The sample's groups are small (a median of 7 held-out members a candidate); `hpc/weefams/propose` repeats
  this on the `dark` subset's whole groups.

## VTREE at the pfam subset's density (2026-12-02, laptop; image 0.11)

The pfam subset's first rung (`hpc/weefams/subset`: 200 families spread over many groups, so many profiles stack on
each protein) ran VTREE for hours. Four changes, in segjoin and `vtree`:
- **Bottom-k proteins per window** (`--tree_k`, default 1,000): each window keeps its 1,000 smallest protein hashes
  in the tree's sample, and a pair's Jaccard is counted over the proteins below the smaller of its two windows'
  thresholds (the coordinated bottom-k estimate; windows with ≤ 1,000 proteins stay exact). The only change that
  alters the tree. On the 1 M test the candidate weefams' ARI against the exact tree is 0.92 / 0.81 / 0.78 / 0.73 at
  k 2,000 / 1,000 / 250 / 50, but the weefams built from them don't move: 6,254 (exact), 6,261 / 6,254 / 6,270 /
  6,268, median self-recall 0.91 and cut 30.6 bits for every k. (ARI is noisy here: a protein fraction of 0.1 gives
  0.95, of 0.25 0.88.)
- **Pairs by a sweep:** each protein's occurrences in residue order, so only overlapping ones are paired (the
  vertical rule needs ≥ 75% overlap): the same edges, a third of the pair work.
- **Pair counts in a hash map** per thread, not a key per pair sorted: the same edges, a fifth less time in the join.
  segjoin's budget for counts and edges is now a quarter of VTREE's memory (`SEGJOIN_MAX_BYTES`, from Nextflow), not
  the laptop's 4 GB, which also capped the edges at about 50 M.
- **Occurrences as uint32 columns**, file by file, and the member thresholds (`member_thresh`) in Rust: a sort per
  window instead of `np.unique(axis=0)` over every occurrence (0.19 s against 27 s at 34 M occurrences). Same output.

Synthetic pfam-like occurrences (20 families of 5,000 proteins, 60 profiles a family, 343 occurrences a protein):
VTREE 44 s old, 16 s new exact, 7 s at k 1,000, 3 s at k 250; peak 2.7 GB old, 2.1 GB at k 1,000. The pfam subset's
windows have far more than 1,000 sampled proteins, so k cuts more there.

## CHAIN, WBUILD, WEXTRACT at density (2026-12-03, laptop; image 0.12)

The stages after VTREE that grow with stacked profiles, rewritten with the same outputs:
- **CHAIN** (`chaining.edges`): pair instances in one pass (each member row's partners on its protein by one
  `searchsorted`, not one pass per neighbour distance, whose count is the stacking depth), and the per-pair
  statistics grouped in numpy (offsets' medians, distinct agreeing proteins, members with room for the other core)
  instead of a Python loop over pairs.
- **WBUILD**: a merge that fails self-recall puts its children back in the worker pool, instead of the worker trying
  them one after another, so a deep split no longer runs in one process; results in the old order.
- **WEXTRACT**: the stored columns filtered file by file before widening, and the build batches split by one sort
  (it made a mask and a dictionary scan per batch, 200 batches on the HPC).

Checked on the 1 M test and on it with initial profiles from 30% clusters of ≥ 5 members (9,455 profiles, 24.7 M
occurrences, 24,353 weefams at median self-recall 0.76 in 11 minutes): identical batch files, tables, models (but
HMMER's DATE and COM lines) and chaining edges. CHAIN's edges 6.4 → 4.7 s there; WBUILD (143 s) and WEXTRACT (7 s)
unchanged in time, since no candidate there splits deeply: the gains are for the pfam subset's large candidates.

## Bottom-k at the pfam subset's scale, and CHAIN in parts (2026-12-03, Codon; image 0.12)

`ladder-pfam` rung m25 (5.0 M proteins, `FRAC` 0.4) run twice from the same SEARCH output, `--tree_k` 1,000 and
4,000:

| | k 1,000 | k 4,000 |
| --- | ---: | ---: |
| VTREE | 9 min 36 s, 103.5 GB | 23 min 43 s, 103.5 GB |
| candidates tested | 266,252 | 266,404 |
| accepted weefams | 99,650 | 99,844 (+0.2%) |
| median self-recall, cut, members (est.), M | 0.753, 30.83 bits, 156, 90 | 0.753, 30.83 bits, 157, 90 |
| windows in accepted weefams | 340,958 | 341,000 |

k 1,000 stays the default: the sample per window, not lost weefams, is what made VTREE fast. VTREE's peak is the
same at both k, so it is set by loading the occurrences, not by the pair counts (the full run's `FRAC` 0.002 loads
far fewer).

`ladder-dark` rung m25 the same way (k 4,000 from the k 1,000 run's cache, 213 of 548 tasks cached): 41,023 weefams
against 41,024, from 70,794 and 70,795 candidates; median self-recall 0.969, cut 30.79 bits, 26 members (est.), M 82
at both; 44,052 windows at both. Every weefam has a counterpart with the same members but 2 (k 1,000) and 4 (k 4,000);
328,181 and 328,258 sampled member proteins, 85 and 162 in one run only. VTREE about 1 s at both. k binds only on
windows with more than k sampled proteins, and the dark subset's candidates are small (97.5% single windows, 266 of
70,794 with ≥ 1,000 members est.), so this tests nothing about k: the pfam subset is the test.

CHAIN was the costly step after SEARCH: its first try failed at 96 GB, the retry peaked at 152-156 GB in 30-33
minutes on one CPU. `chaining.edges` expanded every pair instance (two training rows on one protein, the second
starting within 30 residues of the first's end) at once, about 150 bytes each with their sorts (1 M test with
clusters of >= 5 members: 7.1 M instances, 1.48 GB), so about 10^9 instances here. A pair's instances all start
from a row of its first weefam, so the pairs are now worked in parts by that weefam, about 2^26 instances a part
(~10 GB): identical edges and near-duplicates at parts of 2^26, 1,000 and 1 instances (one weefam a part), 0.48 GB
peak at 10^5. Not in an image yet: it goes into the next one, as a new image reruns every task of a running ladder.

## Part C on the dark subset (2026-12-03, Codon; image 0.13)

`hpc/weefams/propose` masked by `ladder-dark/rung_m25`; in full in `weefams-hpc-plan.md` C6. A first run took the
`pfam` subset's proteins with the dark mask, which propose.py applies by position, and measured nothing; found by
`explore/rung_cover.py`, which maps proteins by name, and `run.sh` now checks the names first.
- **The ladder's next rung wins:** `rung_m10` covers 20.8 M of the 413.7 M uncovered residues (5.0%) in about
  1.5 CPU-h; each propose run 0.24–1.25 M. Proposals in 30% groups share two thirds with the rung (0.40 M beyond
  it); in weefam groups almost nothing (0.24 M beyond). C2 alongside the ladder isn't worth running.
- **No gate:** 87–89% of 30% groups' candidates feed a weefam (51% in weefam groups); the lightest rule keeps
  96–97% of the coverage for at most 1 point more.
- Most uncovered residues are in singletons and small groups (2.77 M of 3.35 M groups are singletons): no in-group
  proposal reaches them.

How much of the subset the ladder's weefams match (`STEP=ladder`, `explore/ladder_cover.py`, cumulative over the
5.0 M proteins, 460.5 M residues; matched = an accepted weefam's occurrence in the protein):

| after | searched | matched | ≥ half covered | residues |
| --- | ---: | ---: | ---: | ---: |
| `rung_m25` | 1.000 | 0.068 (0.34 M) | 0.062 | 0.094 |
| `rung_m10` | 0.925 | 0.121 (0.61 M) | 0.106 | 0.139 |
| `rung_m5` | 0.858 | 0.143 (0.72 M) | 0.123 | 0.151 |

- **One protein in seven** has a weefam after three rungs; each rung adds less (6.8, 5.3, 2.2 points).
- **A match covers most of the protein:** median 0.90 of a matched protein's residues, so residues track proteins.
- **Long proteins are matched far more often:** 0.10 under 100 aa, 0.19 at 100-200, 0.34 at 200-400, 0.51 above.
  What stays unmatched is mostly short proteins.
- **COVERED excludes more than accepted weefams match:** `rung_m10` left out 7.5% of the proteins but `rung_m25`'s
  accepted weefams match 6.8%; the rest (about 35 k proteins) were excluded on rejected weefams' occurrences, and
  no later rung searches them.
