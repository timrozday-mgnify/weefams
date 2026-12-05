"""Seed rules for fixed-frame pieces: sensitivity on true pairs against the rate on random pairs (docs/weefams-pieces.md).

  python explore/piece_seeds.py DIR [--true 100000] [--random 1000000]

DIR holds pieces.faa (piece_cluster.py) and aln.tsv: MMseqs2 prefilter + align of the pieces against themselves at 30%
identity, 0.6 coverage of both (query, target, qstart, tstart, qend, tend, fident). Its pairs from different proteins
are the truth; random pairs of pieces from different proteins are the null.
A seed is a spaced pattern over a reduced alphabet. Only matches on diagonals |i - j| <= 45 count (coverage 0.6 of
both bounds the offset at 40). Rules, for a pair:
  one     at least one match
  two     two matches on diagonals within 12 of each other (BLAST's two-hit)
  thirds  matches in at least two of the query's thirds (0-32, 33-65, 66-99), on diagonals within 12 of each other
  two + ungapped >= u   two-hit, then the best ungapped BLOSUM62 run (raw, half-bits) on those hits' diagonal
Reported: the share of true pairs each rule keeps, the share of random pairs it passes, and the expected false
candidates per piece in a set of N pieces (rate x N).
"""
import argparse
from pathlib import Path

import numpy as np

# Murphy et al. 10-letter alphabet
GROUPS = ["LVIM", "C", "A", "G", "ST", "P", "FYW", "EDNQ", "KR", "H"]
CODE = np.full(256, 10, np.uint8)  # 10: X and others, never matches
for g, letters in enumerate(GROUPS):
    for c in letters:
        CODE[ord(c)] = g
PATTERNS = ["110111", "1110111", "11011011"]
BAND, DRIFT, L = 45, 12, 100


B62_ROWS = """
   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
AA = B62_ROWS.split()[:20]
B62 = np.full((21, 21), -4, np.int32)  # 20: anything else
for r, line in enumerate(B62_ROWS.strip().splitlines()[1:]):
    B62[r, :20] = [int(v) for v in line.split()[1:]]
AAI = np.full(256, 20, np.uint8)
for k, c in enumerate(AA):
    AAI[ord(c)] = k
UNGAPPED = (35, 45, 55)  # raw BLOSUM62 (half-bits)


def best_segment(sc):
    """Kadane: the best-scoring contiguous run."""
    best = cur = 0
    for v in sc:
        cur = max(0, cur + v)
        best = max(best, cur)
    return best


def encode(seqs):
    x = np.full((len(seqs), L), 10, np.uint8)
    for i, s in enumerate(seqs):
        b = np.frombuffer(s.encode(), np.uint8)[:L]
        x[i, :len(b)] = CODE[b]
    return x


def seed_hash(x, pat):
    """(n, L) codes -> (n, L) seed values at each start (-1 where the seed runs off the end or hits X)."""
    pos = [k for k, c in enumerate(pat) if c == "1"]
    span = len(pat)
    h = np.zeros(x.shape, np.int64)
    bad = np.zeros(x.shape, bool)
    for k in pos:
        sh = np.full(x.shape, 10, np.uint8)
        sh[:, :L - k] = x[:, k:]
        h = h * 11 + sh
        bad |= sh == 10
    bad[:, L - span + 1:] = True
    h[bad] = -1
    return h


def rules(hq, ht, aq, at, chunk=20000):
    """Per pair, which rules pass. hq, ht: (n, L) seed values; aq, at: (n, L) amino-acid indices."""
    n = len(hq)
    out = np.zeros((n, 3 + len(UNGAPPED)), bool)
    i = np.arange(L)
    di = i[:, None] - i[None, :]  # query pos - target pos
    inband = np.abs(di) <= BAND
    third = np.minimum(i // 33, 2)
    for a in range(0, n, chunk):
        q, t = hq[a:a + chunk], ht[a:a + chunk]
        m = (q[:, :, None] == t[:, None, :]) & (q[:, :, None] >= 0) & inband  # (c, L, L)
        out[a:a + chunk, 0] = m.any((1, 2))
        # per pair: matched diagonals, and per query third the matched diagonals
        for k in np.flatnonzero(out[a:a + chunk, 0]):
            qi, tj = np.nonzero(m[k])
            d = qi - tj
            if len(d) < 2:
                continue
            order = np.argsort(d)
            d, th = d[order], third[qi[order]]
            # two-hit: two matches with diagonals within DRIFT (distinct positions)
            close = np.diff(d) <= DRIFT
            out[a + k, 1] = close.any()
            if close.any():  # ungapped: the best run on the diagonal of the closest two hits
                j = np.argmin(np.diff(d))
                dg = int(round((d[j] + d[j + 1]) / 2))
                qa, ta = aq[a + k], at[a + k]
                lo, hi = max(0, dg), min(L, L + dg)
                ub = best_segment(B62[qa[lo:hi], ta[lo - dg:hi - dg]])
                out[a + k, 3:] = [ub >= u for u in UNGAPPED]
            # thirds: a window of diagonals of width DRIFT holding matches from >= 2 thirds
            for s in range(len(d)):
                e = np.searchsorted(d, d[s] + DRIFT, "right")
                if len(set(th[s:e].tolist())) >= 2:
                    out[a + k, 2] = True
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--true", type=int, default=100_000)
    ap.add_argument("--random", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.dir)
    names, seqs = [], []
    for ln in open(d / "pieces.faa"):
        if ln[0] == ">":
            names.append(ln[1:].strip())
        else:
            seqs.append(ln.strip())
    idx = {nm: k for k, nm in enumerate(names)}
    prot = np.array([int(nm.split("_")[0]) for nm in names])
    x = encode(seqs)
    aa = np.full((len(seqs), L), 20, np.uint8)
    for k, sq in enumerate(seqs):
        b = np.frombuffer(sq.encode(), np.uint8)[:L]
        aa[k, :len(b)] = AAI[b]
    rng = np.random.default_rng(a.seed)

    pairs = []
    for ln in open(d / "aln.tsv"):
        q, t = ln.split()[:2]
        if q.split("_")[0] != t.split("_")[0]:
            pairs.append((idx[q], idx[t]))
    pairs = np.array(pairs)
    tp = pairs[rng.choice(len(pairs), min(a.true, len(pairs)), replace=False)]
    rp = rng.integers(0, len(names), (a.random, 2))
    rp = rp[prot[rp[:, 0]] != prot[rp[:, 1]]]
    n = len(names)
    print(f"{n:,} pieces; {len(pairs):,} true pairs (sampled {len(tp):,}); {len(rp):,} random pairs")
    print(f"truth per piece: {len(pairs) / n:.0f}")
    print("\n| seed (10 letters) | weight | rule | true kept | random rate | false candidates per piece at N |")
    print("| --- | ---: | --- | ---: | ---: | ---: |")
    for pat in PATTERNS:
        h = seed_hash(x, pat)
        rt = rules(h[tp[:, 0]], h[tp[:, 1]], aa[tp[:, 0]], aa[tp[:, 1]])
        rr = rules(h[rp[:, 0]], h[rp[:, 1]], aa[rp[:, 0]], aa[rp[:, 1]])
        for k, name in enumerate(["one", "two", "thirds", *(f"two + ungapped >= {u}" for u in UNGAPPED)]):
            rate = rr[:, k].mean()
            print(f"| {pat} | {pat.count('1')} | {name} | {rt[:, k].mean():.3f} | {rate:.2e} | {rate * n:,.0f} |")


if __name__ == "__main__":
    main()
