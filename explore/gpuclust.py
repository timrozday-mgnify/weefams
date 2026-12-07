"""A Linclust-shaped clusterer for pieces as whole-array operations: numpy here, CuPy on a GPU (same code).

1. k-mers of each piece (optionally in a reduced alphabet); keep the m with the lowest hash per piece (each pass
   hashes with its own seed, so passes add pairs).
2. Sort the kept k-mers by hash. In each group of equal hashes the longest piece is the centre: every other member
   gets an edge to it, and to the next --adj members (as MMseqs2's --num-adjacency), on the shared k-mer's diagonal.
3. Score every edge ungapped on that diagonal (BLOSUM62): it passes if its best local segment, or the whole overlap,
   has identity >= --id and covers >= --cov of both pieces. With --band, the edges that fail but score >= --gmin
   ungapped get a local alignment with affine gaps in a band of +-band around the diagonal.
4. Greedy cover: nodes ranked by degree; a node is a centre unless a better-ranked centre is its neighbour; each
   other node joins its best-ranked centre neighbour. --rounds 2 clusters the centres again with new seeds (as
   Linclust's second k-mer pass over its representatives) and composes the two.

The settings measured against MMseqs2 (pfam sample, docs/weefams-pieces-hpc.md):
  50%: --id 0.5 -k 6 -m 40 --adj 3 --rounds 2
  30%: --id 0.3 --alph 13 -k 7 -m 50 --adj 3 --rounds 2 --band 8 --gmin 50

  python explore/gpuclust.py IN.faa[.gz] OUT.tsv [--id 0.5] [--cov 0.6] [--alph 21] [-k 10] [-m 20] [--passes 1] [--rounds 1] [--adj 0] [--band 0] [--gmin 20]
IN: one sequence per line after each header (as pieces.py's chop and MMseqs2's convert2fasta write them).
OUT.tsv: representative, member (the input's names). The stage times printed are wall seconds; with no arguments,
a self-test. Results: docs/weefams-pieces-hpc.md, "A clusterer of our own for the GPU".
"""
import argparse
import gzip
import time

try:
    import cupy as xp  # ponytail: whole arrays on one device; chunk the k-mer table past device memory at full scale
except ImportError:
    import numpy as xp
import numpy as np


def now():
    """Wall seconds, after the device has finished its queued work."""
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
    return time.perf_counter()


AA = "ARNDCQEGHILKMFPSTWYVX"
B62 = """4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0 0
-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3 -1
-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3 -1
-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3 -1
0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -2
-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2 -1
-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2 -1
0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3 -1
-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3 -1
-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3 -1
-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1 -1
-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2 -1
-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1 -1
-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2 -2
1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2 0
0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0 0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3 -2
-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1 -1
0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4 -1
0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2 0 0 -2 -1 -1 -1"""
# reduced alphabets as groups of AA (X alone); 21 = none
ALPH = {21: [*AA],
        13: ["A", "C", "D", "E", "FWY", "G", "H", "ILMV", "KR", "N", "P", "Q", "ST", "X"],
        10: ["A", "C", "DENQ", "FWY", "G", "H", "ILMV", "KR", "P", "ST", "X"]}


def read(path):
    names, seqs = [], []
    for ln in (gzip.open if str(path).endswith(".gz") else open)(path, "rt"):
        (names if ln[0] == ">" else seqs).append(ln[1:].strip() if ln[0] == ">" else ln.strip())
    lens = np.array([len(s) for s in seqs], np.int32)
    lut = np.full(256, AA.index("X"), np.uint8)
    lut[np.frombuffer(AA.encode(), np.uint8)] = np.arange(len(AA))
    x = np.full((len(seqs), lens.max()), AA.index("X"), np.uint8)
    flat = lut[np.frombuffer("".join(seqs).encode(), np.uint8)]
    x[np.repeat(np.arange(len(seqs)), lens), np.arange(len(flat)) - np.repeat(np.cumsum(lens) - lens, lens)] = flat
    return names, x, lens


def kmers(x, lens, alph, k, m, seed):
    """(piece, position, hash) of the m lowest-hash k-mers of each piece."""
    red = xp.asarray(np.array([next(i for i, g in enumerate(ALPH[alph]) if a in g) for a in AA], np.int64))
    r = red[x]
    n, L = x.shape
    w = L - k + 1
    code = xp.zeros((n, w), xp.int64)
    for j in range(k):
        code = code * len(ALPH[alph]) + r[:, j:j + w]
    h = (code.astype(xp.uint64) ^ xp.uint64(seed * 0x9E3779B97F4A7C15 & (2**64 - 1))) * xp.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> xp.uint64(31)
    h[xp.arange(w)[None, :] > (lens[:, None] - k)] = xp.uint64(2**64 - 1)  # past the end
    pos = xp.argsort(h, axis=1)[:, :m]
    hh = xp.take_along_axis(h, pos, 1)
    ok = hh != xp.uint64(2**64 - 1)
    piece = xp.broadcast_to(xp.arange(n, dtype=xp.int32)[:, None], pos.shape)
    return piece[ok], pos[ok].astype(xp.int32), hh[ok]


def edges(piece, pos, h, lens, adj=0):
    """member -> centre (the group's longest piece) for each hash group; with the diagonal centre pos - member pos."""
    o = xp.lexsort(xp.stack([piece, -lens[piece], h]))
    piece, pos, h = piece[o], pos[o], h[o]
    start = xp.concatenate([xp.array([True]), h[1:] != h[:-1]])
    grp = xp.cumsum(start) - 1
    first = xp.flatnonzero(start)[grp]  # each row's group's first row
    m, c, d = [piece], [piece[first]], [pos[first] - pos]
    for o in range(1, adj + 1):  # and the next adj members in the group (MMseqs2's --num-adjacency)
        a, b = xp.arange(len(h) - o), xp.arange(o, len(h))
        same = grp[a] == grp[b]
        a, b = a[same], b[same]
        m.append(piece[b]), c.append(piece[a]), d.append(pos[a] - pos[b])
    m, c, d = (xp.concatenate(v) for v in (m, c, d))
    keep = c != m
    return m[keep], c[keep], d[keep]


def score(x, lens, mem, cen, diag, chunk=1 << 20):
    """On each diagonal: the best ungapped local segment's (length, identities), the whole overlap's, and the
    segment's score."""
    s62 = xp.asarray(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int16))
    L = x.shape[1]
    out = [xp.empty(len(mem), xp.int32) for _ in range(5)]
    i = xp.arange(L)[None, :]
    for a in range(0, len(mem), chunk):
        m, c, d = mem[a:a + chunk], cen[a:a + chunk], diag[a:a + chunk, None]
        j = i + d
        ok = (i < lens[m][:, None]) & (j >= 0) & (j < lens[c][:, None])
        xm, xc = x[m], xp.take_along_axis(x[c], xp.clip(j, 0, L - 1), 1)
        s = xp.where(ok, s62[xm, xc], -100).astype(xp.int32)
        idn = xp.cumsum(ok & (xm == xc), 1, dtype=xp.int32)
        idn = xp.concatenate([xp.zeros((len(m), 1), xp.int32), idn], 1)
        cur = xp.zeros(len(m), xp.int32)
        st = xp.zeros(len(m), xp.int32)
        best, bs, be = cur.copy(), st.copy(), st.copy()
        for t in range(L):  # Kadane along the diagonal, all edges at once
            cur = cur + s[:, t]
            reset = cur <= 0
            cur = xp.where(reset, 0, cur)
            st = xp.where(reset, t + 1, st)
            up = cur > best
            best, bs, be = xp.where(up, cur, best), xp.where(up, st, bs), xp.where(up, t + 1, be)
        n = len(m)
        out[0][a:a + n] = be - bs
        out[1][a:a + n] = idn[xp.arange(n), be] - idn[xp.arange(n), bs]
        out[2][a:a + n], out[3][a:a + n], out[4][a:a + n] = ok.sum(1), idn[:, -1], best
    return out


def banded(x, lens, mem, cen, diag, w, go=11, ge=1, chunk=1 << 16 if xp is np else 1 << 20):
    """Local alignment with affine gaps (BLAST's 11 + 1 per residue) in a band of +-w around each diagonal, all pairs
    in step. Returns the best cell's (member span, centre span, identities, columns).
    ponytail: some 40 small kernels per cell column on a GPU; one fused kernel (cupy.RawKernel) if launches dominate."""
    s62 = xp.asarray(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int32))
    L, B, NEG = x.shape[1], 2 * w + 1, -(1 << 20)
    out = [xp.empty(len(mem), xp.int32) for _ in range(4)]
    band = xp.arange(-w, w + 1)[None, :]
    for a in range(0, len(mem), chunk):
        m, c, d = mem[a:a + chunk], cen[a:a + chunk], diag[a:a + chunk, None]
        n = len(m)
        xm, xc, lm, lc = x[m], x[c], lens[m][:, None], lens[c][:, None]
        rows = xp.arange(n)[:, None]
        Hp, Fp = xp.zeros((n, B), xp.int32), xp.full((n, B), NEG, xp.int32)
        Tp, TFp = xp.zeros((4, n, B), xp.int32), xp.zeros((4, n, B), xp.int32)  # start i, start j, identities, columns
        best, bt = xp.zeros(n, xp.int32), xp.zeros((4, n), xp.int32)
        bi, bj = xp.zeros(n, xp.int32), xp.zeros(n, xp.int32)
        for i in range(L):
            j = i + d + band
            ok = (i < lm) & (j >= 0) & (j < lc)
            xcj = xc[rows, xp.clip(j, 0, L - 1)]
            # from above (row i-1, band b+1): a gap in the centre
            Hu = xp.concatenate([Hp[:, 1:], xp.full((n, 1), NEG, xp.int32)], 1)
            Fu = xp.concatenate([Fp[:, 1:], xp.full((n, 1), NEG, xp.int32)], 1)
            Tu = xp.concatenate([Tp[:, :, 1:], xp.zeros((4, n, 1), xp.int32)], 2)
            TFu = xp.concatenate([TFp[:, :, 1:], xp.zeros((4, n, 1), xp.int32)], 2)
            op = Hu - go - ge >= Fu - ge
            F = xp.where(ok, xp.maximum(Hu - go - ge, Fu - ge), NEG)
            TF = xp.where(op[None], Tu, TFu)
            TF[3] += 1
            # diagonal (row i-1, same band), or a fresh start here
            fresh = Hp <= 0
            same = (xm[:, i][:, None] == xcj).astype(xp.int32)
            D = xp.where(fresh, 0, Hp) + s62[xm[:, i][:, None], xcj]
            TD = xp.stack([xp.where(fresh, i, Tp[0]), xp.where(fresh, j, Tp[1]),
                           xp.where(fresh, 0, Tp[2]) + same, xp.where(fresh, 0, Tp[3]) + 1])
            H, T = xp.zeros((n, B), xp.int32), xp.zeros((4, n, B), xp.int32)
            e, te = xp.full(n, NEG, xp.int32), xp.zeros((4, n), xp.int32)
            for b in range(B):  # along the row: a gap in the member
                if b:
                    oe = H[:, b - 1] - go - ge >= e - ge
                    e = xp.maximum(H[:, b - 1] - go - ge, e - ge)
                    te = xp.where(oe[None], T[:, :, b - 1], te)
                    te[3] += 1
                    e = xp.where(ok[:, b], e, NEG)
                h = xp.maximum(xp.maximum(D[:, b], F[:, b]), e)
                t = xp.where((h == D[:, b])[None], TD[:, :, b], xp.where((h == F[:, b])[None], TF[:, :, b], te))
                h = xp.where(ok[:, b], xp.maximum(h, 0), 0)
                H[:, b], T[:, :, b] = h, t
            up = H.max(1) > best
            bb = H.argmax(1)
            best = xp.where(up, H.max(1), best)
            bt = xp.where(up[None], T[:, xp.arange(n), bb], bt)
            bi, bj = xp.where(up, i, bi), xp.where(up, i + d[:, 0] + bb - w, bj)
            Hp, Fp, Tp, TFp = H, F, T, TF
        out[0][a:a + n], out[1][a:a + n] = bi - bt[0] + 1, bj - bt[1] + 1
        out[2][a:a + n], out[3][a:a + n] = bt[2], bt[3]
    return out


def cover(n, u, v, rank):
    """Greedy cover on undirected edges (u, v); the node of lowest rank first. Returns each node's centre."""
    u, v = xp.concatenate([u, v]), xp.concatenate([v, u])
    b = rank[v] < rank[u]
    bu, bv = u[b], v[b]
    nb = xp.bincount(bu, minlength=n)
    state = xp.where(nb == 0, 1, 0).astype(xp.int8)  # 1 centre, 2 not, 0 undecided
    while bool((state == 0).any()):
        sv = state[bv]
        has1 = xp.bincount(bu, weights=(sv == 1).astype(xp.float32), minlength=n) > 0
        all2 = xp.bincount(bu, weights=(sv == 2).astype(xp.float32), minlength=n) == nb
        und = state == 0
        state[und & has1] = 2
        state[und & ~has1 & all2] = 1
    keep = state[v] == 1
    u, v = u[keep], v[keep]
    o = xp.lexsort(xp.stack([rank[v], u]))
    u, v = u[o], v[o]
    f = xp.concatenate([xp.array([True]), u[1:] != u[:-1]])
    centre = xp.arange(n)
    nc = state != 1
    centre[u[f]] = xp.where(nc[u[f]], v[f], u[f])
    return centre


def run(x, lens, ident, cov, alph, k, m, passes, rounds=1, adj=0, band=0, gmin=20):
    """rounds > 1: cluster the centres again with new hash seeds, and compose."""
    centre, ne, nok, t = run1(x, lens, ident, cov, alph, k, m, passes, 0, adj, band, gmin)
    for r in range(1, rounds):
        reps = xp.unique(centre)
        c2, e2, k2, t2 = run1(x[reps], lens[reps], ident, cov, alph, k, m, passes, r * passes, adj, band, gmin)
        centre = reps[c2][xp.searchsorted(reps, centre)]
        ne, nok, t = ne + e2, nok + k2, {a: t[a] + t2[a] for a in t}
    return centre, ne, nok, t


def run1(x, lens, ident, cov, alph, k, m, passes, seed, adj, band=0, gmin=20):
    t = {}
    t0 = now()
    mem, cen, dg = [], [], []
    for p in range(passes):
        e = edges(*kmers(x, lens, alph, k, m, seed + p), lens, adj)
        mem.append(e[0]), cen.append(e[1]), dg.append(e[2])
    mem, cen, dg = (xp.concatenate(v) for v in (mem, cen, dg))
    key = xp.unique((mem.astype(xp.int64) * len(lens) + cen) * 256 + dg + 128)  # ponytail: overflows past ~1e8 pieces
    dg = (key % 256 - 128).astype(xp.int32)
    mem, cen = (key // 256 // len(lens)).astype(xp.int32), (key // 256 % len(lens)).astype(xp.int32)
    t["kmers+edges"] = now() - t0
    t0 = now()
    ok = xp.zeros(len(mem), bool)
    sl, si, ol, oi, sc = score(x, lens, mem, cen, dg)
    for n, i in ((sl, si), (ol, oi)):  # the best segment, or the whole overlap, passes
        ok |= (n >= cov * lens[mem]) & (n >= cov * lens[cen]) & (i >= ident * n) & (n > 0)
    if band:  # the rest with an ungapped segment of score >= gmin: banded gapped alignment
        g = xp.flatnonzero(~ok & (sc >= gmin))
        ms, cs, idn, col = banded(x, lens, mem[g], cen[g], dg[g], band)
        ok[g] = (ms >= cov * lens[mem[g]]) & (cs >= cov * lens[cen[g]]) & (idn >= ident * col)
        t["gapped pairs"] = len(g)
    t["score"] = now() - t0
    t0 = now()
    pair = xp.unique(xp.minimum(mem[ok], cen[ok]).astype(xp.int64) * len(lens) + xp.maximum(mem[ok], cen[ok]))
    u, v = pair // len(lens), pair % len(lens)
    deg = xp.bincount(u, minlength=len(lens)) + xp.bincount(v, minlength=len(lens))
    rank = xp.empty(len(lens), xp.int64)
    rank[xp.lexsort(xp.stack([-lens, -deg]))] = xp.arange(len(lens))
    centre = cover(len(lens), u, v, rank)
    t["cover"] = now() - t0
    return centre, len(mem), int(ok.sum()), t


def selftest():
    names = ["a", "b", "c", "d"]
    s = ["MKVLAAGIVGLPNVGKSTLFNALTGA", "MKVLAAGIVGLPNVGKSTLFNALTGA", "WWWWCCCCHHHHPPPPYYYYMMMMWW", "KVLAAGIVGLPNVGKSTLFNALTGA"]
    lut = {a: i for i, a in enumerate(AA)}
    lens = np.array([len(q) for q in s], np.int32)
    x = np.full((4, lens.max()), 20, np.uint8)
    for r, q in enumerate(s):
        x[r, :len(q)] = [lut[a] for a in q]
    c, *_ = run(xp.asarray(x), xp.asarray(lens), 0.5, 0.6, 21, 5, 10, 1)
    c = [int(v) for v in c]
    assert c[0] == c[1] == c[3] and c[2] == 2, c
    a, b = "MKVLAAGIVGLPNVGKSTLFNALTGAEELLKRWHE", "MKVLAAGIVGLPNVGKGGSTLFNALTGAEELLKRWHE"  # 2 inserted
    x = np.full((2, len(b)), 20, np.uint8)
    for r, q in enumerate((a, b)):
        x[r, :len(q)] = [lut[ch] for ch in q]
    ms, cs, idn, col = (int(v[0]) for v in banded(xp.asarray(x), xp.asarray(np.array([len(a), len(b)], np.int32)),
                                                  xp.array([0]), xp.array([1]), xp.array([0], xp.int32), 4))
    assert (ms, cs, idn, col) == (len(a), len(b), len(a), len(b)), (ms, cs, idn, col)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--id", type=float, default=0.5)
    ap.add_argument("--cov", type=float, default=0.6)
    ap.add_argument("--alph", type=int, default=21, choices=sorted(ALPH))
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("-m", type=int, default=20)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--adj", type=int, default=0)
    ap.add_argument("--band", type=int, default=0, help="banded gapped alignment of +-band (0: ungapped only)")
    ap.add_argument("--gmin", type=int, default=20, help="ungapped score a pair needs for the gapped alignment")
    a = ap.parse_args()
    if not a.inp:
        return selftest()
    names, x, lens = read(a.inp)
    centre, ne, nok, t = run(xp.asarray(x), xp.asarray(lens), a.id, a.cov, a.alph, a.k, a.m, a.passes, a.rounds, a.adj, a.band, a.gmin)
    centre = np.asarray(centre.get() if xp is not np else centre)
    with open(a.out, "w") as f:
        f.writelines(f"{names[c]}\t{names[i]}\n" for i, c in enumerate(centre))
    dev = xp.cuda.runtime.getDeviceProperties(0)["name"].decode() if xp is not np else "CPU (numpy)"
    print(f"{dev}: {len(names):,} pieces, {ne:,} edges scored, {nok:,} kept, {len(set(centre.tolist())):,} clusters; s "
          + ", ".join(f"{k} {v:.1f}" for k, v in t.items()), flush=True)


if __name__ == "__main__":
    main()
