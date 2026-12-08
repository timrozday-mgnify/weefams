"""A Linclust-shaped clusterer for pieces as whole-array operations: numpy on a CPU, CuPy on a GPU (same code).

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

Out of core: the sequences go to the device if they fit (with 16 GB to spare), else stay in host RAM and only
chunks go to the device. The k-mers are taken one hash range at
a time (a group of equal k-mers never spans two), recomputed from the sequences for each range, so the device holds
at most --range-rows k-mers and their edges; only the edges that pass are kept, on the host, and the cover runs there.
The result doesn't depend on the number of ranges (the self-test checks it).

The settings measured against MMseqs2 (pfam sample, docs/weefams-pieces-hpc.md):
  50%: --id 0.5 -k 6 -m 40 --adj 3 --rounds 2
  30%: --id 0.3 --alph 13 -k 7 -m 50 --adj 3 --passes 2 --rounds 2 --band 8 --gmin 50

  python explore/gpuclust.py IN.faa[.gz] OUT.tsv [options]     (no arguments: the self-test)
IN: one sequence per line after each header (as pieces.py's chop and MMseqs2's convert2fasta write them).
OUT.tsv: representative, member, a cluster's rows together and its representative first; the input's names, or with
--keys DB.index (the MMseqs2 DB the FASTA came from, by convert2fasta: same order) the DB's keys, for tsv2db.
Stage times are wall seconds. Results: docs/weefams-pieces-hpc.md, "A clusterer of our own for the GPU".
"""
import argparse
import gzip
import time
from collections import defaultdict

import numpy as np

try:
    import cupy as xp
    if xp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError
except Exception:  # no CuPy, or no GPU on this node: numpy
    xp = np

MAXH = np.uint64(2**64 - 1)


def now():
    """Wall seconds, after the device has finished its queued work."""
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
    return time.perf_counter()


def host(a):
    return a.get() if xp is not np else a


dev = xp.asarray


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


REDUCE = {a: np.array([next(i for i, g in enumerate(gs) if c in g) for c in AA], np.int64) for a, gs in ALPH.items()}


def read(path, names=True):
    """FASTA with each sequence on one line -> (names or None, x: (n, L) residue codes, lens), on the host."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        raw = np.frombuffer(f.read() + b"\n", np.uint8)
    nl = np.flatnonzero(raw == 10)
    st = np.concatenate([[0], nl[:-1] + 1])
    keep = nl > st  # no empty lines
    st, nl = st[keep], nl[keep]
    assert len(st) % 2 == 0 and (raw[st[0::2]] == ord(">")).all(), f"{path}: not one sequence line per header"
    ss, lens = st[1::2], (nl[1::2] - st[1::2]).astype(np.int32)
    lut = np.full(256, AA.index("X"), np.uint8)
    lut[np.frombuffer(AA.encode(), np.uint8)] = np.arange(len(AA))
    L, c = int(lens.max()), 1 << 20
    x, col = np.empty((len(lens), L), np.uint8), np.arange(L)
    for a in range(0, len(lens), c):
        idx = np.minimum(ss[a:a + c, None] + col, len(raw) - 1)
        x[a:a + c] = np.where(col < lens[a:a + c, None], lut[raw[idx]], AA.index("X"))
    nm = [raw[a + 1:b].tobytes().decode() for a, b in zip(st[0::2], nl[0::2])] if names else None
    return nm, x, lens


def hashes(xc, lc, alph, k, seed):
    """The k-mer hashes of a chunk (on the device): (rows, positions) uint64, MAXH past the end."""
    r = dev(REDUCE[alph])[xc]
    n, L = xc.shape
    w = max(L - k + 1, 1)
    code = xp.zeros((n, w), xp.int64)
    for j in range(k):
        code = code * len(ALPH[alph]) + r[:, j:j + w]
    h = (code.astype(xp.uint64) ^ xp.uint64(seed * 0x9E3779B97F4A7C15 & (2**64 - 1))) * xp.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> xp.uint64(31)
    h[xp.arange(w)[None, :] > (lc[:, None] - k)] = MAXH
    return h


def order(*keys):
    """Indices sorting by keys[-1], then keys[-2], ... (as lexsort), by stable single-key sorts: integer keys of
    different widths stay exact (lexsort of a stacked array casts uint64 hashes to float64), and it's much faster."""
    o = xp.argsort(keys[0], kind="stable")
    for k in keys[1:]:
        o = o[xp.argsort(k[o], kind="stable")]
    return o


def edges(piece, pos, h, plen, adj=0):
    """For each group of equal hashes: member -> centre (the longest piece), and -> each of the next adj members;
    with the diagonal (centre position - member position)."""
    if not len(h):
        return piece, piece, pos
    o = order((127 - plen).astype(xp.int64) << 31 | piece, h)  # by hash, then the longest, then the first piece
    piece, pos, h = piece[o], pos[o], h[o]
    start = xp.concatenate([xp.ones(1, bool), h[1:] != h[:-1]])
    grp = xp.cumsum(start) - 1
    first = xp.flatnonzero(start)[grp]  # each row's group's first row
    m, c, d = [piece], [piece[first]], [pos[first] - pos]
    for o in range(1, adj + 1):  # MMseqs2's --num-adjacency
        a, b = xp.arange(len(h) - o), xp.arange(o, len(h))
        same = grp[a] == grp[b]
        a, b = a[same], b[same]
        m.append(piece[b]), c.append(piece[a]), d.append(pos[a] - pos[b])
    m, c, d = (xp.concatenate(v) for v in (m, c, d))
    keep = c != m
    return m[keep], c[keep], d[keep]


def dedup(m, c, d):
    """Each (member, centre, diagonal) once."""
    if not len(m):
        return m, c, d
    o = order(d, m.astype(xp.int64) << 32 | c)
    m, c, d = m[o], c[o], d[o]
    new = xp.concatenate([xp.ones(1, bool), (m[1:] != m[:-1]) | (c[1:] != c[:-1]) | (d[1:] != d[:-1])])
    return m[new], c[new], d[new]


def gather(x, lens, idx):
    """Rows of the sequences (on the host, or already on the device) and their lengths (on the device) for device
    indices, on the device."""
    return (dev(x[host(idx)]) if isinstance(x, np.ndarray) else x[idx]), lens[idx]


def score(x, lens, mem, cen, diag, chunk=1 << 20):
    """On each diagonal: the best ungapped local segment's (length, identities), the whole overlap's, and the
    segment's score."""
    s62 = dev(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int16))
    L = x.shape[1]
    out = [xp.empty(len(mem), xp.int32) for _ in range(5)]
    i = xp.arange(L)[None, :]
    for a in range(0, len(mem), chunk):
        (xm, lm), (xc, lc), d = gather(x, lens, mem[a:a + chunk]), gather(x, lens, cen[a:a + chunk]), diag[a:a + chunk, None]
        n = len(d)
        j = i + d
        ok = (i < lm[:, None]) & (j >= 0) & (j < lc[:, None])
        xc = xp.take_along_axis(xc, xp.clip(j, 0, L - 1), 1)
        s = xp.ascontiguousarray(xp.where(ok, s62[xm, xc], -100).astype(xp.int32).T)  # column t contiguous: s[t]
        idn = xp.cumsum(ok & (xm == xc), 1, dtype=xp.int32)
        idn = xp.concatenate([xp.zeros((n, 1), xp.int32), idn], 1)
        cur, st = xp.zeros(n, xp.int32), xp.zeros(n, xp.int32)
        best, bs, be = cur.copy(), st.copy(), st.copy()
        for t in range(L):  # Kadane along the diagonal, all edges at once
            cur = cur + s[t]
            reset = cur <= 0
            cur = xp.where(reset, 0, cur)
            st = xp.where(reset, t + 1, st)
            up = cur > best
            best, bs, be = xp.where(up, cur, best), xp.where(up, st, bs), xp.where(up, t + 1, be)
        out[0][a:a + n] = be - bs
        out[1][a:a + n] = idn[xp.arange(n), be] - idn[xp.arange(n), bs]
        out[2][a:a + n], out[3][a:a + n], out[4][a:a + n] = ok.sum(1), idn[:, -1], best
    return out


def banded(x, lens, mem, cen, diag, w, go=11, ge=1, chunk=1 << 16 if xp is np else 1 << 20):
    """Local alignment with affine gaps (BLAST's 11 + 1 per residue) in a band of +-w around each diagonal, all pairs
    in step. Returns the best cell's (member span, centre span, identities, columns).
    ponytail: some 40 small kernels per cell column on a GPU; one fused kernel (cupy.RawKernel) if launches dominate."""
    s62 = dev(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int32))
    L, B, NEG = x.shape[1], 2 * w + 1, -(1 << 20)
    out = [xp.empty(len(mem), xp.int32) for _ in range(4)]
    band = xp.arange(-w, w + 1)[None, :]
    for a in range(0, len(mem), chunk):
        (xm, lm), (xc, lc), d = gather(x, lens, mem[a:a + chunk]), gather(x, lens, cen[a:a + chunk]), diag[a:a + chunk, None]
        n = len(d)
        lm, lc = lm[:, None], lc[:, None]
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
    """Greedy cover on undirected edges (u, v), on the host; the node of lowest rank first. Each node's centre."""
    u, v = np.concatenate([u, v]), np.concatenate([v, u])
    b = rank[v] < rank[u]
    bu, bv = u[b], v[b]
    nb = np.bincount(bu, minlength=n)
    state = np.where(nb == 0, 1, 0).astype(np.int8)  # 1 centre, 2 not, 0 undecided
    while (state == 0).any():
        sv = state[bv]
        has1 = np.bincount(bu, weights=sv == 1, minlength=n) > 0
        all2 = np.bincount(bu, weights=sv == 2, minlength=n) == nb
        und = state == 0
        state[und & has1] = 2
        state[und & ~has1 & all2] = 1
    keep = state[v] == 1
    u, v = u[keep], v[keep]
    o = np.lexsort([rank[v], u])
    u, v = u[o], v[o]
    f = np.concatenate([np.ones(1, bool), u[1:] != u[:-1]])
    centre = np.arange(n)
    centre[u[f]] = np.where(state[u[f]] != 1, v[f], u[f])
    return centre


def seen(chunks, keys):
    """Which keys are in any of the sorted chunks."""
    hit = np.zeros(len(keys), bool)
    for c in chunks:
        if len(c):
            i = np.minimum(np.searchsorted(c, keys), len(c) - 1)
            hit |= c[i] == keys
    return hit


def add(chunks, keys):
    """Add keys to the sorted, unique chunks; merging while the newest is the larger keeps about log2(additions)."""
    chunks.append(np.unique(keys))
    while len(chunks) > 1 and len(chunks[-1]) >= len(chunks[-2]):
        b = chunks.pop()
        chunks[-1] = np.union1d(chunks[-1], b)


# score() and banded() as one thread per edge: CUDA (NVRTC) on the GPU, and the same source through cc for the
# self-test on a CPU. The whole-array versions above are the oracle, and their outputs match exactly.
KSRC = r"""
#ifdef __CUDACC_RTC__
#define DEV __device__
#define KERNEL extern "C" __global__
#define EACH(n) int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < n)
#else
#define DEV static
#define KERNEL
#define EACH(n) for (int k = 0; k < n; k++)
#endif
#define NEG (-(1 << 20))
#define MAXB 33
#define ARGS const unsigned char *xm, const int *im, const unsigned char *xc, const int *ic, const int *lm, \
    const int *lc, const int *dg, const int *s62, int L, int n, int w, int *out

DEV int mx(int a, int b) { return a > b ? a : b; }
DEV int clip(int j, int L) { return j < 0 ? 0 : j >= L ? L - 1 : j; }

KERNEL void ungapped(ARGS) {  /* Kadane on the diagonal: out = segment length, its identities, overlap, its
                                 identities, segment score */
    EACH(n) {
        const unsigned char *p = xm + (long long)im[k] * L, *q = xc + (long long)ic[k] * L;
        int d = dg[k], cur = 0, st = 0, idst = 0, best = 0, bs = 0, be = 0, sid = 0, idn = 0, ov = 0;
        for (int t = 0; t < L; t++) {
            int j = t + d, ok = t < lm[k] && j >= 0 && j < lc[k], c = q[clip(j, L)];
            idn += ok && p[t] == c;
            ov += ok;
            cur += ok ? s62[p[t] * 21 + c] : -100;
            if (cur <= 0) { cur = 0; st = t + 1; idst = idn; }
            if (cur > best) { best = cur; bs = st; be = t + 1; sid = idn - idst; }
        }
        out[k] = be - bs; out[n + k] = sid; out[2 * n + k] = ov; out[3 * n + k] = idn; out[4 * n + k] = best;
    }
}

KERNEL void banded(ARGS) {  /* local, affine gaps 11 + 1, band +-w: out = member span, centre span, identities,
                               columns of the best cell's path. ponytail: the band's rows in local memory (2.6 KB a
                               thread at MAXB), shared memory per block if that shows */
    EACH(n) {
        const unsigned char *p = xm + (long long)im[k] * L, *q = xc + (long long)ic[k] * L;
        int d = dg[k], B = 2 * w + 1, go = 11, ge = 1, best = 0, bt[4] = {0, 0, 0, 0}, bi = 0, bj = 0;
        int Hp[MAXB], Fp[MAXB], Tp[4][MAXB], TFp[4][MAXB], H[MAXB], F[MAXB], T[4][MAXB], TF[4][MAXB];
        for (int b = 0; b < B; b++) {
            Hp[b] = 0; Fp[b] = NEG;
            for (int r = 0; r < 4; r++) Tp[r][b] = TFp[r][b] = 0;
        }
        for (int i = 0; i < L; i++) {
            int e = NEG, te[4] = {0, 0, 0, 0}, rmax = -1, bb = 0;
            for (int b = 0; b < B; b++) {
                int j = i + d + b - w, ok = i < lm[k] && j >= 0 && j < lc[k], c = q[clip(j, L)], up = b + 1 < B;
                int hu = up ? Hp[b + 1] : NEG, fu = up ? Fp[b + 1] : NEG, op = hu - go - ge >= fu - ge;
                F[b] = ok ? mx(hu - go - ge, fu - ge) : NEG;  /* from above: a gap in the centre */
                for (int r = 0; r < 4; r++) TF[r][b] = up ? (op ? Tp[r][b + 1] : TFp[r][b + 1]) : 0;
                TF[3][b] += 1;
                int fresh = Hp[b] <= 0, D = (fresh ? 0 : Hp[b]) + s62[p[i] * 21 + c];  /* diagonal, or start here */
                int td[4] = {fresh ? i : Tp[0][b], fresh ? j : Tp[1][b], (fresh ? 0 : Tp[2][b]) + (p[i] == c),
                             (fresh ? 0 : Tp[3][b]) + 1};
                if (b) {  /* along the row: a gap in the member */
                    int g = H[b - 1] - go - ge, oe = g >= e - ge;
                    e = mx(g, e - ge);
                    if (oe) for (int r = 0; r < 4; r++) te[r] = T[r][b - 1];
                    te[3] += 1;
                    if (!ok) e = NEG;
                }
                int h = mx(mx(D, F[b]), e);
                for (int r = 0; r < 4; r++) T[r][b] = h == D ? td[r] : h == F[b] ? TF[r][b] : te[r];
                H[b] = h = ok ? mx(h, 0) : 0;
                if (h > rmax) { rmax = h; bb = b; }
            }
            if (rmax > best) {
                best = rmax; bi = i; bj = i + d + bb - w;
                for (int r = 0; r < 4; r++) bt[r] = T[r][bb];
            }
            for (int b = 0; b < B; b++) {
                Hp[b] = H[b]; Fp[b] = F[b];
                for (int r = 0; r < 4; r++) { Tp[r][b] = T[r][b]; TFp[r][b] = TF[r][b]; }
            }
        }
        out[k] = bi - bt[0] + 1; out[n + k] = bj - bt[1] + 1; out[2 * n + k] = bt[2]; out[3 * n + k] = bt[3];
    }
}
"""
_mod = []


def kcall(name, n, *args):
    """Run a KSRC kernel over n edges: on the GPU, or compiled by cc on a CPU (the self-test's check)."""
    if not _mod:
        if xp is not np:
            _mod.append(xp.RawModule(code=KSRC))
        else:
            import ctypes
            import subprocess
            import tempfile
            d = tempfile.mkdtemp()
            open(f"{d}/k.c", "w").write(KSRC)
            subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", f"{d}/k.so", f"{d}/k.c"], check=True)
            _mod.append(ctypes.CDLL(f"{d}/k.so"))
    if xp is not np:
        _mod[0].get_function(name)(((n + 127) // 128,), (128,), args)
    else:
        import ctypes
        getattr(_mod[0], name)(*(a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray) else
                                 ctypes.c_int(int(a)) for a in args))


def fscore(x, lens, mem, cen, diag, w=0, chunk=1 << 22):
    """score() (w = 0) or banded(x, ..., w) as one kernel a chunk; the same outputs."""
    assert 2 * w + 1 <= 33, "band: at most +-16 (MAXB)"
    s62 = dev(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int32).ravel())
    L, n, k = x.shape[1], len(mem), 4 if w else 5
    out = xp.empty((k, n), xp.int32)
    i32 = lambda v: xp.ascontiguousarray(v, dtype=xp.int32)  # noqa: E731
    for a in range(0, n, chunk):
        m, c = mem[a:a + chunk], cen[a:a + chunk]
        b = len(m)
        if isinstance(x, np.ndarray) and xp is not np:  # the sequences on the host: this chunk's rows
            xm, xc, im = dev(x[host(m)]), dev(x[host(c)]), xp.arange(b, dtype=xp.int32)
            ic = im
        else:
            xm = xc = xp.ascontiguousarray(x)
            im, ic = i32(m), i32(c)
        o = xp.empty((k, b), xp.int32)
        kcall("banded" if w else "ungapped", b, xm, im, xc, ic, i32(lens[m]), i32(lens[c]), i32(diag[a:a + chunk]),
              s62, np.int32(L), np.int32(b), np.int32(w), o)
        out[:, a:a + b] = o
    return tuple(out)


def run(x, lens, o):
    """rounds > 1: cluster the centres again with new hash seeds, and compose."""
    t = defaultdict(float)
    centre = run1(x, lens, o, 0, t)
    for r in range(1, o.rounds):
        reps = np.unique(centre)
        c2 = run1(x[reps], lens[reps], o, r * o.passes, t)
        centre = reps[c2][np.searchsorted(reps, centre)]
    return centre, t


def run1(x, lens, o, seed, t, chunk=1 << 18):
    n = len(lens)
    R = max(1, int(-(-n * o.m * o.passes // o.range_rows)))  # hash ranges
    t["ranges"] = max(t["ranges"], R)
    acc, tried, cut = [], [], [np.empty(n, np.uint64) for _ in range(o.passes)]  # pairs accepted; edges banded
    # the sequences on the device if they fit with room to spare for a range's k-mers, edges and scoring chunks;
    # otherwise rows are gathered on the host for each chunk of edges. The lengths are always on the device.
    # ponytail: a fixed 16 GB margin, measured to need ~5 GB at --range-rows 5e7
    if xp is not np and x.nbytes < xp.cuda.Device().mem_info[0] - (16 << 30):
        x = dev(x)
    t["sequences on device"] = max(t["sequences on device"], int(not isinstance(x, np.ndarray)))
    dl = dev(lens)
    t0 = now()
    for p in range(o.passes):  # each piece's m-th lowest hash: its k-mers in the pass are those at or under it
        for a in range(0, n, chunk):
            h = xp.sort(hashes(dev(x[a:a + chunk]), dl[a:a + chunk], o.alph, o.k, seed + p), 1)
            cut[p][a:a + chunk] = host(h[:, min(o.m, h.shape[1]) - 1])
    t["kmers+edges"] += now() - t0
    for r in range(R):  # the range of a k-mer is by the first pass's hash, so a k-mer is in one range in every pass
        t0 = now()
        E = []
        for p in range(o.passes):
            P, Q, Hs, Ls = [], [], [], []
            for a in range(0, n, chunk):
                xc, lc = dev(x[a:a + chunk]), dl[a:a + chunk]
                h = hashes(xc, lc, o.alph, o.k, seed + p)
                sel = (h <= dev(cut[p][a:a + chunk])[:, None]) & (h != MAXH)
                if R > 1:
                    h0 = h if p == 0 else hashes(xc, lc, o.alph, o.k, seed)
                    sel &= ((h0 >> xp.uint64(32)) * xp.uint64(R)) >> xp.uint64(32) == r
                i, j = xp.nonzero(sel)
                P.append((i + a).astype(xp.int32)), Q.append(j.astype(xp.int32)), Hs.append(h[i, j]), Ls.append(lc[i])
            E.append(edges(*(xp.concatenate(v) for v in (P, Q, Hs, Ls)), o.adj))
            del P, Q, Hs, Ls
        # ponytail: an edge found through different k-mers in two ranges is scored ungapped in both (the banded step
        # skips the pairs accepted already); a global dedup of scored edges if the ungapped repeats show at scale
        mem, cen, dg = dedup(*(xp.concatenate([e[i] for e in E]) for i in range(3)))
        del E
        t["kmers+edges"] += now() - t0
        t0 = now()
        t["edges"] += len(mem)
        ok = xp.zeros(len(mem), bool)
        sl, si, ol, oi, sc = (score if xp is np else fscore)(x, dl, mem, cen, dg)  # one kernel on a GPU
        lm, lc = dl[mem], dl[cen]
        for nn, ii in ((sl, si), (ol, oi)):  # the best segment, or the whole overlap, passes
            ok |= (nn >= o.cov * lm) & (nn >= o.cov * lc) & (ii >= o.id * nn) & (nn > 0)
        key = xp.minimum(mem, cen).astype(xp.int64) * n + xp.maximum(mem, cen)
        if o.band:  # the rest with an ungapped segment of score >= gmin: banded gapped alignment
            g = xp.flatnonzero(~ok & (sc >= o.gmin))
            # but not the pairs accepted already (in an earlier range, or here on another diagonal), nor the edges
            # banded already in an earlier range (the same edge through another k-mer): the result is unchanged.
            # ponytail: the edge key wraps past ~3e8 pieces (a full shard: a few edges a shard wrongly skipped)
            gm, gc, gd = (host(v[g]).astype(np.uint64) for v in (mem, cen, dg))
            ek = (gm * np.uint64(n) + gc) * np.uint64(199) + (gd + np.uint64(99))
            new = ~seen(acc + [np.unique(host(key[ok]))], host(key[g])) & ~seen(tried, ek)
            add(tried, ek[new])
            t["gapped skipped"] += int((~new).sum())
            g = g[dev(new)]
            ms, cs, idn, col = (banded if xp is np else fscore)(x, dl, mem[g], cen[g], dg[g], o.band)
            ok[g] = (ms >= o.cov * lm[g]) & (cs >= o.cov * lc[g]) & (idn >= o.id * col)
            t["gapped pairs"] += len(g)
        add(acc, host(key[ok]))
        t["score"] += now() - t0
    t0 = now()
    pair = np.unique(np.concatenate(acc)) if acc else np.zeros(0, np.int64)
    u, v = pair // n, pair % n
    t["kept"] += len(pair)
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    rank = np.empty(n, np.int64)
    rank[np.lexsort([-lens, -deg])] = np.arange(n)
    centre = cover(n, u, v, rank)
    t["cover"] += now() - t0
    return centre


def parser():
    ap = argparse.ArgumentParser(description="Linclust-shaped clustering of pieces, numpy or CuPy")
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
    ap.add_argument("--range-rows", type=float, default=5e7,
                    help="k-mers on the device at once: the hash ranges are pieces x m x passes / this (2e7 on 16 GB)")
    ap.add_argument("--keys", help="write the keys of this MMseqs2 .index (the DB the FASTA came from) for names")
    return ap


def selftest():
    lut = {a: i for i, a in enumerate(AA)}

    def enc(seqs):
        lens = np.array([len(q) for q in seqs], np.int32)
        x = np.full((len(seqs), lens.max()), AA.index("X"), np.uint8)
        for r, q in enumerate(seqs):
            x[r, :len(q)] = [lut[a] for a in q]
        return x, lens

    o = parser().parse_args(["--id", "0.5", "-k", "5", "-m", "10"])
    s = ["MKVLAAGIVGLPNVGKSTLFNALTGA", "MKVLAAGIVGLPNVGKSTLFNALTGA", "WWWWCCCCHHHHPPPPYYYYMMMMWW", "KVLAAGIVGLPNVGKSTLFNALTGA"]
    c = run(*enc(s), o)[0].tolist()
    assert c[0] == c[1] == c[3] and c[2] == 2, c
    a, b = "MKVLAAGIVGLPNVGKSTLFNALTGAEELLKRWHE", "MKVLAAGIVGLPNVGKGGSTLFNALTGAEELLKRWHE"  # 2 inserted
    x, lens = enc([a, b])
    got = tuple(int(v[0]) for v in banded(x, dev(lens), dev(np.array([0])), dev(np.array([1])), dev(np.zeros(1, np.int32)), 4))
    assert got == (len(a), len(b), len(a), len(b)), got
    # the fused kernels (CUDA on a GPU; cc on a CPU, if there is one) against the whole-array versions
    import shutil
    if xp is not np or shutil.which("cc"):
        rng = np.random.default_rng(2)
        root = rng.integers(0, 20, (300, 100)).astype(np.uint8)
        x = np.where(rng.random((600, 100)) < 0.3, rng.integers(0, 21, (600, 100)), np.tile(root, (2, 1))).astype(np.uint8)
        lens = rng.integers(20, 101, 600).astype(np.int32)
        x[np.arange(100)[None, :] >= lens[:, None]] = AA.index("X")
        e = 5000
        m, c = dev(rng.integers(0, 600, e)), dev(rng.integers(0, 600, e))
        d = dev(np.where(rng.random(e) < 0.5, rng.integers(-3, 4, e), rng.integers(-99, 100, e)).astype(np.int32))
        xd, ld = dev(x), dev(lens)
        for want, got in ((score(x, ld, m, c, d), fscore(xd, ld, m, c, d)),
                          (banded(x, ld, m, c, d, 8), fscore(xd, ld, m, c, d, 8))):
            for a_, b_ in zip(want, got):
                assert (host(a_) == host(b_)).all(), (host(a_) != host(b_)).sum()
    # families of 6, 25% substituted, some with a 2-residue insertion: the same clusters at any number of hash ranges
    rng = np.random.default_rng(1)
    fam = []
    for _ in range(150):
        root = rng.choice(list(AA[:20]), int(rng.integers(60, 101)))
        for v in range(6):
            q = np.where(rng.random(len(root)) < 0.25, rng.choice(list(AA[:20]), len(root)), root)
            fam.append("".join(np.insert(q, len(q) // 2, ["G", "G"]) if v % 3 == 2 else q)[:100])
    x, lens = enc(fam)
    o = parser().parse_args("--id 0.3 --alph 13 -k 5 -m 30 --adj 3 --passes 2 --rounds 2 --band 8 --gmin 30".split())
    one, t1 = run(x, lens, o)
    o.range_rows = 4000
    many, t2 = run(x, lens, o)
    assert t1["ranges"] == 1 and t2["ranges"] > 4 and (one == many).all(), (t1["ranges"], t2["ranges"], (one != many).sum())
    assert t2["gapped skipped"] > 0, dict(t2)
    assert seen([np.array([2, 5, 9])], np.array([1, 5, 9, 10])).tolist() == [False, True, True, False]
    ch = []
    for k in range(1, 9):
        add(ch, np.array([k, k + 100]))
    assert len(ch) == 1 and ch[0].tolist() == [*range(1, 9), *range(101, 109)], ch
    assert len(np.unique(one)) <= 200, len(np.unique(one))  # 150 families
    print(f"selftest ok ({'GPU' if xp is not np else 'numpy'})")


def main():
    a = parser().parse_args()
    if not a.inp:
        return selftest()
    import duckdb
    t0 = now()
    names, x, lens = read(a.inp, names=not a.keys)
    ids = np.array(names) if names else duckdb.sql(
        f"SELECT k FROM read_csv('{a.keys}', delim='\t', header=false, names=['k', 'o', 'l'])").fetchnumpy()["k"]
    assert len(ids) == len(lens), f"{a.keys}: {len(ids)} entries, {len(lens)} sequences"
    t_read = now() - t0
    centre, t = run(x, lens, a)
    n = len(lens)
    o = np.lexsort([np.arange(n), np.arange(n) != centre, centre])  # by cluster, its representative first
    tab = {"r": ids[centre[o]], "m": ids[o]}
    duckdb.sql(f"COPY (SELECT * FROM tab) TO '{a.out}' (FORMAT csv, DELIMITER '\t', HEADER false, QUOTE '')")
    devn = xp.cuda.runtime.getDeviceProperties(0)["name"].decode() if xp is not np else "CPU (numpy)"
    print(f"{devn}: {n:,} pieces, {int(t.pop('edges')):,} edges scored, {int(t.pop('kept')):,} kept, "
          f"{len(np.unique(centre)):,} clusters, {int(t.pop('ranges'))} hash ranges; s read {t_read:.1f}, "
          + ", ".join(f"{k} {v:.1f}" if not k.startswith(("gapped", "sequences")) else f"{k} {int(v):,}" for k, v in t.items()), flush=True)


if __name__ == "__main__":
    main()
