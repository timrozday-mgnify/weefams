"""A Linclust-shaped clusterer for pieces as whole-array operations: numpy on a CPU, CuPy on a GPU (same code).

1. k-mers of each piece (optionally in a reduced alphabet); keep the m with the lowest hash per piece (each pass
   hashes with its own seed, so passes add pairs).
2. Sort the kept k-mers by hash. In each group of equal hashes the longest piece is the centre: every other member
   gets an edge to it, and to the next --adj members (as MMseqs2's --num-adjacency), on the shared k-mer's diagonal.
3. Score every edge ungapped on that diagonal (BLOSUM62): it passes if its best local segment, or the whole overlap,
   has identity >= --id and covers >= --cov of both pieces. With --band, the edges that fail but score >= --gmin
   ungapped get a local alignment with affine gaps in a band of +-band around the diagonal. With --mask (prep, once a
   sequence), residues in low-entropy windows carry a mask bit (32 in their code): they align and score as usual, but
   a pair's identity is the lower of its identity over all columns and over the columns where neither residue is
   masked, so matching low-complexity stretches can lower a pair's identity but never raise it above the rest of its
   alignment's (--mask-kmers: they seed no k-mers either; --mask-kmers T: those under windows below T bits don't). With --comp the identity a
   pair needs rises with its chance identity (sum over residues of p_a q_a, the two pieces' compositions): --id is
   for pieces of background composition (C0), and the excess over chance it stands for is asked of every pair.
4. Greedy cover: nodes ranked by degree; a node is a centre unless a better-ranked centre is its neighbour; each
   other node joins its best-ranked centre neighbour. --rounds 2 clusters the centres again with new seeds (as
   Linclust's second k-mer pass over its representatives) and composes the two.

Out of core: the sequences go to the device if they fit (with 16 GB to spare); otherwise they stay in host RAM (or a
memory-mapped .npy) and each hash range's pieces go to the device in turn. A group of equal k-mers never spans two
hash ranges, so the ranges are independent. The k-mers are hashed once for each group of ranges whose rows fit in
--host-gb and kept on the host by range; each range's edges are then made and scored on the device. Only the
accepted pairs are kept, on the host, and the cover runs there. The result doesn't depend on the number of ranges,
groups or tasks (the self-test checks it).

The settings measured against MMseqs2 (pfam sample, docs/weefams-pieces-hpc.md):
  50%: --id 0.5 -k 6 -m 40 --adj 3 --rounds 2
  30%: --id 0.3 --alph 13 -k 7 -m 50 --adj 3 --passes 2 --rounds 2 --band 8 --gmin 50

  python explore/gpuclust.py IN.faa[.gz] OUT.tsv [options]     (no arguments: the self-test)
Or in parts, across jobs (the same clusters), for inputs too large for one GPU job:
  gpuclust.py --part prep IN DIR [--keys K]           DIR/x.npy (n x L residues, 3 a uint16), width.npy (L), lens.npy,
                                                      ids.npy; IN a FASTA, a .dbs.tsv (lines DB<TAB>KEYS.npy:
                                                      those entries of each DB, in turn), or an
                                                      MMseqs2 sequence DB (its keys as ids)
  for each round r (as --rounds), with the same options:
    gpuclust.py --part cuts DIR --round r [options]: DIR/cut{r}.npy, which the edges tasks then share (optional)
  (cuts and edges: --x X.npy reads DIR/x.npy from a copy, e.g. on node-local disk)
    gpuclust.py --part edges DIR --round r --task t --tasks T [options]   (t = 0..T-1, any GPUs): DIR/acc{r}_{t}.npy
    gpuclust.py --part cover DIR [OUT.tsv on the last round] --round r --tasks T [options]: DIR/centre{r}.npy
IN: one sequence per line after each header (as pieces.py's chop and MMseqs2's convert2fasta write them).
OUT.tsv: representative, member, a cluster's rows together and its representative first; the input's names, or with
--keys DB.index (the MMseqs2 DB the FASTA came from, by convert2fasta: same order) the DB's keys, for tsv2db.
Stage times are wall seconds. Results: docs/weefams-pieces-hpc.md, "A clusterer of our own for the GPU".
"""
import argparse
import ctypes
import gzip
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

# Host work: the Rust library gpuhost/ (parallel) if it is built, else numpy, sort-based (numpy 2.3+'s np.unique hashes:
# ~17x slower than a sort on 10^7+ random 64-bit keys), with threads where numpy releases the GIL. Same results.
THREADS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
NPOOL = min(16, THREADS)
POOL = ThreadPoolExecutor(NPOOL)
_lib = []


def lib():
    """The gpuhost library (ctypes), or None."""
    if not _lib:
        rel = Path(__file__).resolve().parent.parent / "gpuhost" / "target" / "release"
        found = [p for p in (os.environ.get("GPUHOST"), rel / "libgpuhost.so", rel / "libgpuhost.dylib") if p and Path(p).exists()]
        h = ctypes.CDLL(str(found[0])) if found and os.environ.get("GPUHOST") != "" else None  # GPUHOST="": numpy
        if h:
            for f in ("uniq", "merge"):
                getattr(h, f).restype = ctypes.c_size_t
            for f in ("index_count", "index_read", "fill"):
                getattr(h, f).restype = ctypes.c_int64
        _lib.append(h)
    return _lib[0]


def _p(a):
    return ctypes.c_void_p(a.ctypes.data)


def uniq(a, rust=None):
    """np.unique of a 1-d integer array (64-bit keys sort as unsigned: keep them non-negative), on the host."""
    a = np.asarray(a)
    if (lib() if rust is None else rust) and a.dtype.itemsize == 8 and len(a):
        u = np.array(a).view(np.uint64)  # a copy, sorted in place
        return u[:lib().uniq(_p(u), ctypes.c_size_t(len(u)))].view(a.dtype)
    a = np.sort(a)
    return a[np.concatenate([[True], a[1:] != a[:-1]])] if len(a) else a


def union(a, b, rust=None):
    """The union of two sorted, unique arrays (as np.union1d)."""
    if (lib() if rust is None else rust) and a.dtype == b.dtype and a.dtype.itemsize == 8:
        o = np.empty(len(a) + len(b), a.dtype)
        return o[:lib().merge(_p(np.ascontiguousarray(a)), ctypes.c_size_t(len(a)), _p(np.ascontiguousarray(b)),
                              ctypes.c_size_t(len(b)), _p(o))]
    m = np.concatenate([a, b])
    m.sort(kind="stable")  # timsort: two sorted runs merge in linear time
    return m[np.concatenate([[True], m[1:] != m[:-1]])] if len(m) else m


def take(x, idx):
    """x[idx] (rows of a host array or memory-mapped .npy) by threads."""
    out = np.empty((len(idx), *x.shape[1:]), x.dtype)
    cut = np.linspace(0, len(idx), 4 * NPOOL + 1, dtype=np.int64)
    list(POOL.map(lambda k: np.take(x, idx[cut[k]:cut[k + 1]], axis=0, out=out[cut[k]:cut[k + 1]]), range(len(cut) - 1)))
    return out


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


LUT = np.full(256, AA.index("X"), np.uint8)
LUT[np.frombuffer(AA.encode(), np.uint8)] = np.arange(len(AA))


MASK = 32  # a residue code's mask bit (codes 0..20: the residue is code & 31)
KMASK = 64  # --mask-kmers T's bit (with MASK): no k-mer over it


def mask(x, lens, t, kt=0, w=12, chunk=1 << 14, threads=4):
    """SEG-like, in place: residues under any w-window of entropy < t bits (of its residues, X left out) get the mask
    bit (32), and under one < kt bits KMASK too (--mask-kmers T). (masked, k-masked) residues. Once a sequence, in prep. Threads over chunks (numpy releases the GIL in part: 4 threads ~2.8x, more no
    faster). ponytail: ~15 s a million pieces a thread (1.7 h for full30's join at 4); in gpuhost (Rust) if prep's
    mask timer dominates."""
    from concurrent.futures import ThreadPoolExecutor
    eye = np.eye(21, dtype=np.int16)

    def one(a):
        xc, lc = np.asarray(x[a:a + chunk]), lens[a:a + chunk]
        n, L = xc.shape
        if L < w:
            return 0, 0
        cs = np.zeros((n, L + 1, 21), np.int16)
        cs[:, 1:] = np.cumsum(eye[xc & 31], 1)
        c = (cs[:, w:, :20] - cs[:, :-w, :20]).astype(np.float32)
        tot = c.sum(2)
        p = c / np.maximum(tot, 1)[..., None]
        ent = -(p * np.log2(np.where(p > 0, p, 1))).sum(2)
        ok = (tot >= w - 2) & (np.arange(L - w + 1)[None] + w <= lc[:, None])
        got = []
        for tt, bit in ((t, MASK), (kt, MASK | KMASK)):
            d = np.zeros((n, L + 1), np.int16)
            i, j = np.nonzero((ent < tt) & ok)
            np.add.at(d, (i, j), 1)
            np.add.at(d, (i, j + w), -1)
            m = np.cumsum(d[:, :L], 1) > 0
            xc[m] |= bit
            got.append(int(m.sum()))
        x[a:a + chunk] = xc
        return tuple(got)

    with ThreadPoolExecutor(threads or os.cpu_count()) as pool:
        return tuple(int(v) for v in np.sum(list(pool.map(one, range(0, len(lens), chunk))), 0))


def pack(x, masked=0):
    """(n, L) residue codes (0..20) -> (n, ceil(L / 3)) uint16, three to a word (21**3 = 9261 < 2**16): 2/3 of the
    bytes, so the full join's sequences (115 GB) take 77 GB. Padded with X. masked: that many planes of mask bits
    after them (MASK's, then KMASK's), ceil(L / 16) words each (+21% at L 100)."""
    n, L = x.shape
    y = np.full((n, 3 * -(-L // 3)), AA.index("X"), np.uint16)
    y[:, :L] = x & 31
    r = y[:, 0::3] * 441 + y[:, 1::3] * 21 + y[:, 2::3]
    if not masked:
        return r
    planes = [r]
    for p in range(int(masked)):
        b = np.zeros((n, 16 * -(-L // 16)), np.uint8)
        b[:, :L] = (x >> (5 + p)) & 1
        planes.append(np.packbits(b, axis=1, bitorder="little").view(np.uint16))
    return np.concatenate(planes, 1)


def unpack(v, L):
    """pack's inverse, where v is (on the device, or the host): (n, L) uint8, contiguous."""
    m = np if xp is np else xp.get_array_module(v)
    W = -(-L // 3)
    r = v[:, :W]
    out = m.empty((v.shape[0], 3 * W), m.uint8)
    out[:, 0::3], out[:, 1::3], out[:, 2::3] = r // 441, r // 21 % 21, r % 21
    out = out[:, :L]
    Wb = -(-L // 16)
    for p in range((v.shape[1] - W) // Wb):  # the mask bit planes
        bits = (v[:, W + p * Wb:W + (p + 1) * Wb, None].astype(m.uint32) >> m.arange(16, dtype=m.uint32)) & 1
        out |= (bits.reshape(v.shape[0], -1)[:, :L] << (5 + p)).astype(m.uint8)
    return m.ascontiguousarray(out)


def load_x(d, path=None):
    """DIR's sequences, memory-mapped (from path: a copy of DIR/x.npy elsewhere), and the function that makes rows of
    them residue codes: unpack for a packed x.npy (from --part prep), nothing for one of residue codes (from before)."""
    x = np.load(path or Path(d) / "x.npy", mmap_mode="r")
    if x.dtype == np.uint8:
        return x, lambda v: v
    L = int(np.load(Path(d) / "width.npy"))
    return x, lambda v: unpack(v, L)


def records(path, size=1 << 28):
    """Blocks of whole records (bytes) of a FASTA with each sequence on one line."""
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        rest = b""
        while b := f.read(size):
            buf = rest + b
            k = buf.rfind(b"\n>")  # the last record may be incomplete: it goes with the next block
            if k < 0:
                rest = buf
                continue
            rest = buf[k + 1:]
            yield buf[:k + 1]
        if rest.strip():
            yield rest + b"\n"


def parse(buf, names=False, L=None):
    """One block -> (names or None, x (n, L) residue codes or None without L, lens)."""
    raw = np.frombuffer(buf, np.uint8)
    nl = np.flatnonzero(raw == 10)
    st = np.concatenate([[0], nl[:-1] + 1])
    keep = nl > st  # no empty lines
    st, nl = st[keep], nl[keep]
    assert len(st) % 2 == 0 and (raw[st[0::2]] == ord(">")).all(), "not one sequence line per header"
    ss, lens = st[1::2], (nl[1::2] - st[1::2]).astype(np.int32)
    nm = [raw[a + 1:b].tobytes().decode() for a, b in zip(st[0::2], nl[0::2])] if names else None
    if L is None:
        return nm, None, lens
    x, col, c = np.empty((len(lens), L), np.uint8), np.arange(L), 1 << 20
    for a in range(0, len(lens), c):
        idx = np.minimum(ss[a:a + c, None] + col, len(raw) - 1)
        x[a:a + c] = np.where(col < lens[a:a + c, None], LUT[raw[idx]], AA.index("X"))
    return nm, x, lens


def read(path, names=True, out=None, block=1 << 28):
    """FASTA with each sequence on one line -> (names or None, x: (n, L) residue codes, lens), on the host, in two
    passes over the file by blocks: the lengths, then the residues. With out, x is a memory-mapped .npy there."""
    nm, ls = [], []
    for b in records(path, block):
        a, _, ln = parse(b, names)
        nm += a or []
        ls.append(ln)
    lens = np.concatenate(ls)
    n, L = len(lens), int(lens.max())
    x = np.lib.format.open_memmap(out, "w+", np.uint8, (n, L)) if out else np.empty((n, L), np.uint8)
    a = 0
    for b in records(path, block):
        xb = parse(b, False, L)[1]
        x[a:a + len(xb)] = xb
        a += len(xb)
    return (nm if names else None), x, lens


def read_db(db, out=None, rust=None):
    """An MMseqs2 sequence DB -> (keys, x, lens) in its index's order, as read() of its FASTA: by gpuhost straight from
    the DB's files (in parallel), or without it through mmseqs convert2fasta."""
    from numpy.lib.format import open_memmap
    h = lib() if rust is None or rust else None
    if not h:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory(dir=Path(out).parent if out else None) as t:
            subprocess.run(["mmseqs", "convert2fasta", db, f"{t}/in.faa", "-v", "1"], check=True)
            _, x, lens = read(f"{t}/in.faa", names=False, out=out)
        return ids_of(argparse.Namespace(keys=f"{db}.index"), None, len(lens)), x, lens
    keys, offs, ln = db_index(db, h)
    n, w = len(keys), max(int(ln.max()) - 2, 1) if len(keys) else 1  # an entry: the residues, a newline and a 0
    x = open_memmap(out, "w+", np.uint8, (n, w)) if out else np.empty((n, w), np.uint8)
    lens = np.empty(n, np.int32)
    db_fill(db, h, offs, ln, x, lens)
    return keys, x, lens


def db_index(db, h):
    """An MMseqs2 DB's index (by gpuhost): keys, data offsets, entry lengths."""
    idx = f"{db}.index".encode()
    n = h.index_count(idx)
    keys, offs, ln = np.empty(n, np.int64), np.empty(n, np.uint64), np.empty(n, np.uint64)
    assert n >= 0 and h.index_read(idx, _p(keys), _p(offs), _p(ln), ctypes.c_size_t(n)) == 0, f"{db}.index: unreadable"
    return keys, offs, ln


def db_fill(db, h, offs, ln, x, lens):
    """The entries at offs (of lengths ln) of db into rows of x (contiguous; residue codes) and lens, by gpuhost."""
    files = [db] if Path(db).exists() else sorted(map(str, Path(db).parent.glob(Path(db).name + ".[0-9]*")),
                                                  key=lambda f: int(f.rsplit(".", 1)[1]))
    comp = int.from_bytes(Path(f"{db}.dbtype").read_bytes()[:4], "little") >> 31  # MMseqs2's compressed bit
    r = h.fill((ctypes.c_char_p * len(files))(*[f.encode() for f in files]), ctypes.c_size_t(len(files)), ctypes.c_int(comp),
               _p(offs), _p(ln), ctypes.c_size_t(len(offs)), ctypes.c_size_t(x.shape[1]), _p(LUT),
               ctypes.c_uint8(AA.index("X")), _p(x), _p(lens))
    assert r == 0, f"{db}: entry {r - 1} can't be read, or is longer than {x.shape[1]}"


def read_dbs(manifest, out=None):
    """A .dbs.tsv (lines DB<TAB>KEYS.npy[<TAB>OFFSET]) -> (keys, x, lens) as read_db of the DBs' concatenation, each
    DB's entries whose keys are in its KEYS.npy only (e.g. a shard's 30% representatives from its cons0), in index
    order, OFFSET added to their keys (a shard's own keys to global ones: MMseqs2's are 32-bit): no createsubdb or
    concatdbs copies. gpuhost only."""
    from numpy.lib.format import open_memmap
    h = lib()
    if not h:
        raise SystemExit("gpuclust: a .dbs.tsv input needs gpuhost (gpuhost/, as in the image)")
    parts = []
    for ln_ in Path(manifest).read_text().splitlines():
        db, sub, *off = ln_.split("\t")
        keys, offs, ln = db_index(db, h)
        want = np.unique(np.load(sub).astype(np.int64))
        keep = seen([want], keys)
        if keep.sum() != len(want):
            raise SystemExit(f"{db}: {len(want) - keep.sum():,} of {sub}'s keys are not in it")
        parts.append((db, keys[keep] + int(off[0] if off else 0), offs[keep], ln[keep]))
    n = sum(len(p[1]) for p in parts)
    w = max([max(int(p[3].max()) - 2, 1) for p in parts if len(p[1])] or [1])
    x = open_memmap(out, "w+", np.uint8, (n, w)) if out else np.empty((n, w), np.uint8)
    lens, a = np.empty(n, np.int32), 0
    for db, _, offs, ln in parts:
        db_fill(db, h, offs, ln, x[a:a + len(offs)], lens[a:a + len(offs)])
        a += len(offs)
    return np.concatenate([p[1] for p in parts]), x, lens


def hashes(xc, lc, alph, k, seed, mk=None):
    """The k-mer hashes of a chunk (on the device): (rows, positions) uint64, MAXH past the end (and with mk, over a
    residue with KMASK if mk > 0, else MASK)."""
    r = dev(REDUCE[alph])[xc & 31]
    n, L = xc.shape
    w = max(L - k + 1, 1)
    code = xp.zeros((n, w), xp.int64)
    for j in range(k):
        code = code * len(ALPH[alph]) + r[:, j:j + w]
    h = (code.astype(xp.uint64) ^ xp.uint64(seed * 0x9E3779B97F4A7C15 & (2**64 - 1))) * xp.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> xp.uint64(31)
    h[xp.arange(w)[None, :] > (lc[:, None] - k)] = MAXH
    if mk is not None:
        hit = (xc & KMASK) > 0 if mk > 0 else xc >= MASK
        nm = xp.concatenate([xp.zeros((n, 1), xp.int32), xp.cumsum(hit, 1, dtype=xp.int32)], 1)
        h[(nm[:, k:k + w] - nm[:, :w]) > 0] = MAXH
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
    """On each diagonal: the best ungapped local segment's (length, identities), the whole overlap's, the segment's
    score, then the segment's and the overlap's (columns, identities) where neither residue is masked."""
    s62 = dev(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int16))
    L = x.shape[1]
    out = [xp.empty(len(mem), xp.int32) for _ in range(9)]
    i = xp.arange(L)[None, :]
    for a in range(0, len(mem), chunk):
        (xm, lm), (xc, lc), d = gather(x, lens, mem[a:a + chunk]), gather(x, lens, cen[a:a + chunk]), diag[a:a + chunk, None]
        n = len(d)
        j = i + d
        ok = (i < lm[:, None]) & (j >= 0) & (j < lc[:, None])
        xc = xp.take_along_axis(xc, xp.clip(j, 0, L - 1), 1)
        um = (xm < MASK) & (xc < MASK)  # neither masked
        xm, xc = xm & 31, xc & 31
        s = xp.ascontiguousarray(xp.where(ok, s62[xm, xc], -100).astype(xp.int32).T)  # column t contiguous: s[t]
        z = xp.zeros((n, 1), xp.int32)
        same = ok & (xm == xc) & (xm < 20)  # X (unknown) never identical
        idn = xp.concatenate([z, xp.cumsum(same, 1, dtype=xp.int32)], 1)
        uid = xp.concatenate([z, xp.cumsum(same & um, 1, dtype=xp.int32)], 1)
        ucl = xp.concatenate([z, xp.cumsum(ok & um, 1, dtype=xp.int32)], 1)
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
        r = xp.arange(n)
        out[5][a:a + n], out[6][a:a + n] = ucl[r, be] - ucl[r, bs], uid[r, be] - uid[r, bs]
        out[7][a:a + n], out[8][a:a + n] = ucl[:, -1], uid[:, -1]
    return out


def banded(x, lens, mem, cen, diag, w, go=11, ge=1, chunk=1 << 16 if xp is np else 1 << 20):
    """Local alignment with affine gaps (BLAST's 11 + 1 per residue) in a band of +-w around each diagonal, all pairs
    in step. Returns the best cell's (member span, centre span, identities, columns, and the identities and columns
    where neither residue is masked: a gap column counts there).
    ponytail: some 40 small kernels per cell column on a GPU; one fused kernel (cupy.RawKernel) if launches dominate."""
    s62 = dev(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int32))
    L, B, NEG = x.shape[1], 2 * w + 1, -(1 << 20)
    out = [xp.empty(len(mem), xp.int32) for _ in range(6)]
    band = xp.arange(-w, w + 1)[None, :]
    for a in range(0, len(mem), chunk):
        (xm, lm), (xc, lc), d = gather(x, lens, mem[a:a + chunk]), gather(x, lens, cen[a:a + chunk]), diag[a:a + chunk, None]
        n = len(d)
        lm, lc = lm[:, None], lc[:, None]
        rows = xp.arange(n)[:, None]
        Hp, Fp = xp.zeros((n, B), xp.int32), xp.full((n, B), NEG, xp.int32)
        Tp, TFp = xp.zeros((6, n, B), xp.int32), xp.zeros((6, n, B), xp.int32)  # start i, j; identities, columns; unmasked
        best, bt = xp.zeros(n, xp.int32), xp.zeros((6, n), xp.int32)
        bi, bj = xp.zeros(n, xp.int32), xp.zeros(n, xp.int32)
        for i in range(L):
            j = i + d + band
            ok = (i < lm) & (j >= 0) & (j < lc)
            xcj = xc[rows, xp.clip(j, 0, L - 1)]
            # from above (row i-1, band b+1): a gap in the centre
            Hu = xp.concatenate([Hp[:, 1:], xp.full((n, 1), NEG, xp.int32)], 1)
            Fu = xp.concatenate([Fp[:, 1:], xp.full((n, 1), NEG, xp.int32)], 1)
            Tu = xp.concatenate([Tp[:, :, 1:], xp.zeros((6, n, 1), xp.int32)], 2)
            TFu = xp.concatenate([TFp[:, :, 1:], xp.zeros((6, n, 1), xp.int32)], 2)
            op = Hu - go - ge >= Fu - ge
            F = xp.where(ok, xp.maximum(Hu - go - ge, Fu - ge), NEG)
            TF = xp.where(op[None], Tu, TFu)
            TF[3] += 1
            TF[5] += 1
            # diagonal (row i-1, same band), or a fresh start here
            fresh = Hp <= 0
            pm = xm[:, i][:, None]
            um = ((pm < MASK) & (xcj < MASK)).astype(xp.int32)
            pr, cr = pm & 31, xcj & 31
            same = ((pr == cr) & (pr < 20)).astype(xp.int32)  # X (unknown) never identical
            D = xp.where(fresh, 0, Hp) + s62[pr, cr]
            TD = xp.stack([xp.where(fresh, i, Tp[0]), xp.where(fresh, j, Tp[1]),
                           xp.where(fresh, 0, Tp[2]) + same, xp.where(fresh, 0, Tp[3]) + 1,
                           xp.where(fresh, 0, Tp[4]) + same * um, xp.where(fresh, 0, Tp[5]) + um])
            H, T = xp.zeros((n, B), xp.int32), xp.zeros((6, n, B), xp.int32)
            e, te = xp.full(n, NEG, xp.int32), xp.zeros((6, n), xp.int32)
            for b in range(B):  # along the row: a gap in the member
                if b:
                    oe = H[:, b - 1] - go - ge >= e - ge
                    e = xp.maximum(H[:, b - 1] - go - ge, e - ge)
                    te = xp.where(oe[None], T[:, :, b - 1], te)
                    te[3] += 1
                    te[5] += 1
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
        out[4][a:a + n], out[5][a:a + n] = bt[4], bt[5]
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
    f = np.concatenate([np.ones(1, bool), u[1:] != u[:-1]])[:len(u)]  # no edges: no pair (every node its own)
    centre = np.arange(n)
    centre[u[f]] = np.where(state[u[f]] != 1, v[f], u[f])
    return centre


def seen(chunks, keys, rust=None):
    """Which keys are in any of the sorted chunks (each 64-bit, keys of the same dtype)."""
    chunks = [c for c in chunks if len(c)]
    if (lib() if rust is None else rust) and len(keys):
        hit, k = np.zeros(len(keys), np.uint8), np.ascontiguousarray(keys)
        for c in chunks:
            lib().seen(_p(c), ctypes.c_size_t(len(c)), _p(k), ctypes.c_size_t(len(k)), _p(hit))
        return hit.view(bool)

    def one(c):
        i = np.minimum(np.searchsorted(c, keys), len(c) - 1)
        return c[i] == keys
    hit = np.zeros(len(keys), bool)
    for h in POOL.map(one, chunks):
        hit |= h
    return hit


def add(chunks, keys):
    """Add keys to the sorted, unique chunks; merging while the newest is the larger keeps about log2(additions)."""
    chunks.append(uniq(keys))
    while len(chunks) > 1 and len(chunks[-1]) >= len(chunks[-2]):
        b = chunks.pop()
        chunks[-1] = union(chunks[-1], b)


# score() and banded() as one thread per edge: CUDA (NVRTC) on the GPU, and the same source through cc for the
# self-test on a CPU. The whole-array versions above are the oracle, and their outputs match exactly.
KSRC = r"""
#ifdef __CUDACC_RTC__
#define DEV __device__
#define KERNEL extern "C" __global__
#define EACH(n) int k = blockIdx.x * blockDim.x + threadIdx.x; if (k < n)
#define SUBST __shared__ int S[441]; for (int i = threadIdx.x; i < 441; i += blockDim.x) S[i] = s62[i]; __syncthreads();
#else
#define DEV static
#define KERNEL
#define EACH(n) for (int k = 0; k < n; k++)
#define SUBST const int *S = s62;
#endif
#define NEG (-(1 << 20))
#define MAXB 33
#define NT 6  /* traceback: start i, start j, identities, columns, and both where neither residue is masked */
#define ARGS const unsigned char *xm, const int *im, const unsigned char *xc, const int *ic, const int *lm, \
    const int *lc, const int *dg, const int *s62, int L, int n, int w, int *out
typedef unsigned long long u64;

DEV int mx(int a, int b) { return a > b ? a : b; }
DEV int mn(int a, int b) { return a < b ? a : b; }
/* residue i of row b, read 8 at a time: the aligned word is kept while i walks through it (a thread's sequences
   are scattered rows, so byte loads cost a memory request each) */
DEV int at(const unsigned char *b, int i, u64 *addr, u64 *word) {
    u64 u = (u64)(b + i), a = u >> 3;
    if (a != *addr) { *addr = a; *word = *(const u64 *)(a << 3); }
    return (int)((*word >> ((u & 7) * 8)) & 255);
}

KERNEL void ungapped(ARGS) {  /* Kadane on the diagonal: out = segment length, its identities, overlap, its
                                 identities, segment score. Over the overlap only: outside it every column
                                 scored -100, so a segment starts at the overlap's first column */
    SUBST
    EACH(n) {
        const unsigned char *p = xm + (long long)im[k] * L, *q = xc + (long long)ic[k] * L;
        int d = dg[k], t0 = mx(0, -d), t1 = mn(lm[k], lc[k] - d), cur = 0, st = t0, idst = 0, best = 0, bs = 0, be = 0;
        int sid = 0, idn = 0, uid = 0, ucl = 0, ust = 0, ucst = 0, suid = 0, sucl = 0;
        u64 pa = ~0ULL, pw = 0, qa = ~0ULL, qw = 0;
        for (int t = t0; t < t1; t++) {
            int a = at(p, t, &pa, &pw), c = at(q, t + d, &qa, &qw), um = a < 32 && c < 32;  /* neither masked */
            a &= 31; c &= 31;
            int same = a == c && a < 20;  /* X (unknown) never identical */
            idn += same; uid += same && um; ucl += um;
            cur += S[a * 21 + c];
            if (cur <= 0) { cur = 0; st = t + 1; idst = idn; ust = uid; ucst = ucl; }
            if (cur > best) { best = cur; bs = st; be = t + 1; sid = idn - idst; suid = uid - ust; sucl = ucl - ucst; }
        }
        out[k] = be - bs; out[n + k] = sid; out[2 * n + k] = mx(t1 - t0, 0); out[3 * n + k] = idn;
        out[4 * n + k] = best; out[5 * n + k] = sucl; out[6 * n + k] = suid; out[7 * n + k] = ucl;
        out[8 * n + k] = uid;
    }
}

KERNEL void banded(ARGS) {  /* local, affine gaps 11 + 1, band +-w: out = member span, centre span, identities,
                               columns of the best cell's path. Rows only where the band has a valid cell (before:
                               all H = 0; after: none). The previous and this row in two buffers, swapped a row.
                               ponytail: the band's rows in local memory (3.7 KB a thread at MAXB), shared memory per
                               block if that shows */
    SUBST
    EACH(n) {
        const unsigned char *p = xm + (long long)im[k] * L, *q = xc + (long long)ic[k] * L;
        int d = dg[k], B = 2 * w + 1, go = 11, ge = 1, best = 0, bt[NT] = {0, 0, 0, 0, 0, 0}, bi = 0, bj = 0, cb = 0;
        int Hb[2][MAXB], Fb[2][MAXB], Tb[2][NT][MAXB], TFb[2][NT][MAXB];
        u64 qa = ~0ULL, qw = 0;
        for (int b = 0; b < B; b++) {
            Hb[0][b] = 0; Fb[0][b] = NEG;
            for (int r = 0; r < NT; r++) Tb[0][r][b] = TFb[0][r][b] = 0;
        }
        int i1 = mn(lm[k], lc[k] - d + w);
        for (int i = mx(0, -d - w); i < i1; i++, cb ^= 1) {
            int *Hp = Hb[cb], *Fp = Fb[cb], *H = Hb[cb ^ 1], *F = Fb[cb ^ 1];
            int (*Tp)[MAXB] = Tb[cb], (*TFp)[MAXB] = TFb[cb], (*T)[MAXB] = Tb[cb ^ 1], (*TF)[MAXB] = TFb[cb ^ 1];
            int e = NEG, te[NT] = {0, 0, 0, 0, 0, 0}, rmax = -1, bb = 0, pr = p[i], pi = pr & 31;
            for (int b = 0; b < B; b++) {
                int j = i + d + b - w, ok = j >= 0 && j < lc[k], cr = ok ? at(q, j, &qa, &qw) : 0, up = b + 1 < B;
                int c = cr & 31, um = pr < 32 && cr < 32, same = pi == c && pi < 20;  /* X never identical */
                int hu = up ? Hp[b + 1] : NEG, fu = up ? Fp[b + 1] : NEG, op = hu - go - ge >= fu - ge;
                F[b] = ok ? mx(hu - go - ge, fu - ge) : NEG;  /* from above: a gap in the centre */
                for (int r = 0; r < NT; r++) TF[r][b] = up ? (op ? Tp[r][b + 1] : TFp[r][b + 1]) : 0;
                TF[3][b] += 1; TF[5][b] += 1;
                int fresh = Hp[b] <= 0, D = (fresh ? 0 : Hp[b]) + S[pi * 21 + c];  /* diagonal, or start here */
                int td[NT] = {fresh ? i : Tp[0][b], fresh ? j : Tp[1][b], (fresh ? 0 : Tp[2][b]) + same,
                              (fresh ? 0 : Tp[3][b]) + 1, (fresh ? 0 : Tp[4][b]) + (same && um),
                              (fresh ? 0 : Tp[5][b]) + um};
                if (b) {  /* along the row: a gap in the member */
                    int g = H[b - 1] - go - ge, oe = g >= e - ge;
                    e = mx(g, e - ge);
                    if (oe) for (int r = 0; r < NT; r++) te[r] = T[r][b - 1];
                    te[3] += 1; te[5] += 1;
                    if (!ok) e = NEG;
                }
                int h = mx(mx(D, F[b]), e);
                for (int r = 0; r < NT; r++) T[r][b] = h == D ? td[r] : h == F[b] ? TF[r][b] : te[r];
                H[b] = h = ok ? mx(h, 0) : 0;
                if (h > rmax) { rmax = h; bb = b; }
            }
            if (rmax > best) {
                best = rmax; bi = i; bj = i + d + bb - w;
                for (int r = 0; r < NT; r++) bt[r] = T[r][bb];
            }
        }
        out[k] = bi - bt[0] + 1; out[n + k] = bj - bt[1] + 1; out[2 * n + k] = bt[2]; out[3 * n + k] = bt[3];
        out[4 * n + k] = bt[4]; out[5 * n + k] = bt[5];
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


C0 = 0.0585  # chance identity of two pieces of BLOSUM62's background composition (sum of its frequencies squared)


def need(xs, mem, cen, o, chunk=1 << 20):
    """The identity each pair needs: --id, or with --comp, --id's excess over chance at C0 as the same share of what
    chance leaves (1 - c), over the pair's own chance identity c, from the two pieces' compositions (X left out). Two
    unrelated charged pieces (36% Asp+Glu+Lys, c ~0.15) then need 0.37, not 0.30: identity alone took them (full30's
    composition clusters)."""
    if not o.comp:
        return o.id
    u, inv = xp.unique(xp.concatenate([mem, cen]), return_inverse=True)
    comp = xp.empty((len(u), 20), xp.float32)
    for a in range(0, len(u), chunk):
        r = (xs[u[a:a + chunk]] & 31).astype(xp.int64)
        b = len(r)
        cnt = xp.bincount((r + 21 * xp.arange(b)[:, None]).ravel(), minlength=21 * b).reshape(b, 21)[:, :20]
        comp[a:a + b] = cnt / xp.maximum(cnt.sum(1, keepdims=True), 1)
    im, ic = inv.ravel()[:len(mem)], inv.ravel()[len(mem):]
    c = xp.empty(len(mem), xp.float32)
    for a in range(0, len(mem), chunk):
        c[a:a + chunk] = (comp[im[a:a + chunk]] * comp[ic[a:a + chunk]]).sum(1)
    return xp.maximum(o.id, c + (o.id - C0) / (1 - C0) * (1 - c))


def fscore(x, lens, mem, cen, diag, w=0, chunk=1 << 22):
    """score() (w = 0) or banded(x, ..., w) as one kernel a chunk; the same outputs."""
    assert 2 * w + 1 <= 33, "band: at most +-16 (MAXB)"
    s62 = dev(np.array([[int(v) for v in r.split()] for r in B62.splitlines()], np.int32).ravel())
    L, n, k = x.shape[1], len(mem), 6 if w else 9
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


STAGE = False  # stage the sequences a range at a time even when they fit on the device (the self-test's check)
ONDEV = False  # the sequences "on the device" (packed: gathered from there a range at a time) on the host too (the same)


def run(x, lens, o, tasks=1):
    """All rounds in one process. rounds > 1: cluster the centres again with new hash seeds, and compose. tasks > 1
    splits the hash ranges as --part edges does across jobs (the same clusters)."""
    t, centre = defaultdict(float), None
    for r in range(o.rounds):
        sub = None if r == 0 else uniq(centre)
        acc = [a for k in range(tasks) for a in pairs(x, lens, sub, o, r * o.passes, t, k, tasks)]
        c = cover1(lens if sub is None else lens[sub], acc, t)
        centre = c if sub is None else sub[c][np.searchsorted(sub, centre)]
    return centre, t


def buckets(src, dl, cut, n, R, g0, g1, o, seed, chunk):
    """The selected k-mer rows of hash ranges g0..g1-1, on the host: {range: [(piece, position, hash) per pass]}.
    One hashing pass over the pieces serves the whole group of ranges."""
    B = {r: [([], [], []) for _ in range(o.passes)] for r in range(g0, g1)}
    for p in range(o.passes):
        for a in range(0, n, chunk):
            xc, lc = src(a, a + chunk), dl[a:a + chunk]
            h = hashes(xc, lc, o.alph, o.k, seed + p, o.mask_kmers)
            sel = (h <= dev(cut[p][a:a + chunk])[:, None]) & (h != MAXH)
            if R > 1:  # the range of a k-mer is by the first pass's hash, so a k-mer is in one range in every pass.
                # By its low 32 bits: pass 0 keeps each piece's lowest hashes, so the top bits put most rows in the
                # low ranges (89% in the lower half; task 0 got 1.6x the edges of task 1 in the trial's join)
                h0 = h if p == 0 else hashes(xc, lc, o.alph, o.k, seed, o.mask_kmers)
                rg = (((h0 & xp.uint64(0xFFFFFFFF)) * xp.uint64(R)) >> xp.uint64(32)).astype(xp.int32)
                sel &= (rg >= g0) & (rg < g1)
            i, j = xp.nonzero(sel)
            hh = h[i, j]
            rr = rg[i, j] if R > 1 else xp.full(len(i), g0, xp.int32)
            s = xp.argsort(rr, kind="stable")  # by range, the order within a range kept
            P, Q, H = host((i[s] + a).astype(xp.int32)), host(j[s].astype(xp.int16)), host(hh[s])
            ends = np.cumsum(host(xp.bincount(rr - g0, minlength=g1 - g0)))
            for r, b, e in zip(range(g0, g1), np.concatenate([[0], ends[:-1]]), ends):
                for lst, v in zip(B[r][p], (P, Q, H)):
                    lst.append(v[b:e])
    return B


def mix(k):
    """A 64-bit hash (splitmix64's finaliser), on the host."""
    k = (k ^ (k >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    k = (k ^ (k >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return k ^ (k >> np.uint64(31))


def on_device(n, L, free, range_rows):
    """Do n sequences of L bytes each (100 residues: 100, or 68 packed) fit on a device with free bytes, beside a hash range's working set (its k-mers,
    edges, their sorts and the scoring outputs)? The third 1/64 trial's ranges took 37-47 GB at --range-rows 5e7 (CuPy's
    pool): ~1 KB a range row, at least 16 GB."""
    return n * L < free - max(16 << 30, int(range_rows) * 1024)


def int32_ok(n):
    """Piece indices are int32 (buckets' P, the low 31 bits of edges' sort key): a round holds at most 2**31 - 1."""
    if n >= 2**31:
        raise SystemExit(f"{n:,} pieces: over gpuclust's int32 piece indices (2,147,483,647); they need int64")


def cuts(src, dl, n, o, seed, chunk=1 << 18, out=None):
    """Each piece's m-th lowest hash in each pass (passes x n): its k-mers in the pass are those at or under it. The
    same for every task: --part cuts writes it once, for the tasks to share (n x passes x 8 B each otherwise)."""
    cut = np.empty((o.passes, n), np.uint64) if out is None else out
    for p in range(o.passes):
        for a in range(0, n, chunk):
            h = xp.sort(hashes(src(a, a + chunk), dl[a:a + chunk], o.alph, o.k, seed + p, o.mask_kmers), 1)
            cut[p, a:a + chunk] = host(h[:, min(o.m, h.shape[1]) - 1])
    return cut


def pairs(x, lens, sub, o, seed, t, task=0, tasks=1, chunk=1 << 18, cut=None, unp=lambda v: v):
    """The accepted pairs (min * n + max of the round's indices, int64) of this task's share of the hash ranges, as
    sorted host chunks. sub: the round's pieces (rows of x), None for all. x (and cut, from cuts) may be memory-mapped;
    unp makes its rows residue codes (load_x: x may be packed).
    The k-mers are hashed once for each group of ranges whose rows fit in --host-gb, kept on the host by range; each
    range then goes to the device for its edges and scoring."""
    ln = lens if sub is None else lens[sub]
    n = len(ln)
    int32_ok(n)
    rows = (lambda a, b: x[a:b]) if sub is None else (lambda a, b: take(x, sub[a:b]))
    R = max(tasks, int(-(-n * o.m * o.passes // o.range_rows)))  # hash ranges, at least one a task
    t["ranges"] = max(t["ranges"], R)
    dl = dev(ln)
    # the round's sequences on the device if they fit beside a range's working set; otherwise each range's pieces are
    # staged to the device (one gather a piece a range). numpy: all on the host. X: residue codes, indexed by the
    # edges; Xd: packed, on the device, a range's pieces gathered (and unpacked) from it as from the host when staged.
    X = Xd = None
    if xp is np and not STAGE and not ONDEV:  # STAGE, ONDEV: those paths on the host too, for the self-test
        X = unp(rows(0, n))
    elif ONDEV or (not STAGE and on_device(n, x.shape[1] * x.itemsize, xp.cuda.Device().mem_info[0], o.range_rows)):
        D = xp.empty((n, x.shape[1]), x.dtype)
        for a in range(0, n, 1 << 22):  # in pieces: no host copy of them all
            D[a:a + (1 << 22)] = dev(rows(a, a + (1 << 22)))
        X, Xd = (D, None) if x.dtype == np.uint8 else (None, D)
    t["sequences on device"] = max(t["sequences on device"], int((X is not None or Xd is not None) and xp is not np))
    src = (lambda a, b: X[a:b]) if X is not None else (lambda a, b: unp(Xd[a:b] if Xd is not None else dev(rows(a, b))))
    t0 = now()
    if cut is None:
        cut = cuts(src, dl, n, o, seed, chunk)
    t["kmers+edges"] += now() - t0
    lo, hi = task * R // tasks, (task + 1) * R // tasks
    G = max(1, int(o.host_gb * 2**30 / (14 * o.range_rows)))  # ranges a group: 14 B a k-mer row on the host
    acc, tried = [], []  # pairs accepted; edges banded
    for g0 in range(lo, hi, G):
        t0 = now()
        B = buckets(src, dl, cut, n, R, g0, min(hi, g0 + G), o, seed, chunk)
        t["kmers+edges"] += now() - t0
        for r in range(g0, min(hi, g0 + G)):
            t0 = now()
            E = []
            for P, Q, H in B.pop(r):
                P = dev(np.concatenate(P))
                E.append(edges(P, dev(np.concatenate(Q)).astype(xp.int32), dev(np.concatenate(H)), dl[P], o.adj))
            # ponytail: an edge found through different k-mers in two ranges is scored ungapped in both (the banded
            # step skips the pairs accepted already); a global dedup of scored edges if the repeats cost too much
            mem, cen, dg = dedup(*(xp.concatenate([e[i] for e in E]) for i in range(3)))
            del E
            t["kmers+edges"] += now() - t0
            t0 = now()
            t["edges"] += len(mem)
            if X is not None:
                xs, ls, mi, ci = X, dl, mem, cen
            else:  # this range's pieces to the device, the edges renumbered into them
                inv = xp.unique(xp.concatenate([mem, cen]))
                ix = host(inv)
                xs, ls = unp(Xd[inv] if Xd is not None else dev(take(x, ix if sub is None else sub[ix]))), dl[inv]
                mi, ci = xp.searchsorted(inv, mem).astype(xp.int32), xp.searchsorted(inv, cen).astype(xp.int32)
            ok = xp.zeros(len(mem), bool)
            t1 = now()
            sl, si, ol, oi, sc, su, sui, ou, oui = (score if xp is np else fscore)(xs, ls, mi, ci, dg)  # one kernel
            t["kernels"] += now() - t1  # of score
            lm, lc = dl[mem], dl[cen]
            r = xp.zeros(len(mem), xp.float32)  # the best identity of an option that covers enough (--comp's check)
            for nn, ii, uc, ui in ((sl, si, su, sui), (ol, oi, ou, oui)):  # the best segment, or the whole overlap
                cv = (nn >= o.cov * lm) & (nn >= o.cov * lc) & (nn > 0)
                f = xp.minimum(ii / xp.maximum(nn, 1), xp.where(uc > 0, ui / xp.maximum(uc, 1), 0))  # unmasked caps it
                ok |= cv & (ii >= o.id * nn) & (ui >= o.id * uc) & (uc > 0)
                r = xp.where(cv, xp.maximum(r, f), r)
            key = xp.minimum(mem, cen).astype(xp.int64) * n + xp.maximum(mem, cen)  # exact to n = 3e9
            if o.band:  # the rest with an ungapped segment of score >= gmin: banded gapped alignment
                g = xp.flatnonzero(~ok & (sc >= o.gmin))
                t1 = now()
                t["score"] += t1 - t0
                # but not the pairs accepted already (in an earlier range, or here on another diagonal), nor the
                # edges banded already in an earlier range (the same edge through another k-mer): the result is
                # unchanged. The edge's key is a 64-bit hash of (pair, diagonal). ponytail: ~10^10 keys collide a
                # few hundred times (a few edges skipped, no pair wrongly accepted)
                gk, gd = host(key[g]).astype(np.uint64), host(dg[g]).astype(np.int64)
                ek = mix(gk ^ mix((gd + 99).astype(np.uint64)))
                new = ~seen(acc + [host(xp.unique(key[ok]))], host(key[g])) & ~seen(tried, ek)
                add(tried, ek[new])
                t["gapped skipped"] += int((~new).sum())
                g = g[dev(new)]
                t0 = now()
                t["keys"] += t0 - t1
                t1 = now()
                ms, cs, idn, col, uid, ucl = (banded if xp is np else fscore)(xs, ls, mi[g], ci[g], dg[g], o.band)
                t["kernels"] += now() - t1
                ok[g] = (ms >= o.cov * lm[g]) & (cs >= o.cov * lc[g]) & (idn >= o.id * col) & (uid >= o.id * ucl) & (ucl > 0)
                r[g] = xp.where(ok[g], xp.minimum(idn / xp.maximum(col, 1), uid / xp.maximum(ucl, 1)), r[g])
                t["gapped pairs"] += len(g)
            if o.comp:  # only the pairs that pass --id: the identity they need can only be higher (and the banded
                # step is as without --comp: a pair passing --id ungapped isn't aligned again for its higher need)
                t2 = now()
                a_ = xp.flatnonzero(ok)
                ok[a_] = r[a_] >= need(xs, mi[a_], ci[a_], o) - 1e-6
                t["comp"] += now() - t2
            ku = host(xp.unique(key[ok]))  # on the device: the host's single-threaded sort was likely round 0's cost
            t1 = now()
            t["score"] += t1 - t0
            add(acc, ku)
            t["keys"] += now() - t1  # host: the skip lists, their merges and lookups
    return acc


def cover1(ln, acc, t):
    """The greedy cover of the round's accepted pairs: each piece's centre (round indices)."""
    t0 = now()
    n = len(ln)
    pair = uniq(np.concatenate(acc)) if len(acc) else np.zeros(0, np.int64)
    u, v = pair // n, pair % n
    t["kept"] += len(pair)
    deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
    rank = np.empty(n, np.int64)
    rank[np.lexsort([-ln, -deg])] = np.arange(n)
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
    ap.add_argument("--mask", type=float, default=0,
                    help="prep: residues in 12-windows of entropy below this (bits; SEG's 2.2) are masked: a pair's "
                         "identity is the lower of all columns' and unmasked columns' (0: none)")
    ap.add_argument("--mask-kmers", type=float, nargs="?", const=0, default=None,
                    help="no k-mers over masked residues; with T, only over residues in 12-windows below T bits "
                         "(stricter than --mask's)")
    ap.add_argument("--comp", action="store_true",
                    help="the identity a pair needs rises with its chance identity, from the pieces' compositions")
    ap.add_argument("--range-rows", type=float, default=5e7,
                    help="k-mers on the device at once: the hash ranges are pieces x m x passes / this (2e7 on 16 GB)")
    ap.add_argument("--keys", help="write the keys of this MMseqs2 .index (the DB the FASTA came from) for names")
    ap.add_argument("--host-gb", type=float, default=150, help="host RAM for the k-mer rows of a group of ranges")
    ap.add_argument("--part", choices=["prep", "cuts", "edges", "cover"], help="one part of a run split across jobs (below)")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=1)
    ap.add_argument("--x", help="cuts, edges: DIR/x.npy from elsewhere (a copy on node-local disk)")
    ap.add_argument("--reps", help="cover: also write the representatives' ids (sorted int64 .npy) here")
    return ap


def selftest():
    lut = {a: i for i, a in enumerate(AA)}

    def enc(seqs):
        lens = np.array([len(q) for q in seqs], np.int32)
        x = np.full((len(seqs), lens.max()), AA.index("X"), np.uint8)
        for r, q in enumerate(seqs):
            x[r, :len(q)] = [lut[a] for a in q]
        return x, lens

    # --comp: background pieces need about --id, charged ones more; X and padding left out of the compositions
    rng = np.random.default_rng(5)
    bgf = np.array([.074, .052, .045, .054, .025, .034, .054, .074, .026, .068, .099, .058, .025, .047, .039, .057, .051,
                    .013, .032, .073])
    bg = ["".join(rng.choice(list(AA[:20]), 100, p=bgf / bgf.sum())) for _ in range(2)]
    ch = ["".join(rng.choice(list("EKDNAE"), 100)) for _ in range(2)] + ["EKDNAEXXXX"]
    xc_, _ = enc(bg + ch)
    oc = parser().parse_args(["--id", "0.3", "--comp"])
    nd = need(dev(xc_), xp.array([0, 2, 2]), xp.array([1, 3, 4]), oc)
    assert abs(float(nd[0]) - 0.3) < 0.03 and float(nd[1]) > 0.4 and abs(float(nd[1]) - float(nd[2])) < 0.03, nd
    assert need(None, None, None, parser().parse_args(["--id", "0.3"])) == 0.3
    assert cover(3, np.zeros(0, np.int64), np.zeros(0, np.int64), np.arange(3)).tolist() == [0, 1, 2]  # no edges
    o = parser().parse_args(["--id", "0.5", "-k", "5", "-m", "10"])
    s = ["MKVLAAGIVGLPNVGKSTLFNALTGA", "MKVLAAGIVGLPNVGKSTLFNALTGA", "WWWWCCCCHHHHPPPPYYYYMMMMWW", "KVLAAGIVGLPNVGKSTLFNALTGA"]
    c = run(*enc(s), o)[0].tolist()
    assert c[0] == c[1] == c[3] and c[2] == 2, c
    a, b = "MKVLAAGIVGLPNVGKSTLFNALTGAEELLKRWHE", "MKVLAAGIVGLPNVGKGGSTLFNALTGAEELLKRWHE"  # 2 inserted
    x, lens = enc([a, b])
    got = tuple(int(v[0]) for v in banded(x, dev(lens), dev(np.array([0])), dev(np.array([1])), dev(np.zeros(1, np.int32)), 4))
    assert got == (len(a), len(b), len(a), len(b), len(a), len(b)), got  # nothing masked: unmasked = all
    # the fused kernels (CUDA on a GPU; cc on a CPU, if there is one) against the whole-array versions
    import shutil
    if xp is not np or shutil.which("cc"):
        rng = np.random.default_rng(2)
        root = rng.integers(0, 20, (300, 100)).astype(np.uint8)
        x = np.where(rng.random((600, 100)) < 0.3, rng.integers(0, 21, (600, 100)), np.tile(root, (2, 1))).astype(np.uint8)
        lens = rng.integers(20, 101, 600).astype(np.int32)
        x[np.arange(100)[None, :] >= lens[:, None]] = AA.index("X")
        x[:300] |= np.where(rng.random((300, 100)) < 0.2, MASK, 0).astype(np.uint8)  # half the rows partly masked
        e = 5000
        m, c = dev(rng.integers(0, 600, e)), dev(rng.integers(0, 600, e))
        d = dev(np.where(rng.random(e) < 0.5, rng.integers(-3, 4, e), rng.integers(-99, 100, e)).astype(np.int32))
        for L in (100, 97):  # rows of any width: the kernels read 8-byte words across rows
            xL, lL = np.ascontiguousarray(x[:, :L]), np.minimum(lens, L)
            xd, ld = dev(xL), dev(lL)
            for want, got in ((score(xL, ld, m, c, d), fscore(xd, ld, m, c, d)),
                              (banded(xL, ld, m, c, d, 8), fscore(xd, ld, m, c, d, 8)),
                              (banded(xL, ld, m, c, d, 16), fscore(xd, ld, m, c, d, 16))):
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
    # one range at a time on the host (groups of 1), ranges split over 3 tasks, the sequences staged a range at a
    # time (on a GPU): the same clusters
    global STAGE
    o.host_gb, STAGE = 1e-9, True
    staged, t3 = run(x, lens, o, tasks=3)
    STAGE = False
    assert (staged == many).all(), (staged != many).sum()
    # packed, staged from the host, and gathered from the "device": the same clusters
    rr_ = np.random.default_rng(4).random(x.shape)
    xm_ = x | np.where(rr_ < 0.3, MASK, 0).astype(np.uint8)
    xk_ = xm_ | np.where(rr_ < 0.1, KMASK, 0).astype(np.uint8)
    for w_ in (16, 17, 100):  # the mask bits round trip, at any width, one plane or two
        assert (unpack(pack(xm_[:, :w_], 1), w_) == xm_[:, :w_]).all(), w_
        assert (unpack(pack(xk_[:, :w_], 2), w_) == xk_[:, :w_]).all(), w_
    # --mask's rule: a pair matching only over masked residues fails; the same pair unmasked passes
    lc_ = "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ"
    pa_, pb_ = lc_ + "MKVLAAGIVGLPNVGKSTLF", lc_ + "WCHYPDERTNWCHYPDERTN"
    xr, lr = enc([pa_, pb_])
    for msk, want in ((False, 1), (True, 0)):
        xx = xr.copy()
        if msk:
            mask(xx, lr, 2.2)
            assert not (xx & KMASK).any()
            assert (xx[:, :40] >= MASK).all() and not (xx[:, 50:] >= MASK).any()  # its edge: windows reaching in
            mask(xx, lr, 2.2, 1.0)  # the poly-Q's entropy is 0: --mask-kmers 1.0 takes it, k-mers too
            h_ = hashes(dev(xx), dev(lr), 13, 5, 0, 1.0)
            assert (h_[:, :30] == MAXH).all() and (h_[:, 50:56] != MAXH).all()
            xx &= ~np.uint8(KMASK)
        sg = [int(v[0]) for v in score(xx, dev(lr), dev(np.array([0])), dev(np.array([1])), dev(np.zeros(1, np.int32)))]
        ok_ = sg[2] >= 0.3 * 60 and sg[3] >= 0.3 * sg[2] and sg[8] >= 0.3 * sg[7] and sg[7] > 0
        assert ok_ == want, (msk, sg)
    xq, L = pack(x), x.shape[1]
    assert (unpack(xq, L) == x).all() and xq.dtype == np.uint16 and xq.shape[1] == -(-L // 3)
    global ONDEV
    for st, od in ((True, False), (False, True)):
        STAGE, ONDEV = st, od
        tp = defaultdict(float)
        got = cover1(lens, pairs(xq, lens, None, o, 0, tp, unp=lambda v: unpack(v, L)), tp)
        ref = cover1(lens, pairs(x, lens, None, o, 0, tp), tp)
        assert (got == ref).all(), (st, od, (got != ref).sum())
    STAGE = ONDEV = False
    # the parts, through files, from a FASTA: the same clusters and output
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    (d / "in.faa").write_text("".join(f">s{i}\n{q}\n" for i, q in enumerate(fam)))
    py = [sys.executable, __file__]
    opts = "--id 0.3 --alph 13 -k 5 -m 30 --adj 3 --passes 2 --rounds 2 --band 8 --gmin 30 --range-rows 4000".split()
    run_ = lambda *v: subprocess.run([*py, *map(str, v)], check=True, capture_output=True)  # noqa: E731
    run_(d / "in.faa", d / "all.tsv", *opts)
    run_("--part", "prep", d / "in.faa", d / "w")
    nm, xr, lr = read(d / "in.faa", block=1000)  # records cut across blocks
    assert nm == [f"s{i}" for i in range(len(fam))] and (xr == x).all() and (lr == lens).all()
    for r in range(2):
        if r:  # round 0's tasks make their own cut-offs, round 1's share cut1.npy: the same
            run_("--part", "cuts", d / "w", "--round", r, *opts)
        for k in range(2):
            run_("--part", "edges", d / "w", "--round", r, "--task", k, "--tasks", 2, *opts)
        run_("--part", "cover", d / "w", *([d / "parts.tsv", "--reps", d / "reps.npy"] if r else []), "--round", r,
             "--tasks", 2, *opts)
    assert (np.load(d / "w" / "centre1.npy") == many).all()
    po, s1 = parser().parse_args(opts), uniq(np.load(d / "w" / "centre0.npy"))  # cut1.npy: as a task makes them
    assert (np.load(d / "w" / "cut1.npy") == cuts(lambda a, b: dev(x[s1[a:b]]), dev(lens[s1]), len(s1), po, 2)).all()
    assert (d / "all.tsv").read_text() == (d / "parts.tsv").read_text()
    assert (np.load(d / "reps.npy") == np.unique(np.load(d / "w" / "ids.npy")[many])).all()
    assert seen([np.array([2, 5, 9])], np.array([1, 5, 9, 10])).tolist() == [False, True, True, False]
    ch = []
    for k in range(1, 9):
        add(ch, np.array([k, k + 100]))
    assert len(ch) == 1 and ch[0].tolist() == [*range(1, 9), *range(101, 109)], ch
    assert len(np.unique(one)) <= 200, len(np.unique(one))  # 150 families
    # sequences on the device beside a range: a 1/64 shard on an A100 80GB, not a full shard (41 GB); on an H200, both
    a100, h200 = 79 << 30, 139 << 30
    assert on_device(13e6, 100, a100, 5e7) and not on_device(4.1e8, 100, a100, 5e7) and on_device(4.1e8, 100, h200, 5e7)
    assert not on_device(1.7e9, 100, h200, 5e7)  # the full join stages its sequences
    assert on_device(1.15e9, 68, h200, 5e7) and not on_device(1.15e9, 68, a100, 5e7)  # packed: on an H200
    # host helpers: gpuhost (Rust) and numpy give the same, and as np.unique / np.union1d / fancy indexing
    r = np.random.default_rng(3)
    for k in (r.integers(0, 2**62, 100_000), r.integers(0, 50, 1000), np.zeros(0, np.int64),
              r.integers(0, 2**63, 5000).astype(np.uint64) * np.uint64(2)):
        assert all((uniq(k, v) == np.unique(k)).all() and uniq(k, v).dtype == k.dtype for v in (False, *[True][:bool(lib())]))
    a, b = uniq(r.integers(0, 1000, 300)), uniq(r.integers(0, 1000, 500))
    q = r.integers(0, 1100, 2000)
    for v in (False, *[True][:bool(lib())]):
        assert (union(a, b, v) == np.union1d(a, b)).all() and (union(a, b[:0], v) == a).all()
        assert (seen([a, b], q, v) == (np.isin(q, a) | np.isin(q, b))).all()
    assert (take(x, np.arange(len(x))[::-3]) == x[::-3]).all()
    # the prep from an MMseqs2 DB (plain, compressed, in two data files): the FASTA's rows, by gpuhost and through
    # convert2fasta
    import shutil
    if shutil.which("mmseqs"):
        for comp in (0, 1):
            db = str(d / f"db{comp}")
            subprocess.run(["mmseqs", "createdb", d / "in.faa", db, "--compressed", str(comp), "--shuffle", "0", "-v", "1"],
                           check=True)
            if comp:  # the data in two files, the offsets running on across them (as MMseqs2 writes them)
                cut = int(Path(f"{db}.index").read_text().splitlines()[len(fam) // 2].split("\t")[1])
                data = Path(db).read_bytes()
                Path(f"{db}.0").write_bytes(data[:cut]), Path(f"{db}.1").write_bytes(data[cut:]), Path(db).unlink()
            for v in (False, *[True][:bool(lib())]):
                ids, xd_, ld_ = read_db(db, rust=v)
                assert (ids == np.arange(len(fam))).all() and (xd_ == x).all() and (ld_ == lens).all(), (comp, v)
        run_("--part", "prep", d / "db1", d / "wdb")
        if lib():  # a .dbs.tsv: two DBs (the second's keys from 100, then from 0 at offset 2**32 + 100), a subset of
            # each: those rows, in turn
            h = len(fam) // 2
            (d / "a.faa").write_text("".join(f">s{i}\n{q}\n" for i, q in enumerate(fam[:h])))
            (d / "b.faa").write_text("".join(f">s{i}\n{q}\n" for i, q in enumerate(fam[h:])))
            for nm, off in (("a", 0), ("b", 100)):
                subprocess.run(["mmseqs", "createdb", d / f"{nm}.faa", d / f"db_{nm}", "--compressed", "1", "--shuffle",
                                "0", "--id-offset", str(off), "-v", "1"], check=True)
            ka, kb = np.arange(0, h, 2), 100 + np.arange(0, len(fam) - h, 3)
            np.save(d / "ka.npy", ka[::-1]), np.save(d / "kb.npy", kb)  # any order
            (d / "in.dbs.tsv").write_text(f"{d / 'db_a'}\t{d / 'ka.npy'}\n{d / 'db_b'}\t{d / 'kb.npy'}\n")
            subprocess.run(["mmseqs", "createdb", d / "b.faa", d / "db_c", "--compressed", "1", "--shuffle", "0", "-v",
                            "1"], check=True)
            np.save(d / "kc.npy", kb - 100)
            (d / "off.dbs.tsv").write_text(f"{d / 'db_a'}\t{d / 'ka.npy'}\t0\n{d / 'db_c'}\t{d / 'kc.npy'}\t"
                                           f"{2**32 + 100}\n")
            for m, w, kk in (("in", "wm", kb), ("off", "wo", kb - 100 + 2**32 + 100)):
                run_("--part", "prep", d / f"{m}.dbs.tsv", d / w)
                xw, unw = load_x(d / w)
                xm, rows = unw(np.asarray(xw)), np.concatenate([ka, kb - 100 + h])
                assert (np.load(d / w / "ids.npy") == np.concatenate([ka, kk])).all(), m
                assert (xm == x[rows][:, :xm.shape[1]]).all()  # its width: the longest of those rows
                assert (np.load(d / w / "lens.npy") == lens[rows]).all()
        xw, unw = load_x(d / "wdb")
        assert (unw(np.asarray(xw)) == x).all() and (np.load(d / "wdb" / "ids.npy") == np.arange(len(fam))).all()
    print(f"selftest ok ({'GPU' if xp is not np else 'numpy'}; host: {'gpuhost' if lib() else 'numpy'})")


def ids_of(a, names, n):
    """The names to write: the FASTA's, or with --keys the MMseqs2 DB's keys."""
    import duckdb
    ids = np.array(names) if names else duckdb.sql(
        f"SELECT k FROM read_csv('{a.keys}', delim='\t', header=false, names=['k', 'o', 'l'])").fetchnumpy()["k"]
    assert len(ids) == n, f"{a.keys}: {len(ids)} entries, {n} sequences"
    return ids


def write(out, ids, centre):
    """representative, member: a cluster's rows together, its representative first."""
    import duckdb
    n = len(centre)
    o = np.lexsort([np.arange(n), np.arange(n) != centre, centre])
    tab = {"r": ids[centre[o]], "m": ids[o]}  # noqa: F841 (read by DuckDB)
    duckdb.sql(f"COPY (SELECT * FROM tab) TO '{out}' (FORMAT csv, DELIMITER '\t', HEADER false, QUOTE '')")


def report(what, n, t, centre=None):
    import resource
    import sys
    t = dict(t)
    devn = xp.cuda.runtime.getDeviceProperties(0)["name"].decode() if xp is not np else "CPU (numpy)"
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)
    head = [f"{n:,} pieces"]
    for k, unit in (("edges", "edges scored"), ("kept", "kept")):
        if k in t:
            head.append(f"{int(t.pop(k)):,} {unit}")
    if centre is not None:
        head.append(f"{len(uniq(centre)):,} clusters")
    if "ranges" in t:
        head.append(f"{int(t.pop('ranges'))} hash ranges")
    head.append(f"host peak {peak:.1f} GB")
    print(f"{devn} {what}: " + ", ".join(head) + "; s " + ", ".join(
        f"{k} {int(v):,}" if k.startswith(("gapped", "sequences")) else f"{k} {v:.1f}" for k, v in t.items()), flush=True)


def main():
    from pathlib import Path
    a = parser().parse_args()
    if not a.inp:
        return selftest()
    t = defaultdict(float)
    t0 = now()
    if a.part == "prep":  # IN (FASTA, or an MMseqs2 sequence DB) DIR
        d = Path(a.out)
        d.mkdir(parents=True, exist_ok=True)
        if a.inp.endswith(".dbs.tsv"):
            ids, x, lens = read_dbs(a.inp, out=d / "x8.npy")
        elif Path(f"{a.inp}.dbtype").exists():
            ids, x, lens = read_db(a.inp, out=d / "x8.npy")
        else:
            names, x, lens = read(a.inp, names=not a.keys, out=d / "x8.npy")
            ids = ids_of(a, names, len(lens))
        int32_ok(len(lens))  # here, on the CPU, not after the GPU queue
        assert a.mask or not a.mask_kmers, "--mask-kmers T needs --mask"
        planes = bool(a.mask) + bool(a.mask_kmers)
        if a.mask:
            t0m = now()
            t["masked residues"], t["k-mer masked residues"] = mask(x, lens, a.mask, a.mask_kmers or 0)
            t["mask"] = now() - t0m
        # packed (x.npy, width.npy): the edges' random reads and the device copy 2/3 the size
        L_ = x.shape[1]
        xo = np.lib.format.open_memmap(d / "x.tmp.npy", "w+", np.uint16,
                                       (len(lens), -(-L_ // 3) + planes * -(-L_ // 16)))
        for b in range(0, len(lens), 1 << 22):
            xo[b:b + (1 << 22)] = pack(x[b:b + (1 << 22)], planes)
        xo.flush()
        np.save(d / "width.npy", np.int64(x.shape[1]))
        del xo, x
        os.replace(d / "x.tmp.npy", d / "x.npy")
        (d / "x8.npy").unlink()
        np.save(d / "lens.npy", lens)
        np.save(d / "ids.npy", ids)
        t["read"] = now() - t0
        return report("prep", len(lens), t)
    if a.part:  # edges: DIR; cover: DIR [OUT.tsv]
        d = Path(a.inp)
        lens = np.load(d / "lens.npy")
        prev = np.load(d / f"centre{a.round - 1}.npy") if a.round else None
        sub = None if prev is None else uniq(prev)
        n = len(lens) if sub is None else len(sub)
        cf = d / f"cut{a.round}.npy"
        xm, unp = load_x(d, a.x)
        if a.part == "cuts":
            ln = lens if sub is None else lens[sub]
            rows = (lambda s, e: xm[s:e]) if sub is None else (lambda s, e: take(xm, sub[s:e]))
            tmp = d / f"cut{a.round}.tmp.npy"
            out = np.lib.format.open_memmap(tmp, "w+", np.uint64, (a.passes, n))
            cuts(lambda s, e: unp(dev(rows(s, e))), dev(ln), n, a, a.round * a.passes, out=out)
            out.flush()
            del out
            os.replace(tmp, cf)
            t["cuts"] = now() - t0
            return report(f"cuts round {a.round}", n, t)
        if a.part == "edges":
            cut = np.load(cf, mmap_mode="r") if cf.exists() else None
            if cut is not None and cut.shape != (a.passes, n):
                raise SystemExit(f"{cf}: shape {cut.shape}, not ({a.passes}, {n}): from other options; delete it")
            acc = pairs(xm, lens, sub, a, a.round * a.passes, t, a.task, a.tasks, cut=cut, unp=unp)
            tmp = d / f"acc{a.round}_{a.task}.tmp.npy"  # whole or not at all: one-GPU jobs look for it
            np.save(tmp, uniq(np.concatenate(acc)) if acc else np.zeros(0, np.int64))
            os.replace(tmp, d / f"acc{a.round}_{a.task}.npy")
            return report(f"edges round {a.round} task {a.task}/{a.tasks}", n, t)
        c = cover1(lens if sub is None else lens[sub], [np.load(d / f"acc{a.round}_{k}.npy") for k in range(a.tasks)], t)
        centre = c if sub is None else sub[c][np.searchsorted(sub, prev)]
        np.save(d / f"centre{a.round}.npy", centre)
        if a.out:
            write(a.out, np.load(d / "ids.npy"), centre)
        if a.reps:  # the representatives' ids (keys), sorted: e.g. a shard's, for the join's prep (a .dbs.tsv)
            np.save(f"{a.reps}.tmp.npy", np.sort(np.load(d / "ids.npy")[uniq(centre)]))
            os.replace(f"{a.reps}.tmp.npy", a.reps)
        return report(f"cover round {a.round}", n, t, centre)
    names, x, lens = read(a.inp, names=not a.keys)
    ids = ids_of(a, names, len(lens))
    t["read"] = now() - t0
    if a.mask:
        t0 = now()
        t["masked residues"], t["k-mer masked residues"] = mask(x, lens, a.mask, a.mask_kmers or 0)
        t["mask"] = now() - t0
    centre, t2 = run(x, lens, a, a.tasks)
    t.update(t2)
    write(a.out, ids, centre)
    report("all", len(lens), t, centre)


if __name__ == "__main__":
    main()
