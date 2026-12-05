"""Segment tree without all-vs-all: Python side of the segjoin Rust library.

Build first: (cd segjoin && cargo build --release)

    import segjoin
    merges, stats = segjoin.tree(seg, prot, n_seg, frac=0.05, floor=0.05)
    merges = segjoin.linkage(n, a, b, sim)   # the linkage alone, on given edges
    # merges: (n_seg - 1) x 3 array of (kept id, absorbed id, height); heights are average-linkage
    # distances 1 - mean Jaccard; component roots are joined at height 1.
    # stats: occurrences kept, pair work, edges above the floor, key buckets used.

seg, prot: one row per occurrence (window id, protein id). frac: coordinated hash sample of
proteins (FracMinHash); floor: similarities <= floor are dropped (treated as 0); max_np: cap on
windows per protein (0 = none). Pair keys are made in buckets (window-id ranges) so that
each bucket's keys fit max_bytes (default 4 GB); a MemoryError is raised if the kept edges would
exceed it. Self-check against the dense numpy linkage in phase4/segtree.py:
uv run python segjoin/segjoin.py
"""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_LIB = ctypes.CDLL(str(HERE / "target/release" / ("libsegjoin.dylib" if os.uname().sysname == "Darwin"
                                                  else "libsegjoin.so")))
_P = ctypes.c_void_p
_LIB.sj_tree.argtypes = [ctypes.c_uint64, _P, _P, ctypes.c_uint32, ctypes.c_double, ctypes.c_float,
                         ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, _P, _P, _P, _P]
_LIB.sj_tree.restype = ctypes.c_uint64
_LIB.sj_tree_vertical.argtypes = [ctypes.c_uint64, _P, _P, _P, _P, _P, ctypes.c_float, ctypes.c_uint32,
                                  ctypes.c_double, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_uint64, _P, _P, _P, _P]
_LIB.sj_tree_vertical.restype = ctypes.c_uint64
_LIB.sj_window_bottom.argtypes = [ctypes.c_uint64, _P, _P, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, _P, _P]
_LIB.sj_window_bottom.restype = None
_LIB.sj_linkage.argtypes = [ctypes.c_uint32, ctypes.c_uint64, _P, _P, _P, _P, _P, _P]
_LIB.sj_linkage.restype = ctypes.c_uint64
_LIB.sj_annotate.argtypes = [ctypes.c_uint32, ctypes.c_uint64, _P, _P, _P, ctypes.c_uint64, _P, _P, _P,
                             ctypes.c_uint32, ctypes.c_uint32, _P, _P, _P, _P, _P]
THREADS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1  # Slurm: the job's CPUs


MAX_BYTES = int(os.environ.get("SEGJOIN_MAX_BYTES", 4 << 30))  # pair counts and edges (laptop: 4 GB)


def tree(seg, prot, n_seg, frac=1.0, floor=0.0, max_np=0, threads=THREADS, max_bytes=MAX_BYTES,
         lo=None, hi=None, prof_of_seg=None, vov=0.75, k=0):
    """With lo, hi (residue range per occurrence) and prof_of_seg: the vertical tree, where a pair
    counts on a protein only for windows of different profiles overlapping >= vov of the shorter.
    k > 0: each window keeps its bottom-k proteins by hash, and a pair's Jaccard is estimated over the
    proteins below the smaller of its two windows' thresholds (windows with <= k proteins exact)."""
    seg = np.ascontiguousarray(seg, np.uint32)
    prot = np.ascontiguousarray(prot, np.uint32)
    m = max(n_seg - 1, 0)
    a, b = np.zeros(m, np.uint32), np.zeros(m, np.uint32)
    h, st = np.zeros(m, np.float32), np.zeros(4, np.uint64)
    out = (a.ctypes.data, b.ctypes.data, h.ctypes.data, st.ctypes.data)
    if prof_of_seg is None:
        k = _LIB.sj_tree(len(seg), seg.ctypes.data, prot.ctypes.data, n_seg, frac, floor, max_np, k, threads,
                         max_bytes, *out)
    else:
        lo, hi, pr = (np.ascontiguousarray(x, np.uint32) for x in (lo, hi, prof_of_seg))
        k = _LIB.sj_tree_vertical(len(seg), seg.ctypes.data, prot.ctypes.data, lo.ctypes.data, hi.ctypes.data,
                                  pr.ctypes.data, vov, n_seg, frac, floor, max_np, k, threads, max_bytes, *out)
    if k == 2**64 - 1:
        raise MemoryError(f"segjoin: the edges need ~{int(st[0]) / 2**30:.1f} GB "
                          f"(limit {max_bytes / 2**30:.1f} GB); lower frac, raise floor or set max_np")
    return np.c_[a[:k], b[:k], h[:k]], dict(zip(("kept", "work", "edges", "buckets"), st.tolist()))


def linkage(n, a, b, sim):
    """Exact average linkage on a sparse graph of n nodes: edges (a[i], b[i]) with similarity sim[i], missing
    pairs 0. Merges (kept id, absorbed id, height 1 - mean similarity) in a valid order, n - 1 of them
    (component roots joined at height 1). No dense matrix: memory follows the edges."""
    a, b = (np.ascontiguousarray(x, np.uint32) for x in (a, b))
    s = np.ascontiguousarray(sim, np.float32)
    m = max(n - 1, 0)
    oa, ob, oh = np.zeros(m, np.uint32), np.zeros(m, np.uint32), np.zeros(m, np.float32)
    k = _LIB.sj_linkage(n, len(a), a.ctypes.data, b.ctypes.data, s.ctypes.data, oa.ctypes.data, ob.ctypes.data,
                        oh.ctypes.data)
    return np.c_[oa[:k], ob[:k], oh[:k]]


def window_bottom(seg, prot, n_seg, k, threads=THREADS):
    """Per window, its distinct proteins' hashes (top 53 bits of p x MIX): the k-th smallest (2**64 - 1 if
    fewer) and how many there are."""
    seg = np.ascontiguousarray(seg, np.uint32)
    prot = np.ascontiguousarray(prot, np.uint64)
    kth, m = np.zeros(n_seg, np.uint64), np.zeros(n_seg, np.uint64)
    _LIB.sj_window_bottom(len(seg), seg.ctypes.data, prot.ctypes.data, n_seg, k, threads, kth.ctypes.data,
                          m.ctypes.data)
    return kth, m


def annotate(merges, seg, prot, prof_of_seg, k=256, cap=64):
    """Per internal node (node n_seg + i for merge i): left, right child node ids, estimated
    Jaccard of the children's protein sets (bottom-k sketches), distinct origin profiles under it
    (capped), windows under it."""
    n = len(prof_of_seg)
    m = len(merges)
    ma, mb = (np.ascontiguousarray(merges[:, c], np.uint32) for c in (0, 1))
    mh = np.ascontiguousarray(merges[:, 2], np.float32)
    seg = np.ascontiguousarray(seg, np.uint32)
    prot = np.ascontiguousarray(prot, np.uint32)
    prof = np.ascontiguousarray(prof_of_seg, np.uint32)
    left, right, nprof, nwin = (np.zeros(m, np.uint32) for _ in range(4))
    jac = np.zeros(m, np.float32)
    _LIB.sj_annotate(n, m, ma.ctypes.data, mb.ctypes.data, mh.ctypes.data, len(seg), seg.ctypes.data,
                     prot.ctypes.data, prof.ctypes.data, k, cap, left.ctypes.data, right.ctypes.data,
                     jac.ctypes.data, nprof.ctypes.data, nwin.ctypes.data)
    return {"left": left, "right": right, "height": merges[:, 2].astype(np.float32), "jac": jac,
            "nprof": nprof, "nwin": nwin}


def _selftest():
    sys.path.insert(0, str(HERE.parent / "phase4"))
    import segtree  # noqa: PLC0415

    rng = np.random.default_rng(0)
    n, n_prot = 300, 2000
    # windows in "families": each family's windows draw proteins from its own pool, plus noise
    fam = rng.integers(0, 12, n)
    rows = []
    for s in range(n):
        pool = np.arange(fam[s] * 150, fam[s] * 150 + 250) % n_prot
        rows += [(s, p) for p in rng.choice(pool, rng.integers(20, 80), replace=False)]
    occ = np.array(rows, np.int32)
    merges, st = tree(occ[:, 0], occ[:, 1], n)
    C = segtree.shared_counts(np.c_[occ, np.zeros((len(occ), 2), np.int32)], n, False)
    size = np.bincount(occ[:, 0], minlength=n).astype(np.float32)
    J = C / np.maximum(size[:, None] + size[None] - C, 1)
    ref = segtree.linkage((1 - J).astype(np.float32), "average")
    hr = np.sort([x[2] for x in ref])
    hs = np.sort(merges[:, 2])
    assert len(hs) == n - 1 and np.allclose(hr[hr < 1], hs[hs < 1], atol=1e-4), (hr[:5], hs[:5])
    # same flat clusters at a cut
    a = segtree.fcluster(ref, n, 0.7)
    b = segtree.fcluster([(int(x), int(y), z) for x, y, z in merges], n, 0.7)
    pairs = lambda c: {(i, j) for i in range(n) for j in range(i) if c[i] == c[j]}  # noqa: E731
    assert pairs(a) == pairs(b)
    mb, sb = tree(occ[:, 0], occ[:, 1], n, max_bytes=1_000_000)  # ~6 buckets of keys, same tree
    assert sb["buckets"] > 1 and np.allclose(np.sort(mb[:, 2]), hs), sb
    try:
        tree(occ[:, 0], occ[:, 1], n, max_bytes=1000)
        raise AssertionError("memory guard did not trigger")
    except MemoryError:
        pass
    # vertical rule against the dense version (explore/vertical.py): windows on residue ranges
    sys.path.insert(0, str(HERE.parent / "explore"))
    from vertical import vertical_counts  # noqa: PLC0415
    prof = rng.integers(0, 40, n)
    start = rng.integers(1, 200, len(occ))
    occ4 = np.c_[occ, start, start + 39].astype(np.int32)
    occ4 = occ4[np.unique(occ4[:, :2], axis=0, return_index=True)[1]]  # one occurrence per window, protein
    Cv = vertical_counts(occ4, n, prof)
    size = np.bincount(occ4[:, 0], minlength=n).astype(np.float32)
    Jv = Cv / np.maximum(size[:, None] + size[None] - Cv, 1)
    np.fill_diagonal(Jv, 1)
    hv = np.sort([x[2] for x in segtree.linkage((1 - Jv).astype(np.float32), "average")])
    mv, sv = tree(occ4[:, 0], occ4[:, 1], n, lo=occ4[:, 2], hi=occ4[:, 3], prof_of_seg=prof)
    hs = np.sort(mv[:, 2])
    assert np.allclose(hv[hv < 1], hs[hs < 1], atol=1e-4), (hv[:5], hs[:5])
    # linkage alone on a sparse random graph, against the dense one (missing pairs: distance 1)
    m = 300
    ea, eb = rng.integers(0, m, 2000), rng.integers(0, m, 2000)
    k = ea < eb
    ea, eb = np.unique(np.c_[ea[k], eb[k]], axis=0).T
    es = rng.random(len(ea)).astype(np.float32)
    Dl = np.ones((m, m), np.float32)
    Dl[ea, eb] = Dl[eb, ea] = 1 - es
    hd = np.sort([x[2] for x in segtree.linkage(Dl, "average")])
    hl = np.sort(linkage(m, ea, eb, es)[:, 2])
    assert np.allclose(hd, hl, atol=1e-4), (hd[:5], hl[:5])
    print(f"ok: {n - 1} merges match the dense linkage (protein and vertical rules); {st}; vertical {sv}; "
          f"linkage alone on {len(ea):,} edges")


if __name__ == "__main__":
    _selftest()
