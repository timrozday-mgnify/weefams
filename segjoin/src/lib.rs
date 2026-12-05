//! segjoin: the segment tree without all-vs-all comparisons.
//!
//! 1. `join`: Jaccard similarity of windows' protein sets, for pairs that share a protein, by an
//!    inverted index (protein -> windows) over a coordinated hash sample of proteins
//!    (FracMinHash: keep a protein if its hash < frac * 2^53, the same proteins for every window).
//!    Cost sum_p n_p^2 over kept proteins; `max_np` caps windows per protein (hot proteins),
//!    keeping the windows with the smallest hashes so the cap is coordinated too; `k_win` keeps each
//!    window's bottom-k proteins (the pair's Jaccard over the proteins below the smaller of its two
//!    windows' thresholds). Pairs are counted per thread in buckets of window-id ranges sized to
//!    `max_bytes`, so memory is bounded by the occurrences (12 B each; 20 B with residue ranges),
//!    one bucket's counts and the edges kept (EDGE_BYTES each).
//!    Vertical mode (`Vertical`): a pair counts on a protein only if the two windows come from
//!    different profiles and their residue ranges overlap by >= vov of the shorter range (homology
//!    only: neighbouring windows of one profile never pair). Each protein's occurrences are swept in
//!    residue order, so only overlapping ones are compared.
//! 2. `average_linkage`: exact average linkage on the sparse graph (missing pairs have similarity 0)
//!    by nearest-neighbour chain. Each cluster keeps a map neighbour -> summed similarity, so a
//!    merge is a map union (Lance-Williams for sums): no dense matrix, no component split needed.
//!    Distance = 1 - sum / (size_a * size_b). Clusters left with no neighbours are component roots,
//!    joined at height 1 at the end.
//! Standard library only; C ABI for Python (ctypes).

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;

// fixed-key hasher: iteration order, and so the order similarities are summed in, is the same on
// every run (std's RandomState would make near-tied merges, and the tree, vary between runs)
type Map = HashMap<u32, f64, BuildHasherDefault<DefaultHasher>>;

const MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Multiplicative hasher for u64 pair keys (the bucket's pair counts): fast, and fixed, so runs repeat.
#[derive(Default)]
struct PairHasher(u64);

impl std::hash::Hasher for PairHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("pair keys are u64")
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (x ^ (x >> 29)).wrapping_mul(MIX);
    }
}

type Counts = HashMap<u64, u32, BuildHasherDefault<PairHasher>>;

pub fn phash(x: u32) -> u64 {
    (x as u64).wrapping_mul(MIX) >> 11
}

pub struct Joined {
    pub edges: Vec<(u32, u32, f32)>,
    pub kept: u64,
    pub work: u64,
    pub buckets: u32,
}

/// Bytes a bucket's pair counts may need for a given pair work (at most one entry a pair; the vertical
/// work estimate counts every candidate, so it over-counts the pairs kept).
pub fn join_bytes(work: u64) -> u64 {
    work.saturating_mul(20)
}

/// Bytes per edge kept for linkage (edge list plus two neighbour-map entries).
pub const EDGE_BYTES: u64 = 80;

/// Residue ranges per occurrence and the profile of each window, for the vertical rule.
#[derive(Clone, Copy)]
pub struct Vertical<'a> {
    pub lo: &'a [u32],
    pub hi: &'a [u32],
    pub prof_of_seg: &'a [u32],
    pub vov: f32,
}

#[derive(Debug, PartialEq)]
pub enum JoinError {
    /// the edges above the floor (and so the linkage maps) would exceed max_bytes
    Edges(u64),
}

/// Per window, its distinct proteins' hashes (top 53 bits of p x MIX, as `phash`, for u64 ids): the k-th
/// smallest (u64::MAX if fewer) and how many there are. Windows are split over threads by occurrences.
pub fn window_bottom(seg: &[u32], prot: &[u64], n_seg: usize, k: usize, threads: usize) -> (Vec<u64>, Vec<u64>) {
    let mut off = vec![0usize; n_seg + 1];
    for &s in seg {
        off[s as usize + 1] += 1;
    }
    for s in 0..n_seg {
        off[s + 1] += off[s];
    }
    let mut h = vec![0u64; seg.len()];
    let mut cur = off.clone();
    for (&s, &p) in seg.iter().zip(prot) {
        h[cur[s as usize]] = p.wrapping_mul(MIX) >> 11;
        cur[s as usize] += 1;
    }
    drop(cur);
    let (mut kth, mut m) = (vec![u64::MAX; n_seg], vec![0u64; n_seg]);
    let per = seg.len() / threads.max(1) + 1;
    let mut wc = vec![0usize];
    for s in 0..n_seg {
        if off[s + 1] >= per * wc.len() {
            wc.push(s + 1);
        }
    }
    if *wc.last().unwrap() != n_seg {
        wc.push(n_seg);
    }
    std::thread::scope(|sc| {
        let (mut rh, mut rk, mut rm) = (&mut h[..], &mut kth[..], &mut m[..]);
        for w in wc.windows(2) {
            let (w0, w1) = (w[0], w[1]);
            let (hh, a) = std::mem::take(&mut rh).split_at_mut(off[w1] - off[w0]);
            let (kk, b) = std::mem::take(&mut rk).split_at_mut(w1 - w0);
            let (mm, c) = std::mem::take(&mut rm).split_at_mut(w1 - w0);
            (rh, rk, rm) = (a, b, c);
            let off = &off;
            sc.spawn(move || {
                for s in w0..w1 {
                    let v = &mut hh[off[s] - off[w0]..off[s + 1] - off[w0]];
                    v.sort_unstable();
                    let mut d = 0u64;
                    for i in 0..v.len() {
                        if i == 0 || v[i] != v[i - 1] {
                            d += 1;
                            if d == k as u64 {
                                kk[s - w0] = v[i];
                            }
                        }
                    }
                    mm[s - w0] = d;
                }
            });
        }
    });
    (kth, m)
}

/// Per window, the k-th smallest distinct protein hash (u64::MAX for windows with <= k proteins): the
/// window's bottom-k sample. occ is sorted by (protein, window, ..), so a window's repeats on one
/// protein are adjacent and count once.
fn window_thresholds(occ: &[(u32, u32, u32, u32)], n_seg: usize, k: usize) -> Vec<u64> {
    let mut off = vec![0usize; n_seg + 1];
    let mut prev = (u32::MAX, u32::MAX);
    for o in occ {
        if (o.0, o.1) != prev {
            off[o.1 as usize + 1] += 1;
            prev = (o.0, o.1);
        }
    }
    for s in 0..n_seg {
        off[s + 1] += off[s];
    }
    let mut h = vec![0u64; off[n_seg]];
    let mut cur = off.clone();
    prev = (u32::MAX, u32::MAX);
    for o in occ {
        if (o.0, o.1) != prev {
            h[cur[o.1 as usize]] = phash(o.0);
            cur[o.1 as usize] += 1;
            prev = (o.0, o.1);
        }
    }
    let mut thr = vec![u64::MAX; n_seg];
    for s in 0..n_seg {
        let v = &mut h[off[s]..off[s + 1]];
        if v.len() > k {
            thr[s] = *v.select_nth_unstable(k - 1).1;
        }
    }
    thr
}

/// Pair keys are produced bucket by bucket: bucket b holds the pairs whose smaller window id lies
/// in a range chosen so each bucket's pair work fits max_bytes. Groups are sorted, so a bucket's
/// pairs in a group start at a contiguous run of positions (no wasted enumeration).
/// k_win > 0: each window keeps only its bottom-k proteins by hash (`window_thresholds`); a pair
/// counts on a protein kept in both windows, and its Jaccard is over the proteins below the smaller
/// of the two thresholds (every such protein of either window is kept: the coordinated bottom-k
/// estimate). Windows with <= k proteins stay exact. k_win = 0: every protein.
/// Vertical mode pairs only occurrences whose residue ranges overlap, by a sweep over each protein's
/// occurrences in residue order (the same pairs as all-vs-all, without enumerating the rest).
#[allow(clippy::too_many_arguments)]
pub fn join(seg: &[u32], prot: &[u32], n_seg: usize, frac: f64, floor: f32, max_np: usize, k_win: usize,
            threads: usize, max_bytes: u64, vert: Option<Vertical>) -> Result<Joined, JoinError> {
    let t0 = std::time::Instant::now();
    let cut = (frac.clamp(0.0, 1.0) * (1u64 << 53) as f64) as u64;
    // (protein, window, lo, hi); without the vertical rule ranges are 0 and duplicates collapse
    let mut occ: Vec<(u32, u32, u32, u32)> = (0..seg.len())
        .filter(|&k| frac >= 1.0 || phash(prot[k]) < cut)
        .map(|k| match vert {
            Some(v) => (prot[k], seg[k], v.lo[k], v.hi[k]),
            None => (prot[k], seg[k], 0, 0),
        }).collect();
    occ.sort_unstable();
    occ.dedup();
    let n_all = occ.len();
    let thr = if k_win > 0 { window_thresholds(&occ, n_seg, k_win) } else { Vec::new() };
    if k_win > 0 {
        occ.retain(|o| phash(o.0) <= thr[o.1 as usize]);
    }
    eprintln!("segjoin: {n_all} occurrences, {} kept (bottom-{k_win} per window; 0: all), {:.0} s",
              occ.len(), t0.elapsed().as_secs_f64());
    // groups by protein as CSR (flat window ids, their ranges, offsets), capped
    let mut flat: Vec<u32> = Vec::with_capacity(occ.len());
    let mut rng: Vec<(u32, u32)> = Vec::with_capacity(if vert.is_some() { occ.len() } else { 0 });
    let mut gprot: Vec<u32> = Vec::new();
    let mut off: Vec<usize> = vec![0];
    let mut i = 0;
    while i < occ.len() {
        let mut j = i;
        while j < occ.len() && occ[j].0 == occ[i].0 {
            j += 1;
        }
        let mut g: Vec<(u32, u32, u32)> = occ[i..j].iter().map(|x| (x.1, x.2, x.3)).collect();
        if max_np > 0 && g.len() > max_np {
            g.sort_unstable_by_key(|x| (phash(x.0), x.1, x.2));
            g.truncate(max_np);
            g.sort_unstable();
        }
        flat.extend(g.iter().map(|x| x.0));
        if vert.is_some() {
            rng.extend(g.iter().map(|x| (x.1, x.2)));
        }
        gprot.push(occ[i].0);
        off.push(flat.len());
        i = j;
    }
    drop(occ);
    let ng = off.len() - 1;
    let grp = |k: usize| &flat[off[k]..off[k + 1]];
    let mut size = vec![0u32; n_seg];
    for &s in &flat {
        size[s as usize] += 1;
    }
    // bottom-k: per window, the sorted hashes of its kept occurrences, for its size below a threshold
    let (woff, wh) = if k_win > 0 {
        let mut woff = vec![0usize; n_seg + 1];
        for s in 0..n_seg {
            woff[s + 1] = woff[s] + size[s] as usize;
        }
        let mut wh = vec![0u64; flat.len()];
        let mut cur = woff.clone();
        for k in 0..ng {
            let h = phash(gprot[k]);
            for &s in grp(k) {
                wh[cur[s as usize]] = h;
                cur[s as usize] += 1;
            }
        }
        for s in 0..n_seg {
            wh[woff[s]..woff[s + 1]].sort_unstable();
        }
        (woff, wh)
    } else {
        (Vec::new(), Vec::new())
    };
    let size_at = |s: usize, t: u64| -> u32 {
        if k_win == 0 || t >= thr[s] {
            size[s]
        } else {
            wh[woff[s]..woff[s + 1]].partition_point(|&h| h <= t) as u32
        }
    };
    // vertical: each group's positions in residue order (slo: their first residues) and its longest
    // range, so an occurrence's partners are found by binary search
    let (ord, slo, lmax) = if vert.is_some() {
        let mut ord: Vec<u32> = Vec::with_capacity(flat.len());
        let mut slo: Vec<u32> = Vec::with_capacity(flat.len());
        let mut lmax: Vec<u32> = Vec::with_capacity(ng);
        for k in 0..ng {
            let r = &rng[off[k]..off[k + 1]];
            let mut o: Vec<u32> = (0..r.len() as u32).collect();
            o.sort_unstable_by_key(|&x| r[x as usize].0);
            slo.extend(o.iter().map(|&x| r[x as usize].0));
            ord.extend(o);
            lmax.push(r.iter().map(|x| x.1 - x.0).max().unwrap_or(0));
        }
        (ord, slo, lmax)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    // the partners of position x in group k: positions [i0, i1) of the group's residue order
    let span = |k: usize, x: usize| -> (usize, usize) {
        let (o, r) = (off[k], rng[off[k] + x]);
        let s = &slo[o..off[k + 1]];
        (s.partition_point(|&v| v < r.0.saturating_sub(lmax[k])), s.partition_point(|&v| v <= r.1))
    };
    let mut work_a = vec![0u64; n_seg]; // pair work by the pair's smaller window
    let mut work_g = vec![0u64; ng];
    for k in 0..ng {
        let g = grp(k);
        for (x, &s) in g.iter().enumerate() {
            let w = if vert.is_some() {
                let (i0, i1) = span(k, x);
                (i1 - i0) as u64 / 2 // each overlapping pair is seen from both ends; half from the smaller id
            } else {
                (g.len() - x - 1) as u64
            };
            work_a[s as usize] += w;
            work_g[k] += w;
        }
    }
    let work: u64 = work_a.iter().sum();
    // window-id ranges of about equal work, each bucket's keys within a quarter of max_bytes (the
    // rest is for the occurrences and the edges)
    let nb = (join_bytes(work) / (max_bytes / 4).max(1) + 1).max(1);
    let per = work / nb + 1;
    let mut cuts = vec![0u32];
    let mut acc = 0u64;
    for (s, &w) in work_a.iter().enumerate() {
        acc += w;
        if acc >= per * cuts.len() as u64 && s + 1 < n_seg {
            cuts.push(s as u32 + 1);
        }
    }
    cuts.push(n_seg as u32);
    cuts.dedup();
    // thread chunks of groups by total work (reused for every bucket)
    let threads = threads.max(1);
    let tper = work / threads as u64 + 1;
    let mut tb = vec![0usize];
    let mut acc = 0u64;
    for (k, &w) in work_g.iter().enumerate() {
        acc += w;
        if acc >= tper * tb.len() as u64 {
            tb.push(k + 1);
        }
    }
    if *tb.last().unwrap() != ng {
        tb.push(ng);
    }
    eprintln!("segjoin: {} kept occurrences on {ng} proteins, pair work {work}, {} buckets, {threads} threads, {:.0} s",
              flat.len(), cuts.len() - 1, t0.elapsed().as_secs_f64());
    let n = n_seg as u64;
    let mut edges = Vec::new();
    for (bi, w) in cuts.windows(2).enumerate() {
        let (lo, hi) = (w[0], w[1]);
        let parts: Vec<Vec<(u64, u32)>> = std::thread::scope(|sc| {
            let hs: Vec<_> = tb.windows(2).map(|t| {
                let (t0, t1) = (t[0], t[1]);
                let (flat, off, rng, ord, span) = (&flat, &off, &rng, &ord, &span);
                sc.spawn(move || {
                    // pair counts: a pair seen on many proteins is one entry, not one key per protein
                    let mut cnt = Counts::default();
                    for k in t0..t1 {
                        let g = &flat[off[k]..off[k + 1]];
                        let x0 = g.partition_point(|&s| s < lo);
                        let x1 = g.partition_point(|&s| s < hi);
                        for x in x0..x1 {
                            match vert {
                                Some(v) => {
                                    let a = rng[off[k] + x];
                                    let (i0, i1) = span(k, x);
                                    for &y in &ord[off[k] + i0..off[k] + i1] {
                                        let y = y as usize;
                                        if g[y] <= g[x] {
                                            continue; // the smaller id's side; one window twice (repeats)
                                        }
                                        let b = rng[off[k] + y];
                                        let ov = a.1.min(b.1) as i64 - a.0.max(b.0) as i64 + 1;
                                        let short = (a.1 - a.0).min(b.1 - b.0) as i64 + 1;
                                        if v.prof_of_seg[g[x] as usize] == v.prof_of_seg[g[y] as usize]
                                            || (ov as f32) < v.vov * short as f32 {
                                            continue;
                                        }
                                        *cnt.entry(g[x] as u64 * n + g[y] as u64).or_insert(0) += 1;
                                    }
                                }
                                None => {
                                    for &y in &g[x + 1..] {
                                        if y == g[x] {
                                            continue; // one window twice on a protein (repeats)
                                        }
                                        *cnt.entry(g[x] as u64 * n + y as u64).or_insert(0) += 1; // g[x] <= y
                                    }
                                }
                            }
                        }
                    }
                    let mut v: Vec<(u64, u32)> = cnt.into_iter().collect();
                    v.sort_unstable_by_key(|x| x.0);
                    v
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut all: Vec<(u64, u32)> = parts.into_iter().flatten().collect();
        all.sort_unstable_by_key(|x| x.0);
        let mut k = 0;
        while k < all.len() {
            let key = all[k].0;
            let mut c = 0u32;
            while k < all.len() && all[k].0 == key {
                c += all[k].1;
                k += 1;
            }
            let (a, b) = ((key / n) as usize, (key % n) as usize);
            let t = if k_win > 0 { thr[a].min(thr[b]) } else { u64::MAX };
            let j = c as f32 / (size_at(a, t) + size_at(b, t) - c) as f32;
            if j > floor {
                edges.push((a as u32, b as u32, j));
            }
        }
        if edges.len() as u64 * EDGE_BYTES > max_bytes {
            return Err(JoinError::Edges(edges.len() as u64 * EDGE_BYTES));
        }
        if cuts.len() > 2 {
            eprintln!("segjoin: bucket {}/{}: {} edges, {:.0} s", bi + 1, cuts.len() - 1, edges.len(),
                      t0.elapsed().as_secs_f64());
        }
    }
    eprintln!("segjoin: join done, {} edges, {:.0} s", edges.len(), t0.elapsed().as_secs_f64());
    Ok(Joined { edges, kept: flat.len() as u64, work, buckets: (cuts.len() - 1) as u32 })
}

/// Merges (kept id, absorbed id, height); n - 1 of them when n > 0.
pub fn average_linkage(n: usize, edges: &[(u32, u32, f32)]) -> Vec<(u32, u32, f32)> {
    let mut nbr: Vec<Map> = vec![Map::default(); n];
    for &(a, b, j) in edges {
        if a != b {
            *nbr[a as usize].entry(b).or_insert(0.0) += j as f64;
            *nbr[b as usize].entry(a).or_insert(0.0) += j as f64;
        }
    }
    let mut size = vec![1.0f64; n];
    let mut alive = vec![true; n];
    let mut merges = Vec::with_capacity(n.saturating_sub(1));
    let mut chain: Vec<u32> = Vec::new();
    let mut cursor = 0usize;
    loop {
        if chain.is_empty() {
            while cursor < n && !(alive[cursor] && !nbr[cursor].is_empty()) {
                cursor += 1;
            }
            if cursor == n {
                break;
            }
            chain.push(cursor as u32);
        }
        let a = *chain.last().unwrap() as usize;
        if nbr[a].is_empty() {
            chain.pop(); // a component root
            continue;
        }
        let prev = if chain.len() > 1 { Some(chain[chain.len() - 2]) } else { None };
        let mut best = (f64::INFINITY, u32::MAX);
        for (&k, &s) in &nbr[a] {
            let d = 1.0 - s / (size[a] * size[k as usize]);
            // ties: prefer the chain's previous element (termination), then the smaller id
            let better = d < best.0
                || (d == best.0 && (Some(k) == prev || (Some(best.1) != prev && k < best.1)));
            if better {
                best = (d, k);
            }
        }
        let b = best.1;
        if Some(b) == prev {
            chain.pop();
            chain.pop();
            let b = b as usize;
            let nb = std::mem::take(&mut nbr[b]);
            let mut na = std::mem::take(&mut nbr[a]);
            na.remove(&(b as u32));
            for (k, s) in nb {
                if k as usize != a {
                    *na.entry(k).or_insert(0.0) += s;
                }
            }
            for (&k, &s) in &na {
                let m = &mut nbr[k as usize];
                m.remove(&(b as u32));
                m.insert(a as u32, s);
            }
            nbr[a] = na;
            size[a] += size[b];
            alive[b] = false;
            merges.push((a as u32, b as u32, best.0 as f32));
        } else {
            chain.push(b);
        }
    }
    let roots: Vec<u32> = (0..n as u32).filter(|&i| alive[i as usize]).collect();
    for &r in roots.iter().skip(1) {
        merges.push((roots[0], r, 1.0));
    }
    merges
}

/// C ABI: `average_linkage` alone, on given edges (a, b, similarity). out_* hold n - 1 merges.
///
/// # Safety
/// ea, eb, es point to n_edge values; out_* to n - 1 values.
#[no_mangle]
pub unsafe extern "C" fn sj_linkage(n: u32, n_edge: u64, ea: *const u32, eb: *const u32, es: *const f32,
                                    out_a: *mut u32, out_b: *mut u32, out_h: *mut f32) -> u64 {
    let k = n_edge as usize;
    let (ea, eb, es) = (std::slice::from_raw_parts(ea, k), std::slice::from_raw_parts(eb, k),
                        std::slice::from_raw_parts(es, k));
    let edges: Vec<(u32, u32, f32)> = (0..k).map(|i| (ea[i], eb[i], es[i])).collect();
    let m = average_linkage(n as usize, &edges);
    for (i, &(a, b, h)) in m.iter().enumerate() {
        *out_a.add(i) = a;
        *out_b.add(i) = b;
        *out_h.add(i) = h;
    }
    m.len() as u64
}

/// C ABI: build the tree. out_a / out_b / out_h hold n_seg - 1 merges; stats[0..3] = occurrences
/// kept, pair work, edges above the floor, buckets. Returns the number of merges written, or
/// u64::MAX if the edges would need more than max_bytes (stats[0] then holds the estimate).
///
/// # Safety
/// seg and prot point to n_occ values; out_* to n_seg - 1 values; stats to 4.
#[no_mangle]
pub unsafe extern "C" fn sj_tree(n_occ: u64, seg: *const u32, prot: *const u32, n_seg: u32,
                                 frac: f64, floor: f32, max_np: u32, k_win: u32, threads: u32,
                                 max_bytes: u64, out_a: *mut u32, out_b: *mut u32, out_h: *mut f32,
                                 stats: *mut u64) -> u64 {
    let seg = std::slice::from_raw_parts(seg, n_occ as usize);
    let prot = std::slice::from_raw_parts(prot, n_occ as usize);
    let j = match join(seg, prot, n_seg as usize, frac, floor, max_np as usize, k_win as usize, threads as usize,
                       max_bytes, None) {
        Ok(j) => j,
        Err(JoinError::Edges(b)) => {
            *stats = b;
            return u64::MAX;
        }
    };
    let m = average_linkage(n_seg as usize, &j.edges);
    for (k, &(a, b, h)) in m.iter().enumerate() {
        *out_a.add(k) = a;
        *out_b.add(k) = b;
        *out_h.add(k) = h;
    }
    *stats = j.kept;
    *stats.add(1) = j.work;
    *stats.add(2) = j.edges.len() as u64;
    *stats.add(3) = j.buckets as u64;
    m.len() as u64
}

/// C ABI: as `sj_tree`, with the vertical rule: lo / hi per occurrence, the profile of each window
/// (n_seg values) and the overlap fraction vov.
///
/// # Safety
/// As `sj_tree`; lo, hi point to n_occ values, prof to n_seg.
#[no_mangle]
pub unsafe extern "C" fn sj_tree_vertical(n_occ: u64, seg: *const u32, prot: *const u32, lo: *const u32,
                                          hi: *const u32, prof: *const u32, vov: f32, n_seg: u32, frac: f64,
                                          floor: f32, max_np: u32, k_win: u32, threads: u32, max_bytes: u64,
                                          out_a: *mut u32, out_b: *mut u32, out_h: *mut f32,
                                          stats: *mut u64) -> u64 {
    let n = n_occ as usize;
    let seg = std::slice::from_raw_parts(seg, n);
    let prot = std::slice::from_raw_parts(prot, n);
    let v = Vertical { lo: std::slice::from_raw_parts(lo, n), hi: std::slice::from_raw_parts(hi, n),
                       prof_of_seg: std::slice::from_raw_parts(prof, n_seg as usize), vov };
    let j = match join(seg, prot, n_seg as usize, frac, floor, max_np as usize, k_win as usize, threads as usize,
                       max_bytes, Some(v)) {
        Ok(j) => j,
        Err(JoinError::Edges(b)) => {
            *stats = b;
            return u64::MAX;
        }
    };
    let m = average_linkage(n_seg as usize, &j.edges);
    for (k, &(a, b, h)) in m.iter().enumerate() {
        *out_a.add(k) = a;
        *out_b.add(k) = b;
        *out_h.add(k) = h;
    }
    *stats = j.kept;
    *stats.add(1) = j.work;
    *stats.add(2) = j.edges.len() as u64;
    *stats.add(3) = j.buckets as u64;
    m.len() as u64
}

/// Per internal node of a merge list (node n + i for merge i): its children (node ids), the
/// estimated Jaccard of the children's protein sets (bottom-k sketches of protein hashes), the
/// number of distinct origin profiles under it (capped at `cap`) and of windows.
pub struct Annot {
    pub left: Vec<u32>,
    pub right: Vec<u32>,
    pub jac: Vec<f32>,
    pub nprof: Vec<u32>,
    pub nwin: Vec<u32>,
}

fn bottom_k_union(a: &[u32], b: &[u32], k: usize) -> (Vec<u32>, usize) {
    // a, b sorted, distinct; returns the k smallest of the union and how many of them are in both
    let (mut i, mut j, mut out, mut both) = (0, 0, Vec::with_capacity(k), 0);
    while out.len() < k && (i < a.len() || j < b.len()) {
        if j >= b.len() || (i < a.len() && a[i] < b[j]) {
            out.push(a[i]);
            i += 1;
        } else if i >= a.len() || b[j] < a[i] {
            out.push(b[j]);
            j += 1;
        } else {
            out.push(a[i]);
            both += 1;
            i += 1;
            j += 1;
        }
    }
    (out, both)
}

pub fn annotate(n: usize, merges: &[(u32, u32, f32)], seg: &[u32], prot: &[u32], prof_of_seg: &[u32],
                k: usize, cap: usize) -> Annot {
    // leaf sketches: the k smallest protein hashes per window
    let mut sk: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (&s, &p) in seg.iter().zip(prot) {
        sk[s as usize].push((phash(p) >> 21) as u32);
    }
    for v in sk.iter_mut() {
        v.sort_unstable();
        v.dedup();
        v.truncate(k);
    }
    let mut pr: Vec<Vec<u32>> = (0..n).map(|i| vec![prof_of_seg[i]]).collect();
    let mut nw = vec![1u32; n];
    let mut cur: Vec<u32> = (0..n as u32).collect(); // cluster representative -> node id
    let m = merges.len();
    let mut out = Annot { left: Vec::with_capacity(m), right: Vec::with_capacity(m), jac: Vec::with_capacity(m),
                          nprof: Vec::with_capacity(m), nwin: Vec::with_capacity(m) };
    for (i, &(a, b, _)) in merges.iter().enumerate() {
        let (a, b) = (a as usize, b as usize);
        let (u, both) = bottom_k_union(&sk[a], &sk[b], k);
        out.jac.push(if u.is_empty() { 0.0 } else { both as f32 / u.len() as f32 });
        sk[a] = u;
        sk[b] = Vec::new();
        let mut p = std::mem::take(&mut pr[a]);
        p.extend_from_slice(&pr[b]);
        p.sort_unstable();
        p.dedup();
        p.truncate(cap);
        pr[b] = Vec::new();
        out.nprof.push(p.len() as u32);
        pr[a] = p;
        nw[a] += nw[b];
        out.nwin.push(nw[a]);
        out.left.push(cur[a]);
        out.right.push(cur[b]);
        cur[a] = (n + i) as u32;
    }
    out
}

/// C ABI for `annotate`; out_* hold n_merge values.
///
/// # Safety
/// Pointers hold the stated counts.
#[no_mangle]
pub unsafe extern "C" fn sj_annotate(n_seg: u32, n_merge: u64, ma: *const u32, mb: *const u32, mh: *const f32,
                                     n_occ: u64, seg: *const u32, prot: *const u32, prof: *const u32,
                                     k: u32, cap: u32, out_left: *mut u32, out_right: *mut u32,
                                     out_jac: *mut f32, out_nprof: *mut u32, out_nwin: *mut u32) {
    let nm = n_merge as usize;
    let a = std::slice::from_raw_parts(ma, nm);
    let b = std::slice::from_raw_parts(mb, nm);
    let h = std::slice::from_raw_parts(mh, nm);
    let merges: Vec<(u32, u32, f32)> = (0..nm).map(|i| (a[i], b[i], h[i])).collect();
    let seg = std::slice::from_raw_parts(seg, n_occ as usize);
    let prot = std::slice::from_raw_parts(prot, n_occ as usize);
    let prof = std::slice::from_raw_parts(prof, n_seg as usize);
    let r = annotate(n_seg as usize, &merges, seg, prot, prof, k as usize, cap as usize);
    for i in 0..nm {
        *out_left.add(i) = r.left[i];
        *out_right.add(i) = r.right[i];
        *out_jac.add(i) = r.jac[i];
        *out_nprof.add(i) = r.nprof[i];
        *out_nwin.add(i) = r.nwin[i];
    }
}

/// C ABI for `window_bottom`; out_kth, out_m hold n_seg values.
///
/// # Safety
/// seg, prot point to n_occ values; out_* to n_seg.
#[no_mangle]
pub unsafe extern "C" fn sj_window_bottom(n_occ: u64, seg: *const u32, prot: *const u64, n_seg: u32, k: u32,
                                          threads: u32, out_kth: *mut u64, out_m: *mut u64) {
    let seg = std::slice::from_raw_parts(seg, n_occ as usize);
    let prot = std::slice::from_raw_parts(prot, n_occ as usize);
    let (kth, m) = window_bottom(seg, prot, n_seg as usize, k as usize, threads as usize);
    std::ptr::copy_nonoverlapping(kth.as_ptr(), out_kth, n_seg as usize);
    std::ptr::copy_nonoverlapping(m.as_ptr(), out_m, n_seg as usize);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_counts_shared_proteins() {
        // windows 0, 1 share proteins 10, 11; window 2 has only protein 11
        let seg = [0, 1, 0, 1, 2];
        let prot = [10, 10, 11, 11, 11];
        let j = join(&seg, &prot, 3, 1.0, 0.0, 0, 0, 2, u64::MAX, None).unwrap();
        // a tiny key budget forces one bucket per window, with the same edges
        let jb = join(&seg, &prot, 3, 1.0, 0.0, 0, 0, 2, 300, None).unwrap();
        assert!(jb.buckets > 1);
        let mut eb = jb.edges.clone();
        eb.sort_by_key(|x| (x.0, x.1));
        assert_eq!(eb, vec![(0, 1, 1.0), (0, 2, 0.5), (1, 2, 0.5)]);
        assert!(join(&seg, &prot, 3, 1.0, 0.0, 0, 0, 2, 100, None).is_err()); // edges over the limit
        let mut e = j.edges.clone();
        e.sort_by_key(|x| (x.0, x.1));
        assert_eq!(e, vec![(0, 1, 1.0), (0, 2, 0.5), (1, 2, 0.5)]);
        assert_eq!(j.work, 1 + 3);
    }

    #[test]
    fn vertical_needs_overlap_and_other_profile() {
        // protein 10: windows 0 (profile 0) and 1 (profile 1) on the same residues; window 2
        // (profile 0) next to window 0 (no overlap), window 3 (profile 1) overlapping 0 by 20%
        let seg = [0, 1, 2, 3];
        let prot = [10, 10, 10, 10];
        let lo = [1, 3, 41, 33];
        let hi = [40, 42, 80, 72];
        let prof = [0, 1, 0, 1];
        let v = Vertical { lo: &lo, hi: &hi, prof_of_seg: &prof, vov: 0.75 };
        let mut e = join(&seg, &prot, 4, 1.0, 0.0, 0, 0, 1, u64::MAX, Some(v)).unwrap().edges;
        e.sort_by_key(|x| (x.0, x.1));
        // 0-1: other profile, 95% overlap; 2-3: other profile, 32 of 40 = 80%; 1-3: 25%: no;
        // 0-2 same profile: no
        assert_eq!(e, vec![(0, 1, 1.0), (2, 3, 1.0)]);
    }

    /// All-pairs vertical join with an optional bottom-k sample, written the obvious way.
    fn brute(seg: &[u32], prot: &[u32], lo: &[u32], hi: &[u32], prof: &[u32], n: usize, k: usize)
             -> Vec<(u32, u32, f32)> {
        let mut occ: Vec<(u32, u32, u32, u32)> = (0..seg.len()).map(|i| (prot[i], seg[i], lo[i], hi[i])).collect();
        occ.sort_unstable();
        occ.dedup();
        let mut thr = vec![u64::MAX; n];
        if k > 0 {
            for s in 0..n {
                let mut h: Vec<u64> = occ.iter().filter(|o| o.1 as usize == s).map(|o| phash(o.0)).collect();
                h.sort_unstable();
                h.dedup();
                if h.len() > k {
                    thr[s] = h[k - 1];
                }
            }
            occ.retain(|o| phash(o.0) <= thr[o.1 as usize]);
        }
        let mut cnt: HashMap<(u32, u32), u32> = HashMap::new();
        for x in &occ {
            for y in &occ {
                if x.0 != y.0 || x.1 >= y.1 || prof[x.1 as usize] == prof[y.1 as usize] {
                    continue;
                }
                let ov = x.3.min(y.3) as i64 - x.2.max(y.2) as i64 + 1;
                let short = (x.3 - x.2).min(y.3 - y.2) as i64 + 1;
                if ov as f32 >= 0.75 * short as f32 {
                    *cnt.entry((x.1, y.1)).or_insert(0) += 1;
                }
            }
        }
        let size_at = |s: u32, t: u64| occ.iter().filter(|o| o.1 == s && phash(o.0) <= t).count() as u32;
        let mut e: Vec<(u32, u32, f32)> = cnt.into_iter().map(|((a, b), c)| {
            let t = thr[a as usize].min(thr[b as usize]);
            (a, b, c as f32 / (size_at(a, t) + size_at(b, t) - c) as f32)
        }).collect();
        e.sort_by_key(|x| (x.0, x.1));
        e
    }

    #[test]
    fn sweep_and_bottom_k_match_brute_force() {
        let mut r = 12345u64;
        let mut next = |m: u32| {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((r >> 33) % m as u64) as u32
        };
        for trial in 0..40 {
            let (n, np, m) = (30, 40, 600);
            let prof: Vec<u32> = (0..n as u32).map(|s| s / 3).collect();
            let (mut seg, mut prot, mut lo, mut hi) = (vec![], vec![], vec![], vec![]);
            for _ in 0..m {
                let l = 1 + next(300);
                seg.push(next(n as u32));
                prot.push(1000 + next(np));
                lo.push(l);
                hi.push(l + 20 + next(60));
            }
            let v = Vertical { lo: &lo, hi: &hi, prof_of_seg: &prof, vov: 0.75 };
            for k in [0usize, 3, 8, 1000] {
                // a small key budget: several buckets
                let j = join(&seg, &prot, n, 1.0, 0.0, 0, k, 3, 40_000 + trial * 1000, Some(v)).unwrap();
                assert!(j.buckets > 1 || k > 0, "trial {trial}: one bucket");
                let mut e = j.edges;
                e.sort_by_key(|x| (x.0, x.1));
                let b = brute(&seg, &prot, &lo, &hi, &prof, n, k);
                assert_eq!(e.len(), b.len(), "trial {trial} k {k}");
                for (x, y) in e.iter().zip(&b) {
                    assert!(x.0 == y.0 && x.1 == y.1 && (x.2 - y.2).abs() < 1e-6, "trial {trial} k {k}");
                }
                if k == 1000 {
                    assert_eq!(b, brute(&seg, &prot, &lo, &hi, &prof, n, 0)); // k above every window: exact
                }
            }
        }
    }

    #[test]
    fn window_bottom_matches_sorting() {
        let mut r = 7u64;
        let mut next = |m: u64| {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (r >> 33) % m
        };
        let (n, k) = (50usize, 7usize);
        let seg: Vec<u32> = (0..3000).map(|_| next(n as u64) as u32).collect();
        let prot: Vec<u64> = (0..3000).map(|_| next(200) + (1 << 33)).collect(); // repeats; ids past 2^32
        for t in [1, 3, 8] {
            let (kth, m) = window_bottom(&seg, &prot, n, k, t);
            for s in 0..n {
                let mut h: Vec<u64> = seg.iter().zip(&prot).filter(|x| *x.0 as usize == s)
                    .map(|x| x.1.wrapping_mul(MIX) >> 11).collect();
                h.sort_unstable();
                h.dedup();
                assert_eq!(m[s], h.len() as u64);
                assert_eq!(kth[s], if h.len() >= k { h[k - 1] } else { u64::MAX });
            }
        }
    }

    #[test]
    fn annotate_children_and_overlap() {
        // windows 0, 1 share proteins 1..4; window 2 (another profile) has 3..6
        let seg = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2];
        let prot = [1, 2, 3, 4, 1, 2, 3, 4, 3, 4, 5, 6];
        let prof = [0, 0, 1];
        let merges = [(0, 1, 0.0), (0, 2, 0.5)];
        let r = annotate(3, &merges, &seg, &prot, &prof, 64, 8);
        assert_eq!((r.left.clone(), r.right.clone()), (vec![0, 3], vec![1, 2]));
        assert!((r.jac[0] - 1.0).abs() < 1e-6 && (r.jac[1] - 2.0 / 6.0).abs() < 1e-6);
        assert_eq!((r.nprof.clone(), r.nwin.clone()), (vec![1, 2], vec![2, 3]));
    }

    #[test]
    fn linkage_matches_upgma() {
        // two tight pairs joined weakly; one isolated point
        let e = [(0, 1, 0.9), (2, 3, 0.8), (1, 2, 0.4)];
        let m = average_linkage(5, &e);
        assert_eq!(m.len(), 4);
        let h: Vec<f32> = m.iter().map(|x| x.2).collect();
        assert!((h[0] - 0.1).abs() < 1e-6 && (h[1] - 0.2).abs() < 1e-6);
        assert!((h[2] - 0.9).abs() < 1e-6); // average of 0.4 over 4 pairs = 0.1 similarity
        assert_eq!(h[3], 1.0);
    }
}
