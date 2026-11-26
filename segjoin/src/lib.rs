//! segjoin: the segment tree without all-vs-all comparisons.
//!
//! 1. `join`: Jaccard similarity of windows' protein sets, for pairs that share a protein, by an
//!    inverted index (protein -> windows) over a coordinated hash sample of proteins
//!    (FracMinHash: keep a protein if its hash < frac * 2^53, the same proteins for every window).
//!    Cost sum_p n_p^2 over kept proteins; `max_np` caps windows per protein (hot proteins),
//!    keeping the windows with the smallest hashes so the cap is coordinated too. Pair keys are
//!    made in buckets of window-id ranges sized to `max_bytes`, so memory is bounded by the
//!    occurrences (12 B each; 20 B with residue ranges), one bucket's keys and the edges kept
//!    (EDGE_BYTES each).
//!    Vertical mode (`Vertical`): a pair counts on a protein only if the two windows come from
//!    different profiles and their residue ranges overlap by >= vov of the shorter range (homology
//!    only: neighbouring windows of one profile never pair). Same work, same buckets.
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

pub fn phash(x: u32) -> u64 {
    (x as u64).wrapping_mul(MIX) >> 11
}

pub struct Joined {
    pub edges: Vec<(u32, u32, f32)>,
    pub kept: u64,
    pub work: u64,
    pub buckets: u32,
}

/// Bytes the pair keys need for a given pair work (u64 keys, sort, run-length copy).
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

/// Pair keys are produced bucket by bucket: bucket b holds the pairs whose smaller window id lies
/// in a range chosen so each bucket's pair work fits max_bytes. Groups are sorted, so a bucket's
/// pairs in a group start at a contiguous run of positions (no wasted enumeration).
pub fn join(seg: &[u32], prot: &[u32], n_seg: usize, frac: f64, floor: f32, max_np: usize,
            threads: usize, max_bytes: u64, vert: Option<Vertical>) -> Result<Joined, JoinError> {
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
    // groups by protein as CSR (flat window ids, their ranges, offsets), capped
    let mut flat: Vec<u32> = Vec::with_capacity(occ.len());
    let mut rng: Vec<(u32, u32)> = Vec::with_capacity(if vert.is_some() { occ.len() } else { 0 });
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
        off.push(flat.len());
        i = j;
    }
    drop(occ);
    let ng = off.len() - 1;
    let grp = |k: usize| &flat[off[k]..off[k + 1]];
    let mut size = vec![0u32; n_seg];
    let mut work_a = vec![0u64; n_seg]; // pair work by the pair's smaller window
    for k in 0..ng {
        let g = grp(k);
        for (x, &s) in g.iter().enumerate() {
            size[s as usize] += 1;
            work_a[s as usize] += (g.len() - x - 1) as u64;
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
    for k in 0..ng {
        let l = grp(k).len() as u64;
        acc += l * l.saturating_sub(1) / 2;
        if acc >= tper * tb.len() as u64 {
            tb.push(k + 1);
        }
    }
    if *tb.last().unwrap() != ng {
        tb.push(ng);
    }
    let n = n_seg as u64;
    let mut edges = Vec::new();
    for w in cuts.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let parts: Vec<Vec<(u64, u32)>> = std::thread::scope(|sc| {
            let hs: Vec<_> = tb.windows(2).map(|t| {
                let (t0, t1) = (t[0], t[1]);
                let (flat, off, rng) = (&flat, &off, &rng);
                sc.spawn(move || {
                    let mut keys: Vec<u64> = Vec::new();
                    for k in t0..t1 {
                        let g = &flat[off[k]..off[k + 1]];
                        let x0 = g.partition_point(|&s| s < lo);
                        let x1 = g.partition_point(|&s| s < hi);
                        for x in x0..x1 {
                            for (dy, &y) in g[x + 1..].iter().enumerate() {
                                if y == g[x] {
                                    continue; // one window twice on a protein (repeats)
                                }
                                if let Some(v) = vert {
                                    let (a, b) = (rng[off[k] + x], rng[off[k] + x + 1 + dy]);
                                    let ov = a.1.min(b.1) as i64 - a.0.max(b.0) as i64 + 1;
                                    let short = (a.1 - a.0).min(b.1 - b.0) as i64 + 1;
                                    if v.prof_of_seg[g[x] as usize] == v.prof_of_seg[y as usize]
                                        || (ov as f32) < v.vov * short as f32 {
                                        continue;
                                    }
                                }
                                keys.push(g[x] as u64 * n + y as u64); // sorted: g[x] <= y
                            }
                        }
                    }
                    keys.sort_unstable();
                    rle(&keys)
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
            let (a, b) = ((key / n) as u32, (key % n) as u32);
            let j = c as f32 / (size[a as usize] + size[b as usize] - c) as f32;
            if j > floor {
                edges.push((a, b, j));
            }
        }
        if edges.len() as u64 * EDGE_BYTES > max_bytes {
            return Err(JoinError::Edges(edges.len() as u64 * EDGE_BYTES));
        }
    }
    Ok(Joined { edges, kept: flat.len() as u64, work, buckets: (cuts.len() - 1) as u32 })
}

fn rle(keys: &[u64]) -> Vec<(u64, u32)> {
    let mut out: Vec<(u64, u32)> = Vec::new();
    for &k in keys {
        match out.last_mut() {
            Some(last) if last.0 == k => last.1 += 1,
            _ => out.push((k, 1)),
        }
    }
    out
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

/// C ABI: build the tree. out_a / out_b / out_h hold n_seg - 1 merges; stats[0..3] = occurrences
/// kept, pair work, edges above the floor, buckets. Returns the number of merges written, or
/// u64::MAX if the edges would need more than max_bytes (stats[0] then holds the estimate).
///
/// # Safety
/// seg and prot point to n_occ values; out_* to n_seg - 1 values; stats to 4.
#[no_mangle]
pub unsafe extern "C" fn sj_tree(n_occ: u64, seg: *const u32, prot: *const u32, n_seg: u32,
                                 frac: f64, floor: f32, max_np: u32, threads: u32, max_bytes: u64,
                                 out_a: *mut u32, out_b: *mut u32, out_h: *mut f32,
                                 stats: *mut u64) -> u64 {
    let seg = std::slice::from_raw_parts(seg, n_occ as usize);
    let prot = std::slice::from_raw_parts(prot, n_occ as usize);
    let j = match join(seg, prot, n_seg as usize, frac, floor, max_np as usize, threads as usize, max_bytes, None) {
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
                                          floor: f32, max_np: u32, threads: u32, max_bytes: u64,
                                          out_a: *mut u32, out_b: *mut u32, out_h: *mut f32,
                                          stats: *mut u64) -> u64 {
    let n = n_occ as usize;
    let seg = std::slice::from_raw_parts(seg, n);
    let prot = std::slice::from_raw_parts(prot, n);
    let v = Vertical { lo: std::slice::from_raw_parts(lo, n), hi: std::slice::from_raw_parts(hi, n),
                       prof_of_seg: std::slice::from_raw_parts(prof, n_seg as usize), vov };
    let j = match join(seg, prot, n_seg as usize, frac, floor, max_np as usize, threads as usize, max_bytes,
                       Some(v)) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_counts_shared_proteins() {
        // windows 0, 1 share proteins 10, 11; window 2 has only protein 11
        let seg = [0, 1, 0, 1, 2];
        let prot = [10, 10, 11, 11, 11];
        let j = join(&seg, &prot, 3, 1.0, 0.0, 0, 2, u64::MAX, None).unwrap();
        // a tiny key budget forces one bucket per window, with the same edges
        let jb = join(&seg, &prot, 3, 1.0, 0.0, 0, 2, 300, None).unwrap();
        assert!(jb.buckets > 1);
        let mut eb = jb.edges.clone();
        eb.sort_by_key(|x| (x.0, x.1));
        assert_eq!(eb, vec![(0, 1, 1.0), (0, 2, 0.5), (1, 2, 0.5)]);
        assert!(join(&seg, &prot, 3, 1.0, 0.0, 0, 2, 100, None).is_err()); // edges over the limit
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
        let mut e = join(&seg, &prot, 4, 1.0, 0.0, 0, 1, u64::MAX, Some(v)).unwrap().edges;
        e.sort_by_key(|x| (x.0, x.1));
        // 0-1: other profile, 95% overlap; 2-3: other profile, 32 of 40 = 80%; 1-3: 25%: no;
        // 0-2 same profile: no
        assert_eq!(e, vec![(0, 1, 1.0), (2, 3, 1.0)]);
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
