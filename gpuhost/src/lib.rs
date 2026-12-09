//! Host-side helpers for explore/gpuclust.py, called through ctypes. All work is parallel (rayon).
//! - Key sets: sorted, unique u64 arrays (accepted pairs, banded edges): uniq, merge, seen.
//! - prep: an MMseqs2 sequence DB (plain or --compressed 1, one data file or several) to residue codes, without
//!   convert2fasta: index_count, index_read, fill.
use memmap2::Mmap;
use rayon::prelude::*;
use std::ffi::CStr;
use std::fs::File;
use std::os::raw::c_char;
use std::slice;

/// Sort keys in place and drop repeats; returns how many are kept (at the front).
#[no_mangle]
pub unsafe extern "C" fn uniq(p: *mut u64, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let a = slice::from_raw_parts_mut(p, n);
    a.par_sort_unstable();
    let mut w = 1;
    for r in 1..n {
        if a[r] != a[w - 1] {
            a[w] = a[r];
            w += 1;
        }
    }
    w
}

/// The union of two sorted, unique arrays into out (room for na + nb); returns its length.
#[no_mangle]
pub unsafe extern "C" fn merge(a: *const u64, na: usize, b: *const u64, nb: usize, out: *mut u64) -> usize {
    let (a, b) = (slice::from_raw_parts(a, na), slice::from_raw_parts(b, nb));
    let o = slice::from_raw_parts_mut(out, na + nb);
    let (mut i, mut j, mut w) = (0, 0, 0);
    while i < na && j < nb {
        let (x, y) = (a[i], b[j]);
        o[w] = x.min(y);
        i += (x <= y) as usize;
        j += (y <= x) as usize;
        w += 1;
    }
    o[w..w + na - i].copy_from_slice(&a[i..]);
    w += na - i;
    o[w..w + nb - j].copy_from_slice(&b[j..]);
    w + nb - j
}

/// hit[k] = 1 where keys[k] is in the sorted array c (other hits left as they are).
#[no_mangle]
pub unsafe extern "C" fn seen(c: *const u64, nc: usize, keys: *const u64, nk: usize, hit: *mut u8) {
    let c = slice::from_raw_parts(c, nc);
    let k = slice::from_raw_parts(keys, nk);
    let h = slice::from_raw_parts_mut(hit, nk);
    h.par_iter_mut().zip(k.par_iter()).for_each(|(h, k)| {
        if c.binary_search(k).is_ok() {
            *h = 1;
        }
    });
}

unsafe fn map(path: *const c_char) -> Option<Mmap> {
    let f = File::open(CStr::from_ptr(path).to_str().ok()?).ok()?;
    if f.metadata().ok()?.len() == 0 {
        return None;
    }
    Mmap::map(&f).ok()
}

/// The file's lines split into about `parts` pieces at line ends: (start, end) byte ranges.
fn pieces(d: &[u8], parts: usize) -> Vec<(usize, usize)> {
    let mut cuts = vec![0];
    for p in 1..parts {
        let mut c = d.len() * p / parts;
        while c < d.len() && d[c - 1] != b'\n' {
            c += 1;
        }
        if c > *cuts.last().unwrap() {
            cuts.push(c);
        }
    }
    cuts.push(d.len());
    cuts.windows(2).map(|w| (w[0], w[1])).filter(|(a, b)| b > a).collect()
}

/// The number of entries (lines) of an MMseqs2 .index; -1 if it can't be read.
#[no_mangle]
pub unsafe extern "C" fn index_count(path: *const c_char) -> i64 {
    match map(path) {
        None => 0,
        Some(m) => {
            let n = m.par_iter().filter(|&&b| b == b'\n').count();
            (n + (m.last() != Some(&b'\n')) as usize) as i64
        }
    }
}

/// Read an MMseqs2 .index (key, offset, length per line) into keys, offs, lens (n each); 0, or -1 on a bad line.
#[no_mangle]
pub unsafe extern "C" fn index_read(path: *const c_char, keys: *mut i64, offs: *mut u64, lens: *mut u64, n: usize) -> i64 {
    let m = match map(path) {
        None => return if n == 0 { 0 } else { -1 },
        Some(m) => m,
    };
    let ps = pieces(&m, rayon::current_num_threads() * 4);
    let counts: Vec<usize> = ps.par_iter().map(|&(a, b)| {
        let k = m[a..b].iter().filter(|&&c| c == b'\n').count();
        k + (m[b - 1] != b'\n') as usize
    }).collect();
    if counts.iter().sum::<usize>() != n {
        return -1;
    }
    let (keys, offs, lens) = (slice::from_raw_parts_mut(keys, n), slice::from_raw_parts_mut(offs, n), slice::from_raw_parts_mut(lens, n));
    let mut rest = (keys, offs, lens);
    let mut jobs = Vec::new();
    for (&(a, b), &c) in ps.iter().zip(&counts) {
        let (k, kr) = std::mem::take(&mut rest.0).split_at_mut(c);
        let (o, or) = std::mem::take(&mut rest.1).split_at_mut(c);
        let (l, lr) = std::mem::take(&mut rest.2).split_at_mut(c);
        rest = (kr, or, lr);
        jobs.push((a, b, k, o, l));
    }
    let bad = jobs.into_par_iter().map(|(a, b, k, o, l)| {
        for (i, line) in m[a..b].split(|&c| c == b'\n').filter(|s| !s.is_empty()).enumerate() {
            let mut f = line.split(|&c| c == b'\t').map(|s| std::str::from_utf8(s).ok().and_then(|s| s.trim().parse::<u64>().ok()));
            match (f.next().flatten(), f.next().flatten(), f.next().flatten()) {
                (Some(x), Some(y), Some(z)) if i < k.len() => {
                    k[i] = x as i64;
                    o[i] = y;
                    l[i] = z;
                }
                _ => return true,
            }
        }
        false
    }).any(|b| b);
    if bad { -1 } else { 0 }
}

/// The residues of each entry (in index order) into x (n rows of width w): codes lut[byte], the rest of the row pad;
/// each sequence's length into len. paths: the DB's data files (name, or name.0, name.1, ...), whose offsets run on
/// across files; compressed: the DB's dbtype has the compressed bit (each entry: u32 size, then a zstd frame and a 0
/// byte, or the plain residues and 0xff). Returns 0, or 1 + the first entry that can't be read or is longer than w.
#[no_mangle]
pub unsafe extern "C" fn fill(paths: *const *const c_char, nfiles: usize, compressed: i32, offs: *const u64, lens: *const u64,
                              n: usize, w: usize, lut: *const u8, pad: u8, x: *mut u8, len: *mut i32) -> i64 {
    let mut maps = Vec::new();
    let mut starts = Vec::new();
    let mut at = 0u64;
    for p in slice::from_raw_parts(paths, nfiles) {
        match map(*p) {
            Some(m) => {
                starts.push(at);
                at += m.len() as u64;
                maps.push(m);
            }
            None => return 1,
        }
    }
    let (offs, lens, lut) = (slice::from_raw_parts(offs, n), slice::from_raw_parts(lens, n), slice::from_raw_parts(lut, 256));
    let x = slice::from_raw_parts_mut(x, n * w);
    let len = slice::from_raw_parts_mut(len, n);
    let rows = 1 << 14;
    let bad = x.par_chunks_mut(rows * w).zip(len.par_chunks_mut(rows)).enumerate().map(|(c, (xr, lr))| {
        let mut dz = zstd::bulk::Decompressor::new().ok();
        let mut buf: Vec<u8>;
        for (r, (row, l)) in xr.chunks_mut(w).zip(lr.iter_mut()).enumerate() {
            let i = c * rows + r;
            let f = starts.partition_point(|&s| s <= offs[i]) - 1;
            let d = &maps[f][(offs[i] - starts[f]) as usize..];
            let raw: &[u8] = if compressed != 0 {
                if d.len() < 4 {
                    return Some(i);
                }
                let cs = u32::from_le_bytes([d[0], d[1], d[2], d[3]]) as usize;
                if d.len() < 5 + cs {
                    return Some(i);
                }
                if d[4 + cs] == 0 {  // a zstd frame
                    match dz.as_mut().and_then(|z| z.decompress(&d[4..4 + cs], lens[i] as usize + 1).ok()) {
                        Some(v) => {
                            buf = v;
                            &buf
                        }
                        None => return Some(i),
                    }
                } else {
                    &d[4..4 + cs]
                }
            } else {
                &d[..(lens[i] as usize).min(d.len())]
            };
            let s = raw.iter().position(|&b| b == b'\n' || b == 0).unwrap_or(raw.len());
            if s > w {
                return Some(i);
            }
            for (o, &b) in row.iter_mut().zip(&raw[..s]) {
                *o = lut[b as usize];
            }
            row[s..].fill(pad);
            *l = s as i32;
        }
        None
    }).flatten().min();  // the first bad entry, if any
    match bad {
        Some(i) => 1 + i as i64,
        None => 0,
    }
}
