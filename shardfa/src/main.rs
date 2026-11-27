//! shardfa: stages.py shard-proteins, compiled. FASTA (plain, or gzip by its .gz name, decompressed on its own thread)
//! to two-line shards of `--per` proteins (or `--shards` equal ones: a counting pass first), keeping the proteins
//! stages.py keeps: `--sample f` by blake2b-8 of the name below f * 2^64, `--exclude` by the bit of its MGYP number in
//! an exclusion bitmap (exclude.npz). Byte-identical shards to the Python stage. Prints `path<TAB>n` per shard.
//!   shardfa --proteins F --out D --prefix shard_ (--per N | --shards S) [--sample f] [--exclude X.npz]
use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver};

const CHUNK: usize = 4 << 20;

/// Reads what the decompression thread sends.
struct ChanReader {
    rx: Receiver<io::Result<Vec<u8>>>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for ChanReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        while self.pos == self.buf.len() {
            match self.rx.recv() {
                Ok(chunk) => (self.buf, self.pos) = (chunk?, 0),
                Err(_) => return Ok(0), // the thread is done
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn open(path: &Path) -> io::Result<Box<dyn BufRead>> {
    let f = File::open(path)?;
    if !path.to_string_lossy().ends_with(".gz") {
        return Ok(Box::new(BufReader::with_capacity(CHUNK, f)));
    }
    let (tx, rx) = sync_channel(8);
    std::thread::spawn(move || {
        let mut gz = flate2::read::MultiGzDecoder::new(BufReader::with_capacity(CHUNK, f));
        loop {
            let mut chunk = vec![0u8; CHUNK];
            let mut n = 0;
            while n < CHUNK {
                match gz.read(&mut chunk[n..]) {
                    Ok(0) => break,
                    Ok(k) => n += k,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            }
            if n == 0 {
                return;
            }
            chunk.truncate(n);
            if tx.send(Ok(chunk)).is_err() {
                return;
            }
        }
    });
    Ok(Box::new(BufReader::with_capacity(CHUNK, ChanReader { rx, buf: Vec::new(), pos: 0 })))
}

/// Each record as (header without its line end, sequence with every line's surrounding whitespace removed).
fn each_record(path: &Path, mut f: impl FnMut(&[u8], &[u8]) -> io::Result<()>) -> io::Result<()> {
    let mut r = open(path)?;
    let (mut line, mut name, mut seq) = (Vec::new(), None::<Vec<u8>>, Vec::new());
    loop {
        line.clear();
        if r.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        if line[0] == b'>' {
            if let Some(n) = name.take() {
                f(&n, &seq)?;
            }
            let mut end = line.len();
            while end > 0 && (line[end - 1] == b'\n' || line[end - 1] == b'\r') {
                end -= 1;
            }
            name = Some(line[..end].to_vec());
            seq.clear();
        } else {
            seq.extend_from_slice(line.trim_ascii());
        }
    }
    if let Some(n) = name {
        f(&n, &seq)?;
    }
    Ok(())
}

fn first_word(header: &[u8]) -> &[u8] {
    let h = &header[1..];
    let h = &h[h.iter().position(|c| !c.is_ascii_whitespace()).unwrap_or(h.len())..];
    &h[..h.iter().position(|c| c.is_ascii_whitespace()).unwrap_or(h.len())]
}

fn name_hash(name: &[u8]) -> u64 {
    let mut h = Blake2bVar::new(8).unwrap();
    h.update(name);
    let mut out = [0u8; 8];
    h.finalize_variable(&mut out).unwrap();
    u64::from_le_bytes(out)
}

/// The bitmap array of an exclude.npz (uint8, one bit per MGYP number, least significant bit first).
fn load_bitmap(path: &Path) -> io::Result<Vec<u8>> {
    let mut z = zip::ZipArchive::new(File::open(path)?).map_err(io::Error::other)?;
    let mut npy = Vec::new();
    z.by_name("bitmap.npy").map_err(io::Error::other)?.read_to_end(&mut npy)?;
    let bad = || io::Error::other(format!("{}: not a uint8 .npy", path.display()));
    if npy.len() < 10 || &npy[..6] != b"\x93NUMPY" {
        return Err(bad());
    }
    let (len, start) = if npy[6] == 1 {
        (u16::from_le_bytes([npy[8], npy[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([npy[8], npy[9], npy[10], npy[11]]) as usize, 12)
    };
    if !String::from_utf8_lossy(&npy[start..start + len]).contains("|u1") {
        return Err(bad());
    }
    Ok(npy.split_off(start + len))
}

struct Keep {
    below: Option<u128>, // sample: keep a hash < this (stages.py's exact int < float comparison)
    bitmap: Option<Vec<u8>>,
}

impl Keep {
    fn kept(&self, header: &[u8]) -> io::Result<bool> {
        let name = first_word(header);
        if let Some(b) = self.below {
            if (name_hash(name) as u128) >= b {
                return Ok(false);
            }
        }
        let Some(bm) = &self.bitmap else { return Ok(true) };
        let digits = name.strip_prefix(b"MGYP").filter(|d| !d.is_empty() && d.iter().all(u8::is_ascii_digit));
        let Some(d) = digits else {
            return Err(io::Error::other(format!(
                "{:?}: exclusion needs MGnify protein names (MGYP + digits)",
                String::from_utf8_lossy(name)
            )));
        };
        let i: u64 = std::str::from_utf8(d).unwrap().parse().map_err(io::Error::other)?;
        let byte = (i >> 3) as usize;
        Ok(byte >= bm.len() || (bm[byte] >> (i & 7)) & 1 == 0)
    }
}

fn main() -> io::Result<()> {
    let (mut proteins, mut out, mut prefix) = (None, None, String::from("shard_"));
    let (mut per, mut shards, mut sample, mut exclude) = (None, None, None, None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut v = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--proteins" => proteins = Some(PathBuf::from(v())),
            "--out" => out = Some(PathBuf::from(v())),
            "--prefix" => prefix = v(),
            "--per" => per = Some(v().parse::<u64>().expect("--per")),
            "--shards" => shards = Some(v().parse::<u64>().expect("--shards")),
            "--sample" => sample = Some(v().parse::<f64>().expect("--sample")),
            "--exclude" => exclude = Some(PathBuf::from(v())),
            _ => panic!("unknown argument {a}"),
        }
    }
    let proteins = proteins.expect("--proteins");
    let out = out.expect("--out");
    std::fs::create_dir_all(&out)?;
    let below = sample.map(|f| {
        let t = f * 2f64.powi(64);
        if t >= 2f64.powi(64) { u128::MAX } else { t.max(0.0).ceil() as u128 }
    });
    let keep = Keep { below, bitmap: exclude.as_deref().map(load_bitmap).transpose()? };

    let per = match (per, shards) {
        (Some(p), _) if p > 0 => p,
        (_, Some(s)) => {
            let mut total = 0u64;
            each_record(&proteins, |h, _| {
                total += keep.kept(h)? as u64;
                Ok(())
            })?;
            total.div_ceil(s)
        }
        _ => panic!("--per or --shards"),
    };
    let mut done: Vec<(String, u64)> = Vec::new();
    let mut o: Option<BufWriter<File>> = None;
    each_record(&proteins, |h, s| {
        if !keep.kept(h)? {
            return Ok(());
        }
        if o.is_none() || done.last().unwrap().1 == per {
            if let Some(mut w) = o.take() {
                w.flush()?;
            }
            let name = format!("{prefix}{}.faa", done.len());
            o = Some(BufWriter::with_capacity(CHUNK, File::create(out.join(&name))?));
            done.push((name, 0));
        }
        let w = o.as_mut().unwrap();
        w.write_all(h)?;
        w.write_all(b"\n")?;
        w.write_all(s)?;
        w.write_all(b"\n")?;
        done.last_mut().unwrap().1 += 1;
        Ok(())
    })?;
    if let Some(mut w) = o {
        w.flush()?;
    }
    let stdout = io::stdout();
    let mut so = stdout.lock();
    for (name, n) in &done {
        writeln!(so, "{name}\t{n}")?;
    }
    Ok(())
}
