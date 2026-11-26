"""Short families and short proteins: how do 50-column weefams handle them?

Usage: uv run python explore/shortfams.py run      # writes data/phase4/shortfams.pkl
       uv run python explore/shortfams.py report

Pfam is the reference here, not the target (the aim is profiles that work in kfpfam). Pfam-A models
shorter than 50 columns (CANDIDATES drawn at random) are searched at their own GA against the first
N_PROT sample proteins; families with >= MIN_MEMBERS envelopes are kept (at most MAX_FAMS, spread over
length bins). Members = Pfam envelopes, split train / held-out by protein hash as fixedlen.py.
Profiles per family, built from <= 300 training envelopes:
- pad50: 50 residues around each envelope centre (clipped at protein ends), 50 most informative
  contiguous columns: the fixed-length weefam;
- native: the envelope itself, at most 50 columns kept: a short weefam (length = the family's span);
- pfam: the Pfam model (reference; members are its own hits, so its recall is ~1 by construction).
Scored with fixedlen._score: held-out envelopes found at the profile's own GA (max of top reversed
decoy, E = 0.01 at Z = 1e9), by protein length; residues outside the envelope; other proteins above GA.
"""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
from pathlib import Path

import numpy as np
import pyhmmer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
sys.path.insert(0, str(ROOT / "explore"))
import fixedlen as fl  # noqa: E402
from boundaries import ALPH, SAMPLE  # noqa: E402

PFAM = Path.home() / "Documents" / "kfpfam" / "data" / "pfam" / "Pfam-A.hmm"
OUT = ROOT / "data" / "phase4" / "shortfams.pkl"
N_PROT, CANDIDATES, MIN_MEMBERS, MAX_FAMS, MAX_TRAIN = 1_000_000, None, 100, 90, 300
LBINS = ((0, 34), (35, 49), (50, 99), (100, 10**9))
FBINS = ((7, 25), (26, 35), (36, 49))
G = fl.G


def read_proteins(n):
    names, seqs, name, buf = [], [], None, []
    with open(SAMPLE) as f:
        for ln in f:
            if ln[0] == ">":
                if name is not None:
                    names.append(name)
                    seqs.append("".join(buf))
                    if len(names) == n:
                        break
                name, buf = ln[1:].split()[0], []
            else:
                buf.append(ln.strip())
    return names, seqs


def _fam(job):
    acc, hmm, env = job  # env: list of (protein, from, to)
    seqs = G["seqs"]
    rows = [(p, a, b, (a + b) / 2) for p, a, b in env]
    tr = sorted((r for r in rows if fl.train(r[0])), key=lambda r: fl.hkey(r[0]))[:MAX_TRAIN]
    out = {"acc": acc, "M": hmm.M, "n": len(rows), "lens": {p: len(seqs[p]) for p, *_ in rows}}
    if len(tr) < 5:
        return out
    G["pfam"] = {}
    for p, a, b, _ in rows:
        G["pfam"].setdefault(p, []).append((a, b, acc))
    pad = [seqs[p][s - 1:e] for p, a, b, c in tr for s, e in [fl.fixed_seg(c, len(seqs[p]), 50)]]
    nat = [seqs[p][a - 1:b] for p, a, b, c in tr]
    out["pad50"] = fl._score(fl.build_trim(pad, by="re", width=50), rows)
    out["native"] = fl._score(fl.build_trim(nat, by="re", width=50), rows)
    out["pfam"] = fl._score(hmm, rows)
    return out


def run(_):
    rng = np.random.default_rng(0)
    with pyhmmer.plan7.HMMFile(PFAM) as f:
        short = [h for h in f if h.M < 50]
    pick = short if CANDIDATES is None else [short[i] for i in sorted(rng.choice(len(short), CANDIDATES, replace=False))]
    print(f"{len(short):,} Pfam models < 50 columns; searching {len(pick)}", flush=True)
    names, seqs = read_proteins(N_PROT)
    dig = [pyhmmer.easel.TextSequence(name=nm, sequence=s).digitize(ALPH) for nm, s in zip(names, seqs)]
    block = pyhmmer.easel.DigitalSequenceBlock(ALPH, dig)
    idx = {nm: i for i, nm in enumerate(names)}
    env = {}
    for hmm, hits in zip(pick, pyhmmer.hmmsearch(pick, block, cpus=8, bit_cutoffs="gathering")):
        acc = hmm.accession
        for h in hits.included:
            for d in h.domains.included:
                env.setdefault(acc, []).append((idx[h.name], d.env_from, d.env_to))
    by_acc = {h.accession: h for h in pick}
    ok = [a for a in env if len(env[a]) >= MIN_MEMBERS]
    fams = []
    for lo, hi in FBINS:
        b = [a for a in ok if lo <= by_acc[a].M <= hi]
        fams += [b[i] for i in sorted(rng.choice(len(b), min(MAX_FAMS // len(FBINS), len(b)), replace=False))]
    print(f"{len(ok)} with >= {MIN_MEMBERS} envelopes in {N_PROT:,} proteins; testing {len(fams)}", flush=True)
    pk = rng.choice(len(names), fl.DECOYS + fl.OTHERS, replace=False)
    G.update(seqs=seqs, dig=dig, names=names,
             decoys=[pyhmmer.easel.TextSequence(name=f"rev_{names[p]}", sequence=seqs[p][::-1]).digitize(ALPH)
                     for p in pk[:fl.DECOYS]],
             decoy_names=[f"rev_{names[p]}" for p in pk[:fl.DECOYS]],
             others=[dig[p] for p in pk[fl.DECOYS:]], other_names=[names[p] for p in pk[fl.DECOYS:]])
    del block
    res = []
    with ProcessPoolExecutor(fl.PROCS, mp_context=mp.get_context("fork")) as pool:  # raises if a worker dies; Pool hangs
        for r in pool.map(_fam, [(a, by_acc[a], env[a]) for a in fams]):
            res.append(r)
    pickle.dump({"res": res, "n_short": len(short), "n_ok": len(ok), "lens": [len(s) for s in seqs]}, open(OUT, "wb"))


def report(_):
    d = pickle.load(open(OUT, "rb"))
    res = [r for r in d["res"] if "pfam" in r]
    lens = np.array(d["lens"])
    print(f"{d['n_short']:,} Pfam models < 50 columns; {d["n_ok"]} of {CANDIDATES or d["n_short"]} searched have >= {MIN_MEMBERS} "
          f"members in {N_PROT:,} proteins ({(lens < 50).mean():.2f} of them < 50 aa); {len(res)} families tested")
    ms = ("pad50", "native", "pfam")
    print("Median held-out recall at the profile's own GA [share of families < 0.5]; profile length; outside >= 10")
    print(f"{'Pfam length':>11} {'fams':>4} " + " ".join(f"{m:>22}" for m in ms))
    for lo, hi in FBINS:
        b = [r for r in res if lo <= r["M"] <= hi]
        if not b:
            continue
        cells = []
        for m in ms:
            x = np.array([r[m]["recall"] for r in b])
            o = np.concatenate([r[m]["outside"] for r in b])
            cells.append(f"{np.median(x):.2f} [{(x < .5).mean():.2f}] M{np.median([r[m]['M'] for r in b]):3.0f} "
                         f"o{(o >= 10).mean():.2f}")
        print(f"{f'{lo}-{hi}':>11} {len(b):4} " + " ".join(f"{c:>22}" for c in cells))
    print("\nPooled held-out recall by protein length (all families)")
    print(f"{'protein aa':>11} " + " ".join(f"{m:>8}" for m in ms) + f" {'members':>8}")
    for lo, hi in LBINS:
        cells, nn = [], 0
        for m in ms:
            hit = tot = 0
            for r in res:
                ga = r[m]["ga"]
                for p, sc in zip(r[m]["wp"], r[m]["best"]):
                    if lo <= r["lens"][p] <= hi:
                        tot += 1
                        hit += sc >= ga
            cells.append(f"{hit / max(tot, 1):8.2f}")
            nn = tot
        print(f"{f'{lo}-{hi}' if hi < 1e9 else f'{lo}+':>11} " + " ".join(cells) + f" {nn:8}")
    for m in ms:
        print(f"{m}: median GA {np.median([r[m]['ga'] for r in res]):.1f}, best member "
              f"{np.median([np.median(r[m]['best']) for r in res]):.1f} bits; others above GA per held-out member "
              f"{np.mean([r[m]['other'] / max(r[m]['n'], 1) for r in res]):.3f}; GA set by decoys "
              f"{np.mean([r[m]['decoy'] > r[m]['s_e'] for r in res]):.2f}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](None)
