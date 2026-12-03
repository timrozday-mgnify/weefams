#!/usr/bin/env bash
#SBATCH --job-name=weefams-propose
#SBATCH --output=%x.%j.log
#SBATCH --time=7-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --export=ALL
# Part C's experiment at HPC scale (docs/weefams-hpc-plan.md, C5): profiles proposed from the residues an earlier
# rung's weefams leave uncovered, in 30% groups and in groups of a weefam's proteins, every testable candidate
# through the whole pipeline on the masked proteins, then what each lite gate would keep.
#   MASK=../ladder-dark/rung_m25 PROTEINS=../subset/out/dark/proteins.faa CLUSTERS=../subset/out/dark/clusters.tsv \
#       STEP=propose sbatch run.sh
#   ... STEP=global sbatch --cpus-per-task=2 --mem=8G run.sh     (a Nextflow head job: the three runs, one at a time)
#   ... STEP=report sbatch --cpus-per-task=4 --mem=96G run.sh
#   ... RUNG=../ladder-dark/rung_m10 STEP=compare sbatch --cpus-per-task=4 --mem=96G run.sh   (A6: the ladder's next
#       rung against the global runs, over masked.faa's uncovered residues; after report)
#   ... LADDER_DIR=../ladder-dark STEP=ladder sbatch --cpus-per-task=4 --mem=32G run.sh   (the share of PROTEINS each
#       rung's weefams match, cumulative, rungs in LADDER order)
# MASK: a finished weefams.nf run on PROTEINS (results/search/occ_*.npz, results/wcollect/), from one FASTA with no
# SAMPLE or EXCLUDE: protein ids are then positions in PROTEINS, as propose.py reads them. PROTEINS: two-line FASTA
# (subset.py's). Settings: NGROUPS=3000 (groups of each kind, spread over the sizes; 0 all), MIN_MEMBERS=10,
# EXTRA_BITS=5, PREFILTER=d4r>=2 (the k-mer rule a piece pair must pass to be aligned; PREFILTER= for every pair),
# and PER CHUNKS BATCHES FRAC for the global runs (500000 10 200 0.4, the subset ladder's).
# Outputs: cluster/ and weefam/ (groups.tsv, candidates.tsv, all_<method>.hmm), masked.faa, global_*/ (a weefams.nf
# run each), summary.txt, compare_<rung>.txt, ladder_<dir>.txt. Each step skips what it finished; resubmit to resume.
source ../common.sh
: "${MASK:?set MASK to the directory of the masking run (results/search/, results/wcollect/)}"
: "${PROTEINS:?set PROTEINS to the FASTA the masking run searched}"
: "${CLUSTERS:?set CLUSTERS to the 30% cluster table (representative, member)}"
here=$PWD repo=$(cd "$REPO" && pwd) sif=$(cd .. && pwd)/weefams_0.13.sif
[[ -f $sif ]] || { echo "no $sif: run 00-container first" >&2; exit 1; }
bin=$(command -v apptainer || command -v singularity)
py() {  # the container sees only $HOME, $PWD and /tmp unless bound: bind the file systems the inputs live on
    local b=() p
    for p in "$mask" "$proteins" "$clusters" "$here" "$(realpath "$MASK")" "$(realpath "$PROTEINS")" \
             "$(realpath "$CLUSTERS")"; do t=/$(cut -d/ -f2 <<< "$p"); [[ " ${b[*]-} " == *" $t "* ]] || b+=(-B "$t"); done
    # ponytail: the repository's report scripts over 0.13's (occurrences read file by file); drop at the next image
    for p in masked.py propose_global.py propose_lite.py rung_cover.py ladder_cover.py; do b+=(-B "$repo/explore/$p:/opt/mgx/explore/$p"); done
    "$bin" exec "${b[@]}" "$sif" python "$@"
}
mask=$(realpath -s "$MASK") proteins=$(realpath -s "$PROTEINS") clusters=$(realpath -s "$CLUSTERS")
sets="cluster/all_msa cluster/all_pieces weefam/all_pieces"

# propose.py maps MASK's protein ids by position in PROTEINS, so both must hold the same names in the same order (MASK's
# shards are its whole input: one FASTA, no SAMPLE or EXCLUDE); masked.faa, once written, too.
names() { grep -h '^>' "$@" | cut -d' ' -f1; }
ref=$(mktemp); trap 'rm -f "$ref"' EXIT
names $(printf '%s\n' "$mask"/results/shards/shard_*.faa | sort -V) > "$ref"
cmp -s <(names "$proteins") "$ref" || { echo "PROTEINS isn't the FASTA MASK searched (names or order differ)" >&2; exit 1; }
[[ ! -s masked.faa ]] || cmp -s <(names masked.faa) "$ref" || {
    echo "masked.faa was written from other proteins than MASK's: move cluster/ weefam/ masked.faa global_*/ aside" >&2; exit 1; }

link_run() {  # dir src: occurrences and weefams of the run in src, side by side, as propose*.py read a run
    mkdir -p "$1"
    # site.config publishes only weefams.*: SEARCH's occurrences are in work/, as files in the tasks that finished
    # (later tasks' inputs are symlinks to them; a retried task's name repeats, and ln -sf keeps one)
    local f n=0
    while IFS= read -r f; do
        [[ $(cat "${f%/*}/.exitcode" 2>/dev/null) == 0 ]] && ln -sf "$f" "$1/" && n=$((n + 1))
    done < <(find "$2/work" -mindepth 3 -maxdepth 3 -type f -name 'occ_*.npz')
    (( n )) || { echo "no finished SEARCH occ_*.npz under $2/work" >&2; exit 1; }
    ln -sf "$2/results/wcollect/weefams.chain.npz" "$2/results/wcollect/weefams.tsv" "$1/"
}

link_rung() {  # dir rung: link_run, plus what maps the rung's protein ids (its shards' offset + index) to names
    link_run "$1" "$2"
    ln -sf "$(find "$2/work" -mindepth 3 -maxdepth 3 -name proteins.json | head -1)" "$2"/results/shards/shard_*.faa "$1/"
}

if [[ ${STEP:-propose} == propose ]]; then
    link_run mask "$mask"
    p=(/opt/mgx/explore/propose.py --faa "$proteins" --clusters "$clusters" --run mask --procs "${SLURM_CPUS_PER_TASK:-32}"
       --extra-bits "${EXTRA_BITS:-5}" --save-hmm all --groups "${NGROUPS:-3000}" --min-members "${MIN_MEMBERS:-10}")
    pf=${PREFILTER-d4r>=2}; [[ -n $pf ]] && p+=(--prefilter "$pf")
    [[ -s cluster/candidates.tsv ]] || py "${p[@]}" --out cluster --masked masked.faa
    [[ -s weefam/candidates.tsv ]] || py "${p[@]}" --out weefam --by weefam --methods pieces
    grep -c '^NAME' cluster/all_*.hmm weefam/all_*.hmm
fi

if [[ ${STEP:-} == global ]]; then
    for x in $sets; do
        d=$here/global_${x//\//_}
        mkdir -p "$d"
        [[ -s $d/results/wcollect/weefams.hmm ]] && continue
        (cd "$d" && nextflow run "$repo/nextflow/weefams.nf" -c "$here/../site.config" -w work --outdir results -resume \
            --container "$sif" --proteins "$here/masked.faa" --profiles "$here/$x.hmm" --prefix "wee_${x//\//_}_" \
            --per "${PER:-500000}" --chunks "${CHUNKS:-10}" --batches "${BATCHES:-200}" --frac "${FRAC:-0.4}")
    done
fi

if [[ ${STEP:-} == report ]]; then
    for x in $sets; do
        d=$here/global_${x//\//_}
        link_run "$d/eval" "$d"
        origin=(); [[ $x == weefam/* ]] && origin=(--origin mask)
        echo "== $x"
        py /opt/mgx/explore/propose_report.py "$(dirname "$x")"
        py /opt/mgx/explore/propose_global.py --run "$d/eval" --hmm "$x.hmm" --masked masked.faa --clusters "$clusters" \
            ${origin[@]+"${origin[@]}"}
        py /opt/mgx/explore/propose_lite.py --cands "$(dirname "$x")/candidates.tsv" --groups "$(dirname "$x")/groups.tsv" \
            --run "$d/eval" --hmm "$x.hmm" --masked masked.faa
    done | tee summary.txt
fi

if [[ ${STEP:-} == compare ]]; then
    : "${RUNG:?set RUNG to the next rung of the ladder (its work/ and results/shards/)}"
    d=$here/compare_$(basename "$RUNG")
    link_rung "$d" "$(realpath -s "$RUNG")"
    vs=(); for x in $sets; do vs+=("$here/global_${x//\//_}/eval"); done
    py /opt/mgx/explore/rung_cover.py --rung "$d" --masked masked.faa --vs "${vs[@]}" | tee "compare_$(basename "$RUNG").txt"
fi

if [[ ${STEP:-} == ladder ]]; then
    : "${LADDER_DIR:?set LADDER_DIR to the ladder run (its rung_m*/)}"
    ld=$(realpath -s "$LADDER_DIR") out=$here/ladder_$(basename "$LADDER_DIR") rungs=()
    for m in ${LADDER:-25 10 5}; do
        [[ -s $ld/rung_m$m/results/wcollect/weefams.chain.npz ]] || continue
        link_rung "$out/rung_m$m" "$ld/rung_m$m"
        rungs+=("$out/rung_m$m")
    done
    py /opt/mgx/explore/ladder_cover.py --proteins "$proteins" --rung "${rungs[@]}" | tee "ladder_$(basename "$LADDER_DIR").txt"
fi
