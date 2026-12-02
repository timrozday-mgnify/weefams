#!/usr/bin/env bash
#SBATCH --job-name=weefams-ladder
#SBATCH --output=%x.%j.log
#SBATCH --time=30-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL
# Weefams in rungs (docs/weefams-hpc-plan.md): each rung builds its initial profiles from the 30% clusters with at
# least MIN members not yet covered (FAMSA and hmmbuild, as the 1 M test's), searches them against the proteins not
# yet covered (kfpfam r999, then HMMER), and builds weefams. A protein whose residues the rung's occurrences cover by
# COVER or more is left out of every later rung, both as a protein searched and as a cluster member.
#   PROTEINS=/path/mgy_proteins.fa.gz CLUSTERS=/path/clusters_30.tsv sbatch run.sh
# CLUSTERS: two columns, representative and member (MMseqs2 createtsv), a cluster's rows together; members named as
# in PROTEINS (MGYP + digits). Settings (override as needed):
#   LADDER="50 25 10 5"  the rungs' minimum members, in order
#   COVER=0.5            share of a protein's residues under occurrences that leaves it out of later rungs
#   SAMPLE=              keep this fraction of proteins (hash of the name), for a trial ladder (sample10's 0.1)
#   PER, CHUNKS, BATCHES, FRAC   as full/ (5000000, 10, 200, 0.002)
# Each rung runs in rung_m<MIN>/ with its own work/, results/ (weefams.hmm with weefams named wee_m<MIN>_<node>,
# initial/initial.hmm and pclusters.tsv, exclude/exclude.npz), trace.tsv and report.html. Resubmitting resumes: a
# finished rung is skipped (results/exclude/exclude.npz exists), an unfinished one resumes.
# Rung 1 shards PROTEINS, one task per file; each later rung shards the previous rung's results/shards/ (symlinks into
# its work/), so keep every rung's work/ until the ladder is done.
source ../common.sh
: "${PROTEINS:?set PROTEINS to the protein FASTA (plain or .gz), or a glob of several}"
: "${CLUSTERS:?set CLUSTERS to the 30% cluster table (representative, member)}"
[[ -f ../weefams_0.10.sif ]] || { echo "no ../weefams_0.10.sif: run 00-container first" >&2; exit 1; }
here=$PWD repo=$(cd "$REPO" && pwd) sif=$(cd .. && pwd)/weefams_0.10.sif
proteins=$(realpath "$(dirname "$PROTEINS")")/$(basename "$PROTEINS")  # may be a glob: Nextflow expands it
clusters=$(realpath "$CLUSTERS")
prev= input=$proteins
for m in ${LADDER:-50 25 10 5}; do
    dir=$here/rung_m$m
    mkdir -p "$dir"
    if [[ ! -s $dir/results/exclude/exclude.npz ]]; then
        echo "rung m$m: clusters with >= $m members${prev:+, leaving out what earlier rungs covered}"
        # its own launch directory, so that -resume resumes this rung; site.config's relative paths are rung_m*/'s
        (cd "$dir" && nextflow run "$repo/nextflow/weefams.nf" -c "$here/../site.config" -w work --outdir results -resume \
            --container "$sif" --proteins "$input" --clusters "$clusters" --min_members "$m" --prefix "wee_m${m}_" \
            --cover "${COVER:-0.5}" ${prev:+--exclude "$prev"} ${SAMPLE:+--sample "$SAMPLE"} \
            --per "${PER:-5000000}" --chunks "${CHUNKS:-10}" --batches "${BATCHES:-200}" --frac "${FRAC:-0.002}")
    fi
    prev=$dir/results/exclude/exclude.npz
    [[ -s $prev ]] || { echo "rung m$m wrote no exclude.npz: stopping" >&2; exit 1; }
    # the next rung reads this rung's shards (symlinks into its work/, one task each), not the whole input again
    input="$dir/results/shards/shard_*.faa"
done
echo "ladder done: rung_m*/results/wcollect/weefams.hmm"
