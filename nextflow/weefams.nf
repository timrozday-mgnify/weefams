// Weefams (docs/weefams.md): one search of the initial profiles, then the vertical tree and the
// weefam builds (40-100 columns) with their cuts and self-recall tests.
// nextflow run nextflow/weefams.nf --frac 1 [--proteins P.faa --profiles initial.hmm --shards S | --per N, --chunks C --batches B]
// --frac: the protein sample of the vertical tree (1 = exact; at 10^9 proteins about 2e-3, hpc/weefams/)
// --sample: keep this fraction of the input proteins (hash of the name), for a trial run
// --clusters T --min_members m: the initial profiles are built here (the 1 M test's recipe) from the clusters with
//   >= m members left, instead of --profiles; T has two columns, representative and member, a cluster's rows together
// --exclude X: leave out the proteins set in X, the bitmap an earlier rung wrote (hpc/weefams/ladder); --prefix: names
// outputs: weefams.hmm, weefams.tsv, weefams.chain.npz (WCOLLECT); weefams.chaintree.npz, weefams.chains.tsv (CHAIN);
//   weefams.tiled.hmm, tile.tsv (TILE: the weefams kept after tiling);
//   initial.hmm and pclusters.tsv (with --clusters); exclude.npz, this rung's covered proteins added (EXCLUDE)

include { SPLIT_PROFILES; SEARCH } from './round.nf'

// --search_mode: kfpfam's recall mode for the search: r99 (the user's choice, 2026-11-28), or r999 (twice the
//   candidates and three times the join, but 0.06% of weak hits lost against r99's 1.2%)
// --viterbi: kfpfam's Viterbi calls the clear pairs, HMMER the rest; false: HMMER on every candidate
params.search_mode = 'r99'
params.viterbi = true

process PREP_CHUNK {
    tag "$hmm.baseName"
    label 'process_single'
    input:
    path hmm
    output:
    tuple path(hmm), path("${hmm.baseName}.tidx"), path("kprep_*"), emit: index
    script:
    def vit = params.viterbi ? '' : '--no-viterbi'
    "${stage(task.cpus, "prep-chunk --chunk ${hmm} --mode ${params.search_mode} ${vit} --out .")}"
}

// one task per input file (--proteins may be a glob: a release's files, or a previous rung's results/shards/*.faa)
process SHARD_PART {
    tag "p${part}"
    label 'process_single'
    // symlinks, so the next rung can take this rung's shards as its input (keep this rung's work/ until the ladder ends)
    publishDir "${params.outdir}/shards", mode: 'symlink', saveAs: { f -> f.endsWith('.faa') ? f.tokenize('/')[-1] : null }
    input:
    tuple val(part), path(fa)
    path exclude
    output:
    path "shards/shard_*.faa", emit: faa
    path "part_*.json", emit: json
    script:
    def split = params.per ? "--per ${params.per}" : "--shards ${params.shards}"
    def sample = params.sample ? "--sample ${params.sample}" : ""
    def skip = exclude.name == 'NO_FILE' ? '' : "--exclude ${exclude}"
    "${params.python} ${params.stages} shard-proteins --proteins ${fa} --part ${part} ${split} ${sample} ${skip} --out ."
}

process SHARD_INDEX {
    label 'process_single'
    input:
    path parts
    output:
    path "proteins.json", emit: json
    script:
    def sample = params.sample ? "--sample ${params.sample}" : ""
    "${params.python} ${params.stages} shard-index --parts ${parts} ${sample} --out ."
}

// SEG_W only when not the default, so the tasks of runs before it keep their cache
def stage(cpus, String args) {
    def w = params.seg_w == 50 ? '' : "SEG_W=${params.seg_w} "
    "STAGE_CPUS=${cpus} SEG_FRAC=${params.frac} ${w}${params.python} ${params.stages} ${args}"
}

process PCLUSTERS {
    label 'process_long'
    input:
    path clusters
    path exclude
    output:
    path "pclusters.tsv", emit: tsv
    path "pmembers.npy", emit: members
    script:
    def skip = exclude.name == 'NO_FILE' ? '' : "--exclude ${exclude}"
    def sample = params.sample ? "--sample ${params.sample}" : ""  // a trial's clusters sized by its own proteins
    "${stage(task.cpus, "profile-clusters --clusters ${clusters} --min-members ${params.min_members} --max-members ${params.max_members} ${sample} ${skip} --out .")}"
}

process PEXTRACT {
    tag "s${shard}"
    label 'process_single'
    input:
    tuple val(shard), path(faa)
    path proteins_json
    path members
    output:
    path "pmem_${shard}_*.pkl", emit: members
    script:
    "${stage(task.cpus, "profile-extract --shard ${shard} --of ${params.batches} --dir .")}"
}

process PBUILD {
    tag "b${batch}"
    label 'process_medium'
    input:
    tuple val(batch), path(members)
    path clusters
    output:
    path "profiles_b${batch}.hmm", emit: hmm
    script:
    "${stage(task.cpus, "profile-build --batch ${batch} --min-members ${params.min_members} --prefix ip_ --dir .")}"
}

process COVERED {
    tag "s${shard}"
    label 'process_single'
    input:
    tuple val(shard), path(faa), path(occ)
    path proteins_json
    path chain  // WCOLLECT's: only the windows of accepted weefams count
    output:
    path "covered_${shard}.npy", emit: ids
    script:
    "${stage(task.cpus, "covered --shard ${shard} --cover ${params.cover} --windows ${chain} --dir .")}"
}

process EXCLUDE {
    label 'process_single'
    input:
    path covered
    path prev
    output:
    path "exclude.npz"
    script:
    def p = prev.name == 'NO_FILE' ? '' : "--prev ${prev}"
    "${stage(task.cpus, "exclude --covered ${covered} ${p} --out .")}"
}

process VTREE {
    label 'process_high_memory'
    input:
    path occ
    path profiles_json
    output:
    path "vtree.pkl", emit: tree
    path "wnodes.npy", emit: nodes
    path "wsample.npz", emit: sample
    script:
    // segjoin's budget for pair counts and edges: a quarter of the task's memory
    def budget = task.memory ? "SEGJOIN_MAX_BYTES=${task.memory.toBytes().intdiv(4)} " : ''
    "${budget}${stage(task.cpus, "vtree --dir . --hcut ${params.hcut} --tree-k ${params.tree_k} --vov ${params.vov}")}"
}

process WEXTRACT {
    tag "s${shard}"
    label 'process_single'
    input:
    tuple val(shard), path(faa), path(occ)
    path proteins_json
    path sample
    output:
    path "wmembers_${shard}_*.pkl", emit: members
    path "wocc_${shard}.npz", emit: occ  // the tree record: sampled members, for building any node after the run
    script:
    "${stage(task.cpus, "wextract --shard ${shard} --of ${params.batches} --dir .")}"
}

process WBUILD {
    tag "b${batch}"
    label 'process_medium'
    input:
    tuple val(batch), path(members)
    path tree
    path nodes
    path sample
    output:
    path "weefams_${batch}.hmm", emit: hmm
    path "weefams_${batch}.provisional.hmm", emit: prov
    path "weefams_${batch}.tsv", emit: tsv
    path "weefams_${batch}.chain.npz", emit: chain
    path "merges_${batch}.tsv", emit: merges  // merges replaced by their children (failed, or gave way)
    script:
    "${stage(task.cpus, "wbuild --batch ${batch} --of ${params.batches} --dir . --z ${params.wee_z} --prefix ${params.prefix}")}"
}

process WCOLLECT {
    label 'process_single'
    input:
    path hmm
    path prov
    path tsv
    path chain
    path merges
    output:
    path "weefams.hmm", emit: hmm
    path "weefams.provisional.hmm", emit: prov  // near-misses and untestable small windows, for the recruit round
    path "weefams.tsv", emit: tsv
    path "weefams.chain.npz", emit: chain  // members, core coordinates and windows, for chaining
    path "weefams.merges.tsv", emit: merges  // every built merge replaced by its children: the tree's record
    script:
    "${stage(task.cpus, "wcollect --dir .")}"
}

// tiling (docs/weefams-review.md, R5): a weefam that larger weefams cover is dropped if they find nearly all of its
// held-out read fragments; the kept ones are weefams.tiled.hmm
// TILE_PLAN in parts (protein hash mod params.tile_parts): a core is compared only with cores on its own protein, so
// memory per part is about 1/parts of the training cores (25 GB per 10^6 weefams in one process)
process TILE_RANK {
    label 'process_single'
    input:
    path chain  // WBUILD's per-batch chain files, read one at a time
    output:
    path "tile_rank.npz", emit: rank
    script:
    "${stage(task.cpus, "tile-rank --dir .")}"
}

process TILE_COVER {
    tag "p${part}"
    label 'process_single'
    input:
    each part
    path chain
    path rank
    output:
    path "tile_cover_${part}.npz", emit: cover
    script:
    "${stage(task.cpus, "tile-cover --part ${part} --of ${params.tile_parts} --dir .")}"
}

process TILE_PLAN {
    label 'process_single'
    input:
    path rank
    path cover
    output:
    path "tile_plan.npz", emit: plan
    script:
    "${stage(task.cpus, "tile-plan --dir .")}"
}

process TILE_FRAGS {
    tag "s${shard}"
    label 'process_single'
    input:
    tuple val(shard), path(faa)
    path proteins_json
    path plan
    output:
    path "frags_${shard}.pkl", emit: frags
    script:
    "${stage(task.cpus, "tile-frags --shard ${shard} --dir .")}"
}

process TILE {
    label 'process_medium'
    input:
    path hmm
    path tsv
    path plan
    path frags
    output:
    path "weefams.tiled.hmm", emit: hmm
    path "tile.tsv", emit: tsv
    path "tile_hits.npz", emit: hits  // with tile_plan.npz: tiling decided again locally (stages.py tile --miss)
    path "tile_rev.npz", emit: rev  // the other direction: coverers' fragments by the candidates they cover
    script:
    "${stage(task.cpus, "tile --dir . --miss ${params.tile_miss} --prefix ${params.prefix}")}"
}

// post-processing: neighbouring weefams chained by co-occurrence (phase4/chaining.py)
process CHAIN {
    label 'process_high_memory'
    input:
    path chain
    output:
    path "weefams.chaintree.npz", emit: tree
    path "weefams.chains.tsv", emit: chains
    script:
    "${params.python} ${params.stages.replace('stages.py', 'chaining.py')} --dir . --stop ${params.chain_stop}"
}

workflow {
    none = file("${projectDir}/assets/NO_FILE")
    exclude = params.exclude ? file(params.exclude, checkIfExists: true) : none
    // files in name order, numbered: protein ids (shard offset + index) are then the same however the tasks run
    parts = channel.fromList(files(params.proteins, checkIfExists: true).sort().withIndex().collect { f, i -> [i, f] })
    SHARD_PART(parts, exclude)
    SHARD_INDEX(SHARD_PART.out.json.collect())
    pj = SHARD_INDEX.out.json.first()
    ch_shards = SHARD_PART.out.faa.flatten().combine(pj)  // [global shard number, file], from proteins.json
        .map { f, j -> [ new groovy.json.JsonSlurper().parse(j).shards.find { it.path == f.name }.shard as int, f ] }

    if (params.clusters) {
        // initial profiles from the clusters with >= min_members members left, built from this rung's proteins
        PCLUSTERS(file(params.clusters, checkIfExists: true), exclude)
        PEXTRACT(ch_shards, pj, PCLUSTERS.out.members.first())
        per_pbatch = PEXTRACT.out.members.flatten()
            .map { f -> [ (f.name =~ /pmem_\d+_(\d+)\.pkl/)[0][1] as int, f ] }
            .groupTuple()
        PBUILD(per_pbatch, PCLUSTERS.out.tsv.first())
        initial = PBUILD.out.hmm.collectFile(name: 'initial.hmm', storeDir: "${params.outdir}/initial", sort: { f -> f.name })
        PCLUSTERS.out.tsv.collectFile(name: 'pclusters.tsv', storeDir: "${params.outdir}/initial")
    } else {
        initial = channel.fromPath(params.profiles, checkIfExists: true)
    }
    SPLIT_PROFILES(0, initial.collect(), none)
    PREP_CHUNK(SPLIT_PROFILES.out.chunks.flatten())
    profiles_json = SPLIT_PROFILES.out.json.first()
    SEARCH(ch_shards.combine(PREP_CHUNK.out.index), pj, profiles_json, 0)

    VTREE(SEARCH.out.occs.collect(), profiles_json)  // the protein sample (hash < frac)
    sample = VTREE.out.sample.first()
    WEXTRACT(ch_shards.join(SEARCH.out.occ.groupTuple()), pj, sample)
    // every batch's files from every shard: WBUILD b reads only wmembers_*_b
    per_batch = WEXTRACT.out.members.flatten()
        .map { f -> [ (f.name =~ /wmembers_\d+_(\d+)\.pkl/)[0][1] as int, f ] }
        .groupTuple()  // waits for every WEXTRACT
    WBUILD(per_batch, VTREE.out.tree.first(), VTREE.out.nodes.first(), sample)
    WCOLLECT(WBUILD.out.hmm.collect(), WBUILD.out.prov.collect(), WBUILD.out.tsv.collect(), WBUILD.out.chain.collect(),
             WBUILD.out.merges.collect())
    CHAIN(WCOLLECT.out.chain)
    TILE_RANK(WBUILD.out.chain.collect())
    TILE_COVER((0..<params.tile_parts).toList(), WBUILD.out.chain.collect(), TILE_RANK.out.rank)
    TILE_PLAN(TILE_RANK.out.rank, TILE_COVER.out.cover.collect())
    TILE_FRAGS(ch_shards, pj, TILE_PLAN.out.plan.first())
    TILE(WCOLLECT.out.hmm, WCOLLECT.out.tsv, TILE_PLAN.out.plan, TILE_FRAGS.out.frags.collect())
    WCOLLECT.out.tsv.view { t -> "weefams: ${t}" }

    // the next rung leaves out this rung's covered proteins too
    COVERED(ch_shards.join(SEARCH.out.occ.groupTuple()), pj, WCOLLECT.out.chain.first())
    EXCLUDE(COVERED.out.ids.collect(), exclude)
}
