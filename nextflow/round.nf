// One round of the segment-tree pipeline: profiles -> chunked index -> shard x chunk searches
// -> reconcile (tree, annotation, policy) -> per-shard region extraction -> node profile builds.
// Every process calls phase4/stages.py; file names carry the round, chunk and shard, so a task's
// staged inputs are exactly what the stage reads (--dir .).

// SEG_W only when not the default, so the tasks of runs before it keep their cache
def stage(cpus, String args) {
    def w = params.seg_w == 50 ? '' : "SEG_W=${params.seg_w} "
    "STAGE_CPUS=${cpus} SEG_FRAC=${params.frac} ${w}${params.python} ${params.stages} ${args}"
}

process SHARD_PROTEINS {
    label 'process_single'
    input:
    path proteins
    path exclude  // a bitmap of proteins to leave out (the stage exclude's), or NO_FILE
    output:
    path "shard_*.faa", emit: faa
    path "proteins.json", emit: json
    script:
    def split = params.per ? "--per ${params.per}" : "--shards ${params.shards}"
    def sample = params.sample ? "--sample ${params.sample}" : ""
    def skip = exclude.name == 'NO_FILE' ? '' : "--exclude ${exclude}"
    // several files (a glob): streamed in name order, which needs --per (--shards counts in a second pass)
    def many = proteins instanceof List && proteins.size() > 1
    if (many && !params.per) error "several protein files need --per"
    def src = many ? "<(zcat -f ${proteins.join(' ')})" : "${proteins}"
    "${params.python} ${params.stages} shard-proteins --proteins ${src} ${split} ${sample} ${skip} --out ."
}

process SPLIT_PROFILES {
    label 'process_single'
    input:
    val round
    path hmms
    path prev
    output:
    path "chunk_${round}_*.hmm", emit: chunks
    path "profiles_${round}.json", emit: json
    script:
    def p = prev.name == 'NO_FILE' ? '' : "--prev ${prev}"
    "${stage(task.cpus, "split-profiles --hmms ${hmms} --chunks ${params.chunks} --round ${round} ${p} --out .")}"
}

process PREP_CHUNK {
    tag "$hmm.baseName"
    label 'process_single'
    input:
    path hmm
    output:
    tuple path(hmm), path("${hmm.baseName}.tidx"), path("kprep_*"), emit: index
    script:
    "${stage(task.cpus, "prep-chunk --chunk ${hmm} --no-viterbi --out .")}"  // main.nf: HMMER on every candidate, as before
}

process SEARCH {
    tag "r${round} ${hmm.baseName} s${shard}"
    label 'process_high'
    input:
    tuple val(shard), path(faa), path(hmm), path(tidx), path(kprep)
    path proteins_json
    path profiles_json
    val round
    output:
    tuple val(shard), path("occ_*.npz"), emit: occ
    path "occs_*.npz", emit: occs
    path "search_*.json", emit: stats
    script:
    def chunk = (hmm.baseName =~ /chunk_\d+_(\d+)/)[0][1]
    "${stage(task.cpus, "search --shard ${shard} --chunk ${chunk} --round ${round} --dir .")}"
}

process RECONCILE {
    label 'process_high_memory'
    input:
    val round
    path occs
    path profiles_jsons
    val is_final
    output:
    path "tree_${round}.pkl", emit: tree
    path "nodes_${round}.npz", emit: nodes, optional: true
    script:
    "${stage(task.cpus, "reconcile --round ${round} --dir . ${is_final ? '--final' : ''}")}"
}

process EXTRACT {
    tag "r${round} s${shard}"
    label 'process_single'
    input:
    tuple val(shard), path(faa), path(occ)
    path proteins_json
    path profiles_jsons
    path nodes
    val round
    output:
    path "regions_${round}_${shard}.pkl", emit: regions
    script:
    "${stage(task.cpus, "extract --shard ${shard} --round ${round} --dir .")}"
}

process BUILD {
    tag "r${round} b${batch}"
    label 'process_medium'
    input:
    val batch
    path regions
    path nodes
    val round
    output:
    path "nodes_${round}_${batch}.hmm", emit: hmms
    script:
    "${stage(task.cpus, "build --batch ${batch} --of ${params.batches} --round ${round} --dir .")}"
}

workflow ROUND {
    take:
    round          // val: round number
    hmms           // channel of HMM files (collected)
    prev_json      // previous round's profiles json, or NO_FILE
    ch_shards      // [shard, faa]
    proteins_json
    prior_occs     // sampled occurrences of earlier rounds (files)
    prior_occ      // [shard, occ file] of earlier rounds
    prior_jsons    // profiles json of earlier rounds
    is_final       // val: last round (tree only)

    main:
    SPLIT_PROFILES(round, hmms.collect(), prev_json)
    PREP_CHUNK(SPLIT_PROFILES.out.chunks.flatten())
    profiles_json = SPLIT_PROFILES.out.json.first()  // value channel: every search task gets it
    SEARCH(ch_shards.combine(PREP_CHUNK.out.index), proteins_json, profiles_json, round)
    jsons = prior_jsons.mix(SPLIT_PROFILES.out.json)
    occs = prior_occs.mix(SEARCH.out.occs)
    occ = prior_occ.mix(SEARCH.out.occ)
    RECONCILE(round, occs.collect(), jsons.collect(), is_final)
    node_hmms = channel.empty()
    if (!is_final) {
        per_shard = ch_shards.join(occ.groupTuple())
        nodes = RECONCILE.out.nodes.first()
        EXTRACT(per_shard, proteins_json, jsons.collect(), nodes, round)
        BUILD(channel.of(0..<params.batches), EXTRACT.out.regions.collect(), nodes, round)
        node_hmms = BUILD.out.hmms
    }

    emit:
    node_hmms
    json = SPLIT_PROFILES.out.json
    occs
    occ
    jsons
    tree = RECONCILE.out.tree
}
