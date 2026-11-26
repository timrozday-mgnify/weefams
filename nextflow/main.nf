// Segment tree with the pseudo-merge policy, split into shard x chunk jobs with reconciliation.
// nextflow run nextflow/main.nf --proteins P.faa --profiles initial.hmm [--shards S --chunks C]

include { SHARD_PROTEINS } from './round.nf'
include { ROUND as ROUND0 } from './round.nf'
include { ROUND as ROUND1 } from './round.nf'
include { ROUND as ROUND2 } from './round.nf'

workflow {
    none = file("${projectDir}/assets/NO_FILE")
    SHARD_PROTEINS(files(params.proteins, checkIfExists: true).sort(),  // a glob is fine: files in name order
         none)
    ch_shards = SHARD_PROTEINS.out.faa.flatten()
        .map { f -> [ (f.name =~ /shard_(\d+)/)[0][1] as int, f ] }
    pj = SHARD_PROTEINS.out.json.first()

    ROUND0(0, channel.fromPath(params.profiles, checkIfExists: true), none, ch_shards, pj,
           channel.empty(), channel.empty(), channel.empty(), false)
    r0 = ROUND0.out
    ROUND1(1, r0.node_hmms, r0.json, ch_shards, pj, r0.occs, r0.occ, r0.jsons, false)
    r1 = ROUND1.out
    ROUND2(2, r1.node_hmms, r1.json, ch_shards, pj, r1.occs, r1.occ, r1.jsons, true)
    ROUND2.out.tree.view { t -> "final tree: ${t}" }
}
