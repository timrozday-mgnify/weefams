#!/usr/bin/env bash
#SBATCH --job-name=weefams-test-1m
#SBATCH --output=%x.%j.log
#SBATCH --time=1-00:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --export=ALL
# The laptop test on Slurm: initial profiles built from the 30% clusters of >= 25 members of the first 1 M MGnify90
# representatives (691), searched against them, exact vertical tree (frac 1). The laptop (image 0.3) gave 691 initial
# profiles, 6,955 candidates tested, 6,162 weefams, median self-recall 0.90, median cut 30.6 bits, and 139,376 proteins
# covered; x86 HMMER may differ in the last digits of scores, so counts within ~1%.
source ../common.sh
IN=../inputs/test-1m  # copied from the laptop's data/scale/: sub1m.one.faa, cl/c30_cluster.tsv
wee --proteins "$IN/sub1m.one.faa" --clusters "$IN/c30_cluster.tsv" --min_members 25 --shards 4 --chunks 2 --batches 2 --frac 1
