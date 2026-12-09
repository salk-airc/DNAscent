#!/bin/bash
# Hold a CPU allocation for the C++/Rust reference runs; runs join it with srun --jobid=<id> --overlap.
#SBATCH --job-name=dnascent-ref
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
exec sleep infinity
