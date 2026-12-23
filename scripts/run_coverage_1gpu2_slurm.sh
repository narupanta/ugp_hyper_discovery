#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=iam_qos
#SBATCH --nodes=1
#SBATCH --time=48:00:00
#SBATCH --job-name=cov-1gpu2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=n.pantapalin@tu-braunschweig.de

# scripts/run_coverage_2gpu.sh with 2 slots on ONE GPU (2 seeds at a time; extraction round-robin, distillation seeds
# 1 3 5 7 9 / 2 4 6 8 10 per init; each slot's JAX memory capped at 0.45 of the GPU). For heavier runs, e.g. the
# anisotropic recipe (dev + fibre distillation per seed/init). All arguments are passed through; resubmit the same
# command (with --experiment_dir) to continue a stopped study.
#   sbatch scripts/run_coverage_1gpu2_slurm.sh --recipe configs/recipes_v2/aniso2f_hsgp_residual_cv.yaml --n_seeds 10 --n_inits 5
#   sbatch scripts/run_coverage_1gpu2_slurm.sh --experiment_dir results/<exp> --n_seeds 10 --n_inits 5 \
#          --sample_mode dataset_f_random --num_points 128

echo "Launching via Singularity: scripts/run_coverage_2gpu.sh --gpus '0 0' $*"
singularity exec --nv -B /home/npantapalin/workspace/projects/ugp_hyper_discovery:/home/mmdiscovery/shared --pwd /home/mmdiscovery/shared /home/npantapalin/workspace/container/ugp_hyper_discovery.sif bash scripts/run_coverage_2gpu.sh --gpus "0 0" "$@"
