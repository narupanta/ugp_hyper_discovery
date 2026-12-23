#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=iam_qos
#SBATCH --nodes=1
#SBATCH --time=48:00:00
#SBATCH --job-name=cov-3gpu
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=n.pantapalin@tu-braunschweig.de

# scripts/run_coverage_2gpu.sh on 3 GPUs (slots 0 1 2: extraction round-robin; distillation seeds 1 4 7 10 / 2 5 8 / 3 6 9
# per init) on the cluster; all arguments are passed through. Resubmit the same command to continue a stopped study.
#   sbatch scripts/run_coverage_3gpu_slurm.sh --recipe configs/recipes_v2/isihara_hsgp_residual_cv.yaml --n_seeds 10 --n_inits 5
#   sbatch scripts/run_coverage_3gpu_slurm.sh --experiment_dir results/<exp> --n_seeds 10 --n_inits 5 \
#          --sample_mode dataset_f_random --num_points 128

echo "Launching via Singularity: scripts/run_coverage_2gpu.sh --gpus '0 1 2' $*"
singularity exec --nv -B /home/npantapalin/workspace/projects/ugp_hyper_discovery:/home/mmdiscovery/shared --pwd /home/mmdiscovery/shared /home/npantapalin/workspace/container/ugp_hyper_discovery.sif bash scripts/run_coverage_2gpu.sh --gpus "0 1 2" "$@"
