#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=iam_qos
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --job-name=test-sif
#SBATCH --output=test_container_%j.log

# GPU check of a Singularity image (default: the freshly built ugp_hyper_discovery_new.sif):
#   sbatch scripts/test_container_slurm.sh [path/to/image.sif]
# Prints the JAX and PyTorch devices and runs a small computation on the GPU with each (PyTorch with cuDNN, whose
# version differs from the one torch 2.6 was built with: jax[cuda12] upgrades nvidia-cudnn-cu12).
SIF=${1:-/home/npantapalin/workspace/container/ugp_hyper_discovery_new.sif}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
echo "== node $(hostname), image $SIF"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
singularity exec --nv -B "$PWD":/home/mmdiscovery/shared --pwd /home/mmdiscovery/shared "$SIF" python3 - <<'EOF'
import jax, jax.numpy as jnp, torch
print("jax", jax.__version__, jax.devices())
x = jnp.ones((2000, 2000)); print("jax matmul on", (x @ x).devices(), float((x @ x)[0, 0]))
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda, "cudnn", torch.backends.cudnn.version())
if torch.cuda.is_available():
    a = torch.randn(2000, 2000, device="cuda"); print("torch matmul ok", float((a @ a).sum()) == float((a @ a).sum()))
    conv = torch.nn.Conv2d(3, 8, 3).cuda(); print("torch cudnn conv ok", conv(torch.randn(1, 3, 32, 32, device="cuda")).shape)
import jax_fem, dolfinx, petsc4py, gmsh
print("jax_fem / dolfinx", dolfinx.__version__, "/ petsc4py", petsc4py.__version__, ": ok")
EOF
