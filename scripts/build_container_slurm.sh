#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=build-sif
#SBATCH --output=build_container_%j.log

# Build the Singularity image on a compute node (where singularity is available), as a batch job:
#   sbatch scripts/build_container_slurm.sh                 # from the repository root on the cluster
# 1. tries  singularity build --fakeroot  from ugp_hyper_discovery.def;
# 1b. if newgidmap is not permitted: --fakeroot --ignore-subuid (unprivileged fakeroot in a user namespace; enough here,
#     the definition file only pip-installs);
# 2. if neither is allowed and a Docker archive was uploaded (docker save ... -o $OUT_DIR/ugp_hyper_discovery.tar),
#    converts it instead (no root needed).
# Packing the image (mksquashfs) is memory hungry: the job asks for 32G and caps mksquashfs at 8 threads / 8G
# (an earlier job without --mem was OOM-killed at "Creating SIF file").
# Writes $OUT_DIR/ugp_hyper_discovery_new.sif; the image the run scripts use is not touched. After checking the log
# (the %test section prints the JAX devices), replace it:
#   mv $OUT_DIR/ugp_hyper_discovery_new.sif $OUT_DIR/ugp_hyper_discovery.sif

OUT_DIR=/home/npantapalin/workspace/container
DEF=ugp_hyper_discovery.def
NEW=$OUT_DIR/ugp_hyper_discovery_new.sif
TAR=$OUT_DIR/ugp_hyper_discovery.tar

set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p "$OUT_DIR"

# --- what this node provides
echo "== node: $(hostname)"
if type module >/dev/null 2>&1 && ! command -v singularity >/dev/null && ! command -v apptainer >/dev/null; then
    for m in singularity apptainer; do
        module load "$m" >/dev/null 2>&1 && { echo "module '$m' loaded"; break; }
    done
fi
SING=$(command -v singularity || command -v apptainer || true)
if [ -z "$SING" ]; then
    echo "!! neither singularity nor apptainer found on this node"
    module avail 2>&1 | grep -iE "singularity|apptainer" || true
    exit 1
fi
echo "== using $SING: $($SING --version)"

# image layers and the build sandbox are large: keep them off a small /tmp
export SINGULARITY_TMPDIR=${TMPDIR:-$OUT_DIR}/sif_tmp_$$
export SINGULARITY_CACHEDIR=$OUT_DIR/.sif_cache
export APPTAINER_TMPDIR=$SINGULARITY_TMPDIR APPTAINER_CACHEDIR=$SINGULARITY_CACHEDIR
mkdir -p "$SINGULARITY_TMPDIR" "$SINGULARITY_CACHEDIR"
trap 'rm -rf "$SINGULARITY_TMPDIR"' EXIT

SQ=(--mksquashfs-args "-processors 8 -mem 8G")

# --- 1. build from the definition file (needs fakeroot / user namespaces)
echo "== trying: $SING build --fakeroot $NEW $DEF"
if $SING build --force --fakeroot "${SQ[@]}" "$NEW" "$DEF"; then
    echo "== built $NEW from $DEF"
    exit 0
fi
echo "!! fakeroot build failed (newgidmap / subuid mapping not permitted?)"

# --- 1b. unprivileged fakeroot without /etc/subuid mappings (Apptainer >= 1.1)
echo "== trying: $SING build --fakeroot --ignore-subuid $NEW $DEF"
if $SING build --force --fakeroot --ignore-subuid "${SQ[@]}" "$NEW" "$DEF"; then
    echo "== built $NEW from $DEF (unprivileged fakeroot)"
    exit 0
fi
echo "!! unprivileged fakeroot build failed (see the error above: a namespace/permission error, or a failing %post step)"

# --- 2. convert an uploaded Docker archive (no root needed)
if [ -f "$TAR" ]; then
    echo "== trying: $SING build $NEW docker-archive://$TAR"
    if $SING build --force "${SQ[@]}" "$NEW" "docker-archive://$TAR"; then
        echo "== built $NEW from $TAR"
        $SING exec "$NEW" python3 -c "import jax, jax_fem, torch, dolfinx; print('jax', jax.__version__, jax.devices())" || true
        exit 0
    fi
    echo "!! docker-archive build failed"
else
    echo "!! no Docker archive at $TAR. Build it on a machine with Docker and upload it:"
    echo "     docker build --platform linux/amd64 --build-arg USE_CUDA=cuda -t ugp_hyper_discovery ."
    echo "     docker save ugp_hyper_discovery -o ugp_hyper_discovery.tar"
    echo "     scp ugp_hyper_discovery.tar <cluster>:$TAR"
    echo "   then resubmit this job."
fi
exit 1
