#!/bin/bash
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=21
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --time=24:00:00
#SBATCH --job-name=slgps_recreate
#SBATCH --account=ucb273_peak4
#SBATCH --mail-type=ALL
#SBATCH --mail-user=faah7178@colorado.edu

set -e

echo "Job started:"
date

module purge
module load anaconda

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /projects/faah7178/software/anaconda/envs/slgps211

# TensorFlow 2.21.0: expose the cuSOLVER library (confirmed by GPU test).
CUSOLVER_DIR="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cusolver/lib"
if [ ! -f "$CUSOLVER_DIR/libcusolver.so.11" ]; then
    echo "ERROR: libcusolver.so.11 is missing from $CUSOLVER_DIR" >&2
    exit 1
fi
export LD_LIBRARY_PATH="$CUSOLVER_DIR:${LD_LIBRARY_PATH:-}"

# Fail before starting the long pipeline if TensorFlow cannot see the A100.
python -c "import tensorflow as tf; gpus = tf.config.list_physical_devices('GPU'); print('TensorFlow GPUs:', gpus, flush=True); assert gpus, 'GPU not detected'"

echo "Using Python:"
which python
python --version

cd /projects/faah7178/software/SL-GPS-v2.1.1/validation/PODEMechanism

echo "Running SL-GPS CH3OCH2OCH3 recreate pipeline..."
python recreate_from_scratch.py

echo "Job finished:"
date