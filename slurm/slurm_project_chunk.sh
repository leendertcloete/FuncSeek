#!/bin/bash
# Set --partition (and --qos, if your cluster requires one) to match your GPU queue.
#SBATCH --partition=gpu
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=${LOG_DIR}/slurm_%x_%A_%a.out
#SBATCH --error=${LOG_DIR}/slurm_%x_%A_%a.err

# Required environment variables (set via --export or submit_jobs.sh):
#   ESM2_DIR      directory containing chunk_*.parquet from ESM2 embeddings
#   PROSTT5_DIR   directory containing chunk_*.parquet from ProstT5 embeddings
#   PB_DIR        directory containing chunk_*.parquet from ProteinBERT embeddings
#   OUTPUT_DIR    directory for projected output parquets
#   LOG_DIR       directory for SLURM log files
#   MODEL_PATH    path to projection head checkpoint (.pt)
#   PYTHON        path to python3 binary
#   SCRIPTS_DIR   directory containing project_embeddings.py
#   SLURM_ACCOUNT SLURM account name

set -euo pipefail

export PATH="$(dirname "$PYTHON"):$PATH"
export LD_LIBRARY_PATH="$(dirname "$PYTHON")/../lib:${LD_LIBRARY_PATH:-}"

mkdir -p "$OUTPUT_DIR"

CHUNK_FILES=($(find "$ESM2_DIR" -name "chunk_*.parquet" | sort))
CHUNK_IDX=$((SLURM_ARRAY_TASK_ID - 1))

if [ $CHUNK_IDX -ge ${#CHUNK_FILES[@]} ]; then
    echo "Task ID ${SLURM_ARRAY_TASK_ID} exceeds number of chunks (${#CHUNK_FILES[@]}). Exiting."
    exit 0
fi

CHUNK_NAME=$(basename "${CHUNK_FILES[$CHUNK_IDX]}" .parquet)
DONE_FILE="${OUTPUT_DIR}/${CHUNK_NAME}.done"

echo "[$(date)] Projecting: ${CHUNK_NAME}"

if [ -f "$DONE_FILE" ]; then
    echo "[$(date)] Already completed, skipping."
    exit 0
fi

"$PYTHON" "${SCRIPTS_DIR}/project_embeddings.py" \
    --esm2-dir "$ESM2_DIR" \
    --prostt5-dir "$PROSTT5_DIR" \
    --proteinbert-dir "$PB_DIR" \
    --model-path "$MODEL_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --chunk-name "$CHUNK_NAME"

if [ $? -eq 0 ] && [ -f "${OUTPUT_DIR}/${CHUNK_NAME}.parquet" ]; then
    touch "$DONE_FILE"
    echo "[$(date)] Success: ${CHUNK_NAME}"
else
    echo "[$(date)] FAILED: ${CHUNK_NAME}"
    exit 1
fi
