#!/bin/bash
# Set --partition (and --qos, if your cluster requires one) to match your GPU queue.
#SBATCH --partition=gpu
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=${LOG_DIR}/slurm_%x_%A_%a.out
#SBATCH --error=${LOG_DIR}/slurm_%x_%A_%a.err

# Required environment variables (set via --export or submit_jobs.sh):
#   MODEL_TYPE    esm2 | prostt5 | proteinbert
#   MAX_LENGTH    model-specific max sequence length
#   CHUNKS_DIR    directory containing chunk_*.fasta.gz
#   OUTPUT_DIR    directory for output parquets
#   LOG_DIR       directory for SLURM log files
#   PYTHON        path to python3 binary
#   SCRIPTS_DIR   directory containing generate_embeddings.py
#   SLURM_ACCOUNT SLURM account name

set -euo pipefail

export PATH="$(dirname "$PYTHON"):$PATH"
export LD_LIBRARY_PATH="$(dirname "$PYTHON")/../lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE="$HF_HOME"

CHUNK_FILES=($(find "$CHUNKS_DIR" -name "chunk_*.fasta.gz" | sort))
CHUNK_IDX=$((SLURM_ARRAY_TASK_ID - 1))

if [ $CHUNK_IDX -ge ${#CHUNK_FILES[@]} ]; then
    echo "Task ID ${SLURM_ARRAY_TASK_ID} exceeds number of chunks (${#CHUNK_FILES[@]}). Exiting."
    exit 0
fi

CHUNK_FILE="${CHUNK_FILES[$CHUNK_IDX]}"
CHUNK_NAME=$(basename "$CHUNK_FILE" .fasta.gz)
OUTPUT_PARQUET="${OUTPUT_DIR}/${CHUNK_NAME}.parquet"
DONE_FILE="${OUTPUT_DIR}/${CHUNK_NAME}.done"

echo "[$(date)] Model: ${MODEL_TYPE} | Chunk: ${CHUNK_NAME} | Max length: ${MAX_LENGTH}"
echo "[$(date)] Input: ${CHUNK_FILE}"
echo "[$(date)] Output: ${OUTPUT_PARQUET}"

if [ -f "$DONE_FILE" ]; then
    echo "[$(date)] Already completed, skipping."
    exit 0
fi

"$PYTHON" "${SCRIPTS_DIR}/generate_embeddings.py" \
    --fasta-file "$CHUNK_FILE" \
    --output-parquet "$OUTPUT_PARQUET" \
    --model-type "$MODEL_TYPE" \
    --max-length "$MAX_LENGTH" \
    --num-gpus 1 \
    --batch-size 16

if [ $? -eq 0 ] && [ -f "$OUTPUT_PARQUET" ]; then
    touch "$DONE_FILE"
    echo "[$(date)] Success: ${CHUNK_NAME}"
else
    echo "[$(date)] FAILED: ${CHUNK_NAME}"
    exit 1
fi
