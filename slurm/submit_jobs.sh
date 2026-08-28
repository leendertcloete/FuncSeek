#!/bin/bash
# Generic submit script for FuncSeek embedding + projection pipeline.
#
# Usage:
#   bash submit_jobs.sh --chunks-dir <dir> --output-dir <base> --python <python> \
#                       --scripts-dir <dir> --model-path <pt> --account <account>
#
# Submits two SLURM array jobs:
#   1. embed    — one task per chunk, runs all 3 PLMs sequentially per task
#   2. project  — depends on embed, one task per chunk
#
# Each model's embed outputs land in <output-dir>/embeddings/{esm2,prostt5,proteinbert}/
# Projected outputs land in <output-dir>/projected/

set -euo pipefail

CHUNKS_DIR=""
OUTPUT_DIR=""
PYTHON=""
SCRIPTS_DIR=""
MODEL_PATH=""
ACCOUNT=""
ESM2_MAX_LEN=1024
PT5_MAX_LEN=2000
PB_MAX_LEN=2000
SLURM_DIR="$(dirname "$0")"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --chunks-dir)   CHUNKS_DIR="$2";   shift 2 ;;
        --output-dir)   OUTPUT_DIR="$2";   shift 2 ;;
        --python)       PYTHON="$2";       shift 2 ;;
        --scripts-dir)  SCRIPTS_DIR="$2";  shift 2 ;;
        --model-path)   MODEL_PATH="$2";   shift 2 ;;
        --account)      ACCOUNT="$2";      shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

for var in CHUNKS_DIR OUTPUT_DIR PYTHON SCRIPTS_DIR MODEL_PATH ACCOUNT; do
    if [ -z "${!var}" ]; then
        echo "ERROR: --$(echo $var | tr '_ ' '-' | tr '[:upper:]' '[:lower:]') is required"
        exit 1
    fi
done

N_CHUNKS=$(find "$CHUNKS_DIR" -name "chunk_*.fasta.gz" | wc -l)
if [ "$N_CHUNKS" -eq 0 ]; then
    echo "ERROR: no chunk_*.fasta.gz files found in $CHUNKS_DIR"
    exit 1
fi
echo "Found $N_CHUNKS chunks in $CHUNKS_DIR"

LOG_DIR="${OUTPUT_DIR}/logs"
ESM2_DIR="${OUTPUT_DIR}/embeddings/esm2"
PROSTT5_DIR="${OUTPUT_DIR}/embeddings/prostt5"
PB_DIR="${OUTPUT_DIR}/embeddings/proteinbert"
PROJ_DIR="${OUTPUT_DIR}/projected"

mkdir -p "$LOG_DIR" "$ESM2_DIR" "$PROSTT5_DIR" "$PB_DIR" "$PROJ_DIR"

submit_embed() {
    local MODEL_TYPE="$1"
    local MAX_LEN="$2"
    local OUT="$3"
    sbatch \
        --job-name="funcseek_embed_${MODEL_TYPE}" \
        --array="1-${N_CHUNKS}" \
        --export=ALL,\
MODEL_TYPE="${MODEL_TYPE}",\
MAX_LENGTH="${MAX_LEN}",\
CHUNKS_DIR="${CHUNKS_DIR}",\
OUTPUT_DIR="${OUT}",\
LOG_DIR="${LOG_DIR}",\
PYTHON="${PYTHON}",\
SCRIPTS_DIR="${SCRIPTS_DIR}",\
SLURM_ACCOUNT="${ACCOUNT}" \
        "${SLURM_DIR}/slurm_embed_chunk.sh"
}

ESM2_JID=$(submit_embed esm2 $ESM2_MAX_LEN "$ESM2_DIR" | awk '{print $NF}')
PT5_JID=$(submit_embed prostt5 $PT5_MAX_LEN "$PROSTT5_DIR" | awk '{print $NF}')
PB_JID=$(submit_embed proteinbert $PB_MAX_LEN "$PB_DIR" | awk '{print $NF}')

echo "Submitted embed jobs: ESM2=${ESM2_JID}  ProstT5=${PT5_JID}  ProteinBERT=${PB_JID}"

PROJ_JID=$(sbatch \
    --job-name="funcseek_project" \
    --array="1-${N_CHUNKS}" \
    --dependency="afterok:${ESM2_JID}:${PT5_JID}:${PB_JID}" \
    --export=ALL,\
ESM2_DIR="${ESM2_DIR}",\
PROSTT5_DIR="${PROSTT5_DIR}",\
PB_DIR="${PB_DIR}",\
OUTPUT_DIR="${PROJ_DIR}",\
LOG_DIR="${LOG_DIR}",\
MODEL_PATH="${MODEL_PATH}",\
PYTHON="${PYTHON}",\
SCRIPTS_DIR="${SCRIPTS_DIR}",\
SLURM_ACCOUNT="${ACCOUNT}" \
    "${SLURM_DIR}/slurm_project_chunk.sh" | awk '{print $NF}')

echo "Submitted project job: ${PROJ_JID} (depends on embed jobs)"
echo ""
echo "Monitor with: squeue -u \$USER"
echo "Projected output: ${PROJ_DIR}/"
