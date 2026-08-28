# FuncSeek

**Multi-PLM contrastive learning for protein functional similarity search.**

FuncSeek embeds proteins through three protein language models (ESM2, ProstT5, ProteinBERT), projects the concatenated 2816-dim representations to a 256-dim functional similarity space via a contrastive-trained projection head, and retrieves nearest neighbours with FAISS.

> Cloete LJ, Patterton HG. Multi-PLM contrastive learning for protein functional similarity search. bioRxiv [Preprint]. 2026. doi: 10.64898/2026.08.07.738656

---

## Benchmarks

| Benchmark | FuncSeek | CLEAN | BLASTp |
|-----------|----------|-------|--------|
| CARE ood30, test set (top-1 accuracy) | **64.6%** | 55.1% | 51.4% |
| CARE promiscuous, test set (top-1 accuracy) | **93.7%** | 69.4% | 93.7% |
| CARE validation set (EC4 P@1000) | **96.5%** | 69.0% | — |
| BRENDA TrEMBL transfer set (EC4 P@10) | **96.1%** | 86.7% | — |

FuncSeek values are nearest-neighbour retrieval. BLASTp is not evaluated in the Precision@K experiments (—).

---

## Installation

```bash
conda env create -f environment.yaml
conda activate funcseek
```

### Environment configuration

Copy `.env.template` to `.env` and fill in your paths, then source it before running:

```bash
cp .env.template .env
# edit .env
source .env
```

Key variables:

| Variable | Description |
|----------|-------------|
| `HF_HOME` | Parent directory of `proteinbert_models/` containing `default.pkl` (~183MB). ProteinBERT downloads via FTP which is blocked on most HPC clusters — the model must be placed manually. |
| `FUNCSEEK_INDEX_DIR` | Directory containing `funcseek.index` and `protein_ids.npy`. When set, `--index-dir` can be omitted from `funcseek query`. |
| `FUNCSEEK_CACHE_DIR` | Cache directory for projected query embeddings (256-dim `.npy` files). Avoids re-running 3 PLMs for repeated queries. Defaults to `~/.cache/funcseek`. |

---

## Quick start

### 1. Build a searchable database

If starting from a FASTA file (embeds all 3 PLMs + projects):

```bash
funcseek build-db proteins.fasta --output-dir ./db
```

If you already have a projected parquet (229M UniProt example):

```bash
funcseek build-index projected_256d.parquet --output-dir ./db
```

**Index types** — choose based on dataset size:

```bash
# Exact search — good up to ~100M vectors
funcseek build-index projected.parquet --output-dir ./db --index-type flat

# Approximate, ~95-99% recall, same RAM — good for 100M-1B
funcseek build-index projected.parquet --output-dir ./db --index-type ivfflat

# Approximate + compressed (~16x) — required for 1B+ vectors
funcseek build-index projected.parquet --output-dir ./db --index-type ivfpq
```

IVFFlat and IVFPQpartition vectors into clusters during build; at query time only the nearest `--nprobe` clusters are searched (exact within those clusters).

### 2. Query

```bash
# Raw amino acid string
funcseek query MVRLFYNPIKYLFYRR --k 10

# Fetch sequence from UniProt (self-hit removed automatically)
funcseek query --uniprot-id P00533 --k 10

# Fetch sequence from RCSB PDB
funcseek query --pdb-id 4HHB --chain A --k 10

# Single-entry FASTA file
funcseek query query.fasta --k 10
```

Also fetch associated PDB structures for each hit:

```bash
funcseek query --uniprot-id P00533 --k 20 --fetch-pdb --output results.tsv
```

Output columns (TSV): `rank`, `uniprot_id`, `cosine_similarity`, `pdb_ids` (semicolon-separated).

Use `--format json` for structured output instead.

Repeated queries use a cached projection — re-embed with `--force-projection`.

---

## CLI reference

```
funcseek build-db        <fasta>              Embed (3 PLMs) + project to 256-dim parquet
funcseek build-index     <projected.parquet>  Build FAISS index (flat / ivfflat / ivfpq)
funcseek build-reference ...                  Project an accession list into a reference index
funcseek query           <sequence|fasta>     Embed, project, retrieve top-K neighbours
funcseek project         ...                  Project pre-computed embedding parquets
funcseek precision-at-k  ...                  Precision@K within a labelled set
funcseek benchmark       ...                  Top-1 accuracy against a reference index
funcseek train           ...                  Train projection head on pre-computed embeddings
funcseek tune            ...                  Optuna hyperparameter search
```

Run `funcseek <command> --help` for full options.

---

## Model

The projection head maps concatenated PLM embeddings (ESM2 1280-dim + ProstT5 1024-dim + ProteinBERT 512-dim = 2816-dim) to a 256-dim L2-normalised space:

```
Linear(2816 -> 512) -> LayerNorm -> ReLU -> Dropout
Linear(512  -> 512) -> LayerNorm -> ReLU -> Dropout
Linear(512  -> 256) -> L2 normalise
```

Trained with supervised contrastive loss on SwissProt EC4 annotations using structured batches (CLEANBatchSampler: EC-class anchors + hard negatives from nearest EC centroids).

Pre-trained weights are included in `models/FuncSeek.pt` (tracked via Git LFS).

---

## Large-scale processing (SLURM)

For datasets too large to process in one job, use the provided SLURM scripts:

```bash
bash slurm/submit_jobs.sh \
    --chunks-dir /path/to/chunk_fastas \
    --output-dir /path/to/output \
    --python /path/to/env/bin/python3 \
    --scripts-dir /path/to/funcseek_scripts \
    --model-path models/FuncSeek.pt \
    --account your_slurm_account
```

This submits three parallel embed arrays (one per PLM) followed by a dependent projection array. Each chunk is crash-safe via `.done` sentinel files.

See `slurm/` for individual scripts and environment variable documentation.

---

## Training

To retrain the projection head on your own EC annotations:

```bash
# 1. Pre-compute embeddings for your FASTA
funcseek build-db proteins.fasta --output-dir ./embeddings

# 2. Train
funcseek train \
    --embeddings embeddings.npz \
    --ec-tsv Protein.tsv \
    --output projection_head.pt

# 3. Hyperparameter search (uses one process per available GPU)
funcseek tune \
    --embeddings embeddings.npz \
    --ec-tsv Protein.tsv \
    --output-dir ./tune_results \
    --n-trials 100
```

The `--ec-tsv` file should be a tab-separated file with columns `uniprot_id:ID(Protein-ID)` and `ec_numbers` (semicolon-separated, as exported from Neo4j or the UniProt graph schema used in the paper).

---

## Tests

```bash
source .env
pytest tests/ -v
```

Tests embed 5 known proteins (3 alcohol dehydrogenase isozymes + lysozyme + haemoglobin alpha), build a FAISS index, and assert that querying any ADH isozyme returns the other two in the top-3 results above the dissimilar proteins.

---

## Repository structure

```
funcseek/
  embed.py       PLM embedding (ESM2, ProstT5, ProteinBERT)
  project.py     Projection head inference
  index.py       FAISS index build and query
  utils.py       FASTA I/O, UniProt/PDB fetch, sequence normalisation
  train/
    model.py     ProjectionHead, SupConHardLoss
    data.py      ECDataset, CLEANBatchSampler, centroid utilities
    train.py     Training loop
    tune.py      Optuna search
  cli.py         Click entry point
models/
  FuncSeek.pt                Pre-trained weights (Git LFS)
slurm/
  slurm_embed_chunk.sh       SLURM array job: embed one chunk
  slurm_project_chunk.sh     SLURM array job: project one chunk
  submit_jobs.sh             Submit full pipeline for a dataset
.env.template                Environment variable template
```

---

## Requirements

- Python >= 3.10
- CUDA 12 (for GPU inference)
- See `environment.yaml` for the full pinned environment used in the paper

---

## Reproducing the published results

The BRENDA TrEMBL results run directly from the bundled supporting data, on CPU,
in a few seconds:

```bash
funcseek precision-at-k \
    --embeddings supporting_information/S8_Data_embeddings/brenda_trembl_projected.npz \
    --k 1,5,10 --ec-levels 1,2,3,4 --output brenda_pk.csv
```

The CLEAN baseline uses the same command against the baseline projections,
taking EC labels from the accession table:

```bash
funcseek precision-at-k \
    --embeddings supporting_information/S8_Data_embeddings/brenda_trembl_clean_projected.npz \
    --labels-csv supporting_information/S3_Table_brenda_trembl_set.csv
```

The CARE test sets are scored against a reference index. Build that index once
from the training accessions and a UniProt FASTA (GPU, several hours), then
benchmark against it:

```bash
funcseek build-reference \
    --accessions supporting_information/S1_Table_training_set.csv \
    --fasta uniprot_sprot.fasta \
    --output-dir reference/

funcseek benchmark \
    --query-embeddings  <projected test embeddings>.npy \
    --query-labels      supporting_information/CARE_test_splits/30_protein_test.csv \
    --index-embeddings  reference/index_embeddings.npy \
    --index-labels      reference/index_labels.csv \
    --output ood30_predictions.csv
```

`tests/test_evaluate.py` checks the BRENDA numbers against the shipped data:

```bash
pytest tests/test_evaluate.py --noconftest
```

---

## Data and model availability

- **Code:** this repository (https://github.com/leendertcloete/FuncSeek), archived at Zenodo (doi: 10.5281/zenodo.22149399).
- **Trained projection head:** `models/FuncSeek.pt`, and both checkpoints under `supporting_information/S7_Data_models/`.
- **Training and validation splits, and the 8,031 BRENDA-validated TrEMBL evaluation set:** `supporting_information/`, files S1 to S3.
- **Per-table source data:** `supporting_information/`, files S4 to S9.
- **CARE benchmark:** publicly available (Yang et al., 2024).
- **Protein sequences:** UniProt (SwissProt and TrEMBL), https://www.uniprot.org.

The full SwissProt and TrEMBL embedding matrices are not distributed. They are
deterministic outputs of the accession lists in S1 to S3 passed through the
models in S7, and can be regenerated with `funcseek build-reference`.

---

## Citation

If you use FuncSeek, please cite:

> Cloete LJ, Patterton HG. Multi-PLM contrastive learning for protein functional similarity search. bioRxiv [Preprint]. 2026. doi: 10.64898/2026.08.07.738656

---

## License

FuncSeek is released under the Apache License 2.0. See [LICENSE](LICENSE) for the full terms.
