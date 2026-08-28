# Supporting Information

Data underlying the findings reported in:

> Cloete LJ, Patterton HG. Multi-PLM contrastive learning for protein functional similarity search. bioRxiv [Preprint]. 2026. doi: 10.64898/2026.08.07.738656

Tabulated data (S1 to S6) is plain CSV or TSV so the values can be extracted
directly. S7 to S9 hold the trained weights, the embeddings needed to reproduce
the reported retrieval metrics without a GPU, and the hyperparameter search
records. The remaining bulk artefacts (full SwissProt and TrEMBL embeddings,
FAISS indexes) are not included here: they are deterministic outputs of the
accession lists in S1 to S3 passed through the pinned models in S7, and can be
regenerated with the code in this repository.

---

## Contents

| File | Description | Rows |
|------|-------------|------|
| `S1_Table_training_set.csv` | UniProt accessions and EC numbers of the proteins used to train the projection head | 153,888 |
| `S2_Table_validation_set.csv` | UniProt accessions and EC numbers of the held-out validation proteins | 18,293 |
| `S3_Table_brenda_trembl_set.csv` | The BRENDA-validated TrEMBL enzymes used for the transfer evaluation | 8,031 |
| `S4_Table_brenda_precision_at_k.csv` | Precision@K on the BRENDA TrEMBL set, per method and EC level (source data for Table 6) | 24 |
| `S5_Table_brenda_error_disaggregation.csv` | Queries where CLEAN retrieves the correct EC4 and FuncSeek does not, with the EC3 near-miss flag | 70 |
| `S6_Data_diamond_blastp/` | Raw Diamond BLASTp output for the four CARE test sets | 4 files |
| `S7_Data_models/` | Trained projection head weights | 2 files |
| `S8_Data_embeddings/` | Projected and raw embeddings needed to verify the reported tables without a GPU | 7 files |
| `S9_Data_hyperparameters/` | Hyperparameter configuration selected by the Optuna search | 1 file |
| `CARE_test_splits/` | The four CARE test set definitions, included for convenience | 4 files |

---

## Notes on individual files

**S1 / S2.** The training and validation sets are a 90:10 split of the CARE
training universe, stratified by EC4 class, with EC4 classes of fewer than two
members excluded (a single member cannot form a positive pair). The split is
generated with `numpy.random.default_rng(42)`; the accession lists here are the
exact sets used in the paper. Where a protein carries more than one EC
annotation, only the first is used as its training label.

**S3.** TrEMBL entries carrying a BRENDA cross-reference, indicating
experimental characterisation in the primary literature. None of these proteins
appear in the training set. At K=10 this set yields 181 eligible EC4 classes
corresponding to 4,269 eligible queries.

**S4.** Self-excluded nearest-neighbour retrieval within the 8,031-protein set.
A query is counted as eligible when at least K other proteins in the index share
its EC label, so that 100% precision is attainable. The eligible cohort is fixed
at K=10, giving the 4,269 queries over which every reported K is evaluated.

**S5.** Disaggregation of the Precision@1 disagreements between the two methods
on the BRENDA TrEMBL set. FuncSeek retrieves the correct EC4 where CLEAN does
not in 482 cases; the reverse occurs in the 70 cases listed here. The
`same_ec3_near_miss` column marks the 78.6% of those cases where FuncSeek still
retrieved an enzyme of the correct reaction type (matching EC3) but the wrong
substrate specificity.

**S6.** Diamond BLASTp results reproduced in-house for the four CARE test sets.
Columns, in order: query accession, subject accession, percent identity,
E-value, bit score. No header row.

**S7.** Weights for the trained projection head, as PyTorch checkpoints.
`care_aligned_model.pt` is the head trained on the CARE universe with all CARE
test proteins excluded from both the training set and the reference index.
`sp_clean_model.pt` is the head trained across full SwissProt.

**S8.** Embeddings sufficient to re-derive the reported retrieval metrics without
re-running the language models.

- `brenda_trembl_projected.npz`: FuncSeek 256-d projections of the 8,031 BRENDA
  TrEMBL proteins, with accessions and EC numbers.
- `brenda_trembl_clean_projected.npz`: CLEAN 128-d projections of the same 8,031
  proteins, as the baseline.
- `clean_test_projected.npz`: CLEAN 128-d projections of the four CARE test sets.
- `test_*_raw2816.npy`: concatenated ESM2, ProstT5 and ProteinBERT embeddings
  (2816-d) for each of the four CARE test sets, in the row order of the
  corresponding file in `CARE_test_splits/`.

**S9.** The architecture and training hyperparameters selected by the Optuna
search, as reported in the Methods.

**CARE_test_splits.** Redistributed unchanged from the CARE benchmark for
convenience. The benchmark itself should be cited as Yang et al. (2024).