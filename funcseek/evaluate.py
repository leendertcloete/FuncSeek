"""
Retrieval evaluation for FuncSeek: Precision@K, nearest-neighbour top-1, and
centroid retrieval with max-separation selection.

This is the code behind the benchmark tables in the paper. It runs off the files
in supporting_information/, so the reported numbers can be re-derived without
re-embedding anything.

Two evaluation modes:

  precision-at-k   Self-excluded retrieval within one labelled set. Reproduces
                   the BRENDA TrEMBL table directly from S8_Data_embeddings.

  benchmark        Query a test set against a reference index, by nearest
                   neighbour and by centroid matching. Reproduces the CARE
                   tables. Needs a projected reference index, which is not
                   shipped in supporting_information because of its size;
                   build one with `funcseek build-db` on the training set.
"""
from pathlib import Path

import click
import numpy as np
import polars as pl


def l2_normalise(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation, so a dot product gives cosine similarity."""
    mat = np.asarray(mat, dtype=np.float32)
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)


def ec_level(ec: str, level: int) -> str:
    """Truncate an EC string to `level` digits. Returns '' if it is too short."""
    parts = str(ec).split('.')
    if len(parts) < level:
        return ''
    return '.'.join(parts[:level])


def precision_at_k(embeddings: np.ndarray, labels: np.ndarray, k_values: list[int],
                   block: int = 512) -> dict:
    """Mean Precision@K under self-excluded retrieval within a single set.

    A query is eligible only when the index holds at least K other proteins
    sharing its label, so that 100% precision is attainable at that K. The
    eligible cohort is set at the largest K requested, and every K is scored
    over that cohort.

    Returns {k: {'precision': float, 'n_eligible': int}} with precision in [0, 1].
    """
    if len(embeddings) != len(labels):
        raise ValueError(f'embeddings ({len(embeddings)}) and labels ({len(labels)}) differ in length')

    normed = l2_normalise(embeddings)
    n = len(normed)
    max_k = max(k_values)
    if max_k >= n:
        raise ValueError(f'K={max_k} is not smaller than the index size ({n})')

    unique, counts = np.unique(labels, return_counts=True)
    label_counts = dict(zip(unique.tolist(), counts.tolist()))
    eligible = np.array([label_counts[lab] - 1 >= max_k for lab in labels])
    if not eligible.any():
        raise ValueError(f'No query is eligible at K={max_k}; the index has no label with {max_k + 1} members')

    hits = np.zeros((n, max_k), dtype=bool)
    for start in range(0, n, block):
        stop = min(start + block, n)
        sims = normed[start:stop] @ normed.T
        sims[np.arange(stop - start), np.arange(start, stop)] = -np.inf
        top = np.argpartition(-sims, max_k, axis=1)[:, :max_k]
        for row in range(stop - start):
            ranked = top[row][np.argsort(-sims[row, top[row]])]
            hits[start + row] = labels[ranked] == labels[start + row]

    return {
        k: {'precision': float(hits[eligible, :k].mean()),
            'n_eligible': int(eligible.sum())}
        for k in k_values
    }


def nn_top1(query_emb: np.ndarray, index_emb: np.ndarray, index_labels: np.ndarray,
            block: int = 512) -> np.ndarray:
    """Label of the single nearest neighbour in the index, for each query."""
    q = l2_normalise(query_emb)
    idx = l2_normalise(index_emb)
    out = np.empty(len(q), dtype=object)
    for start in range(0, len(q), block):
        stop = min(start + block, len(q))
        sims = q[start:stop] @ idx.T
        out[start:stop] = index_labels[np.argmax(sims, axis=1)]
    return out


def compute_centroids(index_emb: np.ndarray, index_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalised mean embedding per label.

    Returns (labels, centroid_matrix) with labels in sorted order.
    """
    labels = np.array(sorted(set(index_labels)))
    normed = l2_normalise(index_emb)
    centroids = np.zeros((len(labels), normed.shape[1]), dtype=np.float32)
    for i, lab in enumerate(labels):
        centroids[i] = normed[index_labels == lab].mean(axis=0)
    return labels, l2_normalise(centroids)


def centroid_predict(query_emb: np.ndarray, centroid_labels: np.ndarray,
                     centroids: np.ndarray, block: int = 512) -> tuple[np.ndarray, list]:
    """Assign each query to its nearest label centroid.

    Returns (top1_labels, maxsep_labels). The second applies the max-separation
    rule of Yu et al.: rank centroids by decreasing similarity, cut at the
    largest gap between consecutive scores, and return every label above the
    cut. That yields multi-label predictions for promiscuous enzymes.
    """
    q = l2_normalise(query_emb)
    top1 = np.empty(len(q), dtype=object)
    maxsep = []
    for start in range(0, len(q), block):
        stop = min(start + block, len(q))
        sims = q[start:stop] @ centroids.T
        order = np.argsort(-sims, axis=1)
        for row in range(stop - start):
            ranked = order[row]
            scores = sims[row, ranked]
            top1[start + row] = centroid_labels[ranked[0]]
            gaps = scores[:-1] - scores[1:]
            cut = int(np.argmax(gaps)) + 1
            maxsep.append([centroid_labels[i] for i in ranked[:cut]])
    return top1, maxsep


@click.command('precision-at-k')
@click.option('--embeddings', required=True, type=click.Path(exists=True, path_type=Path),
              help='NPZ holding projected embeddings plus labels.')
@click.option('--emb-key', default='embeddings', show_default=True,
              help='Array inside the NPZ holding the embeddings.')
@click.option('--label-key', default='ec_numbers', show_default=True,
              help='Array inside the NPZ holding the EC labels.')
@click.option('--labels-csv', default=None, type=click.Path(exists=True, path_type=Path),
              help='CSV with uniprot_accession,ec_number, used when the NPZ carries no labels.')
@click.option('--id-key', default='protein_ids', show_default=True,
              help='Array inside the NPZ holding accessions, for aligning --labels-csv.')
@click.option('--k', 'k_values', default='1,5,10', show_default=True,
              help='Comma-separated K values.')
@click.option('--ec-levels', default='1,2,3,4', show_default=True,
              help='Comma-separated EC levels to score.')
@click.option('--output', default=None, type=click.Path(path_type=Path),
              help='Write the results table to CSV.')
def precision_at_k_cmd(embeddings, emb_key, label_key, labels_csv, id_key,
                       k_values, ec_levels, output):
    """Precision@K by self-excluded retrieval within one labelled set.

    Reproduces the BRENDA TrEMBL table straight from supporting_information:

      funcseek precision-at-k \\
        --embeddings supporting_information/S8_Data_embeddings/brenda_trembl_projected.npz
    """
    ks = [int(x) for x in k_values.split(',')]
    levels = [int(x) for x in ec_levels.split(',')]

    with np.load(embeddings, allow_pickle=True) as z:
        if emb_key not in z.files:
            raise click.UsageError(f'{embeddings} has no array {emb_key!r}; found {z.files}')
        emb = z[emb_key]
        if label_key in z.files:
            ec = np.array([str(e) for e in z[label_key]])
        elif labels_csv is not None:
            if id_key not in z.files:
                raise click.UsageError(f'{embeddings} has no array {id_key!r} to align --labels-csv against')
            ids = np.array([str(p) for p in z[id_key]])
            table = pl.read_csv(labels_csv)
            mapping = dict(zip(table['uniprot_accession'].to_list(), table['ec_number'].to_list()))
            missing = [p for p in ids if p not in mapping]
            if missing:
                raise click.UsageError(f'{len(missing)} accessions are absent from {labels_csv} (e.g. {missing[:3]})')
            ec = np.array([str(mapping[p]) for p in ids])
        else:
            raise click.UsageError(
                f'{embeddings} has no array {label_key!r}. Pass --labels-csv with the EC numbers.'
            )

    click.echo(f'Loaded {len(emb):,} embeddings of dimension {emb.shape[1]}')
    rows = []
    for level in levels:
        labels = np.array([ec_level(e, level) for e in ec])
        result = precision_at_k(emb, labels, ks)
        for k, res in result.items():
            rows.append({'ec_level': level, 'K': k,
                         'precision_at_k': round(res['precision'] * 100, 2),
                         'n_eligible_queries': res['n_eligible']})
            click.echo(f'  EC{level}  P@{k:<5d} {res["precision"] * 100:6.2f}%  '
                       f'(n={res["n_eligible"]:,})')

    if output:
        pl.DataFrame(rows).write_csv(output)
        click.echo(f'\nWritten to {output}')


@click.command('benchmark')
@click.option('--query-embeddings', required=True, type=click.Path(exists=True, path_type=Path),
              help='NPY of projected query embeddings, one row per test protein.')
@click.option('--query-labels', required=True, type=click.Path(exists=True, path_type=Path),
              help='CSV of the test split, carrying an EC number column.')
@click.option('--index-embeddings', required=True, type=click.Path(exists=True, path_type=Path),
              help='NPY of projected reference embeddings.')
@click.option('--index-labels', required=True, type=click.Path(exists=True, path_type=Path),
              help='CSV with uniprot_accession,ec_number for the reference set.')
@click.option('--ec-column', default='EC number', show_default=True,
              help='EC column name in the query-labels CSV.')
@click.option('--output', default=None, type=click.Path(path_type=Path),
              help='Write per-query predictions to CSV.')
def benchmark_cmd(query_embeddings, query_labels, index_embeddings, index_labels,
                  ec_column, output):
    """Top-1 accuracy of a test split against a reference index.

    Scores nearest-neighbour retrieval and centroid matching side by side, which
    is the comparison reported for the CARE test sets. A query counts as correct
    when the retrieved EC4 is among its annotated EC numbers, so multi-functional
    enzymes are handled without special-casing.
    """
    q_emb = np.load(query_embeddings)
    i_emb = np.load(index_embeddings)

    q_table = pl.read_csv(query_labels)
    if ec_column not in q_table.columns:
        raise click.UsageError(f'{query_labels} has no column {ec_column!r}; found {q_table.columns}')
    if len(q_table) != len(q_emb):
        raise click.UsageError(
            f'{query_labels} has {len(q_table)} rows but {query_embeddings} has {len(q_emb)} embeddings'
        )
    truth = [{e.strip() for e in str(v).replace(',', ';').split(';') if e.strip()}
             for v in q_table[ec_column].to_list()]

    i_table = pl.read_csv(index_labels)
    if len(i_table) != len(i_emb):
        raise click.UsageError(
            f'{index_labels} has {len(i_table)} rows but {index_embeddings} has {len(i_emb)} embeddings'
        )
    i_labels = np.array([str(e) for e in i_table['ec_number'].to_list()])

    click.echo(f'Queries: {len(q_emb):,}   Index: {len(i_emb):,}   '
               f'EC4 classes: {len(set(i_labels)):,}')

    nn_pred = nn_top1(q_emb, i_emb, i_labels)
    cent_labels, centroids = compute_centroids(i_emb, i_labels)
    cent_pred, maxsep_pred = centroid_predict(q_emb, cent_labels, centroids)

    nn_hit = np.array([p in t for p, t in zip(nn_pred, truth)])
    cent_hit = np.array([p in t for p, t in zip(cent_pred, truth)])

    click.echo(f'  Nearest-neighbour top-1 : {nn_hit.mean() * 100:6.2f}%')
    click.echo(f'  Centroid top-1          : {cent_hit.mean() * 100:6.2f}%')

    if output:
        pl.DataFrame({
            'true_ec': [';'.join(sorted(t)) for t in truth],
            'nn_predicted_ec': list(nn_pred),
            'nn_correct': nn_hit.tolist(),
            'centroid_predicted_ec': list(cent_pred),
            'centroid_correct': cent_hit.tolist(),
            'centroid_maxsep_ec': [';'.join(p) for p in maxsep_pred],
        }).write_csv(output)
        click.echo(f'\nPer-query predictions written to {output}')
