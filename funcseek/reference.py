"""
Build a projected reference index from an accession list.

`funcseek benchmark` scores a test split against a reference set of projected
embeddings. That reference set is large, so it is not shipped with the
repository; this command rebuilds it from the accession lists in
supporting_information plus a UniProt FASTA.

    funcseek build-reference \\
        --accessions supporting_information/S1_Table_training_set.csv \\
        --fasta uniprot_sprot.fasta \\
        --output-dir reference/

Writes reference/index_embeddings.npy and reference/index_labels.csv, aligned
row for row and ready to pass straight to `funcseek benchmark`.

The FASTA is whatever release you are working against; download it from
https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/
Only the accessions named in the CSV are embedded, so the rest of the file is
ignored.
"""
from pathlib import Path

import click
import numpy as np
import polars as pl

from funcseek.utils import read_fasta

MAX_LENGTHS = {'esm2': 1024, 'prostt5': 2000, 'proteinbert': 2000}


def resolve_sequences(accessions: list[str], fasta_path: Path) -> dict[str, str]:
    """Pull the requested accessions out of a FASTA, keyed by accession.

    Accepts both bare accessions as the FASTA id and the UniProt `sp|P12345|NAME`
    form. Raises if any requested accession is absent, so a partial index is
    never built silently.
    """
    records = read_fasta(fasta_path)
    lookup = {}
    for header, seq in records.items():
        lookup[header] = seq
        parts = header.split('|')
        if len(parts) >= 2:
            lookup[parts[1]] = seq

    resolved = {}
    missing = []
    for acc in accessions:
        if acc in lookup:
            resolved[acc] = lookup[acc]
        else:
            missing.append(acc)
    if missing:
        raise click.UsageError(
            f'{len(missing)} of {len(accessions)} accessions are not in {fasta_path} '
            f'(e.g. {missing[:5]}). Use a UniProt release that contains them.'
        )
    return resolved


@click.command('build-reference')
@click.option('--accessions', required=True, type=click.Path(exists=True, path_type=Path),
              help='CSV with uniprot_accession,ec_number (e.g. S1_Table_training_set.csv).')
@click.option('--fasta', required=True, type=click.Path(exists=True, path_type=Path),
              help='UniProt FASTA holding the sequences for those accessions.')
@click.option('--output-dir', required=True, type=click.Path(path_type=Path),
              help='Directory for index_embeddings.npy and index_labels.csv.')
@click.option('--model-path', default=None, type=click.Path(path_type=Path),
              help='Projection head checkpoint. Defaults to the bundled model.')
@click.option('--batch-size', default=16, type=int, show_default=True)
@click.option('--device', default='cuda', show_default=True)
@click.option('--dtype', default='float32', type=click.Choice(['float32', 'float16']),
              show_default=True,
              help='Storage precision. float16 halves the file with no practical '
                   'effect on cosine ranking.')
@click.option('--keep-intermediates', is_flag=True, default=False,
              help='Keep the per-PLM parquet files instead of writing them to a temp dir.')
def build_reference_cmd(accessions, fasta, output_dir, model_path, batch_size,
                        device, dtype, keep_intermediates):
    """Embed and project an accession list into a reference index.

    Each of the three language models runs over the full accession list, so this
    is a GPU job: budget several hours for the 153,888-protein training set.
    Per-PLM parquets are written as it goes and skipped if already present, so
    an interrupted run can be restarted with the same command.
    """
    import tempfile

    from funcseek.embed import generate_embeddings
    from funcseek.project import project_parquets

    table = pl.read_csv(accessions)
    for column in ('uniprot_accession', 'ec_number'):
        if column not in table.columns:
            raise click.UsageError(
                f'{accessions} has no column {column!r}; found {table.columns}'
            )
    acc_list = table['uniprot_accession'].to_list()
    click.echo(f'Accessions requested: {len(acc_list):,}')

    sequences = resolve_sequences(acc_list, fasta)
    click.echo(f'Sequences resolved:   {len(sequences):,}')

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        work = output_dir if keep_intermediates else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        parquets = {}
        for model_type, max_length in MAX_LENGTHS.items():
            target = work / f'{model_type}.parquet'
            parquets[model_type] = target
            if target.exists():
                click.echo(f'{model_type}: already embedded, skipping')
                continue
            click.echo(f'Embedding with {model_type.upper()}...')
            frame = generate_embeddings(sequences, model_type, max_length,
                                        batch_size, device)
            frame.write_parquet(target, compression='zstd')
            click.echo(f'  {len(frame):,} embeddings -> {target}')

        click.echo('Projecting to 256-dim...')
        projected = project_parquets(
            parquets['esm2'], parquets['prostt5'], parquets['proteinbert'],
            model_path=model_path, device=device,
        )

    # project_parquets sorts by protein_id, so realign to the CSV row order and
    # emit the labels alongside, keeping embeddings and labels index-aligned.
    dim_columns = [c for c in projected.columns if c.startswith('dim_')]
    matrix = projected.select(dim_columns).to_numpy().astype(np.float32)
    position = {pid: i for i, pid in enumerate(projected['protein_id'].to_list())}

    absent = [a for a in acc_list if a not in position]
    if absent:
        raise click.UsageError(
            f'{len(absent)} accessions were lost during embedding (e.g. {absent[:5]})'
        )
    matrix = matrix[np.array([position[a] for a in acc_list])]

    embeddings_path = output_dir / 'index_embeddings.npy'
    labels_path = output_dir / 'index_labels.csv'
    np.save(embeddings_path, matrix.astype(np.float16 if dtype == 'float16' else np.float32))
    table.select(['uniprot_accession', 'ec_number']).write_csv(labels_path)

    size_mb = embeddings_path.stat().st_size / 1024 ** 2
    click.echo(f'\nWrote {matrix.shape[0]:,} x {matrix.shape[1]} {dtype} embeddings '
               f'({size_mb:.0f} MB)')
    click.echo(f'  {embeddings_path}')
    click.echo(f'  {labels_path}')
    click.echo('\nUse with:')
    click.echo(f'  funcseek benchmark --index-embeddings {embeddings_path} \\')
    click.echo(f'                     --index-labels {labels_path} ...')
