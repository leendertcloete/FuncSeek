"""
FuncSeek CLI entry point.

Commands:
  build-db        Embed a FASTA through all 3 PLMs and project to 256-dim
  build-index     Build a FAISS index from projected embeddings
  build-reference Embed and project an accession list into a reference index
  query           Embed a single sequence and find K nearest neighbours
  precision-at-k  Precision@K by self-excluded retrieval within a labelled set
  benchmark       Top-1 accuracy of a test split against a reference index
  train           Train a projection head on pre-computed embeddings
  tune            Optuna hyperparameter search
"""
import json
import tempfile
from pathlib import Path

import click
from dotenv import load_dotenv

# Load .env from cwd upward, then ~/.funcseek.env as a fallback.
# Already-set env vars are not overwritten (override=False).
load_dotenv()
load_dotenv(Path.home() / '.funcseek.env')
import numpy as np

from funcseek.embed import embed_cmd
from funcseek.project import project_cmd
from funcseek.index import build_index_cmd
from funcseek.evaluate import precision_at_k_cmd, benchmark_cmd
from funcseek.reference import build_reference_cmd
from funcseek.train.train import train_cmd
from funcseek.train.tune import tune_cmd


@click.group()
@click.version_option()
def main():
    """FuncSeek: multi-PLM protein functional similarity search."""


main.add_command(build_index_cmd,     name='build-index')
main.add_command(build_reference_cmd, name='build-reference')
main.add_command(project_cmd,         name='project')
main.add_command(precision_at_k_cmd,  name='precision-at-k')
main.add_command(benchmark_cmd,       name='benchmark')
main.add_command(train_cmd,          name='train')
main.add_command(tune_cmd,           name='tune')


@main.command('build-db')
@click.argument('fasta_file', type=click.Path(exists=True, path_type=Path))
@click.option('--output-dir', required=True, type=click.Path(path_type=Path))
@click.option('--model-path', default=None, type=click.Path(path_type=Path))
@click.option('--max-length', default=2000, type=int, show_default=True)
@click.option('--batch-size', default=16,   type=int, show_default=True)
@click.option('--device',     default='cuda', show_default=True)
def build_db(fasta_file, output_dir, model_path, max_length, batch_size, device):
    """Embed a FASTA (3 PLMs) and project to 256-dim FuncSeek embeddings.

    Produces <output-dir>/projected.parquet ready for build-index.
    """
    from funcseek.embed import generate_embeddings
    from funcseek.project import project_parquets
    from funcseek.utils import read_fasta

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f'Reading {fasta_file}...')
    sequences = read_fasta(fasta_file)
    click.echo(f'Loaded {len(sequences)} sequences')

    esm2_pq        = output_dir / 'esm2.parquet'
    prostt5_pq     = output_dir / 'prostt5.parquet'
    proteinbert_pq = output_dir / 'proteinbert.parquet'
    projected_pq   = output_dir / 'projected.parquet'

    for model_type, out_pq in [('esm2', esm2_pq),
                                ('prostt5', prostt5_pq),
                                ('proteinbert', proteinbert_pq)]:
        if out_pq.exists():
            click.echo(f'{model_type}: already done, skipping')
            continue
        click.echo(f'Embedding with {model_type.upper()}...')
        ml = 1024 if model_type == 'esm2' else max_length
        df = generate_embeddings(sequences, model_type, ml, batch_size, device)
        df.write_parquet(out_pq, compression='zstd')
        click.echo(f'  Saved {len(df)} embeddings -> {out_pq}')

    click.echo('Projecting to 256-dim...')
    project_parquets(esm2_pq, prostt5_pq, proteinbert_pq,
                     model_path=model_path, output_parquet=projected_pq,
                     device=device)
    click.echo(f'Done: {projected_pq}')


@main.command('query')
@click.option('--sequence',    default=None,
              help='Raw amino-acid sequence to query.')
@click.option('--fasta',       default=None, type=click.Path(path_type=Path),
              help='Path to a single-entry FASTA file to query.')
@click.option('--index-dir',   default=None, type=click.Path(exists=True, path_type=Path),
              help='Directory containing funcseek.index and protein_ids.npy. Defaults to $FUNCSEEK_INDEX_DIR.')
@click.option('--model-path',  default=None, type=click.Path(path_type=Path))
@click.option('--k',           default=10,   type=int, show_default=True)
@click.option('--output',      default=None, type=click.Path(), help='Write results to file (format set by --format)')
@click.option('--format',      'out_format', default='tsv', type=click.Choice(['tsv', 'json']), show_default=True)
@click.option('--uniprot-id',  default=None, help='Fetch sequence from UniProt (e.g. P00533)')
@click.option('--pdb-id',      default=None, help='Fetch sequence from RCSB PDB (e.g. 4HHB)')
@click.option('--chain',       default=None, help='PDB chain ID when entry has multiple chains (e.g. A)')
@click.option('--no-gpu',      is_flag=True, default=False,
              help='Force CPU for embedding and FAISS search. Default: auto-detect '
                   'and use all GPUs when available (index is sharded across them).')
@click.option('--fetch-pdb',        is_flag=True, default=False,
              help='For each hit, fetch associated PDB structures from UniProt (batched, 20 at a time).')
@click.option('--cache-dir',        default=None, type=click.Path(path_type=Path),
              help='Cache directory for projected embeddings. Defaults to $FUNCSEEK_CACHE_DIR or ~/.cache/funcseek.')
@click.option('--force-projection', is_flag=True, default=False,
              help='Ignore cached projection and re-embed from scratch.')
@click.option('--include-self',     is_flag=True, default=False,
              help='Include self-hit in results (only relevant for --uniprot-id queries).')
def query(sequence, fasta, index_dir, model_path, k, output, out_format, uniprot_id, pdb_id, chain, no_gpu, fetch_pdb, cache_dir, force_projection, include_self):
    """Find K nearest neighbours for a protein sequence.

    Provide the query as exactly one of: --sequence (raw amino acids),
    --fasta (single-entry FASTA file), --uniprot-id, or --pdb-id.
    """
    import hashlib
    import os
    import faiss
    import torch

    # Auto-detect GPUs and use them for both embedding and FAISS search unless
    # --no-gpu forces CPU. Sharding lets a large index span multiple GPUs.
    if no_gpu:
        device, use_gpu = 'cpu', False
        click.echo('Device: CPU (--no-gpu)')
    elif torch.cuda.is_available() and faiss.get_num_gpus() > 0:
        device, use_gpu = 'cuda', True
        click.echo(f'Device: GPU (torch {torch.cuda.device_count()}, '
                   f'faiss {faiss.get_num_gpus()} device(s))')
    else:
        device, use_gpu = 'cpu', False
        click.echo('Device: CPU (no CUDA GPU detected)')
    if index_dir is None:
        env_index = os.environ.get('FUNCSEEK_INDEX_DIR')
        if not env_index:
            raise click.UsageError('--index-dir is required (or set FUNCSEEK_INDEX_DIR in your .env)')
        index_dir = Path(env_index)
        if not index_dir.exists():
            raise click.UsageError(f'FUNCSEEK_INDEX_DIR does not exist: {index_dir}')

    if cache_dir is None:
        env_cache = os.environ.get('FUNCSEEK_CACHE_DIR', str(Path.home() / '.cache' / 'funcseek'))
        cache_dir = Path(env_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    from funcseek.embed import generate_embeddings
    from funcseek.index import query_index
    from funcseek.utils import read_fasta, fetch_uniprot_sequence, fetch_pdb_sequence

    # Resolve the query source: exactly one of --sequence / --fasta / --uniprot-id / --pdb-id.
    seq_text = sequence
    fasta_path = str(fasta) if fasta is not None else None
    sources = [s for s in [seq_text, fasta_path, uniprot_id, pdb_id] if s is not None]
    if len(sources) == 0:
        raise click.UsageError(
            'Provide one of: --sequence, --fasta, --uniprot-id, or --pdb-id.'
        )
    if len(sources) > 1:
        raise click.UsageError(
            '--sequence, --fasta, --uniprot-id, and --pdb-id are mutually exclusive.'
        )

    if uniprot_id is not None:
        click.echo(f'Fetching UniProt sequence for {uniprot_id}...')
        pid, sequence = fetch_uniprot_sequence(uniprot_id)
        click.echo(f'  ID:       {pid}')
        click.echo(f'  Length:   {len(sequence)} aa')
        _prefix = '  Sequence: '
        _wrap = 80 - len(_prefix)
        click.echo(_prefix + f'\n{" " * len(_prefix)}'.join(
            sequence[i:i + _wrap] for i in range(0, len(sequence), _wrap)
        ))
        cache_key = uniprot_id
    elif pdb_id is not None:
        click.echo(f'Fetching PDB sequence for {pdb_id}' + (f' chain {chain}' if chain else '') + '...')
        pid, sequence = fetch_pdb_sequence(pdb_id, chain)
        click.echo(f'  Entity:   {pid}')
        click.echo(f'  Length:   {len(sequence)} aa')
        _prefix = '  Sequence: '
        _wrap = 80 - len(_prefix)
        click.echo(_prefix + f'\n{" " * len(_prefix)}'.join(
            sequence[i:i + _wrap] for i in range(0, len(sequence), _wrap)
        ))
        cache_key = f'{pdb_id}_{chain}' if chain else pdb_id
    elif fasta_path is not None:
        seq_path = Path(fasta_path)
        if not seq_path.is_file():
            raise click.UsageError(f'FASTA file not found: {seq_path}')
        seqs = read_fasta(seq_path)
        if len(seqs) != 1:
            raise click.UsageError(f'FASTA must contain exactly one sequence, found {len(seqs)}')
        pid, sequence = next(iter(seqs.items()))
        cache_key = f'md5_{hashlib.md5(sequence.encode()).hexdigest()}'
    else:
        sequence = seq_text.strip()
        if not sequence:
            raise click.UsageError('Empty sequence provided.')
        pid = 'query'
        cache_key = f'md5_{hashlib.md5(sequence.encode()).hexdigest()}'

    cache_file = cache_dir / f'{cache_key}.npy'

    if cache_file.exists() and not force_projection:
        click.echo(f'Loading cached projection for {pid} ({cache_key})...')
        embedding = np.load(cache_file)
    else:
        click.echo(f'Embedding {pid} ({len(sequence)} aa)...')
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for model_type, max_len in [('esm2', 1024), ('prostt5', 2000), ('proteinbert', 2000)]:
                df = generate_embeddings({pid: sequence}, model_type, max_len, batch_size=1, device=device)
                df.write_parquet(tmp / f'{model_type}.parquet')

            # Project
            from funcseek.project import project_parquets
            proj_df = project_parquets(
                tmp / 'esm2.parquet',
                tmp / 'prostt5.parquet',
                tmp / 'proteinbert.parquet',
                model_path=model_path,
                device=device,
            )
            dim_cols = [c for c in proj_df.columns if c.startswith('dim_')]
            embedding = np.array(proj_df.select(dim_cols).to_numpy()[0], dtype=np.float32)
        np.save(cache_file, embedding)
        click.echo(f'Projection cached: {cache_file}')

    import time
    index_dir = Path(index_dir)
    # Fetch k+1 when using --uniprot-id so filtering the self-hit still returns k results
    fetch_k = k + 1 if (uniprot_id and not include_self) else k
    t0 = time.perf_counter()
    results = query_index(
        index_dir / 'funcseek.index',
        index_dir / 'protein_ids.npy',
        embedding, k=fetch_k, use_gpu=use_gpu,
    )
    search_s = time.perf_counter() - t0
    if search_s < 1:
        search_str = f'{search_s * 1000:.0f} ms'
    elif search_s < 60:
        search_str = f'{search_s:.1f} s'
    else:
        search_str = f'{int(search_s // 60)} min {int(search_s % 60)} s'

    if uniprot_id and not include_self:
        before = len(results)
        results = [(h, s) for h, s in results if h != uniprot_id]
        if len(results) < before:
            click.echo(f'  (self-hit {uniprot_id} removed)')
        results = results[:k]

    pdb_map = {}
    if fetch_pdb:
        from funcseek.utils import fetch_pdb_ids_for_uniprot
        click.echo('Fetching PDB structures from UniProt...')
        hit_ids = [h for h, _ in results]
        pdb_map = fetch_pdb_ids_for_uniprot(hit_ids, batch_size=20)

    click.echo(f'\nIndex search: {search_str}')
    click.echo(f'Top-{k} neighbours for {pid}:')
    for rank, (hit_id, score) in enumerate(results, 1):
        pdb_str = ''
        if fetch_pdb:
            pdbs = pdb_map.get(hit_id, [])
            pdb_str = f'  PDB: {", ".join(pdbs) if pdbs else "none"}'
        click.echo(f'  {rank:3d}.  {hit_id:<20s}  cosine={score:.4f}{pdb_str}')

    if output:
        rows = [
            {
                'rank':              r + 1,
                'uniprot_id':        h,
                'cosine_similarity': round(float(s), 6),
                'pdb_ids':           ';'.join(pdb_map.get(h, [])) if fetch_pdb else '',
            }
            for r, (h, s) in enumerate(results)
        ]
        out_path = Path(output)
        if out_format == 'tsv':
            header = '\t'.join(rows[0].keys())
            lines = [header] + ['\t'.join(str(v) for v in row.values()) for row in rows]
            out_path.write_text('\n'.join(lines) + '\n')
        else:
            out_path.write_text(json.dumps(rows, indent=2))
        click.echo(f'\nResults written to {output}')
