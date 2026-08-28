"""
Build and query FAISS indices over FuncSeek 256-dim projected embeddings.

Embeddings are L2-normalised so inner product == cosine similarity.

Index types:
  flat    - IndexFlatIP: exact exhaustive search. Good up to ~100M vectors.
            229M UniProt: ~235GB RAM, ~2s per CPU query.
  ivfflat - IndexIVFFlat: inverted file, approximate. Partitions into nlist
            clusters and searches nprobe of them per query. Same RAM as flat
            but searches a fraction of the data. Good for 100M-1B vectors.
            ~95-99% recall with nprobe=64.
  ivfpq   - IndexIVFPQ: inverted file + product quantization. Compresses each
            256-dim float32 vector to pq_bytes bytes (~16x for pq_bytes=64).
            5B MGnify: ~320GB RAM (vs 5TB for flat). Good for 1B+ vectors.
            ~90-98% recall depending on nprobe and compression.

Multi-GPU: build-index uses all available GPUs via IndexShards (data sharding).
           query-index moves the index to all GPUs if enough VRAM is available.
           For flat 229M, ~47GB per GPU is needed — works on 5+ L40S GPUs.
"""
from pathlib import Path

import click
import faiss
import numpy as np
import polars as pl
from tqdm import tqdm


def _auto_nlist(n: int) -> int:
    """Rule of thumb: 4*sqrt(N), clamped to reasonable bounds."""
    return int(min(max(64, 4 * int(n ** 0.5)), 262144))


def build_index(projected_parquet: Path, output_dir: Path,
                index_type: str = 'flat',
                nlist: int = 0, nprobe: int = 64,
                pq_bytes: int = 64) -> None:
    """Build a FAISS index from a projected parquet and save to output_dir.

    Writes:
      <output_dir>/funcseek.index   - FAISS index
      <output_dir>/protein_ids.npy  - protein ID array (same order as index)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import os
    n_threads = int(os.environ.get('POLARS_MAX_THREADS', os.cpu_count() or 8))
    click.echo(f'Loading {projected_parquet} ({n_threads} threads)...')
    click.echo('  (this may take several minutes for large files)')
    df = pl.scan_parquet(projected_parquet).collect(streaming=True)
    protein_ids = np.array(df['protein_id'].to_list())
    dim_cols = [c for c in df.columns if c.startswith('dim_')]
    embeddings = np.array(df.select(dim_cols).to_numpy(), dtype=np.float32)
    del df
    n, d = embeddings.shape
    click.echo(f'Loaded {n:,} proteins, {d}-dim')

    n_gpus = faiss.get_num_gpus()
    use_gpu = n_gpus > 0

    if use_gpu:
        import torch
        total_vram = sum(
            torch.cuda.get_device_properties(i).total_memory
            for i in range(torch.cuda.device_count())
        )
        required = n * d * 4  # float32 bytes
        if required > total_vram * 0.85:
            click.echo(
                f'Index requires ~{required/1e9:.0f}GB VRAM but only '
                f'{total_vram/1e9:.0f}GB available across {n_gpus} GPU(s). '
                f'Building on CPU.'
            )
            use_gpu = False
        else:
            click.echo(f'Using {n_gpus} GPU(s) ({total_vram/1e9:.0f}GB total VRAM)')

    if index_type == 'flat':
        index = faiss.IndexFlatIP(d)
        if use_gpu:
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            index = faiss.index_cpu_to_all_gpus(index, co=co)

        chunk = 1_000_000
        for i in tqdm(range(0, n, chunk), desc='Building index'):
            index.add(embeddings[i:i + chunk])

    elif index_type in ('ivfflat', 'ivfpq'):
        if nlist == 0:
            nlist = _auto_nlist(n)
        click.echo(f'Index: {index_type}  nlist={nlist:,}  nprobe={nprobe}')

        quantizer = faiss.IndexFlatIP(d)

        if index_type == 'ivfflat':
            index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        else:
            if pq_bytes % (d // 4) != 0:
                raise ValueError(
                    f'pq_bytes ({pq_bytes}) must be divisible by {d // 4} for {d}-dim vectors'
                )
            click.echo(f'PQ compression: {d * 4} bytes -> {pq_bytes} bytes per vector '
                       f'({d * 4 / pq_bytes:.1f}x)')
            index = faiss.IndexIVFPQ(quantizer, d, nlist, pq_bytes, 8)

        index.nprobe = nprobe

        if use_gpu:
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            gpu_index = faiss.index_cpu_to_all_gpus(index, co=co)
        else:
            gpu_index = index

        n_train = min(n, max(50 * nlist, 100_000))
        click.echo(f'Training on {n_train:,} vectors...')
        rng = np.random.default_rng(42)
        train_idx = rng.choice(n, size=n_train, replace=False)
        gpu_index.train(embeddings[train_idx])
        click.echo('Training done')

        chunk = 1_000_000
        for i in tqdm(range(0, n, chunk), desc='Building index'):
            gpu_index.add(embeddings[i:i + chunk])

        if use_gpu:
            index = faiss.index_gpu_to_cpu(gpu_index)
        else:
            index = gpu_index

    else:
        raise ValueError(f'Unknown index_type: {index_type!r}. Choose: flat, ivfflat, ivfpq')

    index_path = output_dir / 'funcseek.index'
    ids_path   = output_dir / 'protein_ids.npy'

    if use_gpu and index_type == 'flat':
        index = faiss.index_gpu_to_cpu(index)

    faiss.write_index(index, str(index_path))
    np.save(ids_path, protein_ids)
    click.echo(f'Index saved: {index_path}  ({n:,} vectors, type={index_type})')
    click.echo(f'IDs saved:   {ids_path}')


def query_index(index_path: Path, ids_path: Path,
                embedding: np.ndarray, k: int = 10,
                use_gpu: bool = True) -> list[tuple[str, float]]:
    """Query a FAISS index with a single 256-dim L2-normalised embedding.

    Returns list of (protein_id, cosine_similarity) sorted by descending similarity.
    use_gpu: shard the index across all available GPUs before searching. Sharding
             (not replication) means an index too large for one GPU is split across
             GPUs, so it still fits — no single-GPU VRAM ceiling.
    """
    index = faiss.read_index(str(index_path))
    protein_ids = np.load(ids_path, allow_pickle=True)

    if use_gpu:
        n_gpus = faiss.get_num_gpus()
        if n_gpus == 0:
            raise RuntimeError(
                'GPU search requested but FAISS reports 0 GPUs. Check that '
                'faiss-gpu-cu12 is installed and CUDA is visible, or pass '
                '--no-gpu to search on CPU.'
            )
        co = faiss.GpuMultipleClonerOptions()
        co.shard = True  # split the index across all GPUs so large indices fit
        index = faiss.index_cpu_to_all_gpus(index, co=co)
        click.echo(f'Index sharded across {n_gpus} GPU(s)')

    q = np.array(embedding, dtype=np.float32).reshape(1, -1)
    scores, indices = index.search(q, k)

    return [(str(protein_ids[i]), float(scores[0][rank]))
            for rank, i in enumerate(indices[0]) if i >= 0]


@click.command('build-index')
@click.argument('projected_parquet', type=click.Path(exists=True, path_type=Path))
@click.option('--output-dir',  required=True,  type=click.Path(path_type=Path))
@click.option('--index-type',  default='flat',
              type=click.Choice(['flat', 'ivfflat', 'ivfpq']), show_default=True,
              help='flat: exact (good to ~100M). ivfflat: approximate, same RAM. ivfpq: approximate + compressed (good for 1B+).')
@click.option('--nlist',    default=0,  type=int, show_default=True,
              help='IVF cluster count (0 = auto: 4*sqrt(N)). ivfflat/ivfpq only.')
@click.option('--nprobe',   default=64, type=int, show_default=True,
              help='Cells to search per query. Higher = better recall, slower. ivfflat/ivfpq only.')
@click.option('--pq-bytes', default=64, type=int, show_default=True,
              help='Bytes per compressed vector (lower = less RAM, more loss). ivfpq only. Must divide d/4.')
def build_index_cmd(projected_parquet, output_dir, index_type, nlist, nprobe, pq_bytes):
    """Build a FAISS index from a projected embeddings parquet.

    \b
    Index types:
      flat    - exact, ~2s/query on CPU for 229M vectors
      ivfflat - approximate, ~95-99% recall, same RAM as flat
      ivfpq   - approximate + compressed, good for 1B+ vectors
                (256-dim float32 → 64 bytes = 16x compression)
    """
    build_index(projected_parquet, output_dir, index_type, nlist, nprobe, pq_bytes)
