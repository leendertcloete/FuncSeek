"""
Generate per-protein embeddings from raw sequences using ESM2, ProstT5, or ProteinBERT.

Output: polars parquet with columns protein_id, dim_0, ..., dim_N
  - ESM2:        1280-dim
  - ProstT5:     1024-dim
  - ProteinBERT:  512-dim
"""
import glob
import logging
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
os.environ.setdefault('HF_HUB_VERBOSITY', 'error')
logging.getLogger('transformers').setLevel(logging.ERROR)
logging.getLogger('huggingface_hub').setLevel(logging.ERROR)
logging.getLogger('torch').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

# Ensure conda CUDA/CuDNN libs take precedence over PyTorch's bundled ones.
# Must happen before any import that loads CUDA (torch, tensorflow).
if 'CONDA_PREFIX' in os.environ:
    conda_lib = os.path.join(os.environ['CONDA_PREFIX'], 'lib')
    current = os.environ.get('LD_LIBRARY_PATH', '')
    filtered = [p for p in current.split(':') if 'torch/lib' not in p and p]
    os.environ['LD_LIBRARY_PATH'] = conda_lib + (':' + ':'.join(filtered) if filtered else '')

# TensorFlow/CuDNN must be imported before torch when running ProteinBERT.
# Detect early so we can control the import order.
if '--model-type' in sys.argv and 'proteinbert' in sys.argv:
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    os.environ.setdefault('GLOG_minloglevel', '3')
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    if 'CONDA_PREFIX' in os.environ:
        cudnn_libs = sorted(glob.glob(str(Path(os.environ['CONDA_PREFIX']) / 'lib' / 'libcudnn.so.*')))
        if cudnn_libs:
            try:
                tf.load_library(cudnn_libs[-1])
            except Exception:
                pass

import click
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm

from funcseek.utils import read_fasta, embeddings_to_df

MIN_SEQ_LEN = 10  # sequences shorter than this are skipped


def _embed_batch_prostt5_esm2(batch_ids, batch_seqs, model_type, tokenizer, model, device):
    if model_type == 'prostt5':
        formatted = ["<AA2fold> " + " ".join(list(s)) for s in batch_seqs]
    else:
        formatted = batch_seqs

    ids = tokenizer.batch_encode_plus(
        formatted, add_special_tokens=True, padding='longest', return_tensors='pt'
    ).to(device)

    with torch.no_grad():
        output = model(ids.input_ids, attention_mask=ids.attention_mask)
        hidden = output.last_hidden_state

    results = []
    for i, mask in enumerate(ids.attention_mask):
        masked = hidden[i][mask.bool()]
        # exclude BOS/EOS special tokens
        if masked.shape[0] > 2:
            emb = masked[1:-1].mean(dim=0)
        else:
            emb = masked.mean(dim=0)
        results.append(emb.cpu().numpy())
    return results


def generate_embeddings(sequences: dict, model_type: str, max_length: int,
                        batch_size: int = 16, device: str = 'cuda') -> pl.DataFrame:
    """Embed a dict of {protein_id: sequence} and return a polars DataFrame."""
    model_type = model_type.lower()
    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')

    if model_type == 'prostt5':
        click.echo('Loading ProstT5...')
        from transformers import T5Tokenizer, T5EncoderModel
        tokenizer = T5Tokenizer.from_pretrained('Rostlab/ProstT5', do_lower_case=False)
        model = T5EncoderModel.from_pretrained('Rostlab/ProstT5').to(device_obj)
    elif model_type == 'esm2':
        click.echo('Loading ESM2...')
        from transformers import AutoTokenizer, AutoModel
        tokenizer = AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D')
        model = AutoModel.from_pretrained('facebook/esm2_t33_650M_UR50D').to(device_obj)
    elif model_type == 'proteinbert':
        click.echo('Loading ProteinBERT...')
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
        os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        if 'CONDA_PREFIX' in os.environ:
            cudnn_libs = sorted(glob.glob(str(Path(os.environ['CONDA_PREFIX']) / 'lib' / 'libcudnn.so.*')))
            if cudnn_libs:
                try:
                    tf.load_library(cudnn_libs[-1])
                except Exception:
                    pass
        from proteinbert import load_pretrained_model
        cache_dir = Path(os.environ.get('HF_HOME', Path.home() / '.cache')) / 'proteinbert_models'
        generator, input_encoder = load_pretrained_model(
            local_model_dump_dir=str(cache_dir), validate_downloading=False
        )
        full_model = generator.create_model(max_length + 2)
        pb_model = tf.keras.Model(
            inputs=full_model.inputs,
            outputs=full_model.get_layer('global-merge2-norm-block5').output
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Choose from: esm2, prostt5, proteinbert")

    if model_type != 'proteinbert':
        if device_obj.type != 'cpu':
            try:
                model.half()
            except RuntimeError:
                model.float()
        else:
            model.float()
        model.eval()

    # Sort by length for efficient padding
    sorted_items = sorted(sequences.items(), key=lambda x: len(x[1]))

    protein_ids = []
    embedding_arrays = []
    skipped = []

    batches = []
    cur_ids, cur_seqs = [], []
    for pid, seq in sorted_items:
        if len(seq) < MIN_SEQ_LEN:
            skipped.append((pid, len(seq)))
            continue
        if len(seq) > max_length:
            seq = seq[:max_length]
        cur_ids.append(pid)
        cur_seqs.append(seq)
        if len(cur_ids) >= batch_size:
            batches.append((cur_ids, cur_seqs))
            cur_ids, cur_seqs = [], []
    if cur_ids:
        batches.append((cur_ids, cur_seqs))

    for batch_ids, batch_seqs in tqdm(batches, desc=f'{model_type.upper()} embeddings'):
        try:
            if model_type == 'proteinbert':
                encoded = input_encoder.encode_X(batch_seqs, max_length + 2)
                embs = pb_model.predict(encoded, batch_size=len(batch_seqs), verbose=0)
                for pid, emb in zip(batch_ids, embs):
                    protein_ids.append(pid)
                    embedding_arrays.append(emb.astype(np.float32))
            else:
                embs = _embed_batch_prostt5_esm2(batch_ids, batch_seqs, model_type,
                                                  tokenizer, model, device_obj)
                protein_ids.extend(batch_ids)
                embedding_arrays.extend(embs)
        except torch.cuda.OutOfMemoryError:
            click.echo(f'OOM on batch — skipping {len(batch_ids)} sequences', err=True)
            for pid, seq in zip(batch_ids, batch_seqs):
                skipped.append((pid, len(seq)))
            torch.cuda.empty_cache()

    if skipped:
        click.echo(f'Skipped {len(skipped)} sequences (too short or OOM)', err=True)

    return embeddings_to_df(protein_ids, np.array(embedding_arrays, dtype=np.float32))


@click.command('embed')
@click.argument('fasta_file', type=click.Path(exists=True, path_type=Path))
@click.option('--model-type', type=click.Choice(['esm2', 'prostt5', 'proteinbert']), required=True)
@click.option('--output', type=click.Path(path_type=Path), required=True, help='Output .parquet path')
@click.option('--max-length', default=2000, type=int, show_default=True)
@click.option('--batch-size', default=16, type=int, show_default=True)
@click.option('--device', default='cuda', show_default=True)
def embed_cmd(fasta_file, model_type, output, max_length, batch_size, device):
    """Generate PLM embeddings for all proteins in a FASTA file."""
    click.echo(f'Reading {fasta_file}...')
    sequences = read_fasta(fasta_file)
    click.echo(f'Loaded {len(sequences)} sequences')

    df = generate_embeddings(sequences, model_type, max_length, batch_size, device)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output, compression='zstd')
    click.echo(f'Saved {len(df)} embeddings -> {output}')
