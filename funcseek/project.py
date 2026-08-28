"""
Project concatenated PLM embeddings (2816-dim) through the FuncSeek projection head (256-dim L2-normalised).
"""
import importlib.resources
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


DEFAULT_MODEL_PATH = Path(__file__).parent.parent / 'models' / 'FuncSeek.pt'


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


def load_model(model_path: Path = None, device: str = 'cpu') -> tuple[ProjectionHead, dict]:
    """Load a FuncSeek ProjectionHead checkpoint.

    Returns (model, config) where config contains input_dim, output_dim, hidden_dim, dropout.
    """
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f'Model checkpoint not found: {model_path}')

    ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
    cfg = ckpt.get('config', {})
    config = {
        'input_dim':  ckpt.get('input_dim', 2816),
        'output_dim': ckpt.get('output_dim', 256),
        'hidden_dim': cfg.get('hidden_dim', 512),
        'dropout':    cfg.get('dropout', 0.1),
    }
    model = ProjectionHead(**config)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    return model, config


def project_parquets(esm2_parquet: Path, prostt5_parquet: Path, proteinbert_parquet: Path,
                     model_path: Path = None, output_parquet: Path = None,
                     batch_size: int = 4096, device: str = 'cuda') -> pl.DataFrame:
    """Project three per-PLM embedding parquets to 256-dim.

    Parquets must have been written by embed.py (columns: protein_id, dim_0, ..., dim_N).
    Sorts by protein_id to ensure consistent order across models before concatenating.
    Returns a polars DataFrame and optionally writes it to output_parquet.
    """
    device_str = device if torch.cuda.is_available() else 'cpu'
    model, config = load_model(model_path, device_str)
    output_dim = config['output_dim']

    click.echo('Loading ESM2 parquet...')
    esm2_df     = pl.read_parquet(esm2_parquet).sort('protein_id')
    click.echo('Loading ProstT5 parquet...')
    prostt5_df  = pl.read_parquet(prostt5_parquet).sort('protein_id')
    click.echo('Loading ProteinBERT parquet...')
    pb_df       = pl.read_parquet(proteinbert_parquet).sort('protein_id')

    ids = esm2_df['protein_id'].to_list()
    assert ids == prostt5_df['protein_id'].to_list(), 'protein_id mismatch: ESM2 vs ProstT5'
    assert ids == pb_df['protein_id'].to_list(),      'protein_id mismatch: ESM2 vs ProteinBERT'

    def _emb(df):
        cols = [c for c in df.columns if c.startswith('dim_')]
        return np.array(df.select(cols).to_numpy(), dtype=np.float32)

    concat = np.concatenate([_emb(esm2_df), _emb(prostt5_df), _emb(pb_df)], axis=1)
    del esm2_df, prostt5_df, pb_df
    assert concat.shape[1] == 2816, f'Expected 2816-dim input, got {concat.shape[1]}'

    n = len(ids)
    projected = np.zeros((n, output_dim), dtype=np.float32)
    with torch.no_grad():
        for i in tqdm(range(0, n, batch_size), desc='Projecting'):
            batch = torch.tensor(concat[i:i+batch_size], dtype=torch.float32).to(device_str)
            projected[i:i+batch_size] = model(batch).cpu().numpy()

    data = {'protein_id': ids}
    for d in range(output_dim):
        data[f'dim_{d}'] = projected[:, d]
    out_df = pl.DataFrame(data)

    if output_parquet is not None:
        Path(output_parquet).parent.mkdir(parents=True, exist_ok=True)
        out_df.write_parquet(output_parquet, compression='zstd')

    return out_df


def project_single(embedding: np.ndarray, model_path: Path = None,
                   device: str = 'cpu') -> np.ndarray:
    """Project a single 2816-dim concatenated embedding to 256-dim."""
    model, _ = load_model(model_path, device)
    x = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(x).squeeze(0).cpu().numpy()


@click.command('project')
@click.option('--esm2',        required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--prostt5',     required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--proteinbert', required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--output',      required=True, type=click.Path(path_type=Path))
@click.option('--model-path',  default=None,  type=click.Path(path_type=Path))
@click.option('--batch-size',  default=4096,  type=int, show_default=True)
@click.option('--device',      default='cuda', show_default=True)
def project_cmd(esm2, prostt5, proteinbert, output, model_path, batch_size, device):
    """Project ESM2 + ProstT5 + ProteinBERT parquets to 256-dim FuncSeek embeddings."""
    df = project_parquets(esm2, prostt5, proteinbert, model_path, output, batch_size, device)
    click.echo(f'Projected {len(df)} proteins -> {output}')
