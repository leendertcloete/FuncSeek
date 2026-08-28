"""
FuncSeek contrastive training loop.
Extracted from proteinforge_benchmarks_2.ipynb (cell 10).

Usage:
    funcseek train --embeddings sp_embeddings.npz --ec-tsv Protein.tsv --output model.pt
"""
import json
from collections import defaultdict
from pathlib import Path

import click
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from funcseek.train.model import (
    ProjectionHead, SupConHardLoss,
    BEST_CONFIG, INPUT_DIM, OUTPUT_DIM, MAX_EPOCHS, EARLY_STOPPING_PATIENCE,
)
from funcseek.train.data import (
    ECDataset, CLEANBatchSampler, ec_collate_fn,
    compute_ec_centroids, build_hard_neg_table, stratified_split,
)

GLOBAL_SEED = 42


def train_model(config: dict, train_local, val_local, global_indices, ec_strs,
                embeddings_all, device: str) -> tuple:
    """Train a ProjectionHead and return (model, best_val_loss, history)."""
    model     = ProjectionHead(INPUT_DIM, config['hidden_dim'], OUTPUT_DIM, config['dropout']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, MAX_EPOCHS)
    criterion = SupConHardLoss(temperature=config['temperature'])
    jitter_std = config.get('jitter_std', 0.0)

    centroids      = compute_ec_centroids(train_local, global_indices, embeddings_all, ec_strs)
    hard_neg_table = build_hard_neg_table(centroids, config['n_hard_ec'])

    train_dataset = ECDataset(train_local, global_indices, embeddings_all, ec_strs)
    val_dataset   = ECDataset(val_local,   global_indices, embeddings_all, ec_strs)

    def _make_loaders(seed_offset=0):
        tr_s = CLEANBatchSampler(train_local, ec_strs, hard_neg_table,
                                  config['batch_n_ec'], config['n_pos'], config['n_neg'],
                                  GLOBAL_SEED + seed_offset)
        vl_s = CLEANBatchSampler(val_local, ec_strs, hard_neg_table,
                                  config['batch_n_ec'], config['n_pos'], config['n_neg'],
                                  GLOBAL_SEED + seed_offset + 1)
        tr_l = DataLoader(train_dataset, batch_sampler=tr_s,
                          num_workers=4, pin_memory=True, collate_fn=ec_collate_fn)
        vl_l = DataLoader(val_dataset,   batch_sampler=vl_s,
                          num_workers=2, pin_memory=True, collate_fn=ec_collate_fn)
        return tr_l, vl_l

    train_loader, val_loader = _make_loaders()

    best_val_loss    = float('inf')
    patience_counter = 0
    best_state       = None
    history          = {'epoch': [], 'train_loss': [], 'val_loss': [], 'lr': []}

    for epoch in range(MAX_EPOCHS):
        if epoch > 0 and epoch % config['centroid_refresh_epochs'] == 0:
            model.eval()
            chunks = []
            with torch.no_grad():
                for i in range(0, len(train_local), 4096):
                    batch_li = train_local[i:i+4096]
                    batch_gi = global_indices[batch_li]
                    x = torch.from_numpy(embeddings_all[batch_gi]).float().to(device)
                    chunks.append(model(x).cpu().numpy())
            proj_embs = np.vstack(chunks)

            new_centroids = {}
            ec_to_rows = defaultdict(list)
            for row_i, li in enumerate(train_local):
                ec = ec_strs[li]
                if ec:
                    ec_to_rows[ec].append(row_i)
            for ec, rows in ec_to_rows.items():
                c = proj_embs[rows].mean(axis=0).astype(np.float32)
                new_centroids[ec] = c / (np.linalg.norm(c) + 1e-8)
            hard_neg_table = build_hard_neg_table(new_centroids, config['n_hard_ec'])
            train_loader, val_loader = _make_loaders(seed_offset=epoch)
            print(f'  [epoch {epoch}] Refreshed centroids')

        model.train()
        train_losses = []
        for batch in train_loader:
            emb = batch['embedding'].to(device)
            if jitter_std > 0:
                emb = emb + jitter_std * torch.randn_like(emb)
            proj = model(emb)
            loss = criterion(proj, batch['ec_str'])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                val_losses.append(
                    criterion(model(batch['embedding'].to(device)), batch['ec_str']).item()
                )

        avg_train = float(np.mean(train_losses))
        avg_val   = float(np.mean(val_losses))
        lr        = optimizer.param_groups[0]['lr']
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train)
        history['val_loss'].append(avg_val)
        history['lr'].append(lr)

        print(f'Epoch {epoch+1}/{MAX_EPOCHS}: train={avg_train:.4f}  val={avg_val:.4f}  lr={lr:.2e}')

        if avg_val < best_val_loss:
            best_val_loss    = avg_val
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f'Early stopping at epoch {epoch+1}')
                break

        scheduler.step()

    model.load_state_dict(best_state)
    return model, best_val_loss, history


def _load_embeddings_and_ec(embeddings_npz: Path, ec_tsv: Path):
    """Load pre-computed embeddings and EC annotations from a Protein TSV.

    embeddings_npz: .npz with keys 'embeddings' (N x D) and 'domain_ids' (N,)
    ec_tsv: TSV with columns 'uniprot_id:ID(Protein-ID)' and 'ec_numbers'
    """
    data = np.load(embeddings_npz)
    protein_ids    = data['domain_ids'].tolist()
    embeddings_all = data['embeddings'].astype(np.float32)

    df_ec = (
        pl.scan_csv(ec_tsv, separator='\t', null_values=[''], truncate_ragged_lines=True)
        .select(['uniprot_id:ID(Protein-ID)', 'ec_numbers'])
        .rename({'uniprot_id:ID(Protein-ID)': 'protein_id'})
        .filter(pl.col('ec_numbers').is_not_null())
        .with_columns(pl.col('ec_numbers').str.split(';').list.first().str.strip_chars().alias('ec'))
        .filter(pl.col('ec') != '')
        .select(['protein_id', 'ec'])
        .collect()
    )

    pid_to_ec = dict(zip(df_ec['protein_id'].to_list(), df_ec['ec'].to_list()))
    pid_to_idx = {pid: i for i, pid in enumerate(protein_ids)}

    # only keep proteins with a full EC4 annotation
    def is_full_ec4(ec):
        parts = ec.split('.')
        return len(parts) == 4 and all(p.isdigit() for p in parts)

    eligible_pids = [p for p in protein_ids if p in pid_to_ec and is_full_ec4(pid_to_ec[p])]
    global_indices = np.array([pid_to_idx[p] for p in eligible_pids], dtype=np.int64)
    ec_strs        = np.array([pid_to_ec[p] for p in eligible_pids], dtype=object)

    return embeddings_all, global_indices, ec_strs


@click.command('train')
@click.option('--embeddings', required=True, type=click.Path(exists=True, path_type=Path),
              help='.npz with embeddings (N x 2816) and domain_ids')
@click.option('--ec-tsv', required=True, type=click.Path(exists=True, path_type=Path),
              help='Protein TSV with EC number annotations')
@click.option('--output', required=True, type=click.Path(path_type=Path),
              help='Output .pt checkpoint path')
@click.option('--config', default=None, type=click.Path(path_type=Path),
              help='JSON config file (defaults to BEST_CONFIG)')
@click.option('--device', default='cuda', show_default=True)
def train_cmd(embeddings, ec_tsv, output, config, device):
    """Train a FuncSeek projection head on pre-computed embeddings."""
    if config is not None:
        cfg = json.loads(Path(config).read_text())
    else:
        cfg = BEST_CONFIG.copy()

    click.echo('Loading embeddings and EC annotations...')
    embeddings_all, global_indices, ec_strs = _load_embeddings_and_ec(embeddings, ec_tsv)
    click.echo(f'Proteins with EC4: {len(global_indices):,}  '
               f'Unique EC4: {len(set(ec_strs)):,}')

    train_local, val_local = stratified_split(ec_strs, val_fraction=0.1, seed=GLOBAL_SEED)
    click.echo(f'Train: {len(train_local):,}  Val: {len(val_local):,}')

    click.echo('Training...')
    model, best_val, history = train_model(cfg, train_local, val_local,
                                            global_indices, ec_strs, embeddings_all, device)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'config':    cfg,
        'input_dim': INPUT_DIM,
        'output_dim': OUTPUT_DIM,
        'history':   history,
    }, output)
    click.echo(f'Saved: {output}  (best val loss: {best_val:.4f})')
