"""
Optuna hyperparameter search for FuncSeek.
Extracted from optuna_sp_clean.py — runs one process per GPU in parallel.

Usage:
    funcseek tune --embeddings sp_embeddings.npz --ec-tsv Protein.tsv --output-dir ./tune_results
"""
import json
import math
import os
import random
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

import click
import numpy as np
import torch
from joblib import Parallel, delayed

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

from funcseek.train.model import (
    ProjectionHead, SupConHardLoss,
    INPUT_DIM, OUTPUT_DIM, MAX_EPOCHS, EARLY_STOPPING_PATIENCE,
)
from funcseek.train.data import (
    ECDataset, CLEANBatchSampler, ec_collate_fn,
    compute_ec_centroids, build_hard_neg_table, stratified_split,
)
from funcseek.train.train import _load_embeddings_and_ec

GLOBAL_SEED = 42
N_OPTUNA_TRIALS = 100
OVERFITTING_PENALTY_ALPHA = 0.1

HPARAM_SEARCH_SPACE = {
    'learning_rate':           (1e-5, 5e-3),
    'temperature':             (0.05, 0.20),
    'hidden_dim':              [128, 256, 512, 1024, 2048],
    'batch_n_ec':              [32, 64, 128, 256],
    'n_pos':                   [4, 8, 16, 32],
    'n_neg':                   [4, 8, 16, 32, 64],
    'n_hard_ec':               [4, 8, 16, 32],
    'weight_decay':            (1e-6, 1e-2),
    'dropout':                 (0.0, 0.7),
    'jitter_std':              (0.0, 0.1),
    'centroid_refresh_epochs': [5, 10, 20, 50],
}

LOAD_LOCK_TIMEOUT = 180


def _acquire_load_lock(lock_path: Path):
    while True:
        if lock_path.exists():
            try:
                if time.time() - lock_path.stat().st_mtime < LOAD_LOCK_TIMEOUT:
                    time.sleep(5)
                    continue
            except FileNotFoundError:
                pass
        try:
            lock_path.write_text(str(os.getpid()))
            return
        except Exception:
            time.sleep(1)


def _run_gpu(gpu_id: int, embeddings_npz: Path, ec_tsv: Path, output_dir: Path):
    random.seed(GLOBAL_SEED + gpu_id)
    np.random.seed(GLOBAL_SEED + gpu_id)
    torch.manual_seed(GLOBAL_SEED + gpu_id)
    torch.cuda.manual_seed_all(GLOBAL_SEED + gpu_id)

    device = f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu'

    lock_path = output_dir / '.data_load.lock'
    _acquire_load_lock(lock_path)
    print(f'GPU{gpu_id}: loading data...', flush=True)
    try:
        embeddings_all, global_indices, ec_strs = _load_embeddings_and_ec(embeddings_npz, ec_tsv)
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass

    train_local, val_local = stratified_split(ec_strs, val_fraction=0.1, seed=GLOBAL_SEED)
    train_centroids = compute_ec_centroids(train_local, global_indices, embeddings_all, ec_strs)
    print(f'GPU{gpu_id}: {len(train_local):,} train  {len(val_local):,} val  '
          f'{len(train_centroids):,} EC4 centroids', flush=True)

    from torch.utils.data import DataLoader

    def objective(trial):
        cfg = {
            'learning_rate':           trial.suggest_float('learning_rate', *HPARAM_SEARCH_SPACE['learning_rate'], log=True),
            'temperature':             trial.suggest_float('temperature',   *HPARAM_SEARCH_SPACE['temperature']),
            'hidden_dim':              trial.suggest_categorical('hidden_dim',              HPARAM_SEARCH_SPACE['hidden_dim']),
            'batch_n_ec':              trial.suggest_categorical('batch_n_ec',              HPARAM_SEARCH_SPACE['batch_n_ec']),
            'n_pos':                   trial.suggest_categorical('n_pos',                   HPARAM_SEARCH_SPACE['n_pos']),
            'n_neg':                   trial.suggest_categorical('n_neg',                   HPARAM_SEARCH_SPACE['n_neg']),
            'n_hard_ec':               trial.suggest_categorical('n_hard_ec',               HPARAM_SEARCH_SPACE['n_hard_ec']),
            'weight_decay':            trial.suggest_float('weight_decay',  *HPARAM_SEARCH_SPACE['weight_decay'], log=True),
            'dropout':                 trial.suggest_float('dropout',       *HPARAM_SEARCH_SPACE['dropout']),
            'jitter_std':              trial.suggest_float('jitter_std',    *HPARAM_SEARCH_SPACE['jitter_std']),
            'centroid_refresh_epochs': trial.suggest_categorical('centroid_refresh_epochs', HPARAM_SEARCH_SPACE['centroid_refresh_epochs']),
        }

        torch.cuda.empty_cache()
        from funcseek.train.train import train_model
        model, best_val, history = train_model(
            cfg, train_local, val_local, global_indices, ec_strs, embeddings_all, device
        )
        del model
        torch.cuda.empty_cache()

        # Penalise overfitting using last training loss as proxy for train performance
        last_train = history['train_loss'][-1] if history['train_loss'] else best_val
        score = best_val + OVERFITTING_PENALTY_ALPHA * max(0.0, best_val - last_train)

        result = {'gpu': gpu_id, 'trial': trial.number, 'score': score,
                  'val': best_val, 'params': cfg}
        (output_dir / f'trial_gpu{gpu_id}_{trial.number:04d}.json').write_text(
            json.dumps(result, indent=2))

        all_results = [json.loads(p.read_text()) for p in sorted(output_dir.glob('trial_gpu*.json'))]
        best = min(all_results, key=lambda r: r['score'])
        print(f'  GPU{gpu_id} T{trial.number}: val={best_val:.4f}  score={score:.4f}  '
              + '  '.join(f'{k}={v}' for k, v in cfg.items()), flush=True)
        print(f'  --> global best: GPU{best["gpu"]} T{best["trial"]} score={best["score"]:.4f}  '
              + '  '.join(f'{k}={v}' for k, v in best["params"].items()), flush=True)
        return score

    n_trials = math.ceil(N_OPTUNA_TRIALS / max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=30)
    study  = optuna.create_study(direction='minimize', pruner=pruner)
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    best = study.best_trial
    print(f'GPU{gpu_id} done. Best local: T{best.number} score={best.value:.4f}', flush=True)


@click.command('tune')
@click.option('--embeddings', required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--ec-tsv',     required=True, type=click.Path(exists=True, path_type=Path))
@click.option('--output-dir', required=True, type=click.Path(path_type=Path))
@click.option('--n-trials',   default=100,   type=int, show_default=True)
def tune_cmd(embeddings, ec_tsv, output_dir, n_trials):
    """Optuna hyperparameter search — spawns one process per GPU."""
    global N_OPTUNA_TRIALS
    N_OPTUNA_TRIALS = n_trials

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    print(f'Launching {n_gpus} GPU workers, {n_trials} total trials...')
    Parallel(n_jobs=n_gpus, backend='loky')(
        delayed(_run_gpu)(gpu_id, embeddings, ec_tsv, output_dir)
        for gpu_id in range(n_gpus)
    )

    all_results = [json.loads(p.read_text()) for p in sorted(output_dir.glob('trial_gpu*.json'))]
    if not all_results:
        click.echo('No trial results found.')
        return

    best = min(all_results, key=lambda r: r['score'])
    click.echo(f'\nGlobal best: GPU{best["gpu"]} T{best["trial"]} score={best["score"]:.4f}')
    for k, v in best['params'].items():
        click.echo(f'  {k}: {v}')
    out_json = output_dir / 'best_hyperparameters.json'
    out_json.write_text(json.dumps(best, indent=2))
    click.echo(f'Saved: {out_json}')
