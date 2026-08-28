"""
Dataset, batch sampler, and centroid utilities for FuncSeek contrastive training.
Extracted from proteinforge_benchmarks_2.ipynb (cells 9, 6).
"""
import math
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class ECDataset(Dataset):
    """Dataset of protein embeddings with EC number labels.

    local_indices: positions within global_indices (train or val split)
    global_indices: positions into embeddings_all
    embeddings: full embedding matrix (all proteins)
    ec_strs: EC number strings aligned to local_indices
    """
    def __init__(self, local_indices, global_indices, embeddings, ec_strs):
        self.local_indices  = local_indices
        self.global_indices = global_indices
        self.embeddings     = embeddings
        self.ec_strs        = ec_strs

    def __len__(self):
        return len(self.local_indices)

    def __getitem__(self, local_idx):
        li = int(self.local_indices[local_idx])
        gi = int(self.global_indices[li])
        return {
            'embedding':  torch.from_numpy(self.embeddings[gi]).float(),
            'ec_str':     str(self.ec_strs[li]),
            'local_idx':  li,
        }


def ec_collate_fn(batch):
    return {
        'embedding':  torch.stack([b['embedding'] for b in batch]),
        'ec_str':     [b['ec_str'] for b in batch],
        'local_idx':  [b['local_idx'] for b in batch],
    }


class CLEANBatchSampler(Sampler):
    """Structured batch sampler: for each batch, select batch_n_ec EC classes,
    sample n_pos positives per class, and n_neg hard negatives (nearest EC centroids).
    """
    def __init__(self, local_indices, ec_strs, hard_neg_table,
                 batch_n_ec, n_pos, n_neg, seed):
        self.rng        = np.random.default_rng(seed)
        self.n_pos      = n_pos
        self.n_neg      = n_neg
        self.batch_n_ec = batch_n_ec

        ec_to_local = defaultdict(list)
        for dataset_idx, li in enumerate(local_indices):
            ec = ec_strs[li]
            if ec and ec in hard_neg_table:
                ec_to_local[ec].append(dataset_idx)

        self.ec_list = [ec for ec in sorted(ec_to_local) if len(ec_to_local[ec]) >= 2]
        self.ec_to_local = {ec: np.array(v) for ec, v in ec_to_local.items()
                            if ec in set(self.ec_list)}
        local_ec_set = set(self.ec_list)

        self.hard_neg_table = {}
        for ec in self.ec_list:
            neg_ecs, weights = hard_neg_table[ec]
            filtered = [(ne, w) for ne, w in zip(neg_ecs, weights)
                        if ne in local_ec_set and ne != ec]
            if filtered:
                f_ecs, f_w = zip(*filtered)
                f_w = np.array(f_w, dtype=np.float64)
                f_w /= f_w.sum()
                self.hard_neg_table[ec] = (list(f_ecs), f_w)
            else:
                others = [e for e in self.ec_list if e != ec]
                self.hard_neg_table[ec] = (
                    (others, np.ones(len(others), dtype=np.float64) / len(others))
                    if others else ([], np.array([]))
                )

        self.ec_list = [ec for ec in self.ec_list
                        if len(self.hard_neg_table[ec][0]) > 0]
        n_eligible = sum(len(self.ec_to_local[ec]) for ec in self.ec_list)
        items_per_batch = batch_n_ec * (n_pos + n_neg)
        self.n_batches = max(1, math.ceil(n_eligible / items_per_batch))

    def __iter__(self):
        ec_arr = np.array(self.ec_list)
        for _ in range(self.n_batches):
            n_pick = min(self.batch_n_ec, len(self.ec_list))
            chosen = self.rng.choice(ec_arr, size=n_pick, replace=False)
            batch = []
            for ec in chosen:
                pos_pool = self.ec_to_local[ec]
                batch.extend(self.rng.choice(
                    pos_pool, size=self.n_pos,
                    replace=(len(pos_pool) < self.n_pos)).tolist())
                neg_ecs, weights = self.hard_neg_table[ec]
                for neg_ec in self.rng.choice(neg_ecs, size=self.n_neg, replace=True, p=weights):
                    batch.append(int(self.rng.choice(self.ec_to_local[neg_ec])))
            yield batch

    def __len__(self):
        return self.n_batches


def compute_ec_centroids(local_indices, global_indices, embeddings, ec_strs) -> dict:
    ec_to_embs = defaultdict(list)
    for li in local_indices:
        ec = ec_strs[li]
        if ec:
            ec_to_embs[ec].append(embeddings[global_indices[li]])
    centroids = {}
    for ec, embs in ec_to_embs.items():
        c = np.mean(embs, axis=0).astype(np.float32)
        centroids[ec] = c / (np.linalg.norm(c) + 1e-8)
    return centroids


def build_hard_neg_table(centroids: dict, n_hard_ec: int) -> dict:
    ec_list = sorted(centroids.keys())
    C    = np.stack([centroids[ec] for ec in ec_list], axis=0)
    dot  = C @ C.T
    dist = np.sqrt(np.clip(2 - 2 * dot, 0, None))
    np.fill_diagonal(dist, np.inf)
    hard_neg_table = {}
    for i, ec in enumerate(ec_list):
        nearest_idx = np.argsort(dist[i])[:n_hard_ec]
        nearest_ecs = [ec_list[j] for j in nearest_idx]
        nearest_dists = dist[i][nearest_idx]
        weights = 1.0 / (nearest_dists + 1e-6)
        weights /= weights.sum()
        hard_neg_table[ec] = (nearest_ecs, weights)
    return hard_neg_table


def stratified_split(ec_strs, val_fraction: float = 0.1, seed: int = 42,
                     min_class_size: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """EC4-stratified train/val split of local indices into ec_strs.

    Returns (train_local, val_local) as int64 arrays of indices into ec_strs.
    EC4 classes with fewer than min_class_size members are excluded.
    """
    rng = np.random.default_rng(seed)
    ec4_to_local = defaultdict(list)
    for i, ec in enumerate(ec_strs):
        if ec:
            ec4_to_local[ec].append(i)

    train_local, val_local = [], []
    for ec, members in sorted(ec4_to_local.items()):
        if len(members) < min_class_size:
            continue
        arr = np.array(members)
        rng.shuffle(arr)
        n_val = max(1, round(len(arr) * val_fraction))
        val_local.extend(arr[:n_val].tolist())
        train_local.extend(arr[n_val:].tolist())

    return np.array(train_local, dtype=np.int64), np.array(val_local, dtype=np.int64)
