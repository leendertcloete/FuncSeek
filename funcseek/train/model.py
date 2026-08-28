"""
FuncSeek projection head and supervised contrastive loss.
Extracted from proteinforge_benchmarks_2.ipynb.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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


class SupConHardLoss(nn.Module):
    """Supervised contrastive loss with EC-number positives.

    Positives: same EC number. Negatives: everything else in the batch.
    Hard negatives are selected by the CLEANBatchSampler before this loss is called.
    """
    def __init__(self, temperature: float):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, ec_strs: list[str]) -> torch.Tensor:
        N = embeddings.shape[0]
        dev = embeddings.device
        sim = (embeddings @ embeddings.T) / self.temperature
        eye = torch.eye(N, dtype=torch.bool, device=dev)

        ec_arr = np.array(ec_strs, dtype=object)
        pos_np = (ec_arr[:, None] == ec_arr[None, :]) & (ec_arr[:, None] != np.array(''))
        np.fill_diagonal(pos_np, False)
        pos_mask = torch.from_numpy(pos_np).to(dev)

        n_pos = pos_mask.sum(dim=1).float()
        valid = n_pos > 0
        if not valid.any():
            return sim.new_tensor(0.0, requires_grad=True)

        log_denom = torch.logsumexp(sim.masked_fill(eye, float('-inf')), dim=1)
        pos_sum = (sim * pos_mask).sum(dim=1)
        return (log_denom[valid] - pos_sum[valid] / n_pos[valid]).mean()


# Best hyperparameters from Optuna search on full SwissProt EC-annotated proteins.
BEST_CONFIG = {
    'learning_rate':           0.0005,
    'temperature':             0.1,
    'hidden_dim':              512,
    'batch_n_ec':              64,
    'n_pos':                   8,
    'n_neg':                   30,
    'n_hard_ec':               10,
    'weight_decay':            1e-5,
    'dropout':                 0.1,
    'jitter_std':              0.01,
    'centroid_refresh_epochs': 50,
}

INPUT_DIM  = 2816   # ESM2(1280) + ProstT5(1024) + ProteinBERT(512)
OUTPUT_DIM = 256
MAX_EPOCHS = 500
EARLY_STOPPING_PATIENCE = 20
