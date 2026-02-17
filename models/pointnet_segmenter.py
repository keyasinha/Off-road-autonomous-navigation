"""
models/pointnet_segmenter.py
-----------------------------
PointNet++ semantic segmentation for off-road terrain classification.

Architecture
------------
Encoder: 3 Set Abstraction (SA) layers
  SA1: radius=0.5m,  K=32,  MLPs [32,32,64]
  SA2: radius=1.5m,  K=64,  MLPs [64,64,128]
  SA3: radius=4.0m,  K=128, MLPs [128,128,256]

Decoder: 3 Feature Propagation (FP) layers
  (interpolates back to original resolution)

Segmentation head: MLP [256,128,64] → num_classes

Labels: 0=ground, 1=rock/obstacle, 2=water/puddle, 3=vegetation, 4=unknown

Usage
-----
  # Training
  from models.pointnet_segmenter import PointNetPPSegmenter, train
  seg = PointNetPPSegmenter()
  train(seg, train_clouds, train_labels, save_path="models/weights/pointnetpp.pt")

  # Inference
  seg = PointNetPPSegmenter(weights_path="models/weights/pointnetpp.pt")
  labels = seg.predict(cloud_xyz)   # (N,) int
"""

from __future__ import annotations
import numpy as np
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

NUM_CLASSES = 5


# ═══════════════════════════════════════════════════════════════════
#  Core PointNet++ building blocks
# ═══════════════════════════════════════════════════════════════════

if HAS_TORCH:

    def _square_dist(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        """Pairwise squared L2 distance. src (B,N,C), dst (B,M,C) → (B,N,M)"""
        B, N, _ = src.shape
        _, M, _ = dst.shape
        dist = -2 * torch.bmm(src, dst.transpose(1, 2))        # (B,N,M)
        dist += (src ** 2).sum(-1, keepdim=True)                # (B,N,1)
        dist += (dst ** 2).sum(-1, keepdim=True).transpose(1, 2)  # (B,1,M)
        return dist.clamp(min=0)

    def _fps(xyz: torch.Tensor, n_points: int) -> torch.Tensor:
        """
        Farthest Point Sampling.
        xyz: (B, N, 3) → indices: (B, n_points)
        """
        B, N, _ = xyz.device, xyz.shape[0], xyz.shape[1]
        device   = xyz.device
        sampled  = torch.zeros(B, n_points, dtype=torch.long, device=device)
        dist     = torch.full((B, N), 1e10, device=device)
        farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)

        for i in range(n_points):
            sampled[:, i] = farthest
            centroid = xyz[torch.arange(B, device=device), farthest].unsqueeze(1)  # (B,1,3)
            d = ((xyz - centroid) ** 2).sum(-1)   # (B, N)
            dist = torch.minimum(dist, d)
            farthest = dist.argmax(dim=1)

        return sampled

    def _ball_query(
        radius: float, k: int, xyz: torch.Tensor, query: torch.Tensor
    ) -> torch.Tensor:
        """
        Ball query: find K nearest points within radius for each query.
        xyz:   (B, N, 3)
        query: (B, M, 3)
        → idx: (B, M, K)
        """
        B, N, _ = xyz.shape
        M        = query.shape[1]
        device   = xyz.device

        sq_dists = _square_dist(query, xyz)          # (B, M, N)
        idx      = sq_dists.argsort(dim=-1)[:, :, :k]   # (B, M, K)

        # Replace out-of-radius with first valid point
        first_idx = idx[:, :, 0:1].expand(-1, -1, k)
        mask      = sq_dists.gather(-1, idx) > radius ** 2
        idx[mask] = first_idx[mask]
        return idx

    class SharedMLP(nn.Module):
        """1D conv acting as shared MLP across points (B, C_in, N) → (B, C_out, N)"""
        def __init__(self, in_ch: int, out_ch: int, bn: bool = True):
            super().__init__()
            self.conv = nn.Conv1d(in_ch, out_ch, 1, bias=not bn)
            self.bn   = nn.BatchNorm1d(out_ch) if bn else nn.Identity()
        def forward(self, x):
            return F.relu(self.bn(self.conv(x)))

    class SetAbstraction(nn.Module):
        """
        PointNet++ Set Abstraction layer.
        Groups local neighbourhoods and extracts features.
        """
        def __init__(self, n_center: int, radius: float, k: int, in_ch: int, mlp_dims: list):
            super().__init__()
            self.n_center = n_center
            self.radius   = radius
            self.k        = k
            layers = []
            last_ch = in_ch + 3   # +3 for relative xyz
            for dim in mlp_dims:
                layers.append(SharedMLP(last_ch, dim))
                last_ch = dim
            self.mlp = nn.Sequential(*layers)

        def forward(self, xyz: torch.Tensor, features: torch.Tensor | None):
            """
            xyz:      (B, N, 3)
            features: (B, C, N) or None
            → new_xyz:  (B, n_center, 3)
            → new_feat: (B, mlp_dims[-1], n_center)
            """
            B, N, _ = xyz.shape
            # Sample centroids
            idx_fps  = _fps(xyz, self.n_center)    # (B, n_center)
            new_xyz  = xyz[torch.arange(B).unsqueeze(1), idx_fps]  # (B, n_center, 3)

            # Group
            idx_ball = _ball_query(self.radius, self.k, xyz, new_xyz)  # (B, n_center, K)

            grouped_xyz = xyz.unsqueeze(1).expand(-1, self.n_center, -1, -1)
            grouped_xyz = grouped_xyz.gather(
                2, idx_ball.unsqueeze(-1).expand(-1, -1, -1, 3)
            )  # (B, n_center, K, 3)
            grouped_xyz -= new_xyz.unsqueeze(2)   # relative coords

            if features is not None:
                # features: (B, C, N) → (B, N, C)
                feat_t  = features.transpose(1, 2)
                grouped = feat_t.unsqueeze(1).expand(-1, self.n_center, -1, -1)
                grouped = grouped.gather(
                    2, idx_ball.unsqueeze(-1).expand(-1, -1, -1, feat_t.shape[-1])
                )  # (B, n_center, K, C)
                grouped = torch.cat([grouped_xyz, grouped], dim=-1)  # (B, nc, K, 3+C)
            else:
                grouped = grouped_xyz  # (B, n_center, K, 3)

            # (B, nc, K, Ch) → (B, Ch, K, nc) → conv → max pool
            grouped = grouped.permute(0, 3, 2, 1)  # (B, Ch, K, nc)
            B2, Ch, K, nc = grouped.shape
            grouped = grouped.reshape(B2, Ch, K * nc)
            # Reshape for SharedMLP (operates on last dim)
            grouped = grouped.reshape(B2 * nc, Ch, K)

            # --- BN requires batch > 1; handle inference of single sample ---
            grouped = self.mlp(grouped)                  # (B*nc, mlp_out, K)
            new_feat = grouped.max(dim=-1)[0]            # (B*nc, mlp_out)
            new_feat = new_feat.reshape(B2, nc, -1).transpose(1, 2)  # (B, mlp_out, nc)
            return new_xyz, new_feat

    class FeaturePropagation(nn.Module):
        """
        PointNet++ Feature Propagation: upsample via inverse-distance interpolation.
        """
        def __init__(self, in_ch: int, mlp_dims: list):
            super().__init__()
            layers = []
            last_ch = in_ch
            for dim in mlp_dims:
                layers.append(SharedMLP(last_ch, dim))
                last_ch = dim
            self.mlp = nn.Sequential(*layers)

        def forward(
            self,
            xyz1: torch.Tensor, xyz2: torch.Tensor,
            feat1: torch.Tensor | None, feat2: torch.Tensor,
        ) -> torch.Tensor:
            """
            Interpolate feat2 (sparse) onto xyz1 (dense) using 3-NN weighting.
            xyz1: (B, N, 3) — target (denser)
            xyz2: (B, M, 3) — source (sparser)
            feat1: (B, C1, N) or None — skip connection
            feat2: (B, C2, M)
            → (B, mlp_dims[-1], N)
            """
            B, N, _ = xyz1.shape
            M = xyz2.shape[1]

            if M == 1:
                interp = feat2.expand(-1, -1, N)
            else:
                dists = _square_dist(xyz1, xyz2)          # (B, N, M)
                dists, idx = dists.topk(3, dim=-1, largest=False)  # (B, N, 3)
                dists = torch.clamp(dists, min=1e-10)
                weights = 1.0 / dists                    # (B, N, 3)
                weights = weights / weights.sum(-1, keepdim=True)

                feat2_t = feat2.transpose(1, 2)          # (B, M, C2)
                interp  = (
                    feat2_t.unsqueeze(1)
                    .expand(-1, N, -1, -1)
                    .gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, feat2_t.shape[-1]))
                    * weights.unsqueeze(-1)
                ).sum(2).transpose(1, 2)                 # (B, C2, N)

            if feat1 is not None:
                new_feat = torch.cat([interp, feat1], dim=1)
            else:
                new_feat = interp

            return self.mlp(new_feat)

    class PointNetPP(nn.Module):
        """
        Full PointNet++ segmentation network.
        Input:  (B, N, 3+C_in) — xyz + optional per-point features
        Output: (B, num_classes, N) — per-point logits
        """
        def __init__(self, in_feat_dim: int = 1, num_classes: int = NUM_CLASSES):
            super().__init__()
            # ── Encoder ────────────────────────────────────────────────
            self.sa1 = SetAbstraction(512,  0.5, 32,  in_feat_dim, [32,  32,  64])
            self.sa2 = SetAbstraction(128,  1.5, 64,  64,          [64,  64,  128])
            self.sa3 = SetAbstraction(32,   4.0, 128, 128,         [128, 128, 256])

            # ── Decoder ────────────────────────────────────────────────
            self.fp3 = FeaturePropagation(256 + 128, [256, 256])
            self.fp2 = FeaturePropagation(256 + 64,  [256, 128])
            self.fp1 = FeaturePropagation(128 + in_feat_dim, [128, 128, 128])

            # ── Segmentation head ───────────────────────────────────────
            self.head = nn.Sequential(
                nn.Conv1d(128, 128, 1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Conv1d(128, num_classes, 1),
            )

        def forward(self, xyz: torch.Tensor, features: torch.Tensor | None = None):
            """
            xyz:      (B, N, 3)
            features: (B, N, C) extra per-point features, or None
            → logits: (B, num_classes, N)
            """
            # Transpose features for conv: (B, C, N)
            feat0 = features.transpose(1, 2) if features is not None else None

            # Encode
            xyz1, f1 = self.sa1(xyz, feat0)
            xyz2, f2 = self.sa2(xyz1, f1)
            xyz3, f3 = self.sa3(xyz2, f2)

            # Decode
            f2 = self.fp3(xyz2, xyz3, f2, f3)
            f1 = self.fp2(xyz1, xyz2, f1, f2)
            f0 = self.fp1(xyz,  xyz1, feat0, f1)

            return self.head(f0)   # (B, num_classes, N)


# ═══════════════════════════════════════════════════════════════════
#  High-level wrapper
# ═══════════════════════════════════════════════════════════════════

class PointNetPPSegmenter:
    """
    Drop-in replacement for TerrainSegmenter that uses PointNet++.
    Falls back to heuristic if torch unavailable or no weights loaded.
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        in_feat_dim : int = 1,    # 1 = intensity only; use 8 for full features
        num_classes : int = NUM_CLASSES,
        chunk_size  : int = 8192, # process this many points at a time (memory)
    ):
        self._model      = None
        self._chunk_size = chunk_size
        self._in_feat_dim = in_feat_dim
        self._device     = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"

        if weights_path is not None and HAS_TORCH:
            p = Path(weights_path)
            if p.exists():
                self._model = PointNetPP(in_feat_dim, num_classes).to(self._device)
                self._model.load_state_dict(
                    torch.load(p, map_location=self._device)
                )
                self._model.eval()
                print(f"[PointNetPP] Loaded weights from {p}")
            else:
                print(f"[PointNetPP] Weights not found at {p}; using heuristic fallback.")

    def predict(self, cloud: np.ndarray, features: np.ndarray | None = None) -> np.ndarray:
        """
        cloud    : (N, 3+)  xyz [+ intensity in col 3]
        features : (N, 8)   full feature array (optional; improves accuracy)
        → labels : (N,) int
        """
        if self._model is None or not HAS_TORCH:
            from terrain.segmenter import TerrainSegmenter
            if features is None:
                raise ValueError("features required for heuristic fallback")
            return TerrainSegmenter._heuristic_predict(features)

        return self._chunked_predict(cloud, features)

    def _chunked_predict(self, cloud: np.ndarray, features: np.ndarray | None) -> np.ndarray:
        import torch
        N      = len(cloud)
        labels = np.zeros(N, dtype=np.int32)

        for start in range(0, N, self._chunk_size):
            end   = min(start + self._chunk_size, N)
            chunk_xyz = cloud[start:end, :3]

            # Pad to chunk_size with last point (PointNet++ needs fixed size)
            pad_n = self._chunk_size - (end - start)
            if pad_n > 0:
                chunk_xyz = np.vstack([chunk_xyz, np.tile(chunk_xyz[-1:], (pad_n, 1))])

            xyz_t = torch.tensor(chunk_xyz[None], dtype=torch.float32, device=self._device)

            feat_t = None
            if features is not None:
                chunk_feat = features[start:end, :self._in_feat_dim]
                if pad_n > 0:
                    chunk_feat = np.vstack([chunk_feat, np.tile(chunk_feat[-1:], (pad_n, 1))])
                feat_t = torch.tensor(chunk_feat[None], dtype=torch.float32, device=self._device)
            elif cloud.shape[1] > 3:
                intensity = cloud[start:end, 3:4]
                if pad_n > 0:
                    intensity = np.vstack([intensity, np.tile(intensity[-1:], (pad_n, 1))])
                feat_t = torch.tensor(intensity[None], dtype=torch.float32, device=self._device)

            with torch.no_grad():
                logits = self._model(xyz_t, feat_t)   # (1, C, chunk)
                preds  = logits[0].argmax(dim=0).cpu().numpy()

            labels[start:end] = preds[: end - start]

        return labels


# ═══════════════════════════════════════════════════════════════════
#  Training
# ═══════════════════════════════════════════════════════════════════

def train(
    model         : "PointNetPP",
    clouds        : list,           # list of (N_i, 3+) np arrays
    label_arrays  : list,           # list of (N_i,) int arrays
    save_path     : str | Path = "models/weights/pointnetpp.pt",
    epochs        : int   = 80,
    lr            : float = 1e-3,
    chunk_size    : int   = 8192,
    in_feat_dim   : int   = 1,
):
    """
    Train PointNet++ on a list of point cloud scans with per-point labels.

    clouds      : list of (N_i, 3+) preprocessed clouds
    label_arrays: list of (N_i,) integer labels (0-4)
    chunk_size  : crop each cloud to this many points per batch item
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch required for training.")

    import torch
    from torch.utils.data import Dataset, DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = model.to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit   = nn.CrossEntropyLoss(ignore_index=-1)

    class CloudDataset(Dataset):
        def __init__(self, clouds, labels, chunk_size, in_feat_dim):
            self.clouds     = clouds
            self.labels     = labels
            self.chunk_size = chunk_size
            self.in_feat_dim = in_feat_dim

        def __len__(self):
            return len(self.clouds)

        def __getitem__(self, idx):
            cloud = self.clouds[idx]
            label = self.labels[idx]
            N     = len(cloud)

            # Random crop / pad to chunk_size
            if N >= self.chunk_size:
                sel = np.random.choice(N, self.chunk_size, replace=False)
            else:
                sel = np.concatenate([np.arange(N),
                                       np.random.choice(N, self.chunk_size - N)])
            xyz   = torch.tensor(cloud[sel, :3], dtype=torch.float32)
            lbl   = torch.tensor(label[sel], dtype=torch.long)

            if cloud.shape[1] > 3:
                feat = torch.tensor(
                    cloud[sel, 3 : 3 + self.in_feat_dim], dtype=torch.float32
                )
            else:
                feat = torch.zeros(self.chunk_size, self.in_feat_dim)

            return xyz, feat, lbl

    ds     = CloudDataset(clouds, label_arrays, chunk_size, in_feat_dim)
    loader = DataLoader(ds, batch_size=4, shuffle=True,
                        num_workers=0, pin_memory=(device == "cuda"))

    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xyz_b, feat_b, lbl_b in loader:
            xyz_b  = xyz_b.to(device)
            feat_b = feat_b.to(device)
            lbl_b  = lbl_b.to(device)

            opt.zero_grad()
            logits = model(xyz_b, feat_b)         # (B, C, N)
            loss   = crit(logits, lbl_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()

        sched.step()
        avg = total_loss / len(loader)

        if avg < best_loss:
            best_loss = avg
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.cpu().state_dict(), save_path)
            model.to(device)

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:>3d}/{epochs}  loss={avg:.4f}  best={best_loss:.4f}")

    print(f"Training complete. Best model saved → {save_path}")