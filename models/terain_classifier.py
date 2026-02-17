"""
models/terrain_classifier.py
-----------------------------
Training pipeline wrapper for terrain segmentation.

Supports two backends:
  1. TerrainMLP   (fast, feature-based, no raw geometry)
  2. PointNetPP   (accurate, geometry-aware, needs GPU for large clouds)

Provides:
  - DatasetBuilder   : build train/val splits from your LiDAR archive
  - ClassBalancer    : handle extreme class imbalance (water/unknown are rare)
  - Trainer          : training loop with early stopping + checkpointing
  - Evaluator        : per-class IoU, confusion matrix, F1
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


NUM_CLASSES = 5
CLASS_NAMES = ["ground", "obstacle", "water", "vegetation", "unknown"]

# Typical class frequencies in off-road datasets — used for loss weighting
DEFAULT_CLASS_WEIGHTS = [1.0, 2.5, 8.0, 3.0, 5.0]


# ═══════════════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════════════

# Use plain object if torch unavailable
_BaseDataset = Dataset if HAS_TORCH else object

class TerrainDataset(_BaseDataset):
    """
    Point-wise terrain classification dataset.

    Each item is a single point's feature vector + label.
    For PointNet++, use CloudDataset in pointnet_segmenter.py instead.

    Parameters
    ----------
    features   : (N, 8) float32
    labels     : (N,) int  0-4
    augment    : apply random noise augmentation
    """

    def __init__(
        self,
        features : np.ndarray,
        labels   : np.ndarray,
        augment  : bool = True,
        noise_std: float = 0.02,
    ):
        self.features  = features.astype(np.float32)
        self.labels    = labels.astype(np.int64)
        self.augment   = augment
        self.noise_std = noise_std

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feat = self.features[idx].copy()
        lbl  = self.labels[idx]

        if self.augment:
            feat += np.random.normal(0, self.noise_std, feat.shape).astype(np.float32)
            feat = np.clip(feat, -10, 10)

        if HAS_TORCH:
            return torch.tensor(feat), torch.tensor(lbl)
        return feat, lbl


# ═══════════════════════════════════════════════════════════════════
#  Dataset builder from LiDAR archive
# ═══════════════════════════════════════════════════════════════════

class DatasetBuilder:
    """
    Build a labelled dataset from a directory of LiDAR scans.

    Expected directory structure:
      data_root/
        scan_001.las  (or .npy / .pcd)
        scan_001_labels.npy   ← integer labels per point
        scan_002.las
        scan_002_labels.npy
        ...

    Or, if no labels exist, auto-label with the heuristic segmenter.
    """

    def __init__(
        self,
        data_root    : str | Path,
        label_suffix : str = "_labels.npy",
        auto_label   : bool = True,   # use heuristic if label file missing
        val_fraction : float = 0.15,
        max_points_per_scan: int = 100_000,
    ):
        self.data_root   = Path(data_root)
        self.label_suffix = label_suffix
        self.auto_label  = auto_label
        self.val_fraction = val_fraction
        self.max_pts     = max_points_per_scan

    def build(self) -> Tuple["TerrainDataset", "TerrainDataset"]:
        """
        Scan the data_root, load + featurise all clouds, return train/val datasets.
        """
        from lidar.loader      import load_point_cloud
        from lidar.preprocessor import preprocess
        from terrain.feature_extractor import extract_features
        from terrain.segmenter import TerrainSegmenter

        all_features = []
        all_labels   = []
        heuristic_seg = TerrainSegmenter() if self.auto_label else None

        scan_paths = sorted(
            p for p in self.data_root.iterdir()
            if p.suffix in (".las", ".laz", ".pcd", ".ply", ".npy", ".txt")
            and not p.stem.endswith("_labels")
        )

        if not scan_paths:
            raise FileNotFoundError(f"No scan files found in {self.data_root}")

        print(f"[DatasetBuilder] Found {len(scan_paths)} scans.")

        for scan_path in scan_paths:
            try:
                cloud   = load_point_cloud(scan_path)
                cloud   = preprocess(cloud, voxel_size=0.25)
                feats   = extract_features(cloud, radius=1.0)

                # Subsample
                N = len(cloud)
                if N > self.max_pts:
                    idx   = np.random.choice(N, self.max_pts, replace=False)
                    feats = feats[idx]
                    N     = self.max_pts

                label_path = scan_path.with_name(scan_path.stem + self.label_suffix)
                if label_path.exists():
                    labels_full = np.load(label_path)
                    if len(labels_full) != len(cloud):
                        labels_full = labels_full[:N]
                    if N < len(labels_full):
                        labels_full = labels_full[idx]
                    labels = labels_full.astype(np.int32)
                elif self.auto_label and heuristic_seg is not None:
                    labels = heuristic_seg.predict(feats)
                else:
                    print(f"  Skipping {scan_path.name} (no labels)")
                    continue

                all_features.append(feats)
                all_labels.append(labels)
                print(f"  Loaded {scan_path.name}: {N:,} pts")

            except Exception as e:
                print(f"  Error loading {scan_path.name}: {e}")
                continue

        if not all_features:
            raise RuntimeError("No valid scans loaded.")

        X = np.vstack(all_features)
        y = np.concatenate(all_labels)

        # Shuffle and split
        perm = np.random.permutation(len(X))
        X, y = X[perm], y[perm]
        n_val = int(len(X) * self.val_fraction)

        train_ds = TerrainDataset(X[n_val:], y[n_val:], augment=True)
        val_ds   = TerrainDataset(X[:n_val],  y[:n_val],  augment=False)
        print(f"[DatasetBuilder] Train: {len(train_ds):,}  Val: {len(val_ds):,}")
        return train_ds, val_ds

    @classmethod
    def from_tartanground_npz(
        cls,
        npz_dir      : str,
        val_fraction : float = 0.15,
        max_pts_per_file: int = 80_000,
    ) -> tuple:
        """
        Load pre-built training data from build_imu_risk_dataset() output.

        npz_dir: path to directory containing traj_*.npz files
                 (produced by models/feedback_loop.build_imu_risk_dataset)

        Each .npz contains: features(N,8), labels(N,), risks(N,)

        Returns (train_ds, val_ds) as TerrainDataset objects.
        """
        from pathlib import Path
        npz_dir = Path(npz_dir)
        files   = sorted(npz_dir.glob("traj_*.npz"))
        if not files:
            raise FileNotFoundError(f"No traj_*.npz files in {npz_dir}")

        print(f"[DatasetBuilder] Loading {len(files)} TartanGround .npz files...")
        all_f, all_l = [], []

        for fpath in files:
            data   = np.load(fpath)
            feats  = data["features"]
            labels = data["labels"]
            N = len(feats)
            if N > max_pts_per_file:
                idx    = np.random.choice(N, max_pts_per_file, replace=False)
                feats  = feats[idx]
                labels = labels[idx]
            all_f.append(feats)
            all_l.append(labels)

        X    = np.vstack(all_f)
        y    = np.concatenate(all_l)
        perm = np.random.permutation(len(X))
        X, y = X[perm], y[perm]
        n_val = int(len(X) * val_fraction)

        train_ds = TerrainDataset(X[n_val:], y[n_val:], augment=True)
        val_ds   = TerrainDataset(X[:n_val], y[:n_val], augment=False)
        print(f"[DatasetBuilder] Train: {len(train_ds):,}  Val: {len(val_ds):,}")
        return train_ds, val_ds


# ═══════════════════════════════════════════════════════════════════
#  Trainer
# ═══════════════════════════════════════════════════════════════════

class Trainer:
    """
    Training loop with:
      - Weighted loss for class imbalance
      - Cosine LR schedule
      - Early stopping
      - Checkpoint on best val loss
    """

    def __init__(
        self,
        save_path     : str | Path = "models/weights/terrain_classifier.pt",
        epochs        : int   = 60,
        lr            : float = 1e-3,
        batch_size    : int   = 1024,
        class_weights : List[float] | None = None,
        patience      : int   = 10,
    ):
        self.save_path     = Path(save_path)
        self.epochs        = epochs
        self.lr            = lr
        self.batch_size    = batch_size
        self.class_weights = class_weights or DEFAULT_CLASS_WEIGHTS
        self.patience      = patience

    def fit(
        self,
        model,
        train_ds : "TerrainDataset",
        val_ds   : "TerrainDataset",
    ):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch required.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model  = model.to(device)

        weights = torch.tensor(self.class_weights, dtype=torch.float32, device=device)
        crit    = nn.CrossEntropyLoss(weight=weights)
        opt     = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        # Balanced sampling
        label_arr = train_ds.labels
        class_freq = np.bincount(label_arr, minlength=NUM_CLASSES).astype(float)
        class_freq = np.where(class_freq == 0, 1, class_freq)
        sample_w   = (1.0 / class_freq)[label_arr]
        sampler    = WeightedRandomSampler(
            torch.tensor(sample_w, dtype=torch.float32),
            num_samples=len(train_ds), replacement=True
        )

        train_loader = DataLoader(train_ds, batch_size=self.batch_size,
                                  sampler=sampler, num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=self.batch_size * 2,
                                  shuffle=False, num_workers=0)

        best_val   = float("inf")
        no_improve = 0

        for epoch in range(1, self.epochs + 1):
            # ── Train ──────────────────────────────────────────────────
            model.train()
            train_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                train_loss += loss.item() * len(xb)
            train_loss /= len(train_ds)

            # ── Validate ───────────────────────────────────────────────
            model.eval()
            val_loss = 0.0
            all_preds, all_true = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb)
                    val_loss += crit(logits, yb).item() * len(xb)
                    all_preds.append(logits.argmax(dim=1).cpu().numpy())
                    all_true.append(yb.cpu().numpy())
            val_loss /= len(val_ds)
            sched.step()

            # ── Metrics ────────────────────────────────────────────────
            preds = np.concatenate(all_preds)
            true  = np.concatenate(all_true)
            iou   = _compute_iou(preds, true, NUM_CLASSES)
            miou  = np.nanmean(iou)

            if val_loss < best_val:
                best_val   = val_loss
                no_improve = 0
                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.cpu().state_dict(), self.save_path)
                model.to(device)
                marker = " ← best"
            else:
                no_improve += 1
                marker = ""

            if epoch % 5 == 0:
                print(f"  Epoch {epoch:>3d}/{self.epochs}  "
                      f"train={train_loss:.4f}  val={val_loss:.4f}  "
                      f"mIoU={miou:.3f}{marker}")

            if no_improve >= self.patience:
                print(f"  Early stopping at epoch {epoch}.")
                break

        print(f"Best val loss: {best_val:.4f}  →  {self.save_path}")
        return best_val


# ═══════════════════════════════════════════════════════════════════
#  Evaluator
# ═══════════════════════════════════════════════════════════════════

class Evaluator:
    @staticmethod
    def evaluate(
        model,
        val_ds : "TerrainDataset",
        batch_size: int = 2048,
    ) -> dict:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch required.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model  = model.to(device).eval()
        loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        all_preds, all_true = [], []
        with torch.no_grad():
            for xb, yb in loader:
                logits = model(xb.to(device))
                all_preds.append(logits.argmax(1).cpu().numpy())
                all_true.append(yb.numpy())

        preds = np.concatenate(all_preds)
        true  = np.concatenate(all_true)

        iou  = _compute_iou(preds, true, NUM_CLASSES)
        miou = float(np.nanmean(iou))
        acc  = float((preds == true).mean())

        per_class = {
            CLASS_NAMES[i]: {
                "iou": float(iou[i]) if not np.isnan(iou[i]) else None,
                "f1" : float(_f1(preds, true, i)),
                "n"  : int((true == i).sum()),
            }
            for i in range(NUM_CLASSES)
        }

        conf = _confusion_matrix(true, preds, NUM_CLASSES)

        return {
            "mean_iou"    : miou,
            "accuracy"    : acc,
            "per_class"   : per_class,
            "confusion_matrix": conf.tolist(),
        }


# ── Metric helpers ────────────────────────────────────────────────

def _compute_iou(pred: np.ndarray, true: np.ndarray, n_cls: int) -> np.ndarray:
    iou = np.full(n_cls, np.nan)
    for c in range(n_cls):
        tp = ((pred == c) & (true == c)).sum()
        fp = ((pred == c) & (true != c)).sum()
        fn = ((pred != c) & (true == c)).sum()
        if tp + fp + fn > 0:
            iou[c] = tp / (tp + fp + fn)
    return iou

def _f1(pred: np.ndarray, true: np.ndarray, cls: int) -> float:
    tp = ((pred == cls) & (true == cls)).sum()
    fp = ((pred == cls) & (true != cls)).sum()
    fn = ((pred != cls) & (true == cls)).sum()
    if tp == 0:
        return 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    return 2 * p * r / (p + r + 1e-9)

def _confusion_matrix(true: np.ndarray, pred: np.ndarray, n_cls: int) -> np.ndarray:
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(true, pred):
        if 0 <= t < n_cls and 0 <= p < n_cls:
            cm[t, p] += 1
    return cm