"""
terrain/feature_extractor.py
-----------------------------
Compute per-point geometric and radiometric features used downstream by
the risk estimator and terrain classifier.

Features computed for each point (using its local neighbourhood):
  - slope_deg          : inclination of local fitted plane (degrees)
  - roughness          : RMS residual from local plane fit
  - curvature          : eigenvalue-based surface curvature
  - height_above_ground: z value (already normalised by preprocessor)
  - intensity          : raw LiDAR return intensity (if available)
  - intensity_std      : std of neighbours' intensity (texture proxy)
  - wetness_proxy      : derived from low intensity + smooth surface → puddle
  - point_density      : # neighbours within search radius
"""

from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree


def extract_features(
    cloud: np.ndarray,
    radius: float = 1.0,
    min_neighbours: int = 5,
) -> np.ndarray:
    """
    Parameters
    ----------
    cloud          : (N, C) preprocessed cloud; cols 0-2 = x,y,z;
                     col 3 = intensity (optional)
    radius         : neighbourhood search radius in metres
    min_neighbours : minimum points required for feature calc; below this
                     a point gets a high-risk fallback

    Returns
    -------
    features : (N, 8) float32 array — one row per point, columns as above
    """
    xyz = cloud[:, :3].astype(np.float64)
    has_intensity = cloud.shape[1] > 3
    intensity = cloud[:, 3].astype(np.float64) if has_intensity else np.ones(len(cloud))

    tree = cKDTree(xyz)
    # Query returns all neighbours within radius (including self)
    neighbour_lists = tree.query_ball_point(xyz, r=radius)

    n = len(cloud)
    slope_arr       = np.zeros(n, dtype=np.float32)
    roughness_arr   = np.zeros(n, dtype=np.float32)
    curvature_arr   = np.zeros(n, dtype=np.float32)
    density_arr     = np.zeros(n, dtype=np.float32)
    int_std_arr     = np.zeros(n, dtype=np.float32)

    HIGH_RISK_SLOPE     = 45.0
    HIGH_RISK_ROUGHNESS = 0.5

    for i, neighbours in enumerate(neighbour_lists):
        k = len(neighbours)
        density_arr[i] = k

        if k < min_neighbours:
            # Sparse region → treat as risky/unknown
            slope_arr[i] = HIGH_RISK_SLOPE
            roughness_arr[i] = HIGH_RISK_ROUGHNESS
            curvature_arr[i] = 1.0
            int_std_arr[i] = 0.0
            continue

        pts = xyz[neighbours]
        ints = intensity[neighbours]

        # ── PCA on neighbourhood ───────────────────────────────────────
        centroid = pts.mean(axis=0)
        centred = pts - centroid
        cov = np.cov(centred.T)          # 3×3 covariance
        eigvals, eigvecs = np.linalg.eigh(cov)  # ascending order
        # eigvecs[:, 0] = normal of best-fit plane (smallest eigenvalue)
        normal = eigvecs[:, 0]
        normal /= np.linalg.norm(normal) + 1e-9

        # Slope: angle between normal and vertical [0,0,1]
        cos_angle = abs(normal[2])
        slope_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        slope_arr[i] = float(slope_deg)

        # Roughness: RMS distance from each point to the fitted plane
        residuals = np.abs(centred @ normal)
        roughness_arr[i] = float(np.sqrt((residuals ** 2).mean()))

        # Curvature: λ_min / (λ_min + λ_mid + λ_max)
        total_var = eigvals.sum()
        curvature_arr[i] = float(eigvals[0] / (total_var + 1e-9))

        # Intensity std
        int_std_arr[i] = float(ints.std())

    height_arr  = cloud[:, 2].astype(np.float32)
    int_arr     = intensity.astype(np.float32)

    # ── Wetness proxy ──────────────────────────────────────────────────────
    # Heuristic: low intensity + low roughness + slight depression → likely wet
    # Normalise inputs to [0,1]
    def _norm(arr):
        rng = arr.max() - arr.min()
        return (arr - arr.min()) / (rng + 1e-9)

    norm_int   = _norm(int_arr)
    norm_rough = _norm(roughness_arr)
    norm_h     = _norm(height_arr)

    # Low intensity + smooth + low height → high wetness score
    wetness_proxy = (
        (1.0 - norm_int) * 0.5
        + (1.0 - norm_rough) * 0.3
        + (1.0 - norm_h) * 0.2
    ).astype(np.float32)

    features = np.column_stack([
        slope_arr,       # 0
        roughness_arr,   # 1
        curvature_arr,   # 2
        height_arr,      # 3
        int_arr,         # 4
        int_std_arr,     # 5
        wetness_proxy,   # 6
        density_arr,     # 7
    ]).astype(np.float32)

    return features


FEATURE_NAMES = [
    "slope_deg",
    "roughness",
    "curvature",
    "height_above_ground",
    "intensity",
    "intensity_std",
    "wetness_proxy",
    "point_density",
]