"""
lidar/tartanground.py
---------------------
TartanGround Dataset Reader

Understands the exact folder hierarchy of the TartanGround dataset:

  dataset_root/
    <scene_name>/              e.g. forest_01, urban_02, ...
      <trajectory_id>/         e.g. P000, P001, ...
        lidar/
          <frame>.pcd          LiDAR scans (one per timestep)
        image_lcam_front/      6 camera feeds (lcam/rcam × front/left/right)
        image_lcam_front_depth/
        image_lcam_front_seg/  Semantic segmentation masks
        imu/
          acc.npy              Raw accelerometer (with gravity)
          acc_nograv.npy       Accelerometer, gravity removed, global frame
          acc_nograv_body.npy  Accelerometer, gravity removed, body frame
          gyro.npy             Angular velocity [ωx, ωy, ωz] rad/s
          pos_global.npy       Ground-truth position [x, y, z]
          vel_global.npy       Ground-truth velocity, global frame
          vel_body.npy         Velocity in body frame
          ori_global.npy       Orientation (quaternion [qw, qx, qy, qz])
          imu_time.npy         IMU timestamps (for acc + gyro)
          cam_time.npy         Camera timestamps
          parameter.yaml       Sensor calibration and metadata
        occupancy/             Optional occupancy maps

Public API
----------
  from lidar.tartanground import TartanGroundDataset

  ds = TartanGroundDataset("/mnt/tartanground")
  ds.print_summary()

  # Iterate trajectories
  for traj in ds.iter_trajectories(scenes=["forest_01"]):
      cloud  = traj.load_lidar_frame(0)       # first LiDAR scan
      imu    = traj.load_imu()                 # full IMUData object
      pose   = traj.load_poses()               # (T, 7) pos+quat

  # For training: build feature+label arrays from all trajectories
  ds.build_training_dataset(
      output_dir = "data/training",
      max_trajs  = 200,
  )
"""

from __future__ import annotations
import numpy as np
import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Iterator, List, Optional


# ═══════════════════════════════════════════════════════════════════
#  IMU data container
# ═══════════════════════════════════════════════════════════════════

@dataclass
class IMUData:
    """
    All IMU signals for one trajectory, aligned to the same time axis.

    Shapes
    ------
    All arrays are (T, D) where T = number of IMU timesteps.
      acc            : (T, 3)  raw accelerometer, body frame [m/s²]
      acc_nograv     : (T, 3)  linear accel, global frame (gravity subtracted)
      acc_nograv_body: (T, 3)  linear accel, body frame (gravity subtracted)
      gyro           : (T, 3)  angular velocity, body frame [rad/s]
      pos_global     : (T, 3)  ground-truth position [x, y, z] metres
      vel_global     : (T, 3)  ground-truth velocity, global frame [m/s]
      vel_body       : (T, 3)  velocity in body frame [m/s]
      ori_global     : (T, 4)  orientation quaternion [qw, qx, qy, qz]
      timestamps     : (T,)    IMU timestamps [seconds]
      cam_timestamps : (C,)    Camera timestamps (lower freq than IMU)
    """
    acc            : np.ndarray           # (T, 3)
    acc_nograv     : np.ndarray           # (T, 3)
    acc_nograv_body: np.ndarray           # (T, 3)
    gyro           : np.ndarray           # (T, 3)
    pos_global     : np.ndarray           # (T, 3)
    vel_global     : np.ndarray           # (T, 3)
    vel_body       : np.ndarray           # (T, 3)
    ori_global     : np.ndarray           # (T, 4)
    timestamps     : np.ndarray           # (T,)
    cam_timestamps : Optional[np.ndarray] = None   # (C,)
    params         : dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return len(self.timestamps)

    @property
    def duration_s(self) -> float:
        if len(self.timestamps) < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0])

    def accel_magnitude(self) -> np.ndarray:
        """(T,) magnitude of raw accelerometer [m/s²]."""
        return np.linalg.norm(self.acc, axis=1)

    def gyro_magnitude(self) -> np.ndarray:
        """(T,) magnitude of angular velocity [rad/s]."""
        return np.linalg.norm(self.gyro, axis=1)

    def vibration_score(self) -> np.ndarray:
        """
        (T,) vibration score = deviation of |accel| from gravity.
        High values → rocky / rough terrain.
        """
        GRAVITY = 9.81
        return np.abs(self.accel_magnitude() - GRAVITY)

    def slip_score(self) -> np.ndarray:
        """
        (T,) slip score = high angular rate relative to forward speed.
        High values → wheel slip / slippery surface.
        """
        speed = np.linalg.norm(self.vel_body, axis=1) + 1e-6
        return self.gyro_magnitude() / speed

    def risk_from_imu(self, window_s: float = 0.5) -> np.ndarray:
        """
        (T,) risk score [0,1] derived from IMU signals.

        Logic
        -----
        - High vibration   → rocky/rough → high risk
        - High slip score  → wet/slippery → high risk
        - High angular rate alone → instability → moderate risk
        - Smooth, low-vib → clean traversal → low risk

        window_s: smooth over this many seconds before scoring.
        """
        dt = float(np.median(np.diff(self.timestamps))) if len(self.timestamps) > 1 else 0.01
        k  = max(1, int(window_s / dt))

        vib  = self._smooth(self.vibration_score(), k)
        slip = self._smooth(self.slip_score(), k)
        gyro = self._smooth(self.gyro_magnitude(), k)

        # Normalise each signal to [0,1] across this trajectory
        def _n(arr):
            rng = arr.max() - arr.min()
            return (arr - arr.min()) / (rng + 1e-9)

        risk = (
            0.45 * _n(vib)
            + 0.35 * _n(slip)
            + 0.20 * _n(gyro)
        ).astype(np.float32)

        return np.clip(risk, 0.0, 1.0)

    @staticmethod
    def _smooth(arr: np.ndarray, k: int) -> np.ndarray:
        if k <= 1:
            return arr
        kernel = np.ones(k) / k
        return np.convolve(arr, kernel, mode="same")


# ═══════════════════════════════════════════════════════════════════
#  Single trajectory object
# ═══════════════════════════════════════════════════════════════════

class Trajectory:
    """
    Represents one trajectory (one robot path) within one scene.

    Parameters
    ----------
    path : Path to the trajectory directory (contains lidar/, imu/, ...)
    """

    def __init__(self, path: Path):
        self.path      = path
        self.scene     = path.parent.name
        self.traj_id   = path.name
        self._lidar_frames: Optional[List[Path]] = None

    # ── LiDAR ─────────────────────────────────────────────────────

    @property
    def lidar_dir(self) -> Path:
        # TartanGround stores lidar in lidar/ subdirectory
        for candidate in (self.path / "lidar", self.path / "lidar_left",
                           self.path / "pointcloud"):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No lidar directory in {self.path}")

    @property
    def lidar_frames(self) -> List[Path]:
        if self._lidar_frames is None:
            lidar_dir = self.lidar_dir
            frames = sorted(
                p for p in lidar_dir.iterdir()
                if p.suffix.lower() in (".pcd", ".ply", ".npy")
            )
            if not frames:
                raise FileNotFoundError(f"No LiDAR frames in {lidar_dir}")
            self._lidar_frames = frames
        return self._lidar_frames

    @property
    def n_lidar_frames(self) -> int:
        try:
            return len(self.lidar_frames)
        except FileNotFoundError:
            return 0

    def load_lidar_frame(self, frame_idx: int) -> np.ndarray:
        """
        Load one LiDAR scan by frame index.
        Returns (N, C) float32, cols = x,y,z[,intensity].
        """
        from lidar.loader import load_point_cloud
        frames = self.lidar_frames
        if frame_idx < 0 or frame_idx >= len(frames):
            raise IndexError(f"Frame {frame_idx} out of range [0, {len(frames)-1}]")
        return load_point_cloud(frames[frame_idx])

    def load_lidar_merged(
        self,
        max_frames: int = 10,
        stride: int = 1,
    ) -> np.ndarray:
        """
        Load multiple LiDAR frames and merge them into one cloud.
        Useful for building a denser map from a trajectory.

        Parameters
        ----------
        max_frames : max frames to load
        stride     : take every stride-th frame
        """
        from lidar.loader import load_point_cloud

        frames   = self.lidar_frames[::stride][:max_frames]
        poses    = self.load_poses()
        clouds   = []

        for i, frame_path in enumerate(frames):
            cloud = load_point_cloud(frame_path)
            # Transform into global frame using ground-truth pose
            if i < len(poses):
                cloud = self._transform_to_global(cloud, poses[i])
            clouds.append(cloud)

        return np.vstack(clouds)

    def _transform_to_global(
        self, cloud: np.ndarray, pose: np.ndarray
    ) -> np.ndarray:
        """
        Transform cloud xyz from body to global frame using pose [x,y,z,qw,qx,qy,qz].
        """
        xyz = cloud[:, :3]
        tx, ty, tz = pose[0], pose[1], pose[2]
        qw, qx, qy, qz = pose[3], pose[4], pose[5], pose[6]

        # Quaternion to rotation matrix
        R = np.array([
            [1-2*(qy**2+qz**2),   2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
            [2*(qx*qy+qz*qw),   1-2*(qx**2+qz**2),   2*(qy*qz-qx*qw)],
            [2*(qx*qz-qy*qw),     2*(qy*qz+qx*qw), 1-2*(qx**2+qy**2)],
        ], dtype=np.float32)

        xyz_global = (R @ xyz.T).T + np.array([tx, ty, tz], dtype=np.float32)
        result = cloud.copy()
        result[:, :3] = xyz_global
        return result

    # ── IMU ───────────────────────────────────────────────────────

    @property
    def imu_dir(self) -> Path:
        for candidate in (self.path / "imu", self.path / "IMU"):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No imu/ directory in {self.path}")

    def load_imu(self) -> IMUData:
        """
        Load all IMU signals. Returns an IMUData object.
        Both .npy and .txt variants are supported automatically.
        """
        imu_dir = self.imu_dir

        def _load(name):
            """Try .npy first, fall back to .txt"""
            npy = imu_dir / f"{name}.npy"
            txt = imu_dir / f"{name}.txt"
            if npy.exists():
                arr = np.load(npy).astype(np.float32)
            elif txt.exists():
                arr = np.loadtxt(txt, dtype=np.float32)
            else:
                return None
            return arr if arr.ndim == 2 else arr.reshape(-1, 1)

        def _load1d(name):
            """Load a 1-D array (timestamps)."""
            npy = imu_dir / f"{name}.npy"
            txt = imu_dir / f"{name}.txt"
            if npy.exists():
                return np.load(npy).astype(np.float64).ravel()
            elif txt.exists():
                return np.loadtxt(txt, dtype=np.float64).ravel()
            return None

        # Required fields
        acc             = _load("acc")
        gyro            = _load("gyro")
        pos_global      = _load("pos_global")
        timestamps      = _load1d("imu_time")

        if acc is None or gyro is None or pos_global is None:
            raise FileNotFoundError(
                f"Missing required IMU files (acc, gyro, pos_global) in {imu_dir}"
            )
        if timestamps is None:
            # Synthesise timestamps at 100 Hz if missing
            timestamps = np.arange(len(acc), dtype=np.float64) / 100.0

        # Optional fields — fill with zeros if missing
        T = len(acc)
        def _or_zeros(arr, cols=3):
            return arr if arr is not None and len(arr) == T else np.zeros((T, cols), np.float32)

        acc_nograv      = _or_zeros(_load("acc_nograv"))
        acc_nograv_body = _or_zeros(_load("acc_nograv_body"))
        vel_global      = _or_zeros(_load("vel_global"))
        vel_body        = _or_zeros(_load("vel_body"))
        ori_global      = _or_zeros(_load("ori_global"), cols=4)

        # Make sure ori has 4 columns; if it's 3 (Euler), convert
        if ori_global.shape[1] == 3:
            ori_global = _euler_to_quat(ori_global)

        cam_timestamps  = _load1d("cam_time")

        # Load parameter.yaml if present
        params = {}
        param_file = imu_dir / "parameter.yaml"
        if param_file.exists():
            with open(param_file) as f:
                params = yaml.safe_load(f) or {}

        return IMUData(
            acc=acc, acc_nograv=acc_nograv, acc_nograv_body=acc_nograv_body,
            gyro=gyro, pos_global=pos_global, vel_global=vel_global,
            vel_body=vel_body, ori_global=ori_global,
            timestamps=timestamps, cam_timestamps=cam_timestamps,
            params=params,
        )

    def load_poses(self) -> np.ndarray:
        """
        Load ground-truth poses as (T, 7): [x, y, z, qw, qx, qy, qz].
        Derived from imu/pos_global + imu/ori_global.
        """
        imu = self.load_imu()
        return np.hstack([
            imu.pos_global,
            imu.ori_global,
        ]).astype(np.float32)

    # ── Metadata ──────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (f"Trajectory(scene={self.scene!r}, id={self.traj_id!r}, "
                f"lidar_frames={self.n_lidar_frames})")


# ═══════════════════════════════════════════════════════════════════
#  Dataset-level class
# ═══════════════════════════════════════════════════════════════════

class TartanGroundDataset:
    """
    Top-level interface to the TartanGround dataset.

    Parameters
    ----------
    root : path to the dataset root (contains scene directories)

    Usage
    -----
    ds = TartanGroundDataset("/mnt/tartanground")
    ds.print_summary()

    for traj in ds.iter_trajectories():
        cloud = traj.load_lidar_frame(0)
        imu   = traj.load_imu()
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        self._scenes: Optional[List[str]] = None

    # ── Discovery ────────────────────────────────────────────────

    @property
    def scenes(self) -> List[str]:
        if self._scenes is None:
            self._scenes = sorted(
                d.name for d in self.root.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            )
        return self._scenes

    def trajectories_in_scene(self, scene: str) -> List[Trajectory]:
        scene_dir = self.root / scene
        if not scene_dir.exists():
            raise FileNotFoundError(f"Scene not found: {scene_dir}")
        trajs = []
        for d in sorted(scene_dir.iterdir()):
            if d.is_dir() and not d.name.startswith("."):
                # Check it looks like a trajectory (has lidar/ or imu/)
                if (d / "lidar").exists() or (d / "imu").exists():
                    trajs.append(Trajectory(d))
        return trajs

    def iter_trajectories(
        self,
        scenes: List[str] | None = None,
        max_per_scene: int | None = None,
    ) -> Iterator[Trajectory]:
        """
        Yield Trajectory objects across scenes.

        Parameters
        ----------
        scenes        : list of scene names to include (None = all)
        max_per_scene : limit trajectories per scene
        """
        target_scenes = scenes if scenes is not None else self.scenes
        for scene in target_scenes:
            try:
                trajs = self.trajectories_in_scene(scene)
            except FileNotFoundError:
                continue
            if max_per_scene is not None:
                trajs = trajs[:max_per_scene]
            for traj in trajs:
                yield traj

    def count_trajectories(self) -> int:
        return sum(len(self.trajectories_in_scene(s)) for s in self.scenes)

    # ── Summary ───────────────────────────────────────────────────

    def print_summary(self):
        print(f"TartanGround Dataset @ {self.root}")
        print(f"  Scenes: {len(self.scenes)}")
        total_trajs = 0
        total_frames = 0
        for scene in self.scenes[:10]:   # show first 10
            trajs = self.trajectories_in_scene(scene)
            frames = sum(t.n_lidar_frames for t in trajs)
            total_trajs  += len(trajs)
            total_frames += frames
            print(f"  {scene:30s}: {len(trajs):3d} trajectories  "
                  f"{frames:6,} lidar frames")
        if len(self.scenes) > 10:
            print(f"  ... ({len(self.scenes) - 10} more scenes)")
        print(f"  TOTAL: {total_trajs} trajectories  {total_frames:,} lidar frames")

    # ── Training data builder ─────────────────────────────────────

    def build_training_dataset(
        self,
        output_dir   : str | Path = "data/training",
        max_trajs    : int = 200,
        frames_per_traj: int = 5,
        scenes       : List[str] | None = None,
    ):
        """
        Build a labelled training dataset from TartanGround trajectories.

        For each trajectory:
          1. Load merged LiDAR (multiple frames → denser cloud)
          2. Extract terrain features
          3. Auto-label with heuristic segmenter
          4. Derive risk targets from IMU signals
          5. Save as .npz

        Output files (in output_dir/)
        -----------------------------
          features_{scene}_{traj}.npz   → features (N,8), labels (N,), risks (N,)

        These can then be loaded by models/terrain_classifier.DatasetBuilder
        or models/risk_predictor.RiskDataset.
        """
        from lidar.preprocessor import preprocess
        from terrain.feature_extractor import extract_features
        from terrain.segmenter import TerrainSegmenter

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        seg = TerrainSegmenter()
        saved = 0

        for traj in self.iter_trajectories(scenes=scenes):
            if saved >= max_trajs:
                break
            try:
                # 1. Load + merge LiDAR frames
                cloud = traj.load_lidar_merged(
                    max_frames=frames_per_traj, stride=1
                )

                # 2. Preprocess
                cloud = preprocess(cloud, voxel_size=0.25)
                if len(cloud) < 100:
                    continue

                # 3. Features + labels
                feats  = extract_features(cloud, radius=1.0)
                labels = seg.predict(feats)

                # 4. IMU-derived risk
                imu   = traj.load_imu()
                risks = _imu_risk_to_cloud(imu, cloud, feats, labels)

                # 5. Save
                out_name = f"traj_{traj.scene}_{traj.traj_id}.npz"
                np.savez_compressed(
                    output_dir / out_name,
                    features=feats.astype(np.float32),
                    labels=labels.astype(np.int32),
                    risks=risks.astype(np.float32),
                )
                saved += 1
                print(f"  [{saved:>3d}] {traj.scene}/{traj.traj_id}: "
                      f"{len(cloud):,} pts saved → {out_name}")

            except Exception as e:
                print(f"  SKIP {traj}: {e}")
                continue

        print(f"\nBuilt {saved} training files in {output_dir}/")
        return output_dir


# ═══════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════

def _euler_to_quat(euler: np.ndarray) -> np.ndarray:
    """Convert (T,3) Euler [roll,pitch,yaw] to (T,4) quaternion [qw,qx,qy,qz]."""
    r, p, y = euler[:, 0], euler[:, 1], euler[:, 2]
    cr, sr = np.cos(r/2), np.sin(r/2)
    cp, sp = np.cos(p/2), np.sin(p/2)
    cy, sy = np.cos(y/2), np.sin(y/2)
    qw = cr*cp*cy + sr*sp*sy
    qx = sr*cp*cy - cr*sp*sy
    qy = cr*sp*cy + sr*cp*sy
    qz = cr*cp*sy - sr*sp*cy
    return np.column_stack([qw, qx, qy, qz]).astype(np.float32)


def _imu_risk_to_cloud(
    imu    : IMUData,
    cloud  : np.ndarray,
    feats  : np.ndarray,
    labels : np.ndarray,
) -> np.ndarray:
    """
    Map IMU-derived trajectory risk onto point cloud points.

    Strategy: use the median risk from the whole trajectory as a
    scene-level prior, then modulate by per-point terrain features.
    This avoids needing to know exactly which IMU sample corresponds
    to which point — instead we use IMU to calibrate the feature-based
    risk estimate.
    """
    from terrain.risk_estimator import RiskEstimator

    # Base feature risk
    base_risk = RiskEstimator._heuristic_estimate(feats, labels)

    # IMU trajectory risk summary
    imu_risk    = imu.risk_from_imu()
    imu_median  = float(np.median(imu_risk))
    imu_p75     = float(np.percentile(imu_risk, 75))

    # Scale: if the robot experienced high risk on this trajectory,
    # push all point risks up proportionally
    scale = 1.0 + 0.5 * (imu_median - 0.3)   # neutral=0.3 → no scaling
    scale = float(np.clip(scale, 0.5, 2.0))

    return np.clip(base_risk * scale, 0.0, 1.0).astype(np.float32)