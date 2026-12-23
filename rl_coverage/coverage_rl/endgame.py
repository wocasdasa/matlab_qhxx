"""r8-B 真实残局快照：安全序列化、区域一致性校验与状态恢复。

快照只保存重建同一区域所需的种子与区域校验数组，以及残局动态状态。
训练环境先按 reset_seed 重建区域，再校验并恢复；不使用 pickle。
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .env import CoverageEnv

SNAPSHOT_VERSION = 1


def terrain_hash(env: "CoverageEnv") -> str:
    """整幅世界地形的稳定指纹，防止 DEM 静默回退后误载旧快照。"""
    array = np.ascontiguousarray(env.terrain.h)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class EndgameSnapshot:
    terrain_hash: str
    reset_seed: int
    covered: np.ndarray
    cover_count: int
    pos: np.ndarray
    heading: float
    pitch: float
    yaw: float
    z_uav: float
    required: np.ndarray
    h: np.ndarray
    in_region: np.ndarray
    nfz: np.ndarray
    poly: np.ndarray


def save_endgame_snapshot(env: "CoverageEnv", path: str | Path, reset_seed: int) -> Path:
    """把当前状态保存为残局课程快照；调用方负责在目标覆盖率处调用。"""
    coverage = env.cover_count / max(env.n_required, 1)
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"残局快照要求 0<覆盖率<1，实际 {coverage:.6f}")
    if not (env.required & (env.covered == 0)).any():
        raise ValueError("残局快照必须至少保留一个 required 残格")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with open(temporary, "wb") as f:
        np.savez_compressed(
            f,
            version=np.int64(SNAPSHOT_VERSION),
            terrain_hash=np.str_(terrain_hash(env)),
            reset_seed=np.int64(reset_seed),
            covered=np.asarray(env.covered, dtype=np.int32),
            cover_count=np.int64(env.cover_count),
            pos=np.asarray(env.pos, dtype=np.float64),
            heading=np.float64(env.heading),
            pitch=np.float64(env.pitch),
            yaw=np.float64(env.yaw),
            z_uav=np.float64(env.z_uav),
            required=np.asarray(env.required, dtype=bool),
            h=np.asarray(env.h, dtype=np.float32),
            in_region=np.asarray(env.in_region, dtype=bool),
            nfz=np.asarray(env.nfz, dtype=bool),
            poly=np.asarray(env.poly, dtype=np.float64),
        )
    os.replace(temporary, output)
    return output


def load_endgame_snapshot(path: str | Path) -> EndgameSnapshot:
    """读取并做结构校验；禁止 pickle，损坏文件显式报错。"""
    with np.load(Path(path), allow_pickle=False) as data:
        version = int(data["version"])
        if version != SNAPSHOT_VERSION:
            raise ValueError(f"残局快照版本不支持：{version} != {SNAPSHOT_VERSION}")
        snapshot = EndgameSnapshot(
            terrain_hash=str(data["terrain_hash"]),
            reset_seed=int(data["reset_seed"]),
            covered=data["covered"].copy(),
            cover_count=int(data["cover_count"]),
            pos=data["pos"].copy(),
            heading=float(data["heading"]),
            pitch=float(data["pitch"]),
            yaw=float(data["yaw"]),
            z_uav=float(data["z_uav"]),
            required=data["required"].copy(),
            h=data["h"].copy(),
            in_region=data["in_region"].copy(),
            nfz=data["nfz"].copy(),
            poly=data["poly"].copy(),
        )
    if snapshot.pos.shape != (2,) or not np.isfinite(snapshot.pos).all():
        raise ValueError("残局快照 pos 必须是两个有限数")
    scalars = (snapshot.heading, snapshot.pitch, snapshot.yaw, snapshot.z_uav)
    if not all(np.isfinite(scalars)):
        raise ValueError("残局快照位姿必须是有限数")
    return snapshot


def list_endgame_snapshots(directory: str | Path) -> list[Path]:
    path = Path(directory).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"残局快照目录不存在：{path}")
    paths = sorted(path.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"残局快照目录为空：{path}")
    return paths


def restore_endgame_snapshot(env: "CoverageEnv", snapshot: EndgameSnapshot) -> None:
    """在 reset 已重建相同区域后恢复快照；任何区域不一致都拒绝训练。"""
    if snapshot.terrain_hash != terrain_hash(env):
        raise ValueError("残局快照世界地形不一致：请检查 DEM 路径及地形配置")
    region_fields = ("required", "h", "in_region", "nfz", "poly")
    for name in region_fields:
        expected = getattr(snapshot, name)
        actual = getattr(env, name)
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(
                f"残局快照区域不一致：{name}；请检查 reset_seed、地形和 EnvConfig"
            )
    if snapshot.covered.shape != env.required.shape:
        raise ValueError("残局快照区域不一致：covered 形状")
    if np.any(snapshot.covered < 0) or snapshot.covered[~env.required].any():
        raise ValueError("残局快照 covered 含非法计数或区域外覆盖")
    covered_count = int((snapshot.covered[env.required] > 0).sum())
    if covered_count != snapshot.cover_count:
        raise ValueError("残局快照 cover_count 与 covered 不一致")
    remaining = env.n_required - covered_count
    if remaining <= 0 or covered_count <= 0:
        raise ValueError("残局快照必须同时含已覆盖格和残格")
    x, y = snapshot.pos
    x0, x1, y0, y1 = env.bounds
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        raise ValueError("残局快照 UAV 位置越出允许活动范围")

    env.covered = snapshot.covered.astype(np.int32, copy=True)
    env.cover_count = covered_count
    env.pos = snapshot.pos.astype(float, copy=True)
    env.heading = float(snapshot.heading)
    env.pitch = float(snapshot.pitch)
    env.yaw = float(snapshot.yaw)
    env.z_uav = float(snapshot.z_uav)
    env.endgame_reset = True
