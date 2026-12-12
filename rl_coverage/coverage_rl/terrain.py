"""三维地形模块：DEM 读取、世界窗口选取、重采样与合成地形回退。

设计口径
- 世界（world）是边长 ``world_size_m`` 的正方形地形块，按 ``cell_size`` 采样成 n×n 的高度格，
  高度单位为米，已减去世界最低点（即 ``h >= 0``）。
- 每回合的区域（region）是这个世界里的一个随机子窗口，按格心双线性采样得到 (nx, ny) 的高度场。
- 无人机按 AGL（离地高度）飞行：某一位置的飞行高度 = 该点地面高度 + H。
  这样地形不会导致"撞地"，但会改变斜距、GSD 与通视关系——三维地形的作用全部落在成像侧。
- 模式：
  - ``dem``       读 ``data`` 下的 DEM tif，自动挑一个数据完整、起伏接近目标的窗口；
  - ``synthetic`` 分形起伏的合成地形（无 DEM 或调试用）；
  - ``flat``      全零，等价于旧的平地模型。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np

M_PER_DEG_LAT = 111320.0


@dataclass
class TerrainConfig:
    mode: str = "dem"                    # dem | synthetic | flat
    dem_path: Optional[str] = None       # 为空时按候选路径自动查找
    center_lon: Optional[float] = None   # 为空时自动挑窗口
    center_lat: Optional[float] = None
    world_size_m: float = 8000.0        # 世界边长（米），需覆盖最大区域 + 余量
    cell_size: float = 30.0
    target_relief_m: float = 800.0      # 自动挑窗口时，期望的窗口内起伏（米）
    relief_scale: float = 1.0           # 地形起伏缩放（>1 更陡）
    cache: bool = True
    cache_dir: str = "outputs/.terrain_cache"
    seed: int = 0


# DEM 候选路径：相对本文件、相对工程根、相对仓库根
_DEM_CANDIDATES = (
    "../data/chengduDEM/四川省_高程_Level_12.tif",
    "../../data/chengduDEM/四川省_高程_Level_12.tif",
    "data/chengduDEM/四川省_高程_Level_12.tif",
)


def _find_dem(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit if os.path.exists(explicit) else None
    here = os.path.dirname(os.path.abspath(__file__))
    for rel in _DEM_CANDIDATES:
        p = os.path.normpath(os.path.join(here, rel))
        if os.path.exists(p):
            return p
    cwd = os.getcwd()
    for rel in _DEM_CANDIDATES:
        p = os.path.normpath(os.path.join(cwd, rel))
        if os.path.exists(p):
            return p
    return None


def _bilinear_resample(a: np.ndarray, n: int) -> np.ndarray:
    """把任意二维数组双线性重采样到 n×n。"""
    h, w = a.shape
    if h == n and w == n:
        return a.astype(np.float32)
    yi = np.linspace(0.0, h - 1.0, n)
    xi = np.linspace(0.0, w - 1.0, n)
    y0 = np.floor(yi).astype(int)
    x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (yi - y0)[:, None]
    wx = (xi - x0)[None, :]
    top = a[y0][:, x0] * (1.0 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1.0 - wx) + a[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _window_bounds(lon: float, lat: float, size_m: float) -> Tuple[float, float, float, float]:
    """给定中心经纬度与窗口边长，返回 (left, bottom, right, top)。"""
    mlon = M_PER_DEG_LAT * math.cos(math.radians(lat))
    hx = 0.5 * size_m / mlon
    hy = 0.5 * size_m / M_PER_DEG_LAT
    return lon - hx, lat - hy, lon + hx, lat + hy


def _scan_dem_center(dem: np.ndarray, half_y: int, half_x: int, cfg: TerrainConfig) -> Tuple[int, int, float]:
    """在整幅 DEM 上扫一个数据完整、起伏最接近 target_relief_m 的窗口，返回像素中心 (r0, c0)。

    half_y / half_x 是窗口在行（纬度）/ 列（经度）方向上的半宽（像素）。地理坐标系 DEM 两个
    方向的米/像素不同（经向随纬度收缩、纬向不收缩），必须分开传，窗口在米制下才是正方形。
    """
    h, w = dem.shape
    step = max(min(half_y, half_x) // 2, 1)
    best = None
    for r0 in range(half_y, h - half_y, step):
        for c0 in range(half_x, w - half_x, step):
            win = dem[r0 - half_y:r0 + half_y, c0 - half_x:c0 + half_x]
            if (win > 0.0).mean() < 0.999:
                continue
            relief = float(win.max() - win.min())
            score = abs(relief - cfg.target_relief_m)
            if best is None or score < best[0]:
                best = (score, r0, c0, relief)
    if best is None:
        raise RuntimeError("DEM 中找不到数据完整的窗口，请检查 data 下的 tif")
    return best[1], best[2], best[3]


class Terrain:
    """世界地形：n×n 的米制高度格。"""

    def __init__(self, heights: np.ndarray, cell_size: float, meta: Dict) -> None:
        self.h = np.asarray(heights, dtype=np.float32)
        self.cell = float(cell_size)
        self.n = int(self.h.shape[0])
        self.meta = meta

    @property
    def size_m(self) -> float:
        return self.n * self.cell

    @property
    def relief(self) -> float:
        return float(self.h.max() - self.h.min())

    def at(self, x, y):
        """按格心双线性插值取地面高度；越界按边界钳位。"""
        xa = np.asarray(x, dtype=float)
        ya = np.asarray(y, dtype=float)
        scalar = xa.ndim == 0 and ya.ndim == 0
        u = np.clip(xa / self.cell - 0.5, 0.0, self.n - 1.0 - 1e-6)
        v = np.clip(ya / self.cell - 0.5, 0.0, self.n - 1.0 - 1e-6)
        i0 = np.floor(u).astype(int)
        j0 = np.floor(v).astype(int)
        i1 = np.minimum(i0 + 1, self.n - 1)
        j1 = np.minimum(j0 + 1, self.n - 1)
        fu = u - i0
        fv = v - j0
        top = self.h[j0, i0] * (1.0 - fu) + self.h[j0, i1] * fu
        bot = self.h[j1, i0] * (1.0 - fu) + self.h[j1, i1] * fu
        out = top * (1.0 - fv) + bot * fv
        return float(out) if scalar else out

    def crop(self, x0: float, y0: float, nx: int, ny: int) -> np.ndarray:
        """取以 (x0, y0) 为左下角、nx×ny 个格子的格心高度，形状 (nx, ny)。"""
        xs = x0 + (np.arange(nx) + 0.5) * self.cell
        ys = y0 + (np.arange(ny) + 0.5) * self.cell
        CX, CY = np.meshgrid(xs, ys, indexing="ij")
        return np.asarray(self.at(CX, CY), dtype=np.float32)

    def summary(self) -> Dict:
        d = dict(self.meta)
        d.update(relief_m=round(self.relief, 1), size_m=self.size_m, cells=self.n)
        return d


def _synthetic(n: int, cell: float, cfg: TerrainConfig) -> np.ndarray:
    """分形正弦叠加：确定性、平滑、无 DEM 也能跑。"""
    rng = np.random.default_rng(cfg.seed)
    xs = (np.arange(n) + 0.5) * cell
    CX, CY = np.meshgrid(xs, xs, indexing="ij")
    size = n * cell
    z = np.zeros_like(CX)
    amp = 1.0
    total = 0.0
    for k in range(5):
        lam = size / (2.0 ** k)          # 波长逐级减半
        ph = rng.uniform(0.0, 2.0 * math.pi, 2)
        th = rng.uniform(0.0, math.pi)
        kx = 2.0 * math.pi / lam * math.cos(th)
        ky = 2.0 * math.pi / lam * math.sin(th)
        z += amp * np.sin(kx * CX + ky * CY + ph[0]) * np.cos(0.7 * ky * CY - 0.4 * kx * CX + ph[1])
        total += amp
        amp *= 0.55
    z = z / total
    z = (z - z.min()) / max(float(z.max() - z.min()), 1e-9)
    return (z * cfg.target_relief_m).astype(np.float32)


def build_terrain(cfg: TerrainConfig) -> Terrain:
    """按配置构建世界地形。"""
    n = int(round(cfg.world_size_m / cfg.cell_size))
    # 缓存键不含 relief_scale：缓存统一存未缩放的原始高度，换缩放系数可复用同一份缓存
    key_dict = asdict(cfg)
    key_dict.pop("relief_scale")
    key = hashlib.md5(json.dumps(key_dict, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    cache_file = os.path.join(cfg.cache_dir, f"terrain_{key}.npy")
    meta: Dict = dict(mode=cfg.mode)

    if cfg.mode == "flat":
        meta.update(relief_m=0.0)
        return Terrain(np.zeros((n, n), dtype=np.float32), cfg.cell_size, meta)

    if cfg.cache and os.path.exists(cache_file):
        h = np.load(cache_file)
        meta.update(cached=True)
    elif cfg.mode == "synthetic":
        h = _synthetic(n, cfg.cell_size, cfg)
    else:
        path = _find_dem(cfg.dem_path)
        if path is None:
            print("[terrain] 未找到 DEM，回退到合成地形")
            h = _synthetic(n, cfg.cell_size, cfg)
            meta.update(fallback="synthetic")
        else:
            import rasterio

            with rasterio.open(path) as ds:
                if ds.crs is None or not ds.crs.is_geographic:
                    raise ValueError(
                        f"DEM 需要地理坐标系（经纬度，如 EPSG:4326），实际为 {ds.crs}；"
                        "米制投影请先重投影（如 gdalwarp -t_srs EPSG:4326）"
                    )
                if ds.transform.b != 0.0 or ds.transform.d != 0.0:
                    raise ValueError("暂不支持带旋转的 DEM（transform 的 b/d 非零）")
                dem = ds.read(1).astype(np.float32)
                dem[~np.isfinite(dem)] = 0.0
                # 每像素多少米：经向随纬度余弦收缩，纬向不收缩（与 _window_bounds 的算法一致）
                mid_lat = 0.5 * (ds.bounds.bottom + ds.bounds.top)
                m_per_px_x = abs(ds.transform.a) * M_PER_DEG_LAT * math.cos(math.radians(mid_lat))
                m_per_px_y = abs(ds.transform.e) * M_PER_DEG_LAT
                half_x = max(int(round(0.5 * cfg.world_size_m / m_per_px_x)), 2)
                half_y = max(int(round(0.5 * cfg.world_size_m / m_per_px_y)), 2)
                r0, c0, relief = _scan_dem_center(dem, half_y, half_x, cfg)
                win = dem[r0 - half_y:r0 + half_y, c0 - half_x:c0 + half_x]
                win = np.where(win > 0.0, win, np.nan)
                fill = float(np.nanmedian(win))
                win = np.where(np.isfinite(win), win, fill)
                h = _bilinear_resample(win, n)
                lon = float(ds.transform.c + (c0 + 0.5) * ds.transform.a)
                lat = float(ds.transform.f + (r0 + 0.5) * ds.transform.e)
                meta.update(dem_path=os.path.abspath(path), dem_center=(round(lon, 4), round(lat, 4)),
                           dem_relief_m=round(relief, 1),
                           dem_m_per_px_x=round(m_per_px_x, 1), dem_m_per_px_y=round(m_per_px_y, 1),
                           dem_window_m=(round(2 * half_x * m_per_px_x), round(2 * half_y * m_per_px_y)))

    h = np.asarray(h, dtype=np.float32)
    h = h - float(h.min())
    if cfg.cache and cfg.mode != "flat" and not os.path.exists(cache_file):
        try:  # 缓存未缩放原始高度；relief_scale 只在线下应用，缓存命中时不会重复缩放
            os.makedirs(cfg.cache_dir, exist_ok=True)
            np.save(cache_file, h.astype(np.float32))
        except OSError:
            pass
    if cfg.relief_scale != 1.0:
        h = h * float(cfg.relief_scale)
    meta.update(relief_m=round(float(h.max() - h.min()), 1), size_m=n * cfg.cell_size)
    return Terrain(h, cfg.cell_size, meta)
