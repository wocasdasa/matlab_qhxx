"""地形模块回归测试。

钉住两个已诊断的缺陷（见优化记录与代码审查）：

- H2：EPSG:4326 方度像元的米/像素换算，经向要乘 cos(纬度)、纬向不能乘；
  非地理坐标系（米制投影）的 DEM 必须显式报错，而不是被当成度来静默换算。
- H1：缓存的高度格必须是不含 relief_scale 的原始高度，缩放只在线下应用，
  缓存命中时不得重复缩放；relief_scale 不进缓存键，不同缩放共享同一份缓存。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from coverage_rl.terrain import M_PER_DEG_LAT, TerrainConfig, build_terrain


def _write_dem(path, *, crs="EPSG:4326", res: float = 0.001, n: int = 120, base: float = 500.0):
    """写一个最小 DEM tif：方度像元 res×res，值 = base + 行/列梯度（保证完整且起伏 > 0）。"""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    transform = from_origin(104.0, 32.0, res, res)  # 左上角 (lon, lat)
    dem = (base + np.arange(n)[:, None] * 1.0 + np.arange(n)[None, :] * 0.5).astype(np.float32)
    with rasterio.open(
        path, "w", driver="GTiff", width=n, height=n, count=1,
        dtype="float32", crs=crs, transform=transform,
    ) as ds:
        ds.write(dem, 1)
    # from_origin 北向上：bottom = 32 - n*res
    return 32.0 - 0.5 * n * res  # mid_lat


def _dem_cfg(tif, **kw) -> TerrainConfig:
    base = dict(mode="dem", dem_path=str(tif), world_size_m=600.0, cell_size=30.0,
                target_relief_m=50.0, cache=False)
    base.update(kw)
    return TerrainConfig(**base)


def test_dem_y_direction_ignores_latitude_cosine(tmp_path) -> None:
    """纬向米/像素 = |e|×111320（无 cos）；经向 = |a|×111320×cos(纬度)。"""
    mid_lat = _write_dem(tmp_path / "dem.tif", res=0.001)
    t = build_terrain(_dem_cfg(tmp_path / "dem.tif"))

    assert "dem_m_per_px_x" in t.meta and "dem_m_per_px_y" in t.meta
    expect_x = 0.001 * M_PER_DEG_LAT * math.cos(math.radians(mid_lat))
    expect_y = 0.001 * M_PER_DEG_LAT
    assert t.meta["dem_m_per_px_x"] == pytest.approx(expect_x, rel=0.01)
    assert t.meta["dem_m_per_px_y"] == pytest.approx(expect_y, rel=0.01)


def test_dem_rejects_projected_crs(tmp_path) -> None:
    """米制投影 DEM（如 UTM）没有"度→米"换算，必须显式报错而不是静默产出荒谬地形。"""
    _write_dem(tmp_path / "dem_proj.tif", crs="EPSG:32650")
    with pytest.raises(ValueError, match="地理坐标系"):
        build_terrain(_dem_cfg(tmp_path / "dem_proj.tif"))


def test_dem_rejects_missing_crs(tmp_path) -> None:
    _write_dem(tmp_path / "dem_nocrs.tif", crs=None)
    with pytest.raises(ValueError, match="地理坐标系"):
        build_terrain(_dem_cfg(tmp_path / "dem_nocrs.tif"))


def _synthetic_cfg(cache_dir, relief_scale: float, seed: int = 3) -> TerrainConfig:
    return TerrainConfig(mode="synthetic", world_size_m=600.0, cell_size=30.0,
                         target_relief_m=100.0, relief_scale=relief_scale,
                         cache=True, cache_dir=str(cache_dir), seed=seed)


def test_cache_hit_keeps_relief_scale_applied_once(tmp_path) -> None:
    """relief_scale=2：首跑起伏 ×2，缓存命中后再跑必须还是 ×2（旧实现变 ×4）。"""
    cache_dir = tmp_path / "cache"
    t1 = build_terrain(_synthetic_cfg(cache_dir, relief_scale=2.0))
    assert t1.relief == pytest.approx(200.0, rel=1e-3)

    t2 = build_terrain(_synthetic_cfg(cache_dir, relief_scale=2.0))
    assert t2.meta.get("cached") is True
    assert t2.relief == pytest.approx(200.0, rel=1e-3)


def test_cache_shared_across_relief_scale(tmp_path) -> None:
    """缩放不烘进缓存：scale=1 写的缓存，scale=2 命中后得到 2 倍起伏。"""
    cache_dir = tmp_path / "cache"
    t1 = build_terrain(_synthetic_cfg(cache_dir, relief_scale=1.0))
    assert t1.relief == pytest.approx(100.0, rel=1e-3)

    t2 = build_terrain(_synthetic_cfg(cache_dir, relief_scale=2.0))
    assert t2.meta.get("cached") is True
    assert t2.relief == pytest.approx(200.0, rel=1e-3)
