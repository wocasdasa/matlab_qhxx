#!/usr/bin/env python3
"""残格/尾部行为探针：诊断漏扫与 90→100% 尾部耗时。

用法:
    python tools/residual_probe.py <model_dir> <ep> [--tag TAG] [--out-dir DIR]

- 口径与 evaluate.py 一致：stage=4，seed=1000+ep，argmax，endgame_reset_prob=0。
- 逐步记录 t/cov/残格数/最近残格距离/新格数；每 5% 记残簇数（8 邻域 BFS）；
  80/90/95/100% 快照残格坐标，事后分类（路过距离/贴边/邻禁飞）。
- 兼容字段 transit_time_s/imaging_time_s 分别是零新增格步/有新增格步的耗时；
  环境每步都会成像，因此 transit 不等于“未拍照转场”。new_per_imaging 的分母仅含有新增格步。
- 每局写 <out-dir>/<tag>_ep<N>.json；默认 tag=r7，out-dir=/tmp/residual_probe。
- 批量（30 局并行 10 进程，CPU 即可，每局约 2-4 分钟）:
    for ep in $(seq 0 29); do echo "outputs/r7_abc_30M $ep"; done \
      | xargs -P 10 -n 2 python tools/residual_probe.py
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from evaluate import run_rl_episode  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model_dir")
p.add_argument("ep", type=int)
p.add_argument("--tag", default="r7", help="输出文件名前缀，默认 r7")
p.add_argument("--out-dir", default="/tmp/residual_probe")
args = p.parse_args()

OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

cfg = EnvConfig.from_saved_config(
    json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
)
cfg.endgame_reset_prob = 0.0  # 与 evaluate.resolve_eval_config 一致：完整 0→100% 局
env = CoverageEnv(cfg, stage=4, seed=1000 + args.ep)
CELL = float(cfg.cell_size)

NEI8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def residual_mask(e):
    return e.required & (e.covered == 0)


def cluster_count(mask):
    seen = np.zeros(mask.shape, dtype=bool)
    n = 0
    for i, j in np.argwhere(mask):
        if seen[i, j]:
            continue
        n += 1
        q = deque([(i, j)])
        seen[i, j] = True
        while q:
            ci, cj = q.popleft()
            for di, dj in NEI8:
                ni, nj = ci + di, cj + dj
                if (0 <= ni < mask.shape[0] and 0 <= nj < mask.shape[1]
                        and mask[ni, nj] and not seen[ni, nj]):
                    seen[ni, nj] = True
                    q.append((ni, nj))
    return n


state = {
    "prev_cover": 0, "cross": {}, "snaps": {},
    "series": [],      # 每步: [t, cov%, residual_n, nearest_m, new]
    "clusters_at": {},  # 每 5%: 簇数
}


def on_step(e):
    s = state
    res = residual_mask(e)
    cov = e.cover_count / max(e.n_required, 1)
    new = e.cover_count - s["prev_cover"]
    s["prev_cover"] = e.cover_count
    n_res = int(res.sum())
    if n_res:
        pts = np.argwhere(res) * CELL
        d = float(np.sqrt(((pts - e.pos) ** 2).sum(1)).min())
    else:
        d = 0.0
    s["series"].append([round(float(e.t), 1), round(cov * 100, 2), n_res,
                        round(d, 1), new])
    for pct in range(50, 101, 5):
        if pct not in s["clusters_at"] and cov * 100 >= pct:
            s["clusters_at"][pct] = cluster_count(res)
    for k in range(5, 11):
        key = k * 10
        if key not in s["cross"] and cov >= key / 100.0:
            s["cross"][key] = round(float(e.t), 1)
    for pct in (80, 90, 95, 100):
        if pct not in s["snaps"] and cov * 100 >= pct:
            s["snaps"][pct] = {
                "t": round(float(e.t), 1),
                "residual": np.argwhere(res).tolist(),
                "traj_len": len(e.traj),
            }


model = MaskablePPO.load(str(Path(args.model_dir) / "model_final.zip"), device="cpu")
info = run_rl_episode(env, model, deterministic=True,
                      reset_seed=1000 + args.ep, on_step=on_step)

# --- 事后分类: 残格边界/凹口/禁飞邻接 + 路过距离 ---
traj_xy = np.array([[r["x"], r["y"]] for r in env.traj]) if env.traj else np.zeros((0, 2))
snap_out = {}
for pct, sn in state["snaps"].items():
    cells = np.array(sn["residual"]) if sn["residual"] else np.zeros((0, 2), int)
    path = traj_xy[:sn["traj_len"]]
    classified = []
    for i, j in cells:
        nfz_adj = any(env.nfz[i + di, j + dj] for di, dj in NEI8
                      if 0 <= i + di < env.nx and 0 <= j + dj < env.ny)
        out_adj_n = sum(1 for di, dj in NEI8
                        if not (0 <= i + di < env.nx and 0 <= j + dj < env.ny)
                        or not env.in_region[i + di, j + dj])
        if len(path):
            d_pass = float(np.sqrt(((path - np.array([i, j]) * CELL) ** 2).sum(1)).min())
        else:
            d_pass = -1.0
        classified.append({"i": int(i), "j": int(j), "nfz_adj": bool(nfz_adj),
                           "out_adj_n": out_adj_n, "pass_m": round(d_pass, 1)})
    snap_out[str(pct)] = {"t": sn["t"], "cells": classified}

series = np.array(state["series"]) if state["series"] else np.zeros((0, 5))
t90 = state["cross"].get(90)
tail = {}
mid = {}
if t90 is not None and len(series):
    seg = series[series[:, 0] >= t90]
    news = seg[:, 4]
    best = cur = 0.0
    for r in seg:
        if r[4] == 0:
            cur += 1
        else:
            best = max(best, cur)
            cur = 0
    best = max(best, cur)
    dt = np.diff(seg[:, 0], prepend=seg[0, 0])
    tail = {
        "steps": int(len(seg)),
        "imaging_steps": int((news > 0).sum()),
        "transit_time_s": round(float(dt[news == 0].sum()), 1),
        "imaging_time_s": round(float(dt[news > 0].sum()), 1),
        "new_per_imaging": round(float(news[news > 0].mean()), 2) if (news > 0).any() else 0.0,
        "longest_dry_steps": int(best),
    }
    seg_m = series[series[:, 0] < t90]
    news_m = seg_m[:, 4]
    mid = {"new_per_imaging": round(float(news_m[news_m > 0].mean()), 2)
           if (news_m > 0).any() else 0.0}

result = {
    "ep": args.ep, "region_kind": info["region_kind"], "nfz": info["nfz"],
    "geometry_cells": info["geometry_cells"],
    "final_t": round(float(info["time"]), 1),
    "success": info["termination_reason"] == "success",
    "cross": state["cross"], "clusters_at": state["clusters_at"],
    "snaps": snap_out, "tail": tail, "mid": mid,
    "series": series.tolist(),
}
(OUT / f"{args.tag}_ep{args.ep}.json").write_text(json.dumps(result), encoding="utf-8")
print("done", args.ep, info["termination_reason"], round(info["time"], 1),
      "clusters@90:", state["clusters_at"].get(90))
