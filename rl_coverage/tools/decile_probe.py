#!/usr/bin/env python3
"""十分位耗时探针：逐局记录覆盖率每 10% 的到达时刻。

用法:
    python tools/decile_probe.py <model_dir> <ep> [--tag TAG] [--out-dir DIR]

- 口径与 evaluate.py 一致：stage=4，seed=1000+ep，argmax，endgame_reset_prob=0。
- 每局写 <out-dir>/<tag>_ep<N>.json：
  {"ep": 0, "cross": {"10": 12.3, "20": 25.1, ..., "100": 1372.0},
   "final_t": 1372.0, "success": true}
- 默认 tag = model_dir 目录名；默认 out-dir = outputs/decile_probe/<tag>/。
- 批量（30 局并行 10 进程，CPU 即可）:
    for ep in $(seq 0 29); do echo "outputs/r7ft5M_abc $ep"; done \
      | xargs -P 10 -n 2 python tools/decile_probe.py --tag r7ft
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from evaluate import run_rl_episode  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model_dir")
p.add_argument("ep", type=int)
p.add_argument("--tag", default=None, help="输出文件名前缀，默认 model_dir 目录名")
p.add_argument("--out-dir", default=None, help="默认 outputs/decile_probe/<tag>/")
args = p.parse_args()

tag = args.tag or Path(args.model_dir).resolve().name
out_dir = Path(args.out_dir) if args.out_dir else ROOT / "outputs/decile_probe" / tag
out_dir.mkdir(parents=True, exist_ok=True)

cfg = EnvConfig.from_saved_config(
    json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
)
cfg.endgame_reset_prob = 0.0  # 与 evaluate.resolve_eval_config 一致：完整 0→100% 局
env = CoverageEnv(cfg, stage=4, seed=1000 + args.ep)

cross: dict[int, float] = {}


def on_step(e) -> None:
    frac = e.cover_count / max(e.n_required, 1)
    for k in range(1, 11):
        key = k * 10
        if key not in cross and frac >= key / 100.0:
            cross[key] = round(float(e.t), 1)


model = MaskablePPO.load(str(Path(args.model_dir) / "model_final.zip"), device="cpu")
info = run_rl_episode(env, model, deterministic=True,
                      reset_seed=1000 + args.ep, on_step=on_step)
result = {
    "ep": args.ep,
    "cross": cross,
    "final_t": round(float(info["time"]), 1),
    "success": info["termination_reason"] == "success",
}
(out_dir / f"{tag}_ep{args.ep}.json").write_text(json.dumps(result), encoding="utf-8")
print("done", args.ep, info["termination_reason"], round(info["time"], 1))
