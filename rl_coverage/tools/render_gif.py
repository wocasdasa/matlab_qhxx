#!/usr/bin/env python3
"""重渲染单个回合的三维覆盖 GIF（不重跑整场评估）。

用法:
    python tools/render_gif.py <model_dir> <out.gif> <ep> [sampling|argmax]

- <model_dir> 内含 model_final.zip 与 config.json（如 outputs_archive/r7_abc_30M）。
- 协议与 evaluate.py 一致：stage=4，reset_seed = 1000 + ep，默认 argmax。
- 批量渲染示例（10 回合并行 10 进程，CPU 即可；重渲归档目录请换输出路径避免覆盖）:
    for ep in $(seq 0 9); do
      echo "outputs_archive/r7_abc_30M /tmp/r7_gif/rl_ep${ep}.gif $ep argmax"
    done | xargs -P 10 -n 4 python tools/render_gif.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coverage_rl import EnvConfig  # noqa: E402
from evaluate import render_policy_gif  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402

model_dir, out_gif, ep = sys.argv[1], sys.argv[2], int(sys.argv[3])
mode = sys.argv[4] if len(sys.argv) > 4 else "argmax"
cfg = EnvConfig.from_saved_config(
    json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
)
# 与 evaluate.py resolve_eval_config 一致：评估/渲染禁用残局重置，否则 30% 回合
# 从"已预覆盖"状态开始，GIF 看不到 0→100% 全过程（r7 ep3/5/7/8 曾因此只有 ~150s）
cfg.endgame_reset_prob = 0.0
model = MaskablePPO.load(str(Path(model_dir) / "model_final.zip"), device="cpu")
info, _ = render_policy_gif(
    cfg, 4, 1000 + ep, model, "rl", out_gif, max_frames=480,
    deterministic=(mode == "argmax")
)
print("done", info["termination_reason"], round(info["coverage_fraction"], 4),
      round(info["time"], 1))
