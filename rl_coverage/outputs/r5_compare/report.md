# r5 对照报告 —— BC 蒸馏 CPP 航线结构 + PPO 微调（2026-12-15）

> 方案：不改奖励/动力学/动作空间，用方向优化 CPP 基线的示范做 BC 预训练，
> 再以全新优化器（lr=1e-4）PPO 微调 50M 步。目标：学会基线的全局航线结构，
> 同时保留 RL 在阴影口袋区（ep6 类）的泛化价值。

## 管线与可复现性

- 示范：`collect_demos.py`，SweepPolicy(area=region, sweep_gimbal=True)，stage0-4，
  32+8/阶段，种子基数 20000（train）/205000（val），全部入 manifest.json
- BC：`bc_pretrain.py`，8 epochs @ 86k 训练步；val 精确匹配与四因子曲线见
  `outputs/r5_bc/bc_metrics.json`
- PPO：`train.py --bc-init outputs/r5_bc/bc_model.zip --gimbal-grid fine
  --obs-feedback --timesteps 50000000 --seed 5`，输出 `outputs/r5_fine_bc50M/`
- 未入库产物（种子+代码可复现）：示范 npz、bc_model.zip、ckpt/、vec_normalize.pkl

## BC 学到了什么（验收参考）

（待填：val_accuracy 曲线、dist/lat/pitch/yaw 四因子终值）

## 30 区终评（stage4，seed 1000+ep）

| 口径 | 成功率 | 均时 | 中位 | 出界/超时 |
|---|---:|---:|---:|---:|
| r5 细档 argmax | （待填） | | | |
| r5 细档采样 | （待填） | | | |
| CPP 基线（r4 修正版） | 100% (30/30) | 1637s | 1423 | 0/0 |
| r4 细档 argmax（前代 RL） | 100% (30/30) | 2923s | — | 0/0 |

逐局对打与 ep6 单列：`head_to_head.py` 输出（待填）。

## 验收标准核对（用户方案）

| # | 标准 | 结果 |
|---|---|---|
| 1 | 30 区成功率 100%，零出界零超时 | （待填） |
| 2 | 细档 argmax 均时 ≤2000s | （待填） |
| 3 | turn_total / repeat_rate 较 r4（246 / 9.6）明显下降 | （待填） |
| 4 | 区域外拍摄占比（基线 41% 为生产性区外拍摄参照） | （待填） |
| 5 | ep6 阴影困难区不劣于 r4（4219s @ 1.0） | （待填） |
| 6 | 收官 99→100% 用时（r4: 981~1563s） | （待填，traj 统计） |

若未达标：基于 train.log / 检查点学习曲线 / 逐局轨迹给原因分析（BC 拟合度、
PPO 破坏 BC 结构、课程爬升与示范分布失配等方向），不以"再调奖励"收尾。
