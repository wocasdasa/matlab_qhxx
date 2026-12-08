# 固定翼云台辅助区域覆盖 —— 强化学习训练与推理

对应文档：`doc/固定翼无人机云台辅助区域覆盖航路规划：研究内容（第一版）.md`。
在 Ubuntu 上训练，把模型文件拷到 Windows 上用 CPU 推理、出图、算指标。

## 目录

```
rl_coverage/
├─ coverage_rl/
│  ├─ env.py         Gymnasium 环境：运动学、可达锥、云台、足迹、覆盖记账、奖励
│  ├─ features.py    观测编码器（局部图卷积 + 全局图卷积 + 标量全连接）
│  ├─ curriculum.py  课程学习回调
│  └─ plotting.py    轨迹与覆盖图
├─ train.py          训练入口（Ubuntu）
├─ evaluate.py       推理与评估入口（Windows / Ubuntu，CPU 即可）
├─ baselines.py      脚本化基线：往返扫描（云台固定向下 / 固定摆动）
├─ test_env.py       环境自检，不依赖 torch
├─ requirements.txt
└─ outputs/          训练输出（自动创建）
```

## 安装

Ubuntu（训练）：

```bash
cd rl_coverage
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # 有 NVIDIA 显卡时默认装 CUDA 版 torch
python test_env.py                        # 环境自检，应输出 ALL OK
```

Windows（推理）：

```powershell
cd rl_coverage
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "stable-baselines3>=2.3.0" "sb3-contrib>=2.3.0" "matplotlib>=3.7"
python test_env.py
```

## 训练（Ubuntu）

```bash
# 主方法：云台 + 变步长 + MaskablePPO + 课程学习
python train.py --timesteps 2000000 --n-envs 8 --out-dir outputs/main

# 基线一：无云台的强化学习（云台锁定向下，步长取重叠上限）
python train.py --timesteps 2000000 --n-envs 8 --no-gimbal --out-dir outputs/no_gimbal

# 基线二：固定步长的同一框架（步长 = 3 s × 速度，与云台转角解耦）
python train.py --timesteps 2000000 --n-envs 8 --fixed-step 3.0 --out-dir outputs/fixed_step

# 从断点继续
python train.py --resume outputs/main/model_final.zip --timesteps 1000000 --out-dir outputs/main
```

输出：`outputs/main/model_final.zip`（最终模型）、`ckpt/`（每 5 万步一个检查点）、`config.json`、TensorBoard 日志。
课程学习从 24×24 格矩形开始，最近 50 个回合成功率 ≥ 0.8 就进入下一阶段，一直到 72×72 格的凹多边形加禁飞区。

## 跨平台推理（Windows）

把以下内容拷到 Windows，**保持目录结构**（模型里按引用记录了 `coverage_rl.features.CoverageExtractor`，加载时要能导入这个包）：

```
model_final.zip
coverage_rl/        整个文件夹
evaluate.py
baselines.py
```

```powershell
# 在 10 个未参与训练的区域上推理，输出轨迹图、metrics.csv 和 summary.json
python evaluate.py --model model_final.zip --episodes 10 --out-dir outputs/eval

# 同时跑两个脚本基线做对比
python evaluate.py --model model_final.zip --episodes 10 --compare-baselines

# 固定在最后一个课程阶段评估
python evaluate.py --model model_final.zip --episodes 10 --stage 4
```

推理强制使用 CPU，与训练时的设备无关。

## 环境口径（与文档一致）

| 量 | 定义 | 默认值 |
|---|---|---|
| 速度 V | CW-25E 巡航 | 19.4 m/s |
| 最小转弯半径 R_min | 厂方校核值 | 150 m |
| 高度 H | 离地高度 | 300 m |
| 云台 | 俯仰 0 到 θ_max，方位 ±ψ_max，两轴转速 ω | θ_max = 45°，ψ_max = 90°，ω = 60°/s |
| 相机 | DJI P1 配 50 mm 的视场半角 | 短边 13.5°，长边 19.75°，足迹短边 144 m |
| 可达锥 | 锥高 Δs = V·max(Δt, δ/V)，Δt = max(俯仰转角/ω，方位转角/ω)；半锥角 Δs/R_min | 单步 30 到 58 m |
| 最小分辨率 δ | max(网格边长 d，V × 云台最小转角/ω)，同时作为最短步长 | 30 m（最短步长时间 1.55 s） |
| 步长上限 | (1 − 沿航迹重叠率) × 足迹短边 | 0.7 × 144 ≈ 101 m |
| 动作 | 距离 6 档（锥高的 0.5 到 1.0，下限 δ）× 横向 9 档（半锥角的 −1 到 1 倍）× 俯仰 6 档 × 方位 7 档 | 2268 个组合 |
| 成像 | 只在航路点成像；航路点早于云台转到位时，按到达时刻已转到的角度成像 | |
| 足迹 | 视场四角射线与地面求交得到的凸四边形，格子中心落入即覆盖 | |
| 奖励 | 新覆盖格子比例 × 100；扣转弯、重复覆盖、每步时间；完成 +50，出界或超时 −20 | |

要点：

1. 云台动作决定转动时间，转动时间决定锥高，锥高决定下一步能飞多远；策略输出的是锥内按 δ 分档的航路点和云台目标角。
2. 单步最长 58 m 小于步长上限 101 m，所以当前参数下沿航迹不会留缝；代价二的门槛由云台转速决定，实验二把转速降到 30°/s 就会触发。
3. 固定翼最小转弯直径 300 m 大于足迹短边 144 m，无云台的往返扫描无法做紧凑的 U 形转弯，脚本基线因此用 300 m 间距飞三遍错开 100 m；这正是云台加宽幅宽之后才能省掉的部分。
4. 45° 俯仰下足迹是梯形，外缘到 H·tan(θ_max+α) ≈ 634 m，方位 ±90° 时一条航线就能覆盖约 1.2 km 宽。云台能省多少时间以仿真中按梯形足迹统计的覆盖时间为准，报告时同时给出 GSD；窄视场相机的相对收益大，但分辨率低。

## 已知局限

- 脚本基线不避让禁飞区：航线穿过禁飞区时动作被屏蔽，策略会退回直飞，个别带禁飞区的区域扫不完。
- 区域按平面处理，不考虑地形遮挡与分辨率变化。
- 观测用 16×16 局部图加 16×16 全局降采样图，区域更大时需要调大 `EnvConfig.n_global`。
- 单步时间等于航路点飞行时间，云台在下一个决策点按实际到达的角度继续，不模拟转动过程的动力学。

## 改参数

全部在 `coverage_rl/env.py` 的 `EnvConfig`：平台速度、转弯半径、高度、云台转速与行程、相机视场、重叠率、动作档数、奖励权重、时间上限系数。
