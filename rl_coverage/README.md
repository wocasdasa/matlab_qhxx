# 固定翼云台辅助区域覆盖 —— 强化学习训练与推理

对应文档：`doc/固定翼无人机云台辅助区域覆盖航路规划：研究内容（第一版）.md`。
在 Ubuntu 上训练，把模型文件拷到 Windows 上用 CPU 推理、出图、算指标。

## 目录

```
rl_coverage/
├─ coverage_rl/
│  ├─ env.py         Gymnasium 环境：运动学、可达锥、云台、足迹、覆盖记账、奖励
│  ├─ terrain.py     三维地形：DEM 读取、窗口选取、重采样、缓存、合成地形回退
│  ├─ endgame.py      真实残局安全 NPZ：保存、区域/世界地形校验、状态恢复
│  ├─ features.py    观测编码器（局部图卷积 + 全局图卷积 + 标量全连接）
│  ├─ curriculum.py  课程学习回调
│  └─ plotting.py    轨迹与覆盖图
├─ train.py          训练入口（Ubuntu）
├─ evaluate.py       推理与评估入口（Windows / Ubuntu，CPU 即可）
├─ baselines.py      脚本化基线：往返扫描（云台固定向下 / 固定摆动）
├─ plot_terrain.py   地形预览（山体阴影 + 高程 + 区域位置）
├─ test_env.py       环境自检，不依赖 torch
├─ tools/
│  ├─ render_gif.py       单局三维 GIF 重渲（不重跑整场评估）
│  ├─ plot_5000s_rule.py  30 区 5000s 判负规则三方对比图
│  ├─ decile_probe.py     十分位耗时探针（逐局每 10% 覆盖到达时刻）
│  ├─ decile_table.py     十分位耗时表汇总（CSV + markdown + 对照）
│  ├─ residual_probe.py   残格/残簇与尾部行为探针
│  ├─ residual_summary.py 残格探针聚合（summary.json）
│  ├─ origin_probe.py     事件级残格来源（未入足迹 / GSD / 遮挡）
│  ├─ origin_summary.py   30 局起源汇总（summary.json）
│  └─ collect_endgame_snapshots.py  从轨迹采集首次 90% 真实残局
├─ requirements.txt
└─ outputs/          训练输出（自动创建）
```

## 结果复现指南（每个交付物怎么跑出来的）

通用约定：

- **评估硬规则**：回合用时 ≥ 5000 s 一律判负（覆盖完成也不算），所有方法同一把尺。
- **评估协议**：stage=4，reset_seed = 1000 + ep（共 30 个区域 ep0~ep29），argmax；
  评估强制 `endgame_reset_prob=0` 并清空真实残局快照目录/比例；渲染将 `endgame_reset_prob=0`，
  使随机残局和真实快照分支都不可达（残局课程只是训练初态分布，见下文「r7 收官增强」）。
- 图表中文标注依赖 Noto Sans CJK SC 字体：`sudo apt install fonts-noto-cjk`。

### 1. 训练前代冠军模型 r7（30M 步）

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --timesteps 30000000 --n-envs 32 --out-dir outputs/r7_abc_30M \
    --device cuda --gimbal-grid fine --batch-size 1024 --vec-env subproc \
    --no-reward-norm --obs-feedback --obs-residual \
    --endgame-alpha 0.4 --endgame-reset-prob 0.3
```

课程从 stage0 自动升到 stage4。产物：`model_final.zip`、`ckpt/`、`config.json`、训练日志
（`CUDA_VISIBLE_DEVICES=0 ... 2>&1 | tee outputs/r7_abc_30M_train.log`）。

> 注：上面是“从头复现训练新建目录”的写法。按目录保留规则，已训好的 r7 模型目录与训练日志现已移至
> `outputs_archive/r7_abc_30M` 和 `outputs_archive/r7_abc_30M_train.log`（下文引用旧 r7 权重时也用归档路径）。

### 2. r7ft 微调（5M 步，对照用；不超越 r7）

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --timesteps 5000000 --n-envs 32 --out-dir outputs/r7ft5M_abc \
    --device cuda --start-stage 4 --gimbal-grid fine --batch-size 1024 --vec-env subproc \
    --no-reward-norm --obs-feedback --obs-residual \
    --endgame-alpha 0.4 --endgame-reset-prob 0.3 \
    --resume outputs_archive/r7_abc_30M/model_final.zip
```

`--resume` 是追加训练，步数计数器从 0 重计；观测/奖励旗标必须与 r7 逐位一致。

### 2A. r8-B 真实残局课程（快照池、诊断、30M 续训）

先从 r7 的 30 个固定评估区域采集首次达到 90% 覆盖的状态：

```bash
python tools/collect_endgame_snapshots.py outputs_archive/r7_abc_30M \
    --episodes 30 --workers 10 --out-dir outputs/endgame_snapshots_r7
```

每局生成一个安全压缩 NPZ 和同名来源 JSON，另生成 `manifest.json`。采集目录不得已有 NPZ，
以防不同模型或覆盖率的快照静默混池；需要重采时请先归档旧池或换新目录。NPZ 禁用 pickle，
记录原 reset seed、覆盖/位姿和区域数组，并以 SHA256 绑定整幅世界地形；训练 reset 用局部随机
生成器重建原区域并逐字段校验，不污染各 worker 后续自动 reset 的独立随机流。任何 DEM/区域不一致
都会显式报错。该目录已 gitignore，可用上述命令重建。

事件级漏扫诊断（默认输出 `outputs/origin_probe/`，已 gitignore）：

```bash
seq 0 29 | xargs -P 10 -I{} sh -c \
  'OMP_NUM_THREADS=1 python tools/origin_probe.py outputs_archive/r7_abc_30M "$1"' sh {}
python tools/origin_summary.py --probe-dir outputs/origin_probe
```

类别严格区分 `never_raw`（从未入几何足迹）、`gsd_reject`（入足迹但 GSD 未合格）、
`blocked_reject`（GSD 合格但被遮挡）；“有效 required 却未覆盖”只作为环境异常断言，
不能解释成“可拍未拍”。

正式 B 臂从 r7 追加训练 **30M**，真实快照占已选残局回合的 70%，其余 30% 保留随机小残局：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --timesteps 30000000 --n-envs 32 --out-dir outputs/r8b_real_endgame_30M \
    --device cuda --start-stage 4 --gimbal-grid fine \
    --fine-pitch-step 5 --fine-yaw-step 15 --batch-size 1024 --vec-env subproc \
    --no-reward-norm --obs-feedback --obs-residual --residual-reps 8 \
    --endgame-alpha 0.4 --endgame-reset-prob 0.3 \
    --endgame-snapshot-dir outputs/endgame_snapshots_r7 \
    --endgame-snapshot-fraction 0.7 --endgame-snapshot-time-limit 2500 \
    --resume outputs_archive/r7_abc_30M/model_final.zip
```

真实快照回合独立限时 2500s、训练计时从零开始；0.5–1M 或更短运行只用于工程/行为冒烟，
不作为效果消融。完成后用相同 30 区协议评估（报告/图表仍统一应用 ≥5000s 判负规则）：

```bash
python evaluate.py --model outputs/r8b_real_endgame_30M/model_final.zip \
    --episodes 30 --seed 1000 --stage 4 --no-plot \
    --out-dir outputs/r8b_终评30区
```

配置解析会自动禁用全部残局课程，不会从 90% 快照开始评估。

**本次正式结果**：实际训练 30,015,488 步；5000s 同尺规则下 r8-B 30/30 成功，总时均值
1771.1→1438.7s（−18.8%），0→90% 为 829.9→725.4s，90→100% 为 941.2→713.3s，
90% 残簇数 36.9→25.8，`never_raw` 占比 78.3%→68.9%。总时 27/30 局改善、尾段 23/30 局改善；
但总时 <1400s、尾部 <400s、残簇 <15、`never_raw` <60% 的原目标均未达到，不能称为问题已彻底解决。
完整验收表、逐局退化和起源绝对数变化见 [漏扫与尾部耗时调研方案.md](漏扫与尾部耗时调研方案.md)。

r8-B 的十分位、残格、起源和 5000s 对比图按下面命令复现（所有中间目录与 r7 分离；r7 终评已归档至 `outputs_archive/r7_终评30区/`）：

```bash
# 十分位：30 局逐局探针 → CSV + Markdown（含 r7 对照）
seq 0 29 | xargs -P 6 -I{} sh -c \
  'OMP_NUM_THREADS=1 python tools/decile_probe.py outputs/r8b_real_endgame_30M "$1" \
   --tag r8b --out-dir outputs/decile_probe/r8b' sh {}
python tools/decile_table.py --probe-dir outputs/decile_probe/r8b --tag r8b \
  --metrics-csv outputs/r8b_终评30区/metrics.csv \
  --out outputs/r8b_终评30区/十分位耗时.csv \
  --compare-csv outputs_archive/r7_终评30区/十分位耗时.csv --compare-label r7 \
  > outputs/r8b_终评30区/十分位耗时.md

# 残格/残簇逐步与 80/90/95/100% 快照，再聚合为 summary.json
seq 0 29 | xargs -P 6 -I{} sh -c \
  'OMP_NUM_THREADS=1 python tools/residual_probe.py outputs/r8b_real_endgame_30M "$1" \
   --tag r8b --out-dir outputs/residual_probe_r8b' sh {}
python tools/residual_summary.py --probe-dir outputs/residual_probe_r8b \
  --tag r8b --out outputs/residual_probe_r8b/summary.json

# r7 对照如需重建，使用相同协议和独立目录，再运行同一个聚合器
seq 0 29 | xargs -P 6 -I{} sh -c \
  'OMP_NUM_THREADS=1 python tools/residual_probe.py outputs_archive/r7_abc_30M "$1" \
   --tag r7 --out-dir outputs/residual_probe_r7' sh {}
python tools/residual_summary.py --probe-dir outputs/residual_probe_r7 \
  --tag r7 --out outputs/residual_probe_r7/summary.json

# 事件级起源 + 汇总
seq 0 29 | xargs -P 6 -I{} sh -c \
  'OMP_NUM_THREADS=1 python tools/origin_probe.py outputs/r8b_real_endgame_30M "$1" \
   --out-dir outputs/origin_probe_r8b' sh {}
python tools/origin_summary.py --probe-dir outputs/origin_probe_r8b

# 5000s 同尺三方对比图（CPP / 指定 RL / 固定俯视，默认输出到根目录 结果一览/ 根下，整理时移入对应模型子文件夹）
python tools/plot_5000s_rule.py --only r8-B
```

交付表格为 `outputs/r8b_终评30区/十分位耗时.csv`、`.md`；5000s 对比图由 `plot_5000s_rule.py` 输出到项目根目录
`结果一览/` 根下（精选页整理时可 `mv` 到对应模型子文件夹，如 `结果一览/r8-B/`；历史对比图本地保留在
`outputs_archive/结果一览_旧版/`、不上传 git）；残格汇总为
`outputs/residual_probe_r7/summary.json` 与 `outputs/residual_probe_r8b/summary.json`。
逐格/逐步中间 JSON 及 `outputs/` 下全部产物均已 gitignore、不入库（本地保留）。

r8-B 三维 GIF 与静态轨迹图已单独补渲（正式终评用了 `--no-plot` 未渲染）：`outputs/r8b_终评30区/rl_ep{0..9}.gif/.png`
以及总时退化局 `rl_ep{15,21,22}.gif/.png`，与 r7 规格一致（480 帧、12fps、完整 0→100%、每局时长/步数/区域哈希均核对一致）。
单局复现命令（渲染已内置 `endgame_reset_prob=0`）：

```bash
for ep in 0 1 2 3 4 5 6 7 8 9 15 21 22; do
  echo "outputs/r8b_real_endgame_30M outputs/r8b_终评30区/rl_ep${ep}.gif $ep argmax"
done | xargs -P 10 -n 4 python tools/render_gif.py
```

### 2B. r9 短路径约束（从 r8-B 各微调 5M 步）

在 r8-B 基础上加“路径尽可能短”约束做小规模微调验证（每臂 5M 新步，`actual_timesteps=5,013,504`），不动 30M 训练：

- **硬预算主臂 `r9_budget`**：`--path-budget-m 40000 --path-budget-penalty 1.0`（40 km ≈ 2061.9 s，κ 保持 0.5），超预算 `terminated=True` 判负扣 1 分。评估时 `path_budget_m` 强制清零（`from_saved_config` 与 `resolve_eval_config` 双重保证），仍按 5000 s 判负。
- **高 κ 对照臂 `r9_kappa`**：`--minimal-reward-kappa 3.0`（无硬预算，`path_budget_m=0`）。
- 微调公共超参：`--learning-rate 1e-4 --ent-coef 0.001 --ent-coef-end 0.001`（r8-B 原训练为 `lr=3e-4`、熵 `0.01→0.001`；恒定 `0.001` 避免 `--resume` 时熵退火从 0.01 重启）。

一键复现两臂串行训练（GPU0）+ 30 区正式评估（CPU）：

```bash
bash backup_before_r9_path_20261223/run_r9_ft5M.sh
```

十分位尾段复现（CPU）：

```bash
for tag in r9_budget r9_kappa; do
  seq 0 29 | xargs -P 12 -I{} sh -c \
    'OMP_NUM_THREADS=1 .venv/bin/python tools/decile_probe.py outputs/'"$tag"'_ft5M "$1" --tag '"$tag"' --out-dir outputs/decile_probe/'"$tag" sh {}
  .venv/bin/python tools/decile_table.py --probe-dir outputs/decile_probe/$tag --tag $tag \
    --metrics-csv outputs/${tag}_ft5M_终评30区/metrics.csv \
    --out outputs/${tag}_ft5M_终评30区/十分位耗时.csv \
    --compare-csv outputs/r8b_终评30区/十分位耗时.csv --compare-label r8-B \
    > outputs/${tag}_ft5M_终评30区/十分位耗时.md
done
```

**本轮 5M 实测结论**（30 区 stage4、5000 s 判负，两臂 `region_hash` 与 r8-B 30/30 一致；两臂 30/30 成功，故“全 30 局”与“成功局”分母相同）：

| 模型 | 5000s 达标 | 仿真覆盖成功 | 平均航程 (km) | 中位航程 (km) | 最差航程 (km) | 平均用时 (s) | 最差用时 (s) | 90→100% 均时 (s) | `repeat_rate` 均值 | `turn_total` 均值 |
|---|---|---|---|---|---|---|---|---|---|---|
| r8-B 基线 | 30/30 | 30/30 | 27.91 | 27.76 | 47.61 | 1438.7 | 2454.0 | 713.3 | 3.58 | 135.40 |
| r9_budget（40 km 硬预算） | 30/30 | 30/30 | 24.51（−12.2%） | 24.44 | 37.31 | 1263.3 | 1923.0 | 564.2 | 2.91 | 120.57 |
| r9_kappa（κ=3.0） | 30/30 | 30/30 | 24.10（−13.7%） | 25.08 | 35.24 | 1242.1 | 1816.4 | 553.7 | 3.15 | 119.87 |

- 两臂均 25/30 局航程缩短；r8-B 航程用 `19.4 × time_s` 精确换算。
- **未达标/未测项**：90→100% 段均时降到 564.2 / 553.7 s（<400 s 仅 5/30、6/30 局），未达早先“尾部 <400 s”目标；残簇数 `<15` 与 `never_raw <60%` 本轮未跑残格/起源探针，不下结论；高 κ 臂 `reward_total` 按 κ=3.0 计，不可跨臂直接比该列。
- 设计与完整实测记录见 [r9_短路径约束设计.md](r9_短路径约束设计.md)。注意本轮未设“仅改 lr=1e-4/熵 0.001 而不改奖励”的第三对照臂，不能把全部降幅唯一归因于预算或 κ。

### 3. 30 区终评（metrics.csv / summary.json / 每局 PNG / GIF）

> r7 的正式终评已归档至本地 `outputs_archive/r7_终评30区/`（63 个文件完整保留，不上传 git）。
> 若要重跑复现，请把 `--out-dir` 改成新目录，避免覆盖归档记录。

```bash
python evaluate.py --model outputs_archive/r7_abc_30M/model_final.zip \
    --episodes 30 --seed 1000 --stage 4 \
    --out-dir outputs/r7_终评30区_重跑/细档_argmax \
    --visual-episodes 10 --gif --gif-max-frames 480
```

产物：`metrics.csv`（30 行，逐区 `time_s`/`success`/`coverage`/`repeat_rate` 等）、
`summary.json`、前 10 局的 `rl_ep{0..9}.png`（轨迹覆盖图）与 `rl_ep{0..9}.gif`（三维地形动画）。
CPU 即可跑。加 `--compare-baselines` 可同场跑两条脚本基线（同样 30 区同种子）。

### 4. 单局 GIF 重渲（tools/render_gif.py）

评估的 `--gif` 只渲染前 `--visual-episodes` 局；补渲/重渲指定局：

```bash
python tools/render_gif.py outputs_archive/r7_abc_30M /tmp/ep3.gif 3 argmax

# 批量 10 局、10 进程并行（CPU；输出到新目录 /tmp/r7_gif/ 避免覆盖归档原图）:
mkdir -p /tmp/r7_gif
for ep in $(seq 0 9); do
  echo "outputs_archive/r7_abc_30M /tmp/r7_gif/rl_ep${ep}.gif $ep argmax"
done | xargs -P 10 -n 4 python tools/render_gif.py
```

注意：渲染必须 `endgame_reset_prob=0`（脚本已内置），否则约 30% 回合从预覆盖残局开始，
GIF 只有 ~150 s 而不是完整 0→100%（r7 ep3/5/7/8 曾因此返工）。三维地形渲染网格为
192×192（stage4 的 2880 m 区域约 15 m/格），由 `coverage_rl/animation.py` 的
`TERRAIN_MESH_N` 控制。

### 5. 结果一览（项目根目录 `结果一览/`）与 5000s 判负对比图

```bash
# 默认渲染全部可找到的模型（自动回退到 outputs_archive/ 找已归档 r7 的 CSV）
python tools/plot_5000s_rule.py

# 只渲染关键词命中的模型（写入根目录 结果一览/）
python tools/plot_5000s_rule.py --only r9
```

**根目录 `结果一览/`（`rl_coverage/结果一览/`，不在 `outputs/` 内）是精选展示区（按方法分子文件夹，轻量 GIF 与对应 PNG 成对放置）**：

- **5 个方法子文件夹**：`r9_budget/`、`r9_kappa/`（最近两次训练测评）以及 `r8-B/`（RL 冠军基线）、`sweep_gimbal/`（摇摆云台 ≡ CPP）、`sweep_nadir/`（固定俯视）三组基线；
- **每个子文件夹的内容**：`ep0–ep9` 共 10 个轻量 GIF + **对应的 10 张原分辨率静态 PNG 原图副本**（同 stem 一一对应，如 `r9budget_ep0.gif` 配 `r9budget_ep0.png`；画廊里点击 GIF 即可打开对应 PNG）；
- **5000s 判负三方对比图**：`r9_budget/r9budget_5000s规则_三方对比.png`、`r9_kappa/r9kappa_5000s规则_三方对比.png`（放在对应模型子文件夹里；`plot_5000s_rule.py --only <关键词>` 新生成的图先落在 `结果一览/` 根下，整理时 `mv` 进对应子文件夹）；
- **索引页**：根目录只放 `结果一览/README.md`（GitHub 进入该目录自动渲染，内嵌汇总表、2 张三方对比图与 5 组画廊链接），不混放散图。

为控制云端体积，子文件夹里的 GIF 是从本地全质量原图压缩的**轻量展示副本**（宽 960 px、隔帧抽取保持原播放速度、
共享 128 色调色板，单张约 0.59–1.29 MB，50 张合计 44.67 MB）；同时放入的**对应 PNG 保留原分辨率**（单张 0.34–1.05 MB，50 张合计 25.71 MB），方便查看清晰的坐标与残格标注。整个 `结果一览/`（103 个文件，含 2 张对比图和索引 README）合计约 **70.8 MB（67.5 MiB）**。**原始全质量 30 局 GIF/PNG 全部原样保留在本地**
各终评目录或 `outputs_archive/` 中，一个都不删（子文件夹里的 PNG 只是复制副本，源文件未动）。`sweep_nadir` 的 ep0–9 全质量原图 GIF 与 PNG 本地存放于
`outputs_archive/sweep_nadir_gif_src/`。旧版 `outputs/结果一览/` 的 5 张历史对比图本地保留在 `outputs_archive/结果一览_旧版/`。

**git 跟踪与归档铁律（2026-12-23 用户定）**：`outputs/`（其下所有训练/评估/基线/探针产物）和 `outputs_archive/`
（所有归档）以及 `backup_before_*/` **全部写入 `.gitignore`、不参与 git 跟踪，归档绝不上传 git**；本地磁盘文件完整保留。
根目录 `结果一览/` 是唯一保留版本管理的 GIF 展示区。

5000s 判负口径：`time_s ≥ 5000`、超时、出界都记失败（`ok = success=='1' and time_s < 5000.0`）。
`plot_5000s_rule.py` 先在 `outputs/` 找各代 `metrics.csv`，找不到再回退 `outputs_archive/`（如已归档的 r7）；
两处都没有时打印 `skip` 并继续。超帽范围注释由当前输入数据计算；没有超帽点时会明确标注“本图无超帽用时”。
**CPP 区域扫掠 ≡ 摇摆云台扫掠**（sweep_gimbal：区域对齐往返航线 + 云台摆动），
`cpp_region_30区` 与 `sweep_gimbal_region_30区` 数值完全一致，图里只画一条。

### 6. 十分位耗时表（十分位耗时.csv）

两步：探针逐局记录每 10% 覆盖的到达时刻 → 汇总成表。

```bash
# 探针（30 局，10 进程并行，CPU）
for ep in $(seq 0 29); do echo "outputs_archive/r7ft5M_abc $ep"; done \
  | xargs -P 10 -n 2 python tools/decile_probe.py --tag r7ft

# 汇总成表（可与已归档 r7 的表逐段对比；--metrics-csv 传本模型 r7ft5M 的 CSV）
python tools/decile_table.py --probe-dir outputs/decile_probe/r7ft --tag r7ft \
    --metrics-csv outputs/r7ft5M_终评30区/细档_argmax/metrics.csv \
    --out outputs/r7ft5M_终评30区/十分位耗时.csv \
    --compare-csv outputs_archive/r7_终评30区/十分位耗时.csv --compare-label r7
```

探针 JSON 是中间产物（`outputs/decile_probe/`，已 gitignore）；交付物是 `十分位耗时.csv`
（行 = 地图，列 = 0→10%、…、90→100% 各段耗时 + 合计）。第三列“累计足迹格次”是
`geometry_cells` 行为统计，不是区域需求格数；跨模型同图一致性以 `region_hash` 为准。
失败局未到达的十分位或缺失的对照行显示为“—”而不崩溃；主表平均只统计该段非空局，对照的“配对平均”和差值行按两侧都有该段数据的同一局求均值。

### 7. 脚本基线与贪心基线

```bash
# 两条脚本基线随评估同场生成（sweep_nadir 固定俯视 / sweep_gimbal 摇摆云台）
python evaluate.py --model outputs_archive/r7_abc_30M/model_final.zip \
    --episodes 30 --seed 1000 --stage 4 --compare-baselines --no-plot \
    --out-dir outputs/<某个评估目录>

# 贪心基线（换区域/奖励/动作空间后必须重跑，数值与 region_hash 绑定）
python greedy_benchmark.py --stage 4 --seeds 11 12 --out-dir outputs/greedy_benchmark_stage4
```

### 8. 训练曲线（plot_training.py）与逐次训练台账

每次训练或微调完成后，按既定规则自动做三件事（无需用户提醒）：出全量 30 局评估 GIF/PNG（标题带 `飞行路径长度=`）、画学习参数曲线、更新逐次训练台账 **[doc/训练参数与结果记录.md](doc/训练参数与结果记录.md)**（记录训练参数、相对上次改动 diff、5000s 规则结果、曲线与 GIF 路径、复现命令与未达标项）。

```bash
.venv/bin/python plot_training.py outputs_archive/r7_abc_30M_train.log --out-dir outputs_archive/r7_abc_30M/plots
```

从训练日志按 SB3 `-----` 分隔块解析（修复了旧版按 `total_timesteps` 开新行导致的跨轮错位），出 **7 张 PNG**：成功率 vs 步数、成功局均飞行时间、出界率/超时率、value_loss/approx_kl/clip_fraction/entropy_loss、回合奖励/长度（`ep_rew_mean`/`ep_len_mean`）、航程与预算违约率（`path_length_km_mean`/`path_budget_rate`）、学习率与 `clip_range`。全量测试口径：`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests test_env.py`（根目录 `test_env.py` 不在 `testpaths` 内，需显式带上）。

### 9. 地形预览（outputs/terrain_preview.png）

```bash
python plot_terrain.py --out outputs/terrain_preview.png
```

### 目录与保留约定

- `outputs/` 只留**最新两次**训练目录（当前为 `r9_budget_ft5M`、`r9_kappa_ft5M`）加对比基线、各代终评与结果图；
  更早的非基线训练目录、smoke 目录与旧训练日志一律移入 `outputs_archive/`（gitignored，不入库；`r7_abc_30M`、`r7ft5M_abc` 及其训练日志已归档）。当前冠军模型 `r8b_real_endgame_30M` 作为本轮微调起点与对比基线保留在 `outputs/`。
- 基线目录（`cpp_region_30区`、`sweep_*_region_30区`、`greedy_benchmark*`）**永久保留**在 `outputs/`。
- 模型权重（`model_final.zip`）、`ckpt/`、训练日志（`outputs/*.log`）不入 git；
  终评的 CSV/PNG 入库，GIF 只保留最新 R7 的（其余 `*.gif` gitignore，磁盘仍在）。
- 中间产物（`traj_*.jsonl`、`outputs/decile_probe/`、`outputs/origin_probe*/`、
  `outputs/residual_probe_*/`）一律 gitignore，可由上述命令复现。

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
课程学习从 24×24 格矩形开始，最近 50 个回合成功率 ≥ 0.8 就进入下一阶段，一直到 134×134 格的凹多边形区域。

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
| 细档动作 | 同上的距离、横向档位 × 俯仰 10 档（步长 5°）× 方位 13 档（步长 15°），步长由 `--fine-pitch-step`、`--fine-yaw-step` 改 | 7020 个组合 |
| 成像 | 只在航路点成像；航路点早于云台转到位时，按到达时刻已转到的角度成像 | |
| 地形 | 从 `data/` 下的 DEM 自动选窗口，区域是世界的随机子窗口；无人机按 ASL（等气压高度）飞，起伏直接改变离地高度 | 世界 8 km × 8 km，起伏目标 800 m |
| 足迹 | 视场四角射线与地形求交得到的凸四边形，格子中心落入即覆盖；再按斜距 GSD 与通视剔除 | |
| 奖励 | 默认（r6 起）：极简 PBRS，每步 Δρ − κ·Δt/T_max，终端 成功 +1 / 出界 −1 / 超时 0；`--legacy-reward` 才用旧四项：覆盖 +100、时间 −40×t/T_ref、终点奖 50 按势函数逐步发放、出界 −20 | 极简 PBRS，唯一超参 κ = 0.5；r7-B 可选 α |

**默认奖励（r6 起，极简 PBRS）**：ρ 为覆盖率 ∈[0,1]，T_max 按区域几何计算（相对量），全部量 ∈[−1, 2+α]；κ≤1 结构性保证出界/拖延永不合算；整条奖励 = ΔΦ + 终端项，Φ = ρ − κ·t/T_max（r7-B 开启时 Φ = ρ + α(1−√(1−ρ)) − κ·t/T_max）。该模式下训练不做奖励缩放。数学性质与详解见 `网络与奖励详解.md` 第 4 节。

以下为 **`--legacy-reward` 旧四项口径**（r4/r5 世代，仅作对照）：

终点奖拆成两部分。35 分以势函数形式逐步发放：每拍到一个新格子就按势函数的变化量拿到一小笔，成功结束时这一部分累计正好等于 35 × (1−t/T_max)；出界则把已累计的部分收回。剩下 15 分是完成奖，只在覆盖达标那一步给一次，按剩余时间折减，超时或出界拿不到。

这样拆的原因：
- 全部留在最后一格时，99.83% 覆盖拿 0、100% 覆盖拿 47 分，价值函数在最后一格上跳变几十倍步奖励，难学。
- 全部摊开时，最后一个格子只值约 0.02 分，不够抵消几秒钟的绕路，理性的做法是放着零散格子不拍。留 15 分完成奖后，收尾本身有分量。

时间代价按 \(40 \times t / T_{ref}\) 计，一个格子约值 3.6 秒飞行（最终阶段）。时间上限是 \(T_{ref}\) 的 3 倍，所以磨到超时的时间代价是 −120，超过覆盖总分 100：几乎覆盖完但超时的回合，总回报会是负数（见下方基准表）。

出界除了固定扣 20 分、收回已累计的终点奖，还会把"剩余时间本来要付的时间代价"一次性计清，范围 0 到 −120。因此同样飞不完的回合，提前出界的总回报永远比继续飞到超时低至少 20 分，不存在"提前出界止损"的激励。

要点：

1. 云台动作决定转动时间，转动时间决定锥高，锥高决定下一步能飞多远；策略输出的是锥内按 δ 分档的航路点和云台目标角。
2. 单步最长 58 m 小于步长上限 101 m，所以当前参数下沿航迹不会留缝；代价二的门槛由云台转速决定，实验二把转速降到 30°/s 就会触发。
3. 固定翼最小转弯直径 300 m 大于足迹短边 144 m，无云台的往返扫描无法做紧凑的 U 形转弯，脚本基线因此用 300 m 间距飞三遍错开 100 m；这正是云台加宽幅宽之后才能省掉的部分。
4. 45° 俯仰下足迹是梯形，外缘到 H·tan(θ_max+α) ≈ 634 m，方位 ±90° 时一条航线就能覆盖约 1.2 km 宽。云台能省多少时间以仿真中按梯形足迹统计的覆盖时间为准，报告时同时给出 GSD；窄视场相机的相对收益大，但分辨率低。

## 网络与训练设置

观测 2830 维（`--obs-feedback` 时 2832 维；`--obs-residual` 时 3878 维，两者都开 3880 维），由三部分拼成，经编码器输出 384 维特征，再分出策略头和价值头：

| 部分 | 结构 |
|---|---|
| 局部图 3×16×16 | 卷积 3→24（3×3）→ 卷积 24→48（3×3，步长 2）→ 自适应平均池化 4×4 → 768 维 |
| 全局图 2×32×32（`--obs-residual` 时 3×32×32） | 同上 → 768 维 |
| 标量 14 维（+2 feedback，+24 residual） | 全连接 →64 |
| 拼接 | 1600 → 全连接 384 |
| 策略头 / 价值头 | 各一层 256 宽的全连接；策略头输出 2268（粗档）或 7020（细档）个动作的分值 |

算法是 `MaskablePPO`：学习率 3e-4，每个环境每轮采样 1024 步，批大小 `--batch-size`（默认 256，服务器上用 1024），每轮 10 个 epoch，γ = 0.99，GAE λ = 0.95，裁剪 0.2。熵系数从 0.01 线性降到 0.001。

- **奖励缩放**：**仅 `--legacy-reward` 旧四项奖励**启用：训练时奖励除以折扣回报的滑动标准差（裁剪到 ±10），观测不变（旧奖励量级在 100 上下，不缩放时价值损失的量级在 1e3 到 1e4）。默认的极简 PBRS 奖励量纲已归一（∈[−1, 2+α]），强制不做奖励缩放，避免抹掉 κ 的语义。缩放统计量存为 `vec_normalize.pkl`，只在旧奖励的训练和续训时使用；评估和基准对照用环境原始奖励。
- **网络宽度**：旧结构是卷积 16 通道、特征 256 维、隐藏层 128 宽。参数量从 0.65M 增到 1.42M（粗档），细档从 1.26M 增到 2.64M。用 `--cnn-width 16 --features-dim 256 --hidden-width 128` 可改回旧值。

## 云台离散档位

| 档位 | 俯仰 | 方位 | 姿态数 | 动作数 |
|---|---|---|---:|---:|
| 粗档（默认） | 0 到 45° 共 6 档 | −90° 到 90° 共 7 档 | 42 | 2268 |
| 细档（现行） | 步长 5°，10 档 | 步长 15°，13 档 | 130 | 7020 |
| 细档（旧版） | 步长 3°，16 档 | 步长 5°，37 档 | 592 | 31968 |

细档步长按实测确定，不是取整得来的，三个脚本都在仓库根：

```bash
python experiment_gimbal_redundancy.py   # 相邻姿态的足迹差多少
python experiment_gimbal_reach.py        # 候选网格能触到的格子占 1°×1° 参照网格的多少
python experiment_gimbal_grid.py          # 单个足迹最多能覆盖多少 required 格
```

- 方位步长主导"够不够得着"的格子，对单个足迹最多能覆盖多少格几乎没有影响。方位每转 1°，足迹只差约 1 格，所以可以放粗：5° 到 15° 后，可达集是 1°×1° 参照的 99.50%（旧细档 3°/5° 为 99.92%），单足迹最大覆盖格的损失两种口径都是 3.0%。
- 俯仰步长主导单个足迹最多能覆盖多少格，对可达集几乎没有影响。俯仰每转 1°，足迹差约 2 格，放粗有代价：步长 3° 时单足迹最大覆盖格比参照少 3.0%，5° 时少 4.6%，9° 时少 5.0% 左右。
- 5°/15° 下动作数从 31968 降到 7020，每维 10 档和 13 档落在文献报告的较好区间内（每维 7 到 15 档，档数继续增大时策略梯度的方差上升）。
- 想保留原来的俯仰分辨率，用 `--fine-pitch-step 3`（16 档），此时是 208 个姿态、11232 个动作。
- 以上是几何指标，不是训练结果。动作数减少后是否真的更容易训练，需要在服务器上训一次并与粗档对照。

旧细档模型的 `config.json` 里没有步长字段，复评时按 3°/5° 还原（`EnvConfig.from_saved_config`），
所以旧的 31968 动作模型仍能正常评估；新训练会把步长写进 `config.json`。

## BC 蒸馏 + PPO（r5 管线：学 CPP 基线的航线结构）

三步管线：CPP 示范采集 → 行为克隆预训练 → PPO 微调（奖励/动力学/动作空间不变，只换初始化）。

```bash
# 1. 示范采集：SweepPolicy(area=region, sweep_gimbal=True) 跑 stage0-4，
#    逐步落 obs/action/mask/done npz 分片 + manifest（train/val 种子隔离，全种子入库可复现）
python collect_demos.py --config outputs/r4_细档5x15_dem_新奖励_20M/config.json \
    --stages 0,1,2,3,4 --train-per-stage 32 --val-per-stage 8 --out-dir outputs/r5_demos

# 2. BC 预训练：网络与 train.py policy_kwargs 逐位一致，masked CE，
#    逐 epoch 输出 val 精确匹配 + dist/lat/pitch/yaw 四因子准确率
python bc_pretrain.py --demos-dir outputs/r5_demos --out-dir outputs/r5_bc \
    --epochs 8 --batch 2048 --device cuda

# 3. PPO 微调：bc_model.zip 只当权重初始化（优化器/lr=1e-4/VecNormalize 全新；
#    与 --resume 续训语义不同）。旗标必须与示范 config 一致（fine + obs-feedback）
CUDA_VISIBLE_DEVICES=0 python train.py --bc-init outputs/r5_bc/bc_model.zip \
    --gimbal-grid fine --obs-feedback --vec-env subproc --batch-size 1024 \
    --timesteps 50000000 --n-envs 32 --out-dir outputs/r5_fine_bc50M --seed 5
```

管线测试：`tests/test_bc_pipeline.py`（示范格式/导出兼容/学习信号/初始化语义）。

## 基准解（不训练）

基准值固化在 `coverage_rl/benchmarks.py`，来源是 `greedy_benchmark.py` 在同一环境、同一奖励、同一动作空间下的实测，
原始记录在 `outputs/greedy_benchmark*/metrics.csv`。评估模型时会按区域指纹自动打印对照：

```bash
python evaluate.py --model outputs/<run>/ckpt/best_model.zip --stage 4 --seed 11 --episodes 2
# 输出附带：stage4 基准对照: reward=... → 达到/超过最优基线 / 介于两条基线之间 / 低于最差基线
```

| 区域 | 策略 | 成功 | 覆盖 | 时间 | 总奖励 |
|---|---|---:|---:|---:|---:|
| stage4 / seed11 | sweep_gimbal（云台摆动扫描） | 是 | 100% | 1634 s | **139.97** |
| stage4 / seed11 | 单步贪心 + 边界缓冲带（1600 步上限） | 否 | 95.8% | 1797 s | 88.00 |
| stage4 / seed11 | sweep_nadir（固定对地扫描） | 否 | 99.5% | 27710 s | −20.49 |
| stage4 / seed12 | sweep_gimbal | 是 | 100% | 1764 s | 139.18 |
| stage4 / seed12 | sweep_nadir | 是 | 100% | 9667 s | 90.69 |

细档（7020 动作）重跑的两条扫描基线与粗档**逐位相同**（139.9723 / −20.491，时间也一致）：脚本扫描自己就能到 100%，
多出来的俯仰/方位分辨率它用不上。所以细档与粗档的差别只在贪心和 RL 上体现——同区域、同样 400 步预算下，
细档单步贪心覆盖 63.3%、粗档只有 38.7%。基准表用 `grid` 字段区分两档，评估时按模型实际档位匹配，不混用。

- 参照上限取 **sweep_gimbal ≈ 140.0**：100% 覆盖、用时最短，模型总奖励达到这个量级才算真的学会规划。
- 单步贪心是**弱基线**，不是上界：它每步只看即时奖励，会贴边磨、来回重复拍（重复率 6.0），飞行时间比云台扫描还长却只覆盖 95.8%，按收回未兑现的终点奖计，奖励只有上限的 63%。它的价值在于给出"不看长远会烂到什么程度"的下界。
- 纯贪心（无边界缓冲带）在 stage4 会因贴边后转弯半径不足而直接出界终止（cov 0.343、奖励 +13.7，旧奖励口径），这类结果只当反例，已不采用。
- 终点奖改拆成"逐步发放 35 + 完成奖 15"、时间代价从 20 提到 40 之后，上表已全部重跑。竖直向下扫描在 seed11 上几乎覆盖完但超时，时间代价 −120 使总回报为负，这是"慢到超时比不飞还亏"的直接体现。
- 数值与区域 `region_hash` 绑定，换地形、区域、奖励权重、动作空间或 `cell_size` 后必须重跑：

```bash
python greedy_benchmark.py --stage 4 --seeds 11 12 --out-dir outputs/greedy_benchmark_stage4
python greedy_benchmark.py --stage 4 --seeds 11 --skip-baselines --max-candidates 512 --max-steps 1600 --out-dir outputs/greedy_benchmark_stage4_margin_long
```

## r7 收官增强 A/B/C：残格清理（默认全关，旧模型可复评）

针对"覆盖率到 99% 后剩几个小格、要花很多时间"的三层修复，均由 `EnvConfig` 字段控制，默认关闭。术语口径：**残格** = required 且 covered==0 的格；**残格代表** = A 中按距离选出的抽样代表（彼此间隔 ≥ 3 格 = 90 m，不是连通簇）；**残簇** = C 中 8 邻域连通的残格块；**最终阶段** = 覆盖门槛 = 1 的阶段（stage4）。

| 开关 | 解决的问题 | 做法 |
|---|---|---|
| `--obs-residual`（r7-A 观测补残格） | 看不见残格 | 全局图加第 3 通道：块内未覆盖 required 格数 / `residual_norm_cells`（默认 4，裁剪到 [0,1]），只剩 1 格时该块显示 0.25 而不是 0.9375；标量追加最近 `--residual-reps`（默认 8）个残格代表的机体坐标（前向、侧向，除以 `residual_range_m`=500 m）和邻域残格数（3 格内残格数，/16 上限 1）。残格代表彼此间隔 ≥ 3 格，按距离由近到远选 |
| `--endgame-alpha α`（r7-B 凹势函数） | 尾格划不来、传不回 | 极简 PBRS 势函数改凹：Φ(ρ)=ρ + α(1−√(1−ρ)) − κt/T_max，逐步奖励为 ΔΦ。边际价值 dΦ/dρ = 1 + α/(2√(1−ρ))：99% 时 1+5α、99.9% 时 1+15.8α，α=0 与 r6 逐位一致；成功总回报 2+α−κt/T_max。建议 0.3~0.5 |
| `--endgame-reset-prob p`（r7-C 残局课程） | 残局状态在训练样本里太罕见 | 训练回合以概率 p 重置为残局初态：其余 required 格预覆盖，只留 1~`endgame_max_clusters`（5）个残簇、每簇 1~`endgame_max_cluster_cells`（12，另受 n_required/40 上限约束）格；无人机放在残格质心附近 max(250 m, 8%~16% × 区域长边)（stage4 约 322~643 m），机头朝向质心。只在最终阶段生效；`_prev_rho` 从预覆盖后的覆盖率起算，奖励与正常回合同一口径 |

- 评估（`evaluate.py`）与示范采集（`collect_demos.py`）强制 `endgame_reset_prob=0`，只影响训练初态分布；`info["endgame_reset"]` 标记残局回合，课程推进窗口和训练诊断回调都会排除这些回合。
- 三个开关可任意组合，A 改变观测维度（2830→3878，带 feedback 3880），需从头训练；B 可从 r6 权重续训；C 只改训练时 reset 分布。
- 示例：

```bash
python train.py --gimbal-grid fine --obs-feedback --obs-residual \
    --endgame-alpha 0.5 --endgame-reset-prob 0.15 \
    --vec-env subproc --batch-size 1024 --timesteps 20000000 --n-envs 32 \
    --out-dir outputs/r7_abc
```

## 已知局限

- 脚本基线不避让禁飞区：航线穿过禁飞区时动作被屏蔽，策略会退回直飞，个别带禁飞区的区域扫不完。
- 地形不产生撞地风险：asl 模式下有最小离地高度兜底（0.5H），agl 模式下离地高度恒定。
- 观测用 16×16 局部图（含地形相对高度通道）加 32×32 全局降采样图（r7-A `--obs-residual` 时全局图 3 通道），区域更大时需要调大 `EnvConfig.n_global`。
- 单步时间等于航路点飞行时间，云台在下一个决策点按实际到达的角度继续，不模拟转动过程的动力学。

## 三维地形

DEM 放在仓库根的 `data/chengduDEM/` 下（默认找 `四川省_高程_Level_12.tif`）。首次构建约 3 s，
之后按配置哈希缓存在 `outputs/.terrain_cache/`，重建为 0 s。

起伏通过四条路径进入训练：

1. **离地高度**：默认 `alt_mode=asl`（等气压高度），`z = max(区域平均地面 + H, 地面 + 0.5H)`。
   越过山脊时离地高度被压到 0.5H，进山谷时升到 H 以上，于是视场幅宽和 GSD 都随地形变化。
2. **GSD 按坡面入射角折算**：`GSD = s·β / cos(i)`，`i` 是视线与局部坡面法向的夹角，
   背向相机的坡会更早被分辨率拒收（`slope_gsd=True`）。
3. **通视遮挡**：沿视线采样 6 点，中间地形高于视线即判为不可见。
4. **足迹畸变**：视场四角改为射线与地形求交，坡面上自动拉伸或压缩。

```bash
# 看当前窗口的地形（山体阴影 + 高程 + 本回合区域位置）
python plot_terrain.py --out outputs/terrain.png

# 换更陡的窗口
python plot_terrain.py --relief 1200 --out outputs/terrain_steep.png

# 训练时指定地形与飞行方式
python train.py --terrain dem --terrain-relief 800 --alt-mode asl --out-dir outputs/r4
python train.py --terrain flat --out-dir outputs/flat_ablation      # 平地消融
python train.py --alt-mode agl --out-dir outputs/agl_ablation       # 地形跟随消融
```

区域是世界的随机子窗口，所以每回合的地形起伏都不一样（同一 stage 下实测 122 到 720 m，中位数约 480 m），
相当于自带域随机化。实测同一姿态下每张照片的有效覆盖格数在 12 到 111 之间（中位数 92），
这个差异完全由地形造成，平地模式下它是常数。

注：在 300 m 离地高度、云台俯仰上限 45° 的条件下，通视遮挡几乎不发生——
可达地面距离与高度成正比，遮挡需要局部坡度超过约 60%，本 DEM 没有这么陡的坡。
所以地形主要通过第 1、2、4 条起作用，遮挡是"正确但当前参数下不起作用"的那一项。

## 改参数

全部在 `coverage_rl/env.py` 的 `EnvConfig`：平台速度、转弯半径、高度、云台转速与行程、相机视场、重叠率、动作档数、奖励权重、时间上限系数。
