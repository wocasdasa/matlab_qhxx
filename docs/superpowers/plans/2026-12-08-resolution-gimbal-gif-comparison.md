# GSD 限制、云台粗/细档与 GIF 对照实验实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在相同 10 cm 最大 GSD 约束下，公平比较 2268 动作粗档与 31968 动作细档，以 100% required 格子有效覆盖为成功，并为 RL、固定向下和固定摆动三类策略输出全过程 GIF。

**Architecture:** 环境用统一的逐格观测掩码同时驱动覆盖记账、诊断指标和动画，避免三套几何口径漂移。评估先跑一遍获得回合长度，再以相同 seed 重跑并按需抽帧渲染 GIF；两组模型独立训练、独立输出，最后用相同区域和脚本基线汇总。

**Tech Stack:** Python 3.13、Gymnasium、NumPy、stable-baselines3/sb3-contrib MaskablePPO、Matplotlib、Pillow、pytest。

**Spec:** `docs/superpowers/specs/2026-12-08-resolution-limit-gif-design.md`

## Global Constraints

- 正下视参考 GSD=0.0264 m，最大允许 GSD=0.10 m；粗档=2268 动作，细档=31968 动作。
- 两组均 seed=0、2M 总环境步、随机初始化；正式训练前用短程基准选择两组共用的 n-envs/batch-size，尽量提高 GPU0 计算利用率与吞吐，而非单纯占显存。最终评估 seeds=1000~1029 共 30 个配对区域，前 10 个区域的三类策略都生成 GIF，后 20 个只算指标。
- `coverage_target=1.0`：100% required 格子有效覆盖才 SUCCESS；不使用 98% 成功口径。
- 主对照包含共同最高课程阶段与固定 stage4 两种口径；细档未到 stage4 时只描述固定任务/泛化表现，不断言细分本身无效。
- 单训练种子只作诊断，报告 95% 区间；不自动追加预算，后续追加必须两组对称并保留课程阶段。
- 不修改 NVIDIA 驱动；训练只用 GPU0（`CUDA_VISIBLE_DEVICES=0`），评估用 CPU。
- 修改前备份到 `rl_coverage/backup_before_gsd_gif_20261208/<task>/`，重复修改同一文件也不覆盖早期备份；已有训练输出先归档，不直接覆盖；不自动 git commit。
- 不把首轮 2M 步宣称为收敛训练；不把旧无 GSD 结果与新结果直接混比。
- 使用 `rl_coverage/.venv/bin/python`；测试先红后绿，最终 `test_env.py` 必须 ALL OK，pytest 覆盖率不低于 80%。

## Review Focus

- 非整倍数视场行程（如 θmax=44°、ψmax=88°）不能产生超行程档位；在 Task 1 增加边界测试。
- `max_gsd_m < gsd_nadir_m` 会让正下视也无效，应在 Task 1 构造时 fail fast。
- 极短回合和无当前照片的首帧也必须能生成 GIF；在 Task 3 用短回合测试。
- 抽帧不能丢最终帧，且不能改变评估指标；在 Task 3 检查 GIF 帧数及两遍推理最终状态一致。
- 脚本基线在粗/细档下必须执行相同物理角度序列；在 Task 2 比较其目标角度数组。
- SubprocVecEnv 没有 DummyVecEnv.envs；在 Task 2 测试两种 VecEnv 下课程都广播到全部环境。
- RL 与基线同 seed 必须使用相同区域；在 Task 2 固定 reset 语义并测试多边形一致。

---

### Task 1: GSD 有效覆盖与粗/细档环境

**Files:**
- Modify: `rl_coverage/coverage_rl/env.py`
- Create: `rl_coverage/tests/test_resolution_and_grids.py`
- Modify: `rl_coverage/test_env.py`
- Modify: `rl_coverage/requirements.txt`（测试依赖 pytest）

**Interfaces:**
- Produces: `EnvConfig(gsd_nadir_m=0.0264, max_gsd_m=0.10, gimbal_grid="coarse", coverage_target=1.0)`，其中 `gimbal_grid ∈ {"coarse","fine"}`。
- Produces: `EnvConfig.pitch_angles_deg() -> np.ndarray`、`yaw_angles_deg() -> np.ndarray` 及只读 `n_pitch/n_yaw` 属性；移除可独立设置、可能与角度数组不一致的同名字段。
- Produces: `CoverageEnv.observation_masks(quad, x, y) -> (slice_x, slice_y, raw_mask, valid_mask)`；局部布尔数组分别表示网格内几何足迹与同时满足 GSD 的格子，均不预先套用 required。
- Produces: `CoverageEnv._apply_footprint(quad, x, y) -> (new_cells, repeat)`，只按 `valid_mask & required` 记账。
- Produces: `_info()` 字段 `outside_valid_rate`、`gsd_reject_rate`、`new_per_image`、`outside_region_count`、`nfz_valid_count`、`termination_reason`；前三个比率按设计文档的逐照片事件分母累计，后两个计数也按观测事件重复计数。

- [ ] **Step 1: 备份并写失败测试**

备份 `env.py/test_env.py/requirements.txt`，缺少测试依赖时在 requirements.txt 补 `pytest>=8`、`pytest-cov>=5` 并安装。测试固定 H=300 m、默认 GSD：粗档为 6/7 档及 2268 动作；细档为 16/37 档及 31968 动作，俯仰间隔 3°、方位间隔 5°；θmax=44°、ψmax=88° 时最后档不越界；非法 GSD 配置抛 `ValueError`。

用 `observation_masks()` 验证：正下视足迹全部有效；45° 足迹中地面距离超过公式阈值（默认约 500.9 m）的格子无效、近端有效；斜距阈值处按 `<=` 通过；NFZ/区域外格子即使有效也不增加 `cover_count`，但分别进入诊断计数；同一格被两张照片看到时分母计两次。只有 100% required 格子有效覆盖时 `is_success=True` 且终止原因为 success，98% 必须为 False。

- [ ] **Step 2: 运行测试确认失败**

Run: `cd rl_coverage && .venv/bin/python -m pytest tests/test_resolution_and_grids.py -v`
Expected: 因新增配置和方法不存在而 FAIL。

- [ ] **Step 3: 实现配置、统一掩码和诊断计数**

粗档沿用 linspace；细档用 3°/5° 步进并在非整倍数行程末尾追加精确上限。由角度数组长度提供 `n_pitch/n_yaw`，不再允许配置与数组不一致。`max_slant_range=H*sqrt(max_gsd/gsd_nadir)`，用平方距离避免逐格开方。

`_apply_footprint()` 调用统一掩码；`raw_mask` 包含局部网格内全部几何格，`valid_mask=raw_mask & GSD通过`，覆盖仍另与 required 相交。累计几何格、GSD 拒绝格、有效但落在区域外/NFZ 的格及新增格，按设计公式计算 `_info()` 比率，分母为零时返回 0。reset 清零全部计数；step 传入拍照时无人机位置，并设置 `running/success/out_of_bounds/timeout` 终止原因（success 优先，其次出界，再超时）。

- [ ] **Step 4: 跑新增测试与原有自检**

Run: `.venv/bin/python -m pytest tests/test_resolution_and_grids.py -v && .venv/bin/python test_env.py`
Expected: 新测试 PASS，自检 ALL OK；必要时只在测试确实写错时修测试，不放宽 GSD 语义。

- [ ] **Step 5: 检查点**

记录粗/细档动作数、最大斜距/地面距离及测试结果；本任务不 commit。

### Task 2: 公平评估、训练诊断与粗/细档命令行

**Files:**
- Modify: `rl_coverage/train.py`
- Modify: `rl_coverage/evaluate.py`
- Modify: `rl_coverage/baselines.py`
- Modify: `rl_coverage/coverage_rl/curriculum.py`
- Create: `rl_coverage/coverage_rl/training_diagnostics.py`
- Create: `rl_coverage/tests/test_evaluation_protocol.py`
- Create: `rl_coverage/tests/test_training_diagnostics.py`

**Interfaces:**
- Consumes: Task 1 的 `EnvConfig.gimbal_grid` 与角度数组。
- Produces: `parse_args(argv=None)`；train/evaluate 共有参数 `--gimbal-grid {coarse,fine}`，train 另有 `--batch-size`（默认 256）和 `--vec-env {dummy,subproc}`（默认 dummy）。train 默认 coarse；evaluate 默认读模型同目录 config.json，显式 CLI 可覆盖，但模型与 env 动作空间不一致立即报错。
- Produces: `run_rl_episode(env, model, deterministic=True, reset_seed=None, on_step=None)`；只通过显式 `reset_seed` 重置，回调在首帧和每个 step 后触发。
- Produces: 脚本摆动基线对两种档位都使用物理序列 `[-90,-60,-30,0,30,60,90,60,30,0,-30,-60]°` 的最近档；`run_scripted_episode(..., on_step=None)` 与 RL 一样支持首帧/逐步回调。
- Produces: `PolicyDiagnosticsCallback(batch_size=256)`，每个 rollout 记录 `diagnostics/policy_entropy`、掩码允许的 `diagnostics/valid_action_count` 和概率大于 `1e-6` 的 `diagnostics/effective_action_count`；config.json 增加 `final_stage` 和实际训练步数/并行配置。

- [ ] **Step 1: 写失败测试**

备份 `train.py/evaluate.py/baselines.py/curriculum.py` 后，验证 CLI 参数能生成对应 EnvConfig；粗/细档 `SweepPolicy.yaw_seq` 经 `env.yaw_targets` 解码后都等于上述物理序列；同 seed 的 RL 评估入口和基线入口得到相同 `env.poly/nfz`。用一个 stub model 验证 `reset_seed=1000` 两遍 rollout 的轨迹和最终 info 一致，且 `on_step` 调用次数为 steps+1。用不匹配模型/档位验证 fail fast。分别构造 Dummy/Subproc 小环境，触发一次课程升级并断言所有 rank 的阶段一致。概率诊断测试固定两个分布：均匀分布有高熵/高有效动作数，近 one-hot 分布有低熵/低有效动作数，掩码外动作永不可选。

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/bin/python -m pytest tests/test_evaluation_protocol.py tests/test_training_diagnostics.py -v`
Expected: 因参数、回调、诊断和物理角度映射尚不存在而 FAIL。

- [ ] **Step 3: 实现统一评估与训练诊断协议**

train.py/evaluate.py 用 `EnvConfig(gimbal_grid=args.gimbal_grid)`；train 支持 DummyVecEnv/SubprocVecEnv，curriculum.py 改用 VecEnv 通用的 `env_method/get_attr` 广播与读阶段，不能依赖 DummyVecEnv.envs。CheckpointCallback 使用 `save_freq=max(400000//n_envs,1)`，训练结束把广播后的最终课程阶段、实际 `model.num_timesteps`、n-envs/batch-size/vec-env 写入 config.json。诊断回调从 rollout buffer 分批读取 obs/action_masks，经 `policy.get_distribution()` 计算概率，不全量展开整个 rollout×31968 概率矩阵。

移除 RL 与脚本基线之间不一致的隐式 reset；每个入口显式使用同一个 `args.seed+ep`。固定向下策略必须在创建 env 前设置 `lock_gimbal=True`，不能像旧代码一样建 env 后才改配置。baselines.py 用 `argmin(abs(yaw_targets-target))` 生成下标。metrics.csv 增加 Task 1 的诊断字段、终止原因及由 poly/NFZ/required 计算的 `region_hash`；summary 增加全回合时间/覆盖中位数及成功均时。

- [ ] **Step 4: 验证**

Run: `.venv/bin/python -m pytest tests/test_evaluation_protocol.py tests/test_training_diagnostics.py -v && .venv/bin/python test_env.py`
Expected: 全部 PASS/ALL OK，粗/细档基线自检均完成。

- [ ] **Step 5: 检查点**

保存测试输出；本任务不 commit。

### Task 3: 覆盖过程 GIF 与最终静态图

**Files:**
- Create: `rl_coverage/coverage_rl/animation.py`
- Modify: `rl_coverage/coverage_rl/plotting.py`
- Modify: `rl_coverage/evaluate.py`
- Modify: `rl_coverage/requirements.txt`
- Create: `rl_coverage/tests/test_animation.py`

**Interfaces:**
- Consumes: `CoverageEnv.observation_masks()`、当前 `env.traj/env.covered/env.required/env.nfz`。
- Produces: `CoverageGifWriter(env, path, stride, fps=12)`，方法 `capture()` 与 `close()`；`capture()` 读取当前环境状态，`close()` 写出 GIF。
- Produces: evaluate 参数 `--gif`、`--gif-fps=12`、`--gif-max-frames=240`、`--visual-episodes=10`；对 RL/sweep_nadir/sweep_gimbal 的前 N 个区域都输出 `<policy>_epN.gif` 和 PNG，其余区域只算指标。

- [ ] **Step 1: 写失败测试**

备份 `plotting.py/evaluate.py/requirements.txt` 后，在 24×24 环境分别用 RL stub 与两类脚本策略执行短回合，`stride=2` 写 GIF；断言每类文件存在、PIL 能打开、至少 2 帧且包含终止帧。再验证 max_frames 只改变显示帧数，不改变两遍 rollout 的最终 coverage/time/steps。缺 Pillow 时在 requirements.txt 补 `Pillow>=10`。

- [ ] **Step 2: 运行测试确认失败**

Run: `.venv/bin/python -m pytest tests/test_animation.py -v`
Expected: 因 animation.py/CLI 不存在而 FAIL。

- [ ] **Step 3: 实现动画与评估集成**

动画每帧使用固定图例：橙=未覆盖、蓝=已覆盖、绿=当前 GSD 有效观测、灰=当前几何视场内 GSD 无效部分；画完整梯形、无人机到地面中心的方向箭头、累计航迹、区域/NFZ 边界。`steps=0` 的首帧没有拍照，不伪造当前足迹。标题含覆盖率、observed/required km²、time、steps、pitch/yaw 和 max GSD。

第一次 rollout 得到步数，`stride=ceil(steps/max_frames)`；第二次以同 seed、同 deterministic 策略重跑，脚本策略需新建 env 与 SweepPolicy，RL/基线均只渲染抽中步和最终步。动画复用 Figure、独立 dpi=110（可在 100~120 调整）和固定调色板，使用临时帧文件避免保存整段覆盖历史，并断言两遍最终指标一致。最终静态图复用相同 GSD 掩码口径，当前格仍以灰(GSD无效)>绿(当前有效)优先，历史覆盖一次/重复覆盖分别用浅蓝/深蓝，未覆盖橙，NFZ恒黑，区域外不叠加绿/灰。

- [ ] **Step 4: 验证动画与推理**

Run: `.venv/bin/python -m pytest --cov=coverage_rl --cov=baselines --cov=evaluate --cov=train --cov-report=term-missing --cov-fail-under=80 && .venv/bin/python test_env.py && CUDA_VISIBLE_DEVICES="" .venv/bin/python evaluate.py --model outputs/main/model_final.zip --episodes 1 --stage 0 --gimbal-grid coarse --gif --gif-max-frames 8 --out-dir /tmp/gsd_gif_smoke`
Expected: 全部测试 PASS、覆盖率≥80%、自检 ALL OK，GIF/PNG/metrics 均生成；覆盖率不足时补行为测试，不用排除核心文件凑比例。旧模型只允许用于功能冒烟，不进入对照成绩。

- [ ] **Step 5: 检查点**

实际打开一张 GIF 首帧和末帧，确认图例、方向、有效/无效区域和面积文字可读；由 code-reviewer 复核 Task 1~3，CRITICAL/HIGH 在正式训练前修复，本任务不 commit。

### Task 4: 双组训练、学习曲线、30 区域评估与对照报告

**Files:**
- Create: `rl_coverage/coverage_rl/statistics.py`
- Create: `rl_coverage/compare_runs.py`
- Create: `rl_coverage/tests/test_statistics.py`
- Create: `outputs/gsd10_coarse/`（训练产物）
- Create: `outputs/gsd10_fine/`（训练产物）
- Create: `outputs/gsd10_compare/report.md`

**Interfaces:**
- Consumes: 前三个任务已验证的命令行、config.json 的 `final_stage` 和 GIF 渲染器。
- Produces: `success_wilson_ci(successes, total) -> (low, high)`；`paired_mean_bootstrap_ci(a, b, n_boot=10000, seed=0) -> (mean_difference, low, high)`，差值方向统一为 fine−coarse。
- Produces: 两组 model_final.zip/config.json/train.log、0.4M~2.0M 检查点学习曲线、两种课程口径各 30 区域的 metrics/summary，以及固定 stage4 前 10 区域的三策略 GIF/PNG（共 60 GIF）。

- [ ] **Step 1: 统计函数先红后绿并做短程冒烟**

先写 `test_statistics.py`：全成功/全失败的 Wilson 区间仍在 `[0,1]`；相同数组的配对差及 CI 全为 0；固定 seed 可复现。确认测试因函数不存在而 FAIL，再实现并 PASS。

随后在 GPU0 做吞吐基准：至少比较当前 `8 envs/batch 256/DummyVecEnv` 与一组更高并行/批量配置；若 GPU 在采样阶段空闲，再测相同 n-envs 的 SubprocVecEnv。每组测试运行两个完整 rollout，记录实际 fps、GPU0 计算利用率/显存和课程广播正确性。选择粗细两组共用的 n-envs、batch-size、vec-env：以稳定吞吐为主、利用率为辅，不为塞满显存而盲目加 batch。确认动作数、模型保存/加载和熵/动作数日志正常；冒烟 fps 不当作正式训练速度。

- [ ] **Step 2: 粗档训练**

Run: `mkdir -p outputs/gsd10_coarse && set -o pipefail && CUDA_VISIBLE_DEVICES=0 .venv/bin/python train.py --timesteps 2000000 --n-envs <共用N> --batch-size <共用B> --vec-env <共用VE> --gimbal-grid coarse --out-dir outputs/gsd10_coarse 2>&1 | tee outputs/gsd10_coarse/train.log`
Expected: exit=0；日志保留课程升级、success_rate、entropy 和动作数诊断。`save_freq=max(400000//n_envs,1)`，使检查点按总环境步落在 0.4M 等间隔并核对实际文件名；PPO 必须完成整个 rollout，最终实际步数可能略高于 2M，两组使用相同配置并记录相同实际步数。

- [ ] **Step 3: 细档训练**

Run: 同命令改为 `--gimbal-grid fine --out-dir outputs/gsd10_fine`，日志写入对应目录。
Expected: exit=0；如实记录更慢 fps 或未收敛状态，不提前宣称细档更优，也不单独追加预算。

- [ ] **Step 4: 检查点学习曲线**

对两组 0.4M/0.8M/1.2M/1.6M/2.0M 模型分别执行 `--episodes 3 --seed 1000 --stage 4 --no-plot`，只评 RL、不重复跑恒定脚本基线、不出 GIF。汇总 success/coverage/time/steps 与训练诊断到 `learning_curve.csv`；未展示某能力记实际结果或 NA，不虚构达到同等能力所需步数。

- [ ] **Step 5: 共同最高课程阶段对照**

读取两组 config.json 的 `final_stage`，取 `S=min(coarse_final_stage, fine_final_stage)`；两组分别执行 `--episodes 30 --seed 1000 --stage S --compare-baselines --no-plot`，输出到 `common_stage/<arm>/`。验证同 episode 的 region_kind、NFZ 数量和多边形哈希一致。此口径只算指标，避免与设计的 60 个 GIF 总量冲突。

- [ ] **Step 6: 固定 stage4 对照并生成全部策略 GIF**

两组分别执行 `--episodes 30 --seed 1000 --stage 4 --compare-baselines --gif --visual-episodes 10 --out-dir outputs/gsd10_compare/stage4/<arm>`，默认从各自 config.json 读取档位。前 10 区域输出 RL/sweep_nadir/sweep_gimbal 三类 GIF 和 PNG，后 20 区域只算指标；检查区域配对、最终帧及两遍 rollout 指标一致。

- [ ] **Step 7: 汇总统计并复核**

`compare_runs.py` 汇总共同阶段和 stage4 两套结果：每组成功率及 95% Wilson 区间、fine−coarse 配对覆盖差及 10000 次配对 bootstrap CI、success/out_of_bounds/timeout 数量、成功均时、全回合时间/覆盖中位数、重复率、区域外/NFZ 分项、GSD 拒绝率。结合训练日志列出正式 fps、最终课程阶段、policy entropy、valid/effective action count。检查 60 个 GIF 均可打开且含终止帧；若超过 25 MB，先降低渲染 dpi/分辨率后重渲染，不删最终帧。重跑完整测试与覆盖率，并由 code-reviewer 复核统计与实验脚本，修复 CRITICAL/HIGH。

- [ ] **Step 8: 中文报告**

`report.md` 明确 10 cm 是诊断参数、100% 是 30 m required 格中心有效覆盖、单训练种子和 2M 预算只支持诊断结论；区分共同阶段表现与 stage4 目标任务/泛化表现，说明原脚本基线未按 GSD 重调航线。嵌入/链接代表性 GIF，并同时陈述方向细分收益与样本效率代价；样本不足时不得判断收敛后的优劣。本任务不 commit。
