# 结果一览（最近两次训练测评 + 基线 · 按方法分子文件夹展示）

> **这个目录是干什么的（2026-12-23 用户要求整理，并按方法分文件夹 + 放入对应 PNG）**
>
> - 放在**项目根目录** `rl_coverage/结果一览/`（不在 `outputs/` 里面，**不被 `.gitignore` 忽略**，可随 git 上传云端供网页直接看图）。
> - **按方法分子文件夹存放**：`r9_budget/`、`r9_kappa/`、`r8-B/`、`sweep_gimbal/`、`sweep_nadir/` 共 5 个子文件夹。前两个是**最近两次训练测评**，后三个是**基线**（RL 冠军基线 `r8-B`、传统摇摆云台 `sweep_gimbal`（≡ CPP 区域扫掠）、传统固定俯视 `sweep_nadir`）。
> - **每个子文件夹里放什么**：`ep0–ep9` 共 **10 个轻量 GIF** + **对应的 10 张原分辨率静态 PNG 原图**（每张 PNG 与该局 GIF 一一对应、同名不同后缀，例如 `r9budget_ep0.gif` ↔ `r9budget_ep0.png`）。`r9_budget/` 和 `r9_kappa/` 里另外各放 **1 张该次微调的 5000 s 判负三方对比图 PNG**。根目录只有本说明 `README.md`，不再混放散图。
> - **怎么看对应 PNG**：在下方画廊里**直接点击任意 GIF 动图**就会跳转到该局的全分辨率 PNG 原图，每张图注末尾也有 `[PNG 原图]` 链接可单独点开。
> - **云端轻量、本地全留、归档不上 git**（用户原话：“其他的也不用删除，保留在本地就行，不要让云端的内容太大了就行”、“归档的不要上传git”，以及新要求“结果一览里面也要用文件夹分割一下，对应的png也要放进去”）：
>   - `outputs/`（所有训练、评估、基线原始产物）与 `outputs_archive/`（所有归档目录）已**全部写入 `rl_coverage/.gitignore` 并取消 git 跟踪**，本地磁盘文件**一个都不删除**。这里的 PNG 都是从本地原目录**复制**过来的副本（源文件原样保留），GIF 是从根目录平铺**移动**进各自子文件夹的。
>   - 旧版 `outputs/结果一览/` 已原样移存到本地 `outputs_archive/结果一览_旧版/`（含 `r8b_5000s规则_三方对比.png` 等历史对比图）。
>   - **每次训练/微调后本地照样出全量 30 局原始分辨率 GIF + PNG + 7 张学习曲线**（放在各自终评目录/训练目录，不上传 git）；本目录每个展示子文件夹只收 `ep0–ep9`（GIF 为轻量压缩副本，PNG 为对应原图副本），且展示的模型组合始终保持“最近两次训练 + 基线”。以后有新训练更新本目录时，换下来的旧展示子文件夹也只 `mv` 到 `outputs_archive/` 留底，不删。
> - **轻量 GIF 压缩规格（已用 PIL 实测核对）**：尺寸 `1606×792 → 960×473`（宽度 960 px），隔帧抽取（stride=2，帧数减半）同时把每帧时长加倍补偿，**总播放时长与原 GIF 保持一致**（实测差值 ≤80 ms，为 GIF 10 ms 帧时长量化精度所致，播放速度不变），128 色共享调色板。50 张 GIF 单张约 `0.59–1.29 MB`，合计 `44.67 MB`（`42.60 MiB`）。
> - **对应 PNG 与全目录体积**：50 张对应 PNG 保持源图**原始分辨率**（尺寸 `1355×1109`，与 GIF 帧的 `1606×792` 不同——PNG 是静态末帧画幅，地图与坐标标注清晰可读；单张 `0.34–1.05 MB`），与源文件逐字节一致；全目录（含本 README）合计 **70.79 MB（约 67.51 MiB）**，其中 GIF 44.67 MB、50 张对应 PNG 25.71 MB、2 张三方对比 PNG 0.39 MB。
> - **目录结构速览**：

```text
结果一览/
├── README.md                 # 本索引页（总表 + 三方对比图 + 5 组画廊）
├── r9_budget/                # 最近第二次微调：10 轻量 GIF + 10 对应 PNG + r9budget 三方对比 PNG
├── r9_kappa/                 # 最近一次微调：10 轻量 GIF + 10 对应 PNG + r9kappa 三方对比 PNG
├── r8-B/                     # 冠军基线 r8-B：10 轻量 GIF + 10 对应 PNG
├── sweep_gimbal/             # 摇摆云台基线（≡ CPP）：10 轻量 GIF + 10 对应 PNG
└── sweep_nadir/              # 固定俯视基线：10 轻量 GIF + 10 对应 PNG
```

> - **统一评判口径（5000 s 判负规则）**：`ok = (success == '1' and time_s < 5000.0)`，即飞行时间达到或超过 5000 s 一律判负（`succ` 表示仿真内是否覆盖到 100%，两者分开看）。全部 30 局的完整覆盖时间参数（`t_50`/`t_80`/`t_90`、尾段 `90→100%`、十分位分段、行为参数）和基线逐项差值见台账 [doc/训练参数与结果记录.md](../doc/训练参数与结果记录.md)。

## 1. 五个系列总览对比（30 区 stage4、argmax/规则策略、seed=1000+ep，`region_hash` 与 r8-B 30/30 一致）

| 方法 | 5000s ok | 仿真 succ | 全30均时 s | 中位时 s | 最大时 s | ok 局均时 s（n） | 全30均航程 km | `0→90%` 均时 s | `90→100%` 尾段均时 s（n） | 尾段 `<400s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r9_budget（40 km 硬预算 5M 微调，最近两次中的第二次） | **30/30** | 30/30 | 1263.3 | 1259.6 | 1923.0 | 1263.3（n=30） | 24.51 | 699.2 | 564.2（n=30） | 5/30 |
| r9_kappa（κ=3.0 高时间罚对照 5M 微调，最近的一次） | **30/30** | 30/30 | 1242.1 | 1292.8 | 1816.4 | 1242.1（n=30） | 24.10 | 688.4 | 553.7（n=30） | 6/30 |
| r8-B（当前 RL 冠军基线，真实残局快照 30M） | **30/30** | 30/30 | 1438.7 | 1431.1 | 2454.0 | 1438.7（n=30） | 27.91 | 725.4 | 713.3（n=30） | 4/30 |
| sweep_gimbal（传统摇摆云台区域扫掠基线 ≡ CPP） | **29/30** | 30/30 | 1636.8 | 1421.4 | 6598.3 | 1465.7（n=29） | 31.75 | 781.5 | 855.3（n=30） | 9/30 |
| sweep_nadir（传统固定俯视基线，云台锁定垂直向下） | **0/30** | 7/30 | 25269.8 | 27709.3 | 27712.6 | —（0 局） | 490.23 | 4524.6 | 12946.2（n=7） | 0/7 |

**一句话看懂这 5 个系列**：

- **最近两次微调 vs 冠军基线 r8-B**：`r9_budget` 全 30 均时比 r8-B 快 **`-175.3 s`（`-12.19%`）**，`r9_kappa` 快 **`-196.5 s`（`-13.66%`）**（未舍入原值相减后舍入），均航程从 `27.91 km` 降到 **`24.51 / 24.10 km`**，且都保持 `30/30` 在 5000 s 内 100% 覆盖。
- **对比传统摇摆云台基线 `sweep_gimbal`（≡ CPP）**：`sweep_gimbal` 有 `29/30` 达标（`ep6` 飞了 `6598.3 s` 超线），全 30 均时 `1636.8 s`；在它达标的同一批 29 张地图上比均时，r8-B 为 `1433.6 s`（仅比 sweep 快 `-2.19%`），而 `r9_budget`/`r9_kappa` 降到 **`1254.8 / 1233.4 s`（比 sweep 快 `-14.39%` / `-15.85%`）**。
- **对比传统固定俯视基线 `sweep_nadir`**：固定垂直向下不摆云台，虽然 30 局都能爬到 90%（`t_90` 均时 `4524.6 s`），但只有 `7/30` 能飞到 100% 覆盖且用时全部超过 1.1 万秒，5000 s 规则下 **`ok=0/30`**——这也是必须引入云台控制（以及 RL 学习收官路径）的直观理由。

## 2. 5000 s 判负三方对比图（最近两次微调各自对传统两基线）

下面两张图由 `tools/plot_5000s_rule.py` 生成，每张图的“三方”固定为：**① CPP 区域扫掠（≡ 摇摆云台 `sweep_gimbal`，蓝） + ② 该次 RL 模型（橙） + ③ 固定俯视 `sweep_nadir`（绿）**（图中没有 r8-B 曲线，r8-B 的三方图另见下文说明）。

- **左图**：30 张评估区域的逐区飞行用时（横轴按 CPP 用时升序排列；红色虚线 = 5000 s 判负线，上方淡红区为判负区；圆点 `●` = 5000 s 内成功，三角 `▲` = 覆盖完成但 ≥5000 s 判负，叉 `✕` = 超时判负；超过 7000 s 的点画在 7k 显示帽线上并标注实际范围）。
- **右图**：5000 s 规则内达标局数（`ok/30`）及达标局均时。

### 2.1 最近的一次微调（`r9_kappa`，κ=3.0）

![r9_kappa 5000s规则三方对比](r9_kappa/r9kappa_5000s规则_三方对比.png)

### 2.2 最近第二次微调（`r9_budget`，硬预算 40 km）

![r9_budget 5000s规则三方对比](r9_budget/r9budget_5000s规则_三方对比.png)

> 冠军基线 `r8-B` 对同样两个传统基线的三方对比图仍保留在本地归档 `outputs_archive/结果一览_旧版/r8b_5000s规则_三方对比.png`（需要时用 `python tools/plot_5000s_rule.py --only r8-B` 可重新生成到 `结果一览/` 根目录（再按需 `mv` 进 `r8-B/` 子文件夹即可），但默认不放进精选页以免云端膨胀）。`sweep_gimbal` 与 `sweep_nadir` 是固定规则策略，没有神经网络学习曲线。

## 3. 分组画廊（按方法分子文件夹；每子文件夹 `ep0–ep9` 轻量 GIF + 对应原分辨率 PNG）

各子文件夹里同时存放该组 10 个轻量 GIF 和同名前缀对应的 10 张原分辨率 PNG。点击任意一张 GIF 预览图可直接打开对应 PNG 原图，方便对照静态末帧与坐标/残格标注。

### r9_budget（40 km 硬预算 5M 微调，最近两次中的第二次）

子文件夹 [结果一览/r9_budget/](r9_budget/)：10 个轻量 GIF + 10 张对应原分辨率 PNG（`r9budget_ep0..9.png`）+ 1 张本次三方对比图 [r9budget_5000s规则_三方对比.png](r9_budget/r9budget_5000s规则_三方对比.png)。

| 预览 A（GIF 动图，点击看对应 PNG） | 预览 B（GIF 动图，点击看对应 PNG） |
| --- | --- |
| [![r9budget_ep0.gif](r9_budget/r9budget_ep0.gif)](r9_budget/r9budget_ep0.png)<br>ep0：用时 1308.6 s ｜ 航程 25.39 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep0.png) | [![r9budget_ep1.gif](r9_budget/r9budget_ep1.gif)](r9_budget/r9budget_ep1.png)<br>ep1：用时 1463.8 s ｜ 航程 28.40 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep1.png) |
| [![r9budget_ep2.gif](r9_budget/r9budget_ep2.gif)](r9_budget/r9budget_ep2.png)<br>ep2：用时 1749.0 s ｜ 航程 33.93 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep2.png) | [![r9budget_ep3.gif](r9_budget/r9budget_ep3.gif)](r9_budget/r9budget_ep3.png)<br>ep3：用时 1246.3 s ｜ 航程 24.18 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep3.png) |
| [![r9budget_ep4.gif](r9_budget/r9budget_ep4.gif)](r9_budget/r9budget_ep4.png)<br>ep4：用时 1417.2 s ｜ 航程 27.49 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep4.png) | [![r9budget_ep5.gif](r9_budget/r9budget_ep5.gif)](r9_budget/r9budget_ep5.png)<br>ep5：用时 1352.7 s ｜ 航程 26.24 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep5.png) |
| [![r9budget_ep6.gif](r9_budget/r9budget_ep6.gif)](r9_budget/r9budget_ep6.png)<br>ep6：用时 1511.0 s ｜ 航程 29.31 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep6.png) | [![r9budget_ep7.gif](r9_budget/r9budget_ep7.gif)](r9_budget/r9budget_ep7.png)<br>ep7：用时 1195.2 s ｜ 航程 23.19 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep7.png) |
| [![r9budget_ep8.gif](r9_budget/r9budget_ep8.gif)](r9_budget/r9budget_ep8.png)<br>ep8：用时 1032.5 s ｜ 航程 20.03 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep8.png) | [![r9budget_ep9.gif](r9_budget/r9budget_ep9.gif)](r9_budget/r9budget_ep9.png)<br>ep9：用时 1331.8 s ｜ 航程 25.84 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_budget/r9budget_ep9.png) |

本地全量 30 局原图位置：`outputs/r9_budget_ft5M_终评30区/rl_ep0..29.gif`（及同名 `.png`）。

### r9_kappa（κ=3.0 高时间罚对照 5M 微调，最近的一次）

子文件夹 [结果一览/r9_kappa/](r9_kappa/)：10 个轻量 GIF + 10 张对应原分辨率 PNG（`r9kappa_ep0..9.png`）+ 1 张本次三方对比图 [r9kappa_5000s规则_三方对比.png](r9_kappa/r9kappa_5000s规则_三方对比.png)。

| 预览 A（GIF 动图，点击看对应 PNG） | 预览 B（GIF 动图，点击看对应 PNG） |
| --- | --- |
| [![r9kappa_ep0.gif](r9_kappa/r9kappa_ep0.gif)](r9_kappa/r9kappa_ep0.png)<br>ep0：用时 1358.6 s ｜ 航程 26.36 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep0.png) | [![r9kappa_ep1.gif](r9_kappa/r9kappa_ep1.gif)](r9_kappa/r9kappa_ep1.png)<br>ep1：用时 1396.4 s ｜ 航程 27.09 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep1.png) |
| [![r9kappa_ep2.gif](r9_kappa/r9kappa_ep2.gif)](r9_kappa/r9kappa_ep2.png)<br>ep2：用时 1816.4 s ｜ 航程 35.24 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep2.png) | [![r9kappa_ep3.gif](r9_kappa/r9kappa_ep3.gif)](r9_kappa/r9kappa_ep3.png)<br>ep3：用时 1273.9 s ｜ 航程 24.71 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep3.png) |
| [![r9kappa_ep4.gif](r9_kappa/r9kappa_ep4.gif)](r9_kappa/r9kappa_ep4.png)<br>ep4：用时 1293.3 s ｜ 航程 25.09 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep4.png) | [![r9kappa_ep5.gif](r9_kappa/r9kappa_ep5.gif)](r9_kappa/r9kappa_ep5.png)<br>ep5：用时 1330.7 s ｜ 航程 25.82 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep5.png) |
| [![r9kappa_ep6.gif](r9_kappa/r9kappa_ep6.gif)](r9_kappa/r9kappa_ep6.png)<br>ep6：用时 1494.8 s ｜ 航程 29.00 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep6.png) | [![r9kappa_ep7.gif](r9_kappa/r9kappa_ep7.gif)](r9_kappa/r9kappa_ep7.png)<br>ep7：用时 897.1 s ｜ 航程 17.40 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep7.png) |
| [![r9kappa_ep8.gif](r9_kappa/r9kappa_ep8.gif)](r9_kappa/r9kappa_ep8.png)<br>ep8：用时 1290.1 s ｜ 航程 25.03 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep8.png) | [![r9kappa_ep9.gif](r9_kappa/r9kappa_ep9.gif)](r9_kappa/r9kappa_ep9.png)<br>ep9：用时 1341.8 s ｜ 航程 26.03 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r9_kappa/r9kappa_ep9.png) |

本地全量 30 局原图位置：`outputs/r9_kappa_ft5M_终评30区/rl_ep0..29.gif`（及同名 `.png`）。

### r8-B（当前 RL 冠军基线，真实残局快照 30M）

子文件夹 [结果一览/r8-B/](r8-B/)：10 个轻量 GIF（`r8b_ep0..9.gif`）+ 10 张对应原分辨率 PNG（`r8b_ep0..9.png`）。

| 预览 A（GIF 动图，点击看对应 PNG） | 预览 B（GIF 动图，点击看对应 PNG） |
| --- | --- |
| [![r8b_ep0.gif](r8-B/r8b_ep0.gif)](r8-B/r8b_ep0.png)<br>ep0：用时 1692.5 s ｜ 航程 32.83 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep0.png) | [![r8b_ep1.gif](r8-B/r8b_ep1.gif)](r8-B/r8b_ep1.png)<br>ep1：用时 1631.6 s ｜ 航程 31.65 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep1.png) |
| [![r8b_ep2.gif](r8-B/r8b_ep2.gif)](r8-B/r8b_ep2.png)<br>ep2：用时 2454.0 s ｜ 航程 47.61 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep2.png) | [![r8b_ep3.gif](r8-B/r8b_ep3.gif)](r8-B/r8b_ep3.png)<br>ep3：用时 1449.6 s ｜ 航程 28.12 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep3.png) |
| [![r8b_ep4.gif](r8-B/r8b_ep4.gif)](r8-B/r8b_ep4.png)<br>ep4：用时 1460.2 s ｜ 航程 28.33 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep4.png) | [![r8b_ep5.gif](r8-B/r8b_ep5.gif)](r8-B/r8b_ep5.png)<br>ep5：用时 1629.1 s ｜ 航程 31.61 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep5.png) |
| [![r8b_ep6.gif](r8-B/r8b_ep6.gif)](r8-B/r8b_ep6.png)<br>ep6：用时 1586.3 s ｜ 航程 30.78 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep6.png) | [![r8b_ep7.gif](r8-B/r8b_ep7.gif)](r8-B/r8b_ep7.png)<br>ep7：用时 1011.5 s ｜ 航程 19.62 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep7.png) |
| [![r8b_ep8.gif](r8-B/r8b_ep8.gif)](r8-B/r8b_ep8.png)<br>ep8：用时 1099.4 s ｜ 航程 21.33 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep8.png) | [![r8b_ep9.gif](r8-B/r8b_ep9.gif)](r8-B/r8b_ep9.png)<br>ep9：用时 1482.7 s ｜ 航程 28.76 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](r8-B/r8b_ep9.png) |

本地全量 30 局原图位置：`outputs/r8b_终评30区/rl_ep0..29.gif`（及同名 `.png`）。

### sweep_gimbal（传统摇摆云台区域扫掠基线 ≡ CPP）

子文件夹 [结果一览/sweep_gimbal/](sweep_gimbal/)：10 个轻量 GIF + 10 张对应原分辨率 PNG（`sweep_gimbal_ep0..9.png`）。

| 预览 A（GIF 动图，点击看对应 PNG） | 预览 B（GIF 动图，点击看对应 PNG） |
| --- | --- |
| [![sweep_gimbal_ep0.gif](sweep_gimbal/sweep_gimbal_ep0.gif)](sweep_gimbal/sweep_gimbal_ep0.png)<br>ep0：用时 1810.9 s ｜ 航程 35.13 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep0.png) | [![sweep_gimbal_ep1.gif](sweep_gimbal/sweep_gimbal_ep1.gif)](sweep_gimbal/sweep_gimbal_ep1.png)<br>ep1：用时 1588.9 s ｜ 航程 30.82 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep1.png) |
| [![sweep_gimbal_ep2.gif](sweep_gimbal/sweep_gimbal_ep2.gif)](sweep_gimbal/sweep_gimbal_ep2.png)<br>ep2：用时 2831.0 s ｜ 航程 54.92 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep2.png) | [![sweep_gimbal_ep3.gif](sweep_gimbal/sweep_gimbal_ep3.gif)](sweep_gimbal/sweep_gimbal_ep3.png)<br>ep3：用时 1258.8 s ｜ 航程 24.42 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep3.png) |
| [![sweep_gimbal_ep4.gif](sweep_gimbal/sweep_gimbal_ep4.gif)](sweep_gimbal/sweep_gimbal_ep4.png)<br>ep4：用时 1114.8 s ｜ 航程 21.63 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep4.png) | [![sweep_gimbal_ep5.gif](sweep_gimbal/sweep_gimbal_ep5.gif)](sweep_gimbal/sweep_gimbal_ep5.png)<br>ep5：用时 1550.4 s ｜ 航程 30.08 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep5.png) |
| [![sweep_gimbal_ep6.gif](sweep_gimbal/sweep_gimbal_ep6.gif)](sweep_gimbal/sweep_gimbal_ep6.png)<br>ep6：用时 6598.3 s ｜ 航程 128.01 km ｜ ❌ 超5000s判负（已到100%） ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep6.png) | [![sweep_gimbal_ep7.gif](sweep_gimbal/sweep_gimbal_ep7.gif)](sweep_gimbal/sweep_gimbal_ep7.png)<br>ep7：用时 928.7 s ｜ 航程 18.02 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep7.png) |
| [![sweep_gimbal_ep8.gif](sweep_gimbal/sweep_gimbal_ep8.gif)](sweep_gimbal/sweep_gimbal_ep8.png)<br>ep8：用时 1016.3 s ｜ 航程 19.72 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep8.png) | [![sweep_gimbal_ep9.gif](sweep_gimbal/sweep_gimbal_ep9.gif)](sweep_gimbal/sweep_gimbal_ep9.png)<br>ep9：用时 1208.4 s ｜ 航程 23.44 km ｜ ✅ 5000s 达标 ｜ [PNG 原图](sweep_gimbal/sweep_gimbal_ep9.png) |

> 注意：本组 `ep6` 就是 `sweep_gimbal` 唯一超 5000 s 判负的一局（`6598.3 s`、航程 `128.01 km`，虽然飞到 100% 覆盖仍按规则判负），特意保留在 `ep0–9` 里方便直接观察传统扫掠的长尾局。

本地全量 30 局原图位置：`outputs/sweep_gimbal_region_30区/sweep_gimbal_ep0..29.gif`（及同名 `.png`）。

### sweep_nadir（传统固定俯视基线，云台锁定垂直向下）

子文件夹 [结果一览/sweep_nadir/](sweep_nadir/)：10 个轻量 GIF + 10 张对应原分辨率 PNG（`sweep_nadir_ep0..9.png`，即归档原图的逐字节副本）。

| 预览 A（GIF 动图，点击看对应 PNG） | 预览 B（GIF 动图，点击看对应 PNG） |
| --- | --- |
| [![sweep_nadir_ep0.gif](sweep_nadir/sweep_nadir_ep0.gif)](sweep_nadir/sweep_nadir_ep0.png)<br>ep0：用时 27710.0 s ｜ 航程 537.57 km ｜ ❌ 超时未覆盖完（cov 0.9956） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep0.png) | [![sweep_nadir_ep1.gif](sweep_nadir/sweep_nadir_ep1.gif)](sweep_nadir/sweep_nadir_ep1.png)<br>ep1：用时 27709.7 s ｜ 航程 537.57 km ｜ ❌ 超时未覆盖完（cov 0.9999） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep1.png) |
| [![sweep_nadir_ep2.gif](sweep_nadir/sweep_nadir_ep2.gif)](sweep_nadir/sweep_nadir_ep2.png)<br>ep2：用时 27709.8 s ｜ 航程 537.57 km ｜ ❌ 超时未覆盖完（cov 0.9951） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep2.png) | [![sweep_nadir_ep3.gif](sweep_nadir/sweep_nadir_ep3.gif)](sweep_nadir/sweep_nadir_ep3.png)<br>ep3：用时 27711.7 s ｜ 航程 537.61 km ｜ ❌ 超时未覆盖完（cov 0.9979） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep3.png) |
| [![sweep_nadir_ep4.gif](sweep_nadir/sweep_nadir_ep4.gif)](sweep_nadir/sweep_nadir_ep4.png)<br>ep4：用时 27710.2 s ｜ 航程 537.58 km ｜ ❌ 超时未覆盖完（cov 0.9996） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep4.png) | [![sweep_nadir_ep5.gif](sweep_nadir/sweep_nadir_ep5.gif)](sweep_nadir/sweep_nadir_ep5.png)<br>ep5：用时 27708.4 s ｜ 航程 537.54 km ｜ ❌ 超时未覆盖完（cov 0.9993） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep5.png) |
| [![sweep_nadir_ep6.gif](sweep_nadir/sweep_nadir_ep6.gif)](sweep_nadir/sweep_nadir_ep6.png)<br>ep6：用时 27708.8 s ｜ 航程 537.55 km ｜ ❌ 超时未覆盖完（cov 0.9785） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep6.png) | [![sweep_nadir_ep7.gif](sweep_nadir/sweep_nadir_ep7.gif)](sweep_nadir/sweep_nadir_ep7.png)<br>ep7：用时 11733.2 s ｜ 航程 227.63 km ｜ ❌ 超5000s判负（已到100%） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep7.png) |
| [![sweep_nadir_ep8.gif](sweep_nadir/sweep_nadir_ep8.gif)](sweep_nadir/sweep_nadir_ep8.png)<br>ep8：用时 22982.1 s ｜ 航程 445.85 km ｜ ❌ 超5000s判负（已到100%） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep8.png) | [![sweep_nadir_ep9.gif](sweep_nadir/sweep_nadir_ep9.gif)](sweep_nadir/sweep_nadir_ep9.png)<br>ep9：用时 17303.7 s ｜ 航程 335.69 km ｜ ❌ 超5000s判负（已到100%） ｜ [PNG 原图](sweep_nadir/sweep_nadir_ep9.png) |

> 本组前 10 局全部超过 5000 s 判负：其中 `ep7`、`ep8`、`ep9` 3 局虽覆盖到 100% 但用时在 1.17 万~2.30 万秒之间，其余 7 局拖到仿真超时上限（约 27709 s）覆盖率仍停在 `0.9785~0.9999` 之间，直观展示固定垂直俯视收官困难的真实形态。

本地全质量 GIF/PNG 位置：`outputs_archive/sweep_nadir_gif_src/sweep_nadir_ep0..9.{gif,png}`（已渲染 `ep0–ep9` 共 **10 张 GIF + 10 张 PNG**，与上方轻量副本同源；`ep10..29` 未渲染全质量 GIF），30 区评估 `metrics.csv` 在 `outputs/sweep_nadir_region_30区/metrics.csv`。
