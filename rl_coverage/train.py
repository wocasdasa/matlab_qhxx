#!/usr/bin/env python
"""训练入口（Ubuntu）。

示例：
    python train.py --timesteps 5000000 --n-envs 8 --out-dir outputs/gsd10_coarse
    python train.py --gimbal-grid fine --vec-env subproc --out-dir outputs/gsd10_fine
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys

import numpy as np
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Sequence

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.utils import FloatSchedule

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_rl import CoverageEnv, EnvConfig  # noqa: E402
from coverage_rl.curriculum import CurriculumCallback  # noqa: E402
from coverage_rl.features import CoverageExtractor  # noqa: E402
from coverage_rl.training_diagnostics import PolicyDiagnosticsCallback  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=str, default="outputs/main")
    p.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    p.add_argument("--start-stage", type=int, default=0)
    p.add_argument("--gimbal-grid", choices=("coarse", "fine"), default="coarse")
    p.add_argument("--fine-pitch-step", type=float, default=5.0, help="fine 网格俯仰步长（度），默认 5=实验确定值")
    p.add_argument("--fine-yaw-step", type=float, default=15.0, help="fine 网格方位步长（度），默认 15=实验确定值")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--no-reward-norm", action="store_true",
                   help="关闭奖励缩放（消融对照用）。默认开启：训练时奖励除以回报的滑动标准差，观测不变")
    p.add_argument("--cnn-width", type=int, default=24, help="局部图/全局图卷积第一层通道数（旧结构为 16）")
    p.add_argument("--features-dim", type=int, default=384, help="编码器输出特征维度（旧结构为 256）")
    p.add_argument("--hidden-width", type=int, default=256, help="策略头与价值头的隐藏层宽度（旧结构为 128）")
    p.add_argument("--bc-init", type=str, default=None,
                   help="bc_model.zip 路径：BC 蒸馏权重初始化（新流程，非 --resume 续训）")
    p.add_argument("--legacy-reward", action="store_true",
                   help="使用旧五项奖励（默认 r6 极简 PBRS 奖励）")
    p.add_argument("--vec-env", choices=("dummy", "subproc"), default="dummy")
    p.add_argument("--no-gimbal", action="store_true", help="基线：云台锁定向下，步长取重叠上限")
    p.add_argument("--fixed-step", type=float, default=None, help="基线：固定步长时间 (s)")
    p.add_argument("--resume", type=str, default=None, help="从该模型继续训练")
    p.add_argument("--learning-rate", type=float, default=None,
                   help="初始学习率；--resume 时不给则沿用 checkpoint 学习率，给则覆盖 lr_schedule")
    p.add_argument("--minimal-reward-kappa", type=float, default=None,
                   help="极简 PBRS 奖励的时间/航程代价系数 κ（默认 None=沿用 EnvConfig 的 0.5）")
    p.add_argument("--path-budget-m", type=float, default=0.0,
                   help="r9 训练侧完整回合最大允许飞行航程(米)，>=预算判负；0=关闭（评估一律关闭）")
    p.add_argument("--path-budget-penalty", type=float, default=1.0,
                   help="r9 触发航程硬预算判负时额外扣的终端惩罚（默认 1.0）")
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-coef-end", type=float, default=0.001,
                   help="熵系数线性退火终点（从 --ent-coef 随训练进度线性降到该值）")
    p.add_argument("--w-cov", type=float, default=100.0,
                   help="覆盖进度奖励：全部 required 格覆盖完累计 +w_cov")
    p.add_argument("--w-time", type=float, default=40.0,
                   help="时间代价：每飞满一个基准扫描时间 T_ref 扣 w_time 分")
    p.add_argument("--bonus-success", type=float, default=50.0,
                   help="终点奖总额：逐步发放部分 + 完成奖，均按剩余时间线性折减")
    p.add_argument("--bonus-completion", type=float, default=15.0,
                   help="终点奖中覆盖达标那一步一次性发放的部分（其余逐步发放）")
    p.add_argument("--penalty-oob", type=float, default=-20.0,
                   help="出界罚")
    p.add_argument("--enforce-settle", action="store_true",
                   help="屏蔽未等相机稳定（转动+恢复）的拍照动作")
    p.add_argument("--obs-feedback", action="store_true",
                   help="观测追加 last_new/last_rejected 两维标量")
    p.add_argument("--obs-residual", action="store_true",
                   help="r7-A：全局图加残格可见化通道，标量追加最近 K 个残格代表（观测维度相应增加）")
    p.add_argument("--residual-reps", type=int, default=8,
                   help="r7-A：标量里最近残格代表个数 K（间隔≥3格的抽样代表，非连通簇；默认 8）")
    p.add_argument("--obs-cluster", action="store_true",
                   help="簇感知残格观测：配合 --obs-residual，把 3K 散点代表换成最近 K 个 8-连通残簇代表"
                        "（质心机体坐标 + log1p簇大小）；obs_dim 不变，建议仅从头训练使用")
    p.add_argument("--endgame-alpha", type=float, default=0.0,
                   help="r7-B：凹势函数系数 α（默认 0=线性旧行为；建议 0.3~0.5）")
    p.add_argument("--endgame-reset-prob", type=float, default=0.0,
                   help="r7-C：训练回合以该概率重置为残局初态（仅最终阶段生效，默认 0=关）")
    p.add_argument("--endgame-snapshot-dir", type=str, default="",
                   help="r8-B：真实轨迹残局 .npz 目录；仅训练 reset 使用")
    p.add_argument("--endgame-snapshot-fraction", type=float, default=0.0,
                   help="r8-B：残局回合中真实快照占比 [0,1]，其余保留 r7 随机残局")
    p.add_argument("--endgame-snapshot-time-limit", type=float, default=2500.0,
                   help="r8-B：真实快照回合独立时限（秒），默认 2500，高于 r7 实测最大尾部 1714.6s")
    p.add_argument("--terrain", choices=("dem", "synthetic", "flat"), default="dem",
                   help="地形模式：dem=读 data 下的 DEM；synthetic=合成地形；flat=平地")
    p.add_argument("--dem-path", type=str, default=None, help="显式指定 DEM tif 路径")
    p.add_argument("--terrain-relief", type=float, default=800.0,
                   help="自动挑 DEM 窗口时期望的起伏（米）；越大坡越陡")
    p.add_argument("--alt-mode", choices=("asl", "agl"), default="asl",
                   help="asl=等气压高度（起伏直接改变离地高度）；agl=地形跟随（离地高度恒定）")
    p.add_argument("--no-obs-terrain", action="store_true",
                   help="不在局部图里加入地形相对高度通道（回到 2 通道）")
    return p.parse_args(argv)


def build_env_config(args: argparse.Namespace) -> EnvConfig:
    """把 CLI 参数映射为 EnvConfig（纯函数，便于单测与复现）。"""
    cfg = EnvConfig(gimbal_grid=args.gimbal_grid)
    cfg.fine_pitch_step_deg = float(args.fine_pitch_step)
    cfg.fine_yaw_step_deg = float(args.fine_yaw_step)
    if args.no_gimbal:
        cfg.lock_gimbal = True
    if args.fixed_step is not None:
        cfg.fixed_step_time = float(args.fixed_step)
    cfg.w_time = float(args.w_time)
    cfg.w_cov = float(args.w_cov)
    cfg.bonus_success = float(args.bonus_success)
    cfg.bonus_completion = min(float(args.bonus_completion), cfg.bonus_success)
    cfg.penalty_oob = float(args.penalty_oob)
    cfg.enforce_settle = bool(args.enforce_settle)
    cfg.obs_feedback = bool(args.obs_feedback)
    cfg.obs_residual = bool(args.obs_residual)
    cfg.residual_reps = int(args.residual_reps)
    cfg.obs_cluster = bool(args.obs_cluster)
    cfg.endgame_potential_alpha = float(args.endgame_alpha)
    cfg.endgame_reset_prob = float(args.endgame_reset_prob)
    cfg.endgame_snapshot_dir = (
        str(Path(args.endgame_snapshot_dir).expanduser().resolve())
        if args.endgame_snapshot_dir else ""
    )
    cfg.endgame_snapshot_fraction = float(args.endgame_snapshot_fraction)
    cfg.endgame_snapshot_time_limit_s = float(args.endgame_snapshot_time_limit)
    cfg.path_budget_m = float(args.path_budget_m)
    cfg.path_budget_terminal_penalty = float(args.path_budget_penalty)
    if args.minimal_reward_kappa is not None:
        cfg.minimal_reward_kappa = float(args.minimal_reward_kappa)
    cfg.terrain.mode = args.terrain
    cfg.terrain.target_relief_m = float(args.terrain_relief)
    cfg.alt_mode = args.alt_mode
    if args.dem_path:
        cfg.terrain.dem_path = args.dem_path
    cfg.obs_terrain = not args.no_obs_terrain
    return cfg


def apply_resume_learning_rate(model, learning_rate: float | None) -> None:
    """--resume 后按参数覆盖学习率（同步改 lr_schedule 与 optimizer，不调会访问未初始化 _logger 的接口）。"""
    if learning_rate is None:
        return
    lr = float(learning_rate)
    model.learning_rate = lr
    model.lr_schedule = FloatSchedule(lr)
    for group in model.policy.optimizer.param_groups:
        group["lr"] = lr


def make_env(seed: int, rank: int, cfg: EnvConfig, stage: int) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        return Monitor(CoverageEnv(cfg, stage=stage, seed=seed + rank))

    return _init


def wrap_for_training(vec_env, gamma: float = 0.99):
    """训练时缩放奖励：除以折扣回报的滑动标准差（裁剪到 ±10），观测原样保留。

    只用于 `--legacy-reward` 旧四项奖励（覆盖满分 100 + 终点奖 50，量级在 100 上下，
    不缩放时价值损失的量级在 1e3~1e4，与 3e-4 的学习率搭配容易震荡）。默认的极简
    PBRS 奖励量纲已归一（∈[−1, 2+α]），不调用本函数。观测本身已经裁剪到 [-1, 1]，
    所以不做观测归一化。缩放只存在于训练；评估与基准对照仍用环境原始奖励。
    """
    return VecNormalize(
        vec_env, training=True, norm_obs=False, norm_reward=True,
        clip_reward=10.0, gamma=gamma,
    )


class VecNormalizeSaveCallback(BaseCallback):
    """与 CheckpointCallback 同频保存奖励缩放的统计量，断点续训时才能接上同一套缩放。"""

    def __init__(self, save_path: Path, save_freq: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.save_path = save_path
        self.save_freq = max(int(save_freq), 1)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0 and isinstance(self.training_env, VecNormalize):
            self.training_env.save(str(self.save_path / "vec_normalize.pkl"))
        return True


class EntropyAnnealCallback(BaseCallback):
    """熵系数线性退火：SB3 的 ent_coef 不支持 callable，改为每个 rollout 前直接改模型属性。"""

    def __init__(self, start: float, end: float, total_timesteps: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.start = start
        self.end = end
        self.total = total_timesteps

    def _on_step(self) -> bool:
        progress = 1.0 - min(self.model.num_timesteps / max(self.total, 1), 1.0)
        self.model.ent_coef = self.end + (self.start - self.end) * progress
        return True


def apply_bc_init(model, bc_zip_path: str) -> None:
    """r5 BC 蒸馏第 3 步：把 bc_model.zip 的策略权重搬进全新 MaskablePPO。

    set_parameters 会连 BC 的 Adam 状态与学习率一并搬来——这里清空优化器
    状态并重置 lr 为 PPO 的 1e-4，保证"权重来自 BC、优化器全新"的初始化语义
    （区别于 --resume 续训；VecNormalize 统计由 env 侧全新累计）。
    """
    model.set_parameters(bc_zip_path, exact_match=True, device=model.device)
    from collections import defaultdict

    model.policy.optimizer.state = defaultdict(dict)
    for group in model.policy.optimizer.param_groups:
        group["lr"] = float(model.lr_schedule(1))


class DiagnosticsCallback(BaseCallback):
    """逐 rollout 窗口记录回合终止诊断：成功局均飞行时间/出界率/超时率。

    数据来自窗口内每个回合结束的 env info（termination_reason/time/is_success），
    通过 logger.record 进 SB3 迭代表，供日志解析画图。
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._times: list[float] = []
        self._oob = 0
        self._timeout = 0
        self._budget = 0
        self._path_lengths: list[float] = []
        self._episodes = 0

    def _on_step(self) -> bool:
        dones = self.locals.get("dones", ())
        infos = self.locals.get("infos", ())
        for done, info in zip(dones, infos):
            if not done:
                continue
            # SB3 2.9.2 Monitor 把 env._info() 平铺在 done info 顶层（无 terminal_info 键），
            # 这里保留 terminal_info 读取仅作防御性兜底
            env_info = info.get("terminal_info", info)
            if env_info.get("endgame_reset", False) or info.get("endgame_reset", False):
                continue  # 残局课程回合不混入完整回合诊断
            self._episodes += 1
            reason = env_info.get("termination_reason", info.get("termination_reason", ""))
            is_success = env_info.get("is_success", info.get("is_success", False))
            t_end = env_info.get("time", info.get("time"))
            plen = env_info.get("path_length_m", info.get("path_length_m"))
            if reason == "out_of_bounds":
                self._oob += 1
            elif reason == "timeout":
                self._timeout += 1
            elif reason == "path_budget":
                self._budget += 1
            if plen is not None:
                self._path_lengths.append(float(plen) / 1000.0)
            if is_success and t_end is not None:
                self._times.append(float(t_end))
        return True

    def _on_rollout_end(self) -> None:
        if self._episodes:
            self.logger.record("diag/success_time_mean",
                               float(np.mean(self._times)) if self._times else 0.0)
            self.logger.record("diag/oob_rate", self._oob / self._episodes)
            self.logger.record("diag/timeout_rate", self._timeout / self._episodes)
            self.logger.record("diag/path_budget_rate", self._budget / self._episodes)
            self.logger.record(
                "diag/path_length_km_mean",
                float(np.mean(self._path_lengths)) if self._path_lengths else 0.0,
            )
        self._times.clear()
        self._path_lengths.clear()
        self._oob = self._timeout = self._budget = self._episodes = 0


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_env_config(args)

    vec_cls = SubprocVecEnv if args.vec_env == "subproc" else DummyVecEnv
    env = vec_cls([
        make_env(args.seed, rank, cfg, args.start_stage)
        for rank in range(args.n_envs)
    ])
    # 极简奖励量纲已归一（∈[−1,2]），再套 VecNormalize 会抹掉 κ 的语义——强制关闭
    if args.legacy_reward:
        cfg.minimal_reward = False
        reward_norm = not args.no_reward_norm
    else:
        reward_norm = False
    if reward_norm:
        env = wrap_for_training(env, gamma=0.99)
    n_local_ch = 3 if cfg.obs_terrain else 2
    n_global_ch = 3 if cfg.obs_residual else 2
    policy_kwargs = dict(
        features_extractor_class=CoverageExtractor,
        features_extractor_kwargs=dict(
            local_shape=(n_local_ch, cfg.n_local, cfg.n_local),
            global_shape=(n_global_ch, cfg.n_global, cfg.n_global),
            features_dim=args.features_dim,
            cnn_width=args.cnn_width,
        ),
        net_arch=dict(pi=[args.hidden_width], vf=[args.hidden_width]),
    )
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(
        f"[train] device={device} envs={args.n_envs} timesteps={args.timesteps} "
        f"grid={cfg.gimbal_grid} actions={cfg.n_dist * cfg.n_lat * cfg.n_pitch * cfg.n_yaw} "
        f"batch_size={args.batch_size} vec_env={args.vec_env} "
        f"lock_gimbal={cfg.lock_gimbal} fixed_step_time={cfg.fixed_step_time} "
        f"ent_coef={args.ent_coef}->{args.ent_coef_end} "
        f"reward_norm={reward_norm} backbone=cnn{args.cnn_width}/feat{args.features_dim}/hidden{args.hidden_width} "
        f"min_step={cfg.min_step_m}m recovery={cfg.camera_recovery_s}s "
        f"terrain={cfg.terrain.mode}(obs_ch={n_local_ch}) relief_target={cfg.terrain.target_relief_m}m "
        f"alt_mode={cfg.alt_mode} slope_gsd={cfg.slope_gsd} "
        f"cov_target={cfg.cov_target_start}->{cfg.coverage_target} "
        f"w_cov={cfg.w_cov} w_time={cfg.w_time}/T_ref bonus={cfg.bonus_success}"
        f"(含完成奖 {cfg.bonus_completion}) "
        f"oob={cfg.penalty_oob} settle={cfg.enforce_settle} "
        f"obs_fb={cfg.obs_feedback} obs_res={cfg.obs_residual}(K={cfg.residual_reps},cl={cfg.obs_cluster}) "
        f"endgame_alpha={cfg.endgame_potential_alpha} "
        f"endgame_reset_prob={cfg.endgame_reset_prob} "
        f"endgame_snapshots={cfg.endgame_snapshot_dir!r} "
        f"snapshot_fraction={cfg.endgame_snapshot_fraction} "
        f"snapshot_time_limit={cfg.endgame_snapshot_time_limit_s}s",
        flush=True,
    )

    tb_log = str(out_dir) if importlib.util.find_spec("tensorboard") is not None else None
    if args.resume:
        stats_path = Path(args.resume).parent / "vec_normalize.pkl"
        if reward_norm and stats_path.exists():
            env = VecNormalize.load(str(stats_path), env)  # 接上训练中断时的缩放统计量
        elif reward_norm:
            print(f"[train] 警告：{stats_path} 不存在，奖励缩放统计量从头累计", flush=True)
        model = MaskablePPO.load(args.resume, env=env, device=device, seed=args.seed)
        model.batch_size = args.batch_size
        apply_resume_learning_rate(model, args.learning_rate)
    else:
        init_lr = (
            float(args.learning_rate) if args.learning_rate is not None
            else (1e-4 if args.bc_init else 3e-4)
        )
        model = MaskablePPO(
            "MlpPolicy", env,
            learning_rate=init_lr,
            n_steps=1024,
            batch_size=args.batch_size, n_epochs=10, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, ent_coef=args.ent_coef, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs=policy_kwargs, tensorboard_log=tb_log,
            seed=args.seed, device=device, verbose=1,
        )
        if args.bc_init:
            apply_bc_init(model, args.bc_init)
            print(f"[train] BC 初始化权重来自 {args.bc_init}（新流程，lr=1e-4）",
                  flush=True)

    if args.resume and args.ent_coef != args.ent_coef_end:
        print(
            f"[train] 注意：--resume 时 learn() 默认将 num_timesteps 归零，熵退火会从 "
            f"{args.ent_coef} 重新退火到 {args.ent_coef_end}（恒定熵系数请令两者相等）",
            flush=True,
        )
    initial_lr = float(model.lr_schedule(1.0))
    print(
        f"[train] overrides path_budget_m={cfg.path_budget_m}m "
        f"budget_penalty={cfg.path_budget_terminal_penalty} "
        f"kappa={cfg.minimal_reward_kappa} lr={initial_lr} "
        f"ent_coef={args.ent_coef}->{args.ent_coef_end}",
        flush=True,
    )

    save_freq = max(400_000 // args.n_envs, 1)
    callbacks = [
        CurriculumCallback(eval_every=20, window=50, promote_threshold=0.8, verbose=1),
        EntropyAnnealCallback(args.ent_coef, args.ent_coef_end, args.timesteps),
        CheckpointCallback(save_freq=save_freq, save_path=str(out_dir / "ckpt"), name_prefix="rl"),
        VecNormalizeSaveCallback(out_dir / "ckpt", save_freq),
        PolicyDiagnosticsCallback(batch_size=min(args.batch_size, 256)),
        DiagnosticsCallback(),
    ]
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)

    model.save(out_dir / "model_final")
    if isinstance(env, VecNormalize):
        env.save(str(out_dir / "vec_normalize.pkl"))
    config = dict(vars(cfg))
    config["terrain"] = asdict(cfg.terrain)  # 嵌套 dataclass 需要显式转成 dict 才能 json 序列化
    config.update(
        actual_timesteps=int(model.num_timesteps),
        n_envs=args.n_envs,
        batch_size=args.batch_size,
        vec_env=args.vec_env,
        final_stage=int(env.get_attr("stage")[0]),
        reward_norm=reward_norm,
        cnn_width=args.cnn_width,
        features_dim=args.features_dim,
        hidden_width=args.hidden_width,
        learning_rate=float(initial_lr),
        ent_coef=float(args.ent_coef),
        ent_coef_end=float(args.ent_coef_end),
    )
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    env.close()
    print(f"[train] saved {out_dir / 'model_final.zip'}", flush=True)


if __name__ == "__main__":
    main()
