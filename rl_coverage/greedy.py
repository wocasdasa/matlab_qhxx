"""单步贪心基准：不训练，直接枚举当前合法动作的一步奖励取最大。

与脚本基线（往返扫描）不同，这里的选择完全由环境奖励决定：
每一步对所有合法动作试算一次即时奖励 r(s,a)，取最大者执行。
因此它给出的是"奖励函数在贪心口径下的解"，既不受神经网络容量限制，
也不使用任何长期价值估计，可作为 PPO 的对照基准。

代价是短视：贪心只看下一步，可能前期拍得密、后期剩余格分散。
它不是全局最优解，报告时必须与"最优"区分。
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from coverage_rl.env import CoverageEnv


class GreedyPolicy:
    """单步贪心：每步枚举合法动作，取即时奖励最大者。

    - 只在 action_masks() 为真的动作里搜索，与 PPO 的候选集完全一致。
    - 默认剔除会造成出界的动作（avoid_out_of_bounds=True）。原因：出界罚是一次性的
      -20，而回合随即结束，短视贪心会把"冲出边界"当成止损，导致覆盖率很低就终止；
      这不是奖励设计要考察的行为，而是短视的伪解，因此按可行性过滤掉。
    - 平手时取动作编号最小者，保证同种子、同区域下结果可复现。
    - 试算通过 env.probe 完成，试算后环境状态必须与试算前逐位一致。
    """

    def __init__(
        self,
        env: CoverageEnv,
        max_candidates: Optional[int] = None,
        avoid_out_of_bounds: bool = True,
        safety_margin: Optional[float] = None,
    ) -> None:
        self.env = env
        self.max_candidates = max_candidates  # 仅用于调试/限时；None 表示全枚举
        self.avoid_out_of_bounds = bool(avoid_out_of_bounds)
        # 边界缓冲带：固定翼最小转弯半径内不进入，否则贴边后转弯半径不足、全候选出界而死锁
        self.safety_margin = float(env.cfg.R_min if safety_margin is None else safety_margin)
        self.probes = 0
        self.probe_seconds = 0.0
        self.ties = 0
        self.oob_excluded = 0
        self.oob_forced = 0
        self.margin_excluded = 0
        self.margin_forced = 0

    def _candidates(self, limit: Optional[int] = None) -> np.ndarray:
        """合法动作编号；给定 limit 时等间隔抽样（保持全范围覆盖且可复现）。"""
        candidates = np.flatnonzero(self.env.action_masks())
        cap = self.max_candidates if limit is None else limit
        if cap is not None and candidates.size > int(cap):
            stride = int(math.ceil(candidates.size / int(cap)))
            candidates = candidates[::stride]
        return candidates

    def _scan(
        self, limit: Optional[int] = None
    ) -> Tuple[
        List[Tuple[float, int]],
        List[Tuple[float, int, float]],
        List[Tuple[float, int, float]],
    ]:
        """试算一批动作的即时奖励，分成 可用 / 缓冲带 / 出界 三类。"""
        env = self.env
        scored: List[Tuple[float, int]] = []
        excluded: List[Tuple[float, int, float]] = []   # (reward, action, 越界量)
        near_edge: List[Tuple[float, int, float]] = []  # (reward, action, 距边界余量)
        t0 = time.perf_counter()
        for action in self._candidates(limit):
            reward, _, _, _, reason, pos = env.probe(int(action))
            self.probes += 1
            if reason == "out_of_bounds":
                excluded.append((float(reward), int(action), env.bounds_violation(pos)))
                continue
            clearance = env.edge_clearance(pos)
            if clearance < self.safety_margin:
                near_edge.append((float(reward), int(action), clearance))
                continue
            scored.append((float(reward), int(action)))
        self.probe_seconds += time.perf_counter() - t0
        return scored, near_edge, excluded

    def _safety_fallback(
        self,
        scored: List[Tuple[float, int]],
        near_edge: List[Tuple[float, int, float]],
        excluded: List[Tuple[float, int, float]],
    ) -> Optional[int]:
        """安全过滤；需要兜底时返回动作，返回 None 表示照常从 scored 里选。"""
        if self.avoid_out_of_bounds:
            self.oob_excluded += len(excluded)
            self.margin_excluded += len(near_edge)
            if not scored and near_edge:
                # 已进入缓冲带：朝远离边界的方向走，避免在贴边处耗尽转弯半径
                self.margin_forced += 1
                return max(near_edge, key=lambda t: (t[2], t[0]))[1]
            if not scored and excluded:
                # 已经无路可走（全候选越界）：取越界最少的一步
                self.oob_forced += 1
                return min(excluded, key=lambda t: (t[2], -t[0]))[1]
            return None
        scored.extend((reward, action) for reward, action, _ in excluded)
        return None

    def act(self) -> int:
        scored, near_edge, excluded = self._scan()
        forced = self._safety_fallback(scored, near_edge, excluded)
        if forced is not None:
            return forced

        if not scored:
            return 0

        best_reward = max(reward for reward, _ in scored)
        self.ties += sum(1 for reward, _ in scored if abs(reward - best_reward) <= 1e-12) - 1
        best_action = min(action for reward, action in scored if reward >= best_reward - 1e-12)

        # 完全平手且非正收益（例如所有动作都拍不到新格）时，优先直飞中档，避免原地打转
        if best_reward <= 0.0:
            return self._straight_action([a for _, a in scored], best_action)
        return best_action

    def _straight_action(self, candidates: List[int], fallback: int) -> int:
        """平手兜底：距离最大档、横向中档、绕航向角最小的云台档。"""
        env, c = self.env, self.env.cfg
        best = None
        best_cost = math.inf
        for action in candidates:
            d, lat, p, y = env.decode_action(int(action))
            if lat != (c.n_lat - 1) // 2:
                continue
            cost = abs(float(env.yaw_targets[y]) - env.yaw) + abs(float(env.pitch_targets[p]) - env.pitch)
            if cost < best_cost:
                best_cost, best = cost, int(action)
        return fallback if best is None else best


class LookaheadGreedyPolicy(GreedyPolicy):
    """两层前瞻贪心：先按即时奖励取前 K 个候选，再分别试算"走一步之后最好的下一步"。

    与单步贪心的唯一区别是选择准则：
        value(a) = r(s,a) + γ · max_b r(s', b)
    其中 s' 是执行 a 之后的状态。这样能看到"这一步拍完，下一步还剩什么可拍"，
    从而避开把走廊拍空、把飞机带到只剩重复格的位置。

    代价是每步多算 top_k × sub_candidates 次试算；深度只有 2，不是滚动时域优化，
    也不做长期价值估计，因此仍然是"贪心的加强版"，不是最优解。
    """

    def __init__(
        self,
        env: CoverageEnv,
        top_k: int = 8,
        sub_candidates: Optional[int] = 64,
        discount: float = 0.95,
        max_candidates: Optional[int] = None,
        avoid_out_of_bounds: bool = True,
        safety_margin: Optional[float] = None,
    ) -> None:
        super().__init__(
            env, max_candidates=max_candidates,
            avoid_out_of_bounds=avoid_out_of_bounds, safety_margin=safety_margin,
        )
        self.top_k = max(1, int(top_k))
        self.sub_candidates = None if sub_candidates in (None, 0) else int(sub_candidates)
        self.discount = float(discount)
        self.rollouts = 0

    def act(self) -> int:
        env = self.env
        base = env.save_state()

        scored, near_edge, excluded = self._scan()
        forced = self._safety_fallback(scored, near_edge, excluded)
        if forced is not None:
            return forced
        if not scored:
            return 0

        scored.sort(key=lambda item: (-item[0], item[1]))
        top = scored[: self.top_k]
        if len(top) == 1:
            return top[0][1]

        best_action = top[0][1]
        best_value = -math.inf
        for r1, action in top:
            env.load_state(base)
            _, reward, terminated, truncated, _ = env.step(int(action), _with_obs=False)
            self.rollouts += 1
            if terminated or truncated:
                value = float(reward)
            else:
                # 第二步只看即时奖励，出界与贴边的候选已被 _scan 剔除
                future, _, _ = self._scan(self.sub_candidates)
                best_next = max((item[0] for item in future), default=0.0)
                value = float(reward) + self.discount * float(best_next)
            if value > best_value + 1e-12 or (
                abs(value - best_value) <= 1e-12 and int(action) < int(best_action)
            ):
                best_value, best_action = value, int(action)

        env.load_state(base)  # 试算改变了状态，必须还原，否则外层 step 会走双步
        return best_action


def run_greedy_episode(
    env: CoverageEnv,
    max_steps: int = 20000,
    reset_seed: Optional[int] = None,
    max_candidates: Optional[int] = None,
    avoid_out_of_bounds: bool = True,
    safety_margin: Optional[float] = None,
    lookahead: Optional[Dict[str, float]] = None,
    log: bool = False,
) -> Tuple[dict, Dict[str, float]]:
    """运行一次贪心回合，返回 (info, 统计)。

    lookahead 非空时启用两层前瞻，取值：top_k / sub_candidates / discount。

    统计包含奖励分项与搜索开销：
      reward_total / reward_coverage / reward_time / reward_shaping / reward_terminal
      probes / probe_seconds / seconds_per_step / ties / rollouts
      oob_excluded / oob_forced / margin_excluded / margin_forced
    """
    env.reset(seed=reset_seed)
    if lookahead:
        policy = LookaheadGreedyPolicy(
            env, max_candidates=max_candidates, avoid_out_of_bounds=avoid_out_of_bounds,
            safety_margin=safety_margin, **lookahead,
        )
    else:
        policy = GreedyPolicy(
            env, max_candidates=max_candidates, avoid_out_of_bounds=avoid_out_of_bounds,
            safety_margin=safety_margin,
        )
    c = env.cfg
    n_req = max(env.n_required, 1)
    T_ref = max(env.T_ref, 1e-6)
    T_max = max(env.T_max, 1e-9)

    reward_total = 0.0
    reward_coverage = 0.0
    reward_time = 0.0
    reward_shaping = 0.0
    reward_terminal = 0.0
    t_prev = 0.0
    info = env._info()
    start = time.perf_counter()
    episode_seconds = 0.0

    for _ in range(max_steps):
        t_act = time.perf_counter()
        action = policy.act()
        episode_seconds += time.perf_counter() - t_act
        obs, reward, terminated, truncated, info = env.step(action)

        # 奖励分解：与前向公式逐项对应，shaping 为终点奖的势函数项，
        # terminal 为其余项之和（完成奖 + 出界罚，正常进行中为 0）
        cov_part = c.w_cov * int(env.last_new_cells) / n_req
        time_part = -c.w_time * ((env.t - t_prev) / T_ref)
        shaping_part = float(env.last_shaping)
        t_prev = env.t
        reward_total += float(reward)
        reward_coverage += cov_part
        reward_time += time_part
        reward_shaping += shaping_part
        reward_terminal += float(reward) - cov_part - time_part - shaping_part

        if log:
            print(
                f"  step {env.steps:>4} a={action:>5} new={env.last_new_cells:>3} "
                f"r={reward:+.3f} cov={env.cover_count / n_req:.3f} t={env.t:.0f}s",
                flush=True,
            )
        if terminated or truncated:
            break

    stats = dict(
        reward_total=reward_total,
        reward_coverage=reward_coverage,
        reward_time=reward_time,
        reward_shaping=reward_shaping,
        reward_terminal=reward_terminal,
        probes=int(policy.probes),
        probe_seconds=float(episode_seconds),
        seconds_per_step=float(episode_seconds / max(env.steps, 1)),
        ties=int(policy.ties),
        oob_excluded=int(policy.oob_excluded),
        oob_forced=int(policy.oob_forced),
        margin_excluded=int(policy.margin_excluded),
        margin_forced=int(policy.margin_forced),
        rollouts=int(getattr(policy, "rollouts", 0)),
    )
    info["wall_seconds"] = float(time.perf_counter() - start)
    return info, stats


def baseline_stats(env: CoverageEnv, traj: List[Dict], info: dict) -> Dict[str, float]:
    """从脚本基线的轨迹反推同一套奖励分项（用于三方同口径对照）。"""
    c = env.cfg
    n_req = max(env.n_required, 1)
    T_ref = max(env.T_ref, 1e-6)
    T_max = max(env.T_max, 1e-9)

    cov = sum(c.w_cov * int(rec["new_cells"]) / n_req for rec in traj)
    total = sum(float(rec["reward"]) for rec in traj)
    t_prev = 0.0
    tim = 0.0
    shaping = 0.0
    for rec in traj:
        tim += -c.w_time * ((float(rec["t"]) - t_prev) / T_ref)
        shaping += float(rec.get("shaping", 0.0))
        t_prev = float(rec["t"])

    terminal = total - cov - tim - shaping
    return dict(
        reward_total=total,
        reward_coverage=cov,
        reward_time=tim,
        reward_shaping=shaping,
        reward_terminal=terminal,
        probes=0,
        probe_seconds=0.0,
        seconds_per_step=0.0,
        ties=0,
        oob_excluded=0,
    )
