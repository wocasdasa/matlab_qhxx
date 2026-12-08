"""课程学习：按阶段成功率推进区域尺寸与形状复杂度。"""

from __future__ import annotations

from collections import deque
from typing import Deque

from stable_baselines3.common.callbacks import BaseCallback


class CurriculumCallback(BaseCallback):
    """每 eval_every 个回合检查最近 window 个回合的成功率，达到阈值就进入下一阶段。"""

    def __init__(self, eval_every: int = 20, window: int = 50, promote_threshold: float = 0.8,
                 verbose: int = 1):
        super().__init__()
        self.eval_every = eval_every
        self.window = window
        self.promote_threshold = promote_threshold
        self.verbose = verbose
        self.rewards: Deque[float] = deque(maxlen=window)
        self.successes: Deque[bool] = deque(maxlen=window)
        self.episode_count = 0
        self.last_stage = 0

    def _base_envs(self):
        """全部并行环境的 base env（升级必须广播到每个 env，否则其余环境永远停在旧阶段）。"""
        return [e.unwrapped for e in self.training_env.envs]

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1
                self.rewards.append(info["episode"]["r"])
                env_info = info.get("terminal_info", info)
                self.successes.append(bool(env_info.get("is_success", False)))
                if self.episode_count % self.eval_every == 0:
                    self._maybe_promote()
        return True

    def _maybe_promote(self) -> None:
        envs = self._base_envs()
        env = envs[0]
        if env.stage >= env.n_stages - 1 or len(self.successes) < self.window:
            return
        rate = sum(self.successes) / len(self.successes)
        mean_r = sum(self.rewards) / len(self.rewards)
        if rate >= self.promote_threshold:
            for e in envs:  # 广播：全部并行环境同步进入下一阶段
                e.set_stage(env.stage + 1)
            self.successes.clear()
            self.rewards.clear()
            if self.verbose:
                print(f"[curriculum] episodes={self.episode_count} success={rate:.2f} "
                      f"mean_reward={mean_r:.1f} -> stage {env.stage} (all {len(envs)} envs)")
        elif self.verbose:
            print(f"[curriculum] episodes={self.episode_count} success={rate:.2f} "
                  f"mean_reward={mean_r:.1f} (stage {env.stage})")

    def _on_training_end(self) -> None:
        self.last_stage = self._base_envs()[0].stage
