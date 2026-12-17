"""课程学习：按阶段成功率推进区域尺寸与形状复杂度。"""

from __future__ import annotations

from collections import deque
from typing import Deque

from stable_baselines3.common.callbacks import BaseCallback


class CurriculumCallback(BaseCallback):
    """每 eval_every 个回合检查最近 window 个回合的成功率，达到阈值就进入下一阶段。"""

    def __init__(
        self, eval_every: int = 20, window: int = 50,
        promote_threshold: float = 0.8, verbose: int = 1,
    ) -> None:
        super().__init__()
        self.eval_every = eval_every
        self.window = window
        self.promote_threshold = promote_threshold
        self.verbose = verbose
        self.rewards: Deque[float] = deque(maxlen=window)
        self.successes: Deque[bool] = deque(maxlen=window)
        self.episode_count = 0
        self.last_stage = 0

    def _current_stage(self) -> int:
        stages = [int(stage) for stage in self.training_env.get_attr("stage")]
        if len(set(stages)) != 1:
            raise RuntimeError(f"并行环境课程阶段不一致：{stages}")
        return stages[0]

    def _on_step(self) -> bool:
        stage = self._current_stage()
        for info in self.locals.get("infos", []):
            if "episode" not in info:
                continue
            env_info = info.get("terminal_info", info)
            # 残局课程回合（预覆盖初态）不代表该阶段完整任务的成功率，不进课程窗口
            if env_info.get("endgame_reset", False) or info.get("endgame_reset", False):
                continue
            # set_stage 只影响下一次 reset；旧区域回合不得进入新阶段窗口。
            if int(env_info.get("stage", -1)) != stage:
                continue
            self.episode_count += 1
            self.rewards.append(info["episode"]["r"])
            self.successes.append(bool(env_info.get("is_success", False)))
            if self.episode_count % self.eval_every == 0:
                self._maybe_promote()
                if self._current_stage() != stage:
                    # 同一 VecEnv step 中剩余 infos 也属于刚结束的旧阶段。
                    break
        return True

    def _maybe_promote(self) -> None:
        stage = self._current_stage()
        n_stages = int(self.training_env.get_attr("n_stages")[0])
        if stage >= n_stages - 1 or len(self.successes) < self.window:
            return
        rate = sum(self.successes) / len(self.successes)
        mean_r = sum(self.rewards) / len(self.rewards)
        if rate >= self.promote_threshold:
            self.training_env.env_method("set_stage", stage + 1)
            self.successes.clear()
            self.rewards.clear()
            if self.verbose:
                print(
                    f"[curriculum] episodes={self.episode_count} success={rate:.2f} "
                    f"mean_reward={mean_r:.1f} -> stage {stage + 1} "
                    f"(all {self.training_env.num_envs} envs)",
                    flush=True,
                )
        elif self.verbose:
            print(
                f"[curriculum] episodes={self.episode_count} success={rate:.2f} "
                f"mean_reward={mean_r:.1f} (stage {stage})",
                flush=True,
            )

    def _on_training_end(self) -> None:
        self.last_stage = self._current_stage()
