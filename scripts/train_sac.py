"""Train the SAC residual policy (Stable-Baselines3).

Examples
--------
python scripts/train_sac.py --steps 300000 --n-envs 4      # full run (~1-2 h on a laptop CPU)
python scripts/train_sac.py --steps 3000 --n-envs 1         # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from iiwa_polish.env import PolishingEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs/sac_residual"))
    ap.add_argument("--tensorboard", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    vec_cls = SubprocVecEnv if args.n_envs > 1 else None
    env = make_vec_env(lambda: Monitor(PolishingEnv()), n_envs=args.n_envs, seed=args.seed,
                       vec_env_cls=vec_cls)
    model = SAC(
        "MlpPolicy", env,
        learning_rate=3e-4, buffer_size=300_000, batch_size=256, gamma=0.98, tau=0.005,
        learning_starts=min(5_000, args.steps // 2), train_freq=1, gradient_steps=1,
        ent_coef="auto_0.1",          # start with little exploration noise: the residual should stay small
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=str(args.out / "tb") if args.tensorboard else None,
        seed=args.seed, verbose=1,
    )
    t0 = time.time()
    model.learn(total_timesteps=args.steps, log_interval=10,
                callback=CheckpointCallback(save_freq=max(50_000 // args.n_envs, 1),
                                            save_path=str(args.out / "checkpoints")))
    model.save(args.out / "final_model")
    meta = dict(vars(args), out=str(args.out), wall_time_s=round(time.time() - t0, 1))
    (args.out / "train_config.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {args.out / 'final_model.zip'}  ({meta['wall_time_s']} s)")


if __name__ == "__main__":
    main()
