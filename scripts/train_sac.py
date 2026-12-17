"""Train the SAC residual policy (Stable-Baselines3).

Examples
--------
python scripts/train_sac.py --steps 300000 --n-envs 4      # full run (several hours on a laptop CPU)
python scripts/train_sac.py --steps 300000 --n-envs 4 --control-hz 100 --out runs/sac_100hz
python scripts/train_sac.py --steps 300000 --n-envs 14 --control-hz 100 --flange --out runs/sac_flange
python scripts/train_sac.py --steps 200000 --n-envs 14 --control-hz 100 --flange --rl-after-contact \
    --approach-speed 0.04 --out runs/sac_pad_flange               # foam pad (default tool), hybrid
python scripts/train_sac.py --tool ball ...                       # the earlier ball tool
python scripts/train_sac.py --steps 3000 --n-envs 1         # smoke test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from iiwa_polish.env import PolishingEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs/sac_residual"))
    ap.add_argument("--control-hz", type=float, default=50.0, help="policy rate (50 or 100)")
    ap.add_argument("--flange", action="store_true", help="use the active contact flange")
    ap.add_argument("--tool", choices=("pad", "ball"), default="pad",
                    help="80 mm foam pad (default) or the earlier ball tool")
    ap.add_argument("--rl-after-contact", action="store_true",
                    help="hybrid mode: classical approach, residual only after contact")
    ap.add_argument("--approach-speed", type=float, default=None,
                    help="base approach speed [m/s] (default 0.02; 0.04 for the hybrid flange setup)")
    ap.add_argument("--threads", type=int, default=1,
                    help="PyTorch threads; 1 is fastest for this small network (more threads compete "
                         "with the simulation processes)")
    ap.add_argument("--tensorboard", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    vec_cls = SubprocVecEnv if args.n_envs > 1 else None
    meta = dict(vars(args), out=str(args.out))
    (args.out / "train_config.json").write_text(json.dumps(meta, indent=1))   # evaluate.py reads control_hz
    env = make_vec_env(lambda: Monitor(PolishingEnv(
                           control_hz=args.control_hz, flange=args.flange, tool=args.tool,
                           residual_after_contact=args.rl_after_contact,
                           param_overrides=({"approach_speed": args.approach_speed}
                                            if args.approach_speed else None))),
                       n_envs=args.n_envs, seed=args.seed,
                       vec_env_cls=vec_cls)
    model = SAC(
        "MlpPolicy", env,
        # discount per step chosen so the planning horizon is ~1 s at any policy rate
        learning_rate=3e-4, buffer_size=300_000, batch_size=256,
        gamma=0.98 ** (50.0 / args.control_hz), tau=0.005,
        # one gradient update per collected sample, independent of the number of parallel envs
        learning_starts=min(5_000, args.steps // 2), train_freq=1, gradient_steps=args.n_envs,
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
    meta["wall_time_s"] = round(time.time() - t0, 1)
    (args.out / "train_config.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {args.out / 'final_model.zip'}  ({meta['wall_time_s']} s)")


if __name__ == "__main__":
    main()
