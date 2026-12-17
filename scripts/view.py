"""Watch an episode in the interactive MuJoCo viewer (needs a display).

python scripts/view.py                       # classical baseline, default part
python scripts/view.py --burr 0.001           # with a 1 mm burr
python scripts/view.py --burr 0.001 --flange  # with the active contact flange
python scripts/view.py --tilt 2 --flange       # part tilted by 2 degrees: watch the tilt alignment
python scripts/view.py --tool ball --flange    # the earlier ball tool
python scripts/view.py --policy runs/sac_residual/final_model.zip --random --seed 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from iiwa_polish.env import PolishingEnv
from iiwa_polish.task import ParamRanges, TaskParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, default=None)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--burr", type=float, default=0.0)
    ap.add_argument("--slowmo", type=float, default=1.0, help="2 = half speed")
    ap.add_argument("--flange", action="store_true", help="use the active contact flange")
    ap.add_argument("--tool", choices=("pad", "ball"), default="pad")
    ap.add_argument("--tilt", type=float, default=0.0, help="part tilt [deg] (pad only)")
    args = ap.parse_args()

    fixed = None if args.random else TaskParams(burr_height=args.burr, tilt=np.radians(args.tilt))
    env = PolishingEnv(fixed_params=fixed, ranges=ParamRanges(), flange=args.flange, tool=args.tool)
    policy = None
    if args.policy:
        from stable_baselines3 import SAC
        policy = SAC.load(args.policy, device="cpu")
        cfg_path = args.policy.parent / "train_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        hz = float(cfg.get("control_hz", 50.0))
        tool = cfg.get("tool", "ball")        # policies from before the pad were trained on the ball
        env = PolishingEnv(fixed_params=fixed, ranges=ParamRanges(), flange=args.flange,
                           control_hz=hz, tool=tool,
                           residual_after_contact=bool(cfg.get("rl_after_contact", False)))

    obs, _ = env.reset(seed=args.seed)
    m, d = env.task.m, env.task.d
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = [0.6, 0.0, 0.25]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.4, 150, -20
        while viewer.is_running():
            t0 = time.time()
            a = np.zeros(env.action_space.shape) if policy is None else policy.predict(obs, deterministic=True)[0]
            obs, _, term, trunc, _ = env.step(a)
            viewer.sync()
            if term or trunc:
                time.sleep(1.0)
                obs, _ = env.reset()
            time.sleep(max(0.0, args.slowmo * env.task.substeps * env.task.dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
