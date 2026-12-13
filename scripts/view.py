"""Watch an episode in the interactive MuJoCo viewer (needs a display).

python scripts/view.py                       # classical baseline, default part
python scripts/view.py --burr 0.001           # with a 1 mm burr
python scripts/view.py --policy runs/sac_residual/final_model.zip --random --seed 4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iiwa_polish.env import PolishingEnv  # noqa: E402
from iiwa_polish.task import ParamRanges, TaskParams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=Path, default=None)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--burr", type=float, default=0.0)
    ap.add_argument("--slowmo", type=float, default=1.0, help="2 = half speed")
    args = ap.parse_args()

    fixed = None if args.random else TaskParams(burr_height=args.burr)
    env = PolishingEnv(fixed_params=fixed, ranges=ParamRanges())
    policy = None
    if args.policy:
        from stable_baselines3 import SAC
        policy = SAC.load(args.policy, device="cpu")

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
