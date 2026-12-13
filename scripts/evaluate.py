"""Compare the classical baseline with a trained residual policy.

Both controllers see exactly the same randomized conditions and sensor noise
(same seeds). Test seeds start at 100000, so they are never used in training.

Examples
--------
python scripts/evaluate.py --episodes 50                                   # baseline only
python scripts/evaluate.py --episodes 100 --policy runs/sac_residual/final_model.zip
python scripts/evaluate.py --episodes 100 --policy ... --shift             # out-of-distribution test
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iiwa_polish.env import PolishingEnv  # noqa: E402
from iiwa_polish.metrics import episode_metrics, format_table, summarize  # noqa: E402
from iiwa_polish.task import ParamRanges  # noqa: E402

TEST_SEED_OFFSET = 100_000

# Conditions outside the training ranges (sim-to-sim robustness check)
SHIFTED = ParamRanges(offset_y=(-0.008, 0.008), offset_z=(-0.008, 0.008),
                      log10_contact_timeconst=(np.log10(0.003), np.log10(0.006)),
                      friction=(0.6, 1.0), burr_probability=1.0, burr_height=(0.001, 0.002),
                      force_noise=(0.3, 0.6))


def run_episode(env: PolishingEnv, seed: int, policy=None) -> dict:
    obs, _ = env.reset(seed=seed)
    while True:
        a = np.zeros(env.action_space.shape) if policy is None else policy.predict(obs, deterministic=True)[0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            return info["metrics"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--policy", type=Path, default=None)
    ap.add_argument("--shift", action="store_true", help="use out-of-distribution conditions")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    ranges = SHIFTED if args.shift else ParamRanges()
    env = PolishingEnv(ranges=ranges, log=True)
    controllers = {"baseline": None}
    if args.policy is not None:
        from stable_baselines3 import SAC
        controllers["residual_sac"] = SAC.load(args.policy, device="cpu")

    rows = {name: [] for name in controllers}
    for i in range(args.episodes):
        seed = TEST_SEED_OFFSET + i
        for name, pol in controllers.items():
            m = run_episode(env, seed, pol)
            m.update(seed=seed, **{f"p_{k}": v for k, v in asdict(env.task.params).items()})
            rows[name].append(m)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{args.episodes} episodes")

    tag = "shifted" if args.shift else "nominal"
    args.out.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        with open(args.out / f"eval_{tag}_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r[0]))
            w.writeheader()
            w.writerows(r)

    keys = ["force_rmse", "force_mae", "in_band", "impact_peak", "sweep_peak",
            "contact_loss_ms", "approach_time", "cycle_time", "lateral_err_max_mm"]
    summaries = {n: summarize(r, keys) for n, r in rows.items()}
    table = format_table(summaries)
    header = (f"Evaluation ({tag} conditions, {args.episodes} episodes, test seeds "
              f"{TEST_SEED_OFFSET}..{TEST_SEED_OFFSET + args.episodes - 1}); mean ± 95% CI\n\n")
    (args.out / f"eval_{tag}_summary.md").write_text(header + table + "\n")
    print(header + table)
    if "residual_sac" in summaries:
        b, s = summaries["baseline"], summaries["residual_sac"]
        rel = {k: 100 * (s[k][0] - b[k][0]) / b[k][0] for k in keys if b[k][0] != 0}
        print("\nchange vs. baseline [%]:", json.dumps({k: round(v, 1) for k, v in rel.items()}))


if __name__ == "__main__":
    main()
