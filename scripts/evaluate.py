"""Compare the classical baseline, hand-tuned two-stage approaches and a trained residual policy.

All controllers see exactly the same randomized conditions and sensor noise
(same seeds). Test seeds start at 100000, so they are never used in training.

Examples
--------
python scripts/evaluate.py --episodes 50                                   # baseline only
python scripts/evaluate.py --episodes 50 --two-stage                       # + two-stage approaches
python scripts/evaluate.py --episodes 100 --two-stage --policy runs/sac_residual/final_model.zip
python scripts/evaluate.py --episodes 100 --two-stage --policy ... --shift # out-of-distribution test
python scripts/evaluate.py --episodes 100 --flange --two-stage --policy runs/sac_flange/final_model.zip
python scripts/evaluate.py --episodes 100 --flange --two-stage --hybrid \
    --policy models/policies/sac_flange_200k/policy.zip              # the policy used in the README
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from iiwa_polish.env import PolishingEnv
from iiwa_polish.metrics import format_paired, format_table, paired_comparison, summarize
from iiwa_polish.task import ParamRanges

TEST_SEED_OFFSET = 100_000

# Hand-tuned comparison controllers: fast approach, slow in the last 8 mm above the nominal
# surface (covers the +/-5 mm pose uncertainty plus a 3 mm margin). Tuned on 20 test parts.
TWO_STAGE = {
    "two_stage_4_1": dict(approach_speed=0.04, approach_slow_zone=0.008, approach_slow_speed=0.010),
    "two_stage_4_0.75": dict(approach_speed=0.04, approach_slow_zone=0.008, approach_slow_speed=0.0075),
}

# With the active contact flange the impact is small, so the comparison controllers simply
# approach faster (4 or 8 cm/s instead of 2 cm/s) to shorten the cycle time.
FLANGE_VARIANTS = {
    "approach_4": dict(approach_speed=0.04),
    "approach_8": dict(approach_speed=0.08),
}

# Hybrid mode: the classical controller approaches (with these settings), the residual policy
# acts only after contact.
HYBRID_APPROACH = {True: FLANGE_VARIANTS["approach_4"], False: TWO_STAGE["two_stage_4_1"]}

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
    ap.add_argument("--two-stage", action="store_true",
                    help="also evaluate the hand-tuned variants (two-stage approach; with --flange: "
                         "faster approaches)")
    ap.add_argument("--flange", action="store_true", help="use the active contact flange")
    ap.add_argument("--hybrid", action="store_true",
                    help="also evaluate the policy in hybrid mode (classical approach, residual "
                         "only after contact)")
    ap.add_argument("--control-hz", type=float, default=None,
                    help="policy rate; default: read from the policy's train_config.json, else 50")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    ranges = SHIFTED if args.shift else ParamRanges()
    # name -> (environment, policy or None)
    fl = args.flange
    controllers = {"baseline": (PolishingEnv(ranges=ranges, log=True, flange=fl), None)}
    if args.two_stage:
        for name, ov in (FLANGE_VARIANTS if fl else TWO_STAGE).items():
            controllers[name] = (PolishingEnv(ranges=ranges, param_overrides=ov, log=True,
                                              flange=fl), None)
    if args.policy is not None:
        from stable_baselines3 import SAC
        cfg = policy_config(args.policy)
        if bool(cfg.get("flange", False)) != fl:
            raise SystemExit(f"policy was trained with flange={cfg.get('flange', False)}; "
                             f"evaluate it {'with' if cfg.get('flange') else 'without'} --flange")
        hz = args.control_hz or float(cfg.get("control_hz", 50.0))
        policy = SAC.load(args.policy, device="cpu")
        trained_hybrid = bool(cfg.get("rl_after_contact", False))
        ov = {"approach_speed": cfg["approach_speed"]} if cfg.get("approach_speed") else None
        controllers["residual_sac"] = (PolishingEnv(ranges=ranges, control_hz=hz, log=True, flange=fl,
                                                    residual_after_contact=trained_hybrid,
                                                    param_overrides=ov), policy)
        if args.hybrid and not trained_hybrid:
            controllers["residual_sac_hybrid"] = (
                PolishingEnv(ranges=ranges, control_hz=hz, log=True, flange=fl,
                             residual_after_contact=True, param_overrides=HYBRID_APPROACH[fl]), policy)
        print(f"policy runs at {hz:g} Hz, flange={fl}")

    rows = {name: [] for name in controllers}
    for i in range(args.episodes):
        seed = TEST_SEED_OFFSET + i
        for name, (env, pol) in controllers.items():
            m = run_episode(env, seed, pol)
            m.update(seed=seed, **{f"p_{k}": v for k, v in asdict(env.task.params).items()})
            rows[name].append(m)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{args.episodes} episodes")

    tag = ("flange_" if fl else "") + ("shifted" if args.shift else "nominal")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, r in rows.items():
        with open(args.out / f"eval_{tag}_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r[0]))
            w.writeheader()
            w.writerows(r)

    keys = ["force_rmse", "force_mae", "in_band", "impact_peak", "sweep_peak",
            "contact_loss_ms", "approach_time", "cycle_time", "lateral_err_max_mm",
            "removal_cv", "removal_out_of_band", "removal_min", "removal_max"]
    summaries = {n: summarize(r, keys) for n, r in rows.items()}
    table = format_table(summaries)
    header = (f"Evaluation ({tag} conditions, {args.episodes} episodes, test seeds "
              f"{TEST_SEED_OFFSET}..{TEST_SEED_OFFSET + args.episodes - 1}); mean ± 95% CI\n\n")
    text = header + table + "\n"
    # paired comparison: every policy controller against every classical controller
    policies = [n for n in rows if n.startswith("residual_sac")]
    classical = [n for n in rows if not n.startswith("residual_sac")]
    for pol in policies:
        for ref in classical:
            pc = paired_comparison(rows[pol], rows[ref], keys)
            text += (f"\n### Paired difference {pol} − {ref} (same {args.episodes} parts, "
                     f"bootstrap 95 % CI)\n\n" + format_paired(pc, pol, ref) + "\n")
    (args.out / f"eval_{tag}_summary.md").write_text(text)
    print(text)


def policy_config(policy_path: Path) -> dict:
    """train_config.json next to the model (or one folder up for checkpoints), else {}."""
    for folder in (policy_path.parent, policy_path.parent.parent):
        cfg = folder / "train_config.json"
        if cfg.exists():
            return json.loads(cfg.read_text())
    return {}


if __name__ == "__main__":
    main()
