"""Run one episode with the classical controller and plot it.

Examples
--------
python scripts/run_baseline.py                          # default workpiece
python scripts/run_baseline.py --burr 0.001 --stiff     # 1 mm burr on a stiff part
python scripts/run_baseline.py --random --seed 3        # randomized conditions
python scripts/run_baseline.py --burr 0.001 --stiff --flange   # with the active contact flange
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from iiwa_polish.metrics import episode_metrics
from iiwa_polish.task import ParamRanges, Phase, PolishingTask, TaskParams


def plot_episode(L: dict, title: str, path: Path, flange: bool = False):
    t = L["t"]
    n = 4 if flange else 3
    fig, ax = plt.subplots(n, 1, figsize=(10, 2.7 * n), sharex=True)
    ax[0].plot(t, L["f_meas"], color="0.75", lw=0.5, label="F/T sensor (noisy)")
    ax[0].plot(t, L["f_true"], lw=1.0, label="true contact force")
    ax[0].plot(t, L["f_ref"], "k--", lw=1.0, label="reference")
    ax[0].set_ylabel("normal force [N]")
    ax[0].set_ylim(-2, max(25, 1.1 * min(L["f_true"].max(), 200)))
    ax[0].legend(loc="upper right")
    ax[1].plot(t, L["dist_true"] * 1e3)
    ax[1].set_ylabel("tip-surface distance [mm]")
    ax[1].set_ylim(-0.5, 5)
    ax[2].plot(t, L["lateral_err"] * 1e3, label="lateral (x)")
    ax[2].plot(t, L["path_err"] * 1e3, label="along path")
    ax[2].set_ylabel("tracking error [mm]")
    ax[2].legend(loc="upper right")
    if flange:
        ax[3].plot(t, L["stroke"] * 1e3)
        ax[3].set_ylabel("flange stroke [mm]")
    ax[-1].set_xlabel("time [s]")
    for a in ax:
        for ph, c in ((Phase.CONTACT, "tab:orange"), (Phase.SWEEP, "tab:green")):
            idx = np.where(L["phase"] == ph)[0]
            if len(idx):
                a.axvspan(t[idx[0]], t[idx[-1]], color=c, alpha=0.07)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true", help="sample randomized conditions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--burr", type=float, default=0.0, help="burr height [m]")
    ap.add_argument("--stiff", action="store_true", help="stiff part (timeconst 0.005 s)")
    ap.add_argument("--flange", action="store_true", help="use the active contact flange")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    if args.random:
        params = ParamRanges().sample(np.random.default_rng(args.seed))
    else:
        params = TaskParams(radius=args.radius, burr_height=args.burr,
                            contact_timeconst=0.005 if args.stiff else 0.01)
    task = PolishingTask(flange=args.flange)
    L = task.run_baseline(params, seed=args.seed)
    met = episode_metrics(L, params.force_ref, sweep_speed=params.sweep_speed)

    args.out.mkdir(parents=True, exist_ok=True)
    name = "baseline_episode_flange.png" if args.flange else "baseline_episode.png"
    title = ("Classical control with active contact flange" if args.flange
             else "Classical baseline: Cartesian impedance + PI force control (rigid tool)")
    plot_episode(L, title, args.out / name, flange=args.flange)
    print("parameters:", json.dumps(asdict(params), indent=1))
    print("metrics:", json.dumps(met, indent=1))
    print(f"plot saved to {args.out / name}")


if __name__ == "__main__":
    main()
