"""Run one episode with the classical controller and plot it.

Examples
--------
python scripts/run_baseline.py                          # default workpiece
python scripts/run_baseline.py --burr 0.001 --stiff     # 1 mm burr on a stiff part
python scripts/run_baseline.py --random --seed 3        # randomized conditions
python scripts/run_baseline.py --burr 0.001 --stiff --flange   # with the active contact flange
python scripts/run_baseline.py --tilt 2 --flange               # part tilted by 2 degrees
python scripts/run_baseline.py --tilt 2 --flange --no-align    # ... without tilt alignment
python scripts/run_baseline.py --tool ball --flange            # the earlier ball tool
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

from iiwa_polish.metrics import episode_metrics, pad_removal_region
from iiwa_polish.task import ParamRanges, Phase, PolishingTask, TaskParams, TiltGains


def plot_episode(L: dict, title: str, path: Path, flange: bool = False):
    t = L["t"]
    pad = "removal_map" in L
    n = 3 + int(flange) + int(pad)
    fig, ax = plt.subplots(n, 1, figsize=(10, 2.7 * n), sharex=True)
    ax[0].plot(t, L["f_meas"], color="0.75", lw=0.5, label="F/T sensor (noisy)")
    ax[0].plot(t, L["f_true"], lw=1.0, label="true contact force")
    ax[0].plot(t, L["f_ref"], "k--", lw=1.0, label="reference")
    ax[0].set_ylabel("normal force [N]")
    ax[0].set_ylim(-2, max(25, 1.1 * min(L["f_true"].max(), 200)))
    ax[0].legend(loc="upper right")
    ax[1].plot(t, L["dist_true"] * 1e3)
    ax[1].set_ylabel("pad-surface distance [mm]" if pad else "tip-surface distance [mm]")
    ax[1].set_ylim(-1.5 if pad else -0.5, 5)
    ax[2].plot(t, L["lateral_err"] * 1e3, label="lateral (x)")
    ax[2].plot(t, L["path_err"] * 1e3, label="along path")
    ax[2].set_ylabel("tracking error [mm]")
    ax[2].legend(loc="upper right")
    if flange:
        ax[3].plot(t, L["stroke"] * 1e3)
        ax[3].set_ylabel("flange stroke [mm]")
    if pad:
        a = ax[-1]
        a.plot(t, L["cop"][:, 0] * 1e3, label="pressure centre, across path")
        a.plot(t, L["cop"][:, 1] * 1e3, label="pressure centre, along path")
        a.plot(t, np.degrees(L["theta"][:, 1]) * 5, "k:", lw=1, label="tilt correction [0.2 deg]")
        a.set_ylabel("[mm]")
        a.legend(loc="upper right", fontsize=8)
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


def plot_removal(L: dict, title: str, path: Path):
    """2D material-removal map of the polished strip (1.0 = nominal)."""
    s, u, D = L["removal_s"], L["removal_u"], L["removal_map"]
    fig, ax = plt.subplots(1, 1, figsize=(10, 3.0))
    im = ax.imshow(D.T, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.5,
                   extent=[s[0] * 1e3, s[-1] * 1e3, u[0] * 1e3, u[-1] * 1e3])
    s_r, u_r, _ = pad_removal_region(L)
    ax.add_patch(plt.Rectangle((s_r[0] * 1e3, u_r[0] * 1e3), (s_r[-1] - s_r[0]) * 1e3,
                               (u_r[-1] - u_r[0]) * 1e3, fill=False, ec="w", ls="--", lw=1))
    ax.set_xlabel("position along the path [mm]")
    ax.set_ylabel("across the path [mm]")
    fig.colorbar(im, ax=ax, label="removal (1 = nominal)")
    ax.set_title(title)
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
    ap.add_argument("--tool", choices=("pad", "ball"), default="pad")
    ap.add_argument("--tilt", type=float, default=0.0, help="part tilt [deg] (pad only)")
    ap.add_argument("--no-align", action="store_true", help="switch off the tilt alignment")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    if args.random:
        params = ParamRanges().sample(np.random.default_rng(args.seed))
    else:
        params = TaskParams(radius=args.radius, burr_height=args.burr,
                            contact_timeconst=0.005 if args.stiff else 0.01,
                            tilt=np.radians(args.tilt))
    task = PolishingTask(flange=args.flange, tool=args.tool,
                         tilt_gains=TiltGains(enabled=not args.no_align))
    L = task.run_baseline(params, seed=args.seed)
    met = episode_metrics(L, params.force_ref, sweep_speed=params.sweep_speed)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = "baseline_episode" + ("_flange" if args.flange else "") + ("_ball" if args.tool == "ball" else "")
    name = stem + ".png"
    tool = "foam pad" if args.tool == "pad" else "ball tool"
    title = (f"Classical control with active contact flange ({tool})" if args.flange
             else f"Classical baseline: Cartesian impedance + PI force control ({tool}, rigid mount)")
    plot_episode(L, title, args.out / name, flange=args.flange)
    if "removal_map" in L:
        plot_removal(L, "Material removal" + (f", part tilted {args.tilt:g} deg" if args.tilt else "")
                     + (", no tilt alignment" if args.no_align else ""),
                     args.out / (stem + "_removal.png"))
    print("parameters:", json.dumps(asdict(params), indent=1))
    print("metrics:", json.dumps(met, indent=1))
    print(f"plot saved to {args.out / name}")


if __name__ == "__main__":
    main()
