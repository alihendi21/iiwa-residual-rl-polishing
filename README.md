# Residual RL for Force-Controlled Robotic Polishing (KUKA LBR iiwa 14)

[![tests](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml/badge.svg)](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml)

Robotic polishing with a torque-controlled KUKA LBR iiwa 14 in **MuJoCo** (1 kHz), comparing
three ways to keep a constant contact force on parts whose pose, stiffness and defects are
unknown:

1. **Arm only**: Cartesian impedance control + PI force loop, rigid tool;
2. **Arm + active contact flange**: a light, force-controlled tool head on a 25 mm slide,
   as used in industrial polishing cells, with classical control;
3. **Residual reinforcement learning (SAC)**: a learned correction on top of the classical
   flange controller, active once the tool touches the part.

All controllers are compared on the same 100 held-out randomized parts, with paired
statistics and a material-removal (Preston) model as an end-of-task quality measure.
ROS 2 integration (KUKA `lbr_fri_ros2_stack`) is the next milestone.

![Polishing cell](docs/images/scene.png)

> All results are from simulation. ROS 2 integration and the visual demo are in progress.

## Why this problem

Polishing, grinding and deburring need a constant contact force on parts whose exact pose,
stiffness and surface defects are not known in advance. Steady sliding is easy for a well-tuned
force controller; the transients are hard:

* **first contact**: the moving robot carries momentum into the part and the force spikes;
* **burrs / weld seams**: a 1 mm bump causes a force spike and a short loss of contact;
* **unknown conditions**: part pose errors of a few mm, stiffness from compliant pads to hard
  metal, friction coefficients from 0.1 to 0.8.

## Main results

100 held-out randomized parts, mean ± 95 % CI. Each column is the best-tuned version of
its setup (fastest approach without extra impact).

| | arm only (two-stage approach) | arm + flange (classical) | arm + flange + RL residual |
|---|---|---|---|
| force RMSE during sweep [N] | 0.45 ± 0.09 | 0.082 ± 0.008 | **0.068 ± 0.006** |
| impact peak at first contact [N] (reference 10 N) | 14.8 ± 1.2 | 10.3 | 10.3 |
| peak force during sweep (burrs) [N] | 23.6 ± 3.8 | 10.8 ± 0.2 | 10.8 ± 0.2 |
| contact loss during sweep [ms] | 7.3 ± 1.6 | 0 | 0 |
| polishing unevenness (removal CV) | 1.72 % | 1.64 % | **1.43 %** |
| most over-polished spot (1.0 = nominal) | 1.09 | 1.08 | **1.06** |
| cycle time [s] | 8.08 | **7.45** | **7.45** |

**Effect of the RL residual**, paired on the same 100 parts (flange + RL minus classical
flange, bootstrap 95 % CI):

| | nominal parts | out-of-range parts (`--shift`) |
|---|---|---|
| force RMSE | −17 % [−20, −14 %], better on 98 % of parts | −18 % [−19, −17 %], better on 100 % |
| polishing unevenness | −13 % [−15, −10 %], better on 100 % | −14 % [−15, −14 %], better on 100 % |
| path outside ±20 % removal | 0.05 % → 0 % | 1.16 % → 0.39 % |
| most over-polished spot | 1.077 → 1.065 | 1.19 → 1.15 |
| peak force at burrs | +0.02 N (negligible) | −0.05 N (not significant) |
| cycle time | unchanged | unchanged |

### Findings

1. **With the arm alone, the transients are limited by physics, not by tuning.** The impact
   depends almost only on approach speed (stiff part: 10 N at 0.5 cm/s, 48 N at 2 cm/s,
   90 N at 4 cm/s), and a hand-tuned two-stage approach already halves it. Burr spikes and
   contact loss barely change when the force-loop gains are varied by a factor of 8, on soft
   or stiff parts: a 30 kg arm cannot follow a 1 mm bump within milliseconds. A residual
   policy on the arm alone did not beat the two-stage approach.
2. **An active contact flange removes these limits.** The moving mass at the contact drops to
   0.3 kg, so impacts stay at the reference force, burr peaks shrink from 24 N to 11 N, the
   tool never lifts off, and the approach can be twice as fast.
3. **On top of the flange, the RL residual makes the polishing more even.** Acting only after
   contact (the classical controller approaches), it reduces the force error by 17 % and the
   removal unevenness by 13 % at equal cycle time, mostly by handling burrs better. On
   harder, out-of-range parts the gain holds or grows (−18 %, −14 %, two thirds fewer
   off-target spots). The absolute differences are small, because the classical flange
   controller already works close to the sensor-noise limit.
4. **Letting the policy also control the approach was a mistake.** Given approach speed as an
   action, it learned a slow approach (1.7 s instead of 0.5 s) for no measurable benefit. The
   hybrid mode (`--hybrid`) keeps the classical approach and uses the policy only on the part.
5. **Short force spikes hardly change the polishing result.** Material removal integrates the
   force while the pad passes a point, so millisecond spikes average out. Spikes still matter
   for surface damage, so both peak force and removal are reported.

The lesson for a real cell: choose the compliance of the hardware first; learning then
refines a controller that already works, rather than compensating for mechanics that
prevent it.

## Control architecture

```
                 100 Hz                                 1 kHz
 F/T sensor,  ┌────────────┐  Δforce, 2 gains    ┌───────────────────────────────┐  torques  ┌───────────────┐
 encoders,    │ SAC policy │  (after contact) ─► │ PI force loop (surface normal) │ ────────► │ iiwa 14       │
 stroke,      └────────────┘    (residual)       │ + Cartesian impedance (arm)    │           │ [+ flange]    │
 nominal path                                    │ + flange force / stroke reg.   │ ◄──────── │ (MuJoCo)      │
                                                 └───────────────────────────────┘ q,q̇,F/T,s └───────────────┘
```

* **Arm** (`iiwa_polish/controller.py`): Cartesian impedance control with separate tangential
  and normal stiffness/damping, orientation control, gravity and Coriolis compensation and a
  nullspace posture task, sent as joint torques (as on the real iiwa through FRI). An outer PI
  loop on the measured normal force (wrist F/T sensor, tared, low-pass filtered) sets the force.
* **Active contact flange** (`--flange`, `iiwa_polish/task.py`): housing on the wrist, 0.3 kg
  tool head on a 25 mm slide, force actuator with a 5 ms lag. While approaching, the head is
  pushed against its outer end stop with 2 N; contact is detected when it is pushed in. Then
  the flange produces the force (PI command + gravity compensation of the head − virtual
  damping), and the arm only positions the housing, slowly moving its set-point so that the
  head stays at mid-stroke.
* **Residual policy** (`iiwa_polish/env.py`): 4 actions in [-1, 1] at 50 or 100 Hz — extra
  force (±50 %), two gain scalings (arm: normal stiffness and damping; flange: flange damping
  and stroke-regulation gain, 0.5–2×) and approach speed (0.35–2.8×, unused in hybrid mode).
  An all-zero action is exactly the classical controller. The observation contains only
  signals a real cell has (F/T sensor, joint encoders, flange stroke, nominal path from CAD).
* **Reward**: force-tracking error, quadratic penalty on force spikes above 1.2× the
  reference, contact loss, approach time, residual size after contact and action jumps.
  Spikes count in every phase: the first-contact impact peaks a few ms *before* contact is
  detected, and an early version that only counted spikes after detection taught the policy
  to rush into the part (40 N impacts). Rate-based terms are scaled with the policy period.
* **Training**: Stable-Baselines3 SAC, two hidden layers of 256, 14 parallel environments,
  one gradient update per sample. The policy in `models/policies/sac_flange_200k` was trained
  for 200k steps (about 70 min on a 16-core laptop CPU).

## Task, randomization and metrics

Approach the part from 2 cm, establish 10 N contact, then sweep 30 cm sideways over a curved
workpiece at 5 cm/s. Every episode draws new, hidden conditions:

| parameter | training / nominal range | out-of-range test (`--shift`) |
|---|---|---|
| curvature radius | 0.3 – 1.0 m | 0.3 – 1.0 m |
| part pose error (normal / along path) | ±5 mm / ±5 mm | ±8 mm / ±8 mm |
| contact stiffness (MuJoCo time constant) | 5 – 40 ms (~90 – 5600 N/mm) | 3 – 6 ms (stiffer) |
| friction coefficient | 0.1 – 0.8 | 0.6 – 1.0 |
| burr / weld seam | 0.3 – 1.5 mm, 50 % of parts | 1 – 2 mm, every part |
| F/T sensor noise (std) | 0.1 – 0.4 N | 0.3 – 0.6 N |

Test parts use seeds that are never used in training, and all controllers see exactly the
same parts and sensor noise, so differences are evaluated pairwise (bootstrap CI of the mean
difference and the share of parts on which one controller is better). Force metrics use the
true contact force from the simulator.

**Material removal (Preston's law).** The removal rate is proportional to pressure × relative
speed. With a rotating pad the relative speed is constant, so the depth removed at a point of
the path is proportional to the contact force integrated over the time the pad (10 mm wide)
passes it. The profile is normalized to an ideal pass (1.0 = nominal), the first and last
3 cm (lead-in/out) are excluded, and the episode reports the unevenness (coefficient of
variation), the share of the path outside ±20 %, and the least and most polished spots.

## Detailed results

Full tables with all metrics and all paired comparisons:
[arm only](docs/eval_arm_nominal.md) ·
[flange, nominal parts](docs/eval_flange_nominal.md) ·
[flange, out-of-range parts](docs/eval_flange_shifted.md)

**Arm only** (100 test parts):

| metric | constant 2 cm/s | two-stage 4 → 1 cm/s | two-stage 4 → 0.75 cm/s |
|---|---|---|---|
| force RMSE during sweep [N] | 0.45 ± 0.09 | 0.45 ± 0.09 | 0.45 ± 0.09 |
| impact peak at first contact [N] | 25.5 ± 2.7 | 14.8 ± 1.2 | 12.3 ± 0.7 |
| peak force during sweep (burrs) [N] | 23.5 ± 3.8 | 23.6 ± 3.8 | 23.5 ± 3.8 |
| contact loss during sweep [ms] | 7.4 ± 1.6 | 7.3 ± 1.6 | 7.4 ± 1.6 |
| approach time [s] | 1.02 ± 0.03 | 1.13 ± 0.05 | 1.40 ± 0.07 |
| removal unevenness (CV) | 1.72 % | 1.72 % | 1.72 % |

**Arm + flange** (same 100 test parts):

| metric | classical 2 cm/s | classical 4 cm/s | classical 8 cm/s | RL residual (also controls approach) | RL residual after contact (hybrid) |
|---|---|---|---|---|---|
| force RMSE during sweep [N] | 0.083 ± 0.008 | 0.082 ± 0.008 | 0.080 ± 0.008 | 0.069 ± 0.006 | 0.068 ± 0.006 |
| impact peak at first contact [N] | 10.4 | 10.3 | 12.0 ± 0.7 | 10.3 | 10.3 |
| peak force during sweep (burrs) [N] | 10.8 ± 0.2 | 10.8 ± 0.2 | 10.8 ± 0.2 | 10.8 ± 0.2 | 10.8 ± 0.2 |
| approach time [s] | 1.01 | 0.50 | 0.25 | 1.71 | 0.50 |
| removal unevenness (CV) | 1.63 % | 1.64 % | 1.62 % | 1.43 % | 1.43 % |
| most over-polished spot | 1.08 | 1.08 | 1.08 | 1.06 | 1.06 |

![Arm only](docs/images/baseline_episode.png)

![With flange](docs/images/baseline_episode_flange.png)

*Same stiff part with a 1 mm burr. Arm only (top): impact spike at first contact and a spike
plus loss of contact at the burr (t ≈ 5 s). With the flange (bottom): the head retracts by
about 0.7 mm at the burr and the force stays close to 10 N.*

## Getting started

Python 3.10+ on Linux, Windows or macOS.

```bash
pip install -e ".[rl,dev]"                       # or: pip install -r requirements.txt
pytest -q                                         # 17 fast checks (~20 s)
python scripts/view.py --burr 0.001 [--flange]    # interactive 3D viewer
python scripts/run_baseline.py --burr 0.001 --stiff [--flange]   # one episode + plot in results/

# reproduce the flange results with the stored policy (about 10 min each)
python scripts/evaluate.py --episodes 100 --flange --two-stage --hybrid --policy models/policies/sac_flange_200k/policy.zip
python scripts/evaluate.py --episodes 100 --flange --two-stage --hybrid --shift --policy models/policies/sac_flange_200k/policy.zip

# train a new policy (hybrid mode, classical approach at 4 cm/s)
python scripts/train_sac.py --steps 300000 --n-envs 14 --control-hz 100 --flange --rl-after-contact --approach-speed 0.04 --out runs/<name>
```

Install in editable mode (`-e`): the package loads the robot models from the `models/` folder.
Without the `rl` extra (no PyTorch) the simulation, controllers and tests still work. Use as
many training environments as CPU cores minus two; one PyTorch thread (the default) is fastest
for this small network. Outputs go to `results/` and `runs/`, which are not tracked by Git.

## Repository layout

```
models/
  kuka_iiwa_14/              MuJoCo Menagerie model (BSD-3, unchanged)
  iiwa14_torque.xml          torque-controlled iiwa 14 + rigid polishing tool + wrist F/T sensor
  iiwa14_flange.xml          same robot with the active contact flange
  polishing_scene*.xml       cells with the randomized workpiece and burr
  policies/sac_flange_200k/  trained residual policy used for the results above
iiwa_polish/
  geometry.py                workpiece surface and path
  controller.py              Cartesian impedance controller, PI force loop
  task.py                    1 kHz simulation, phases, flange control, randomization, friction
  env.py                     Gymnasium environment for the residual policy (incl. hybrid mode)
  metrics.py                 episode metrics, material removal, CIs, paired comparison
scripts/                     view, run_baseline, train_sac, evaluate
tests/                       pytest checks (incl. regression tests for modelling pitfalls)
docs/                        README images, full evaluation tables
```

## Modelling notes

* **Robot**: MuJoCo Menagerie `kuka_iiwa_14` with position servos replaced by torque motors
  (iiwa 14 R820 torque limits), plus small joint damping and rotor armature.
* **Friction**: normal contact uses MuJoCo soft contacts; sliding friction is applied as a
  regularized Coulomb force at the tool tip. MuJoCo's built-in frictional contact made the
  rigid spherical tip bounce at ~50 Hz while sliding, a simulation artefact.
* **Collision midphase disabled**: the workpiece is resized and moved at every reset, and
  MuJoCo's precomputed per-body bounding volumes would then miss contacts.
* **Sensor tare**: the F/T sensor is tared with the static weight below it. Taring in a single
  simulation step included the flange head settling against its end stop and biased every
  force measurement by 1.4 N.
* Each of these has a regression test.
* **No sim-to-real claim**: everything here is simulation. The KUKA ROS 2 stack has the same
  torque interface, so the controller structure carries over; real results need hardware.

## Roadmap

- [x] MuJoCo cell, classical controller, randomization, metrics, Gymnasium env, SAC pipeline
- [x] Reward rework, 100 Hz policy, hand-tuned two-stage baselines
- [x] Active contact flange with classical control; material-removal metric
- [x] Residual SAC on the flange; hybrid mode; nominal and out-of-range evaluation (paired)
- [ ] ROS 2 (Jazzy): controller and policy as nodes with `lbr_fri_ros2_stack` /
      `ros2_control`, loop-timing measurements
- [ ] Demo: force arrow and colored polishing trail in the viewer, side-by-side video
- [ ] Optional: train directly in hybrid mode; harder regimes (faster sweeps)

## References

* A. Ranjbar et al., *Residual Feedback Learning for Contact-Rich Manipulation Tasks with
  Uncertainty*, IROS 2021, arXiv:2106.04306
* E. Cramer, L. Jäschke, S. Trimpe, *CHEQ-ing the Box: Safe Variable Impedance Learning for
  Robotic Polishing*, arXiv:2501.07985
* T. Johannink et al., *Residual Reinforcement Learning for Robot Control*, ICRA 2019
* F. W. Preston, *The theory and design of plate glass polishing machines*, J. Soc. Glass
  Technology 11, 1927
* M. Huber et al., *LBR-Stack: ROS 2 and Python Integration of KUKA FRI for Med and IIWA
  Robots*, JOSS 9(103), 2024
* MuJoCo Menagerie, Google DeepMind

## License

Code: MIT (see `LICENSE`). The robot model in `models/kuka_iiwa_14` is from MuJoCo Menagerie
and keeps its BSD-3-Clause license.
