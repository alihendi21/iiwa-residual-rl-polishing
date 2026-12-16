# Residual RL for Force-Controlled Robotic Polishing (KUKA LBR iiwa 14)

[![tests](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml/badge.svg)](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml)

Robotic polishing with a torque-controlled KUKA LBR iiwa 14 in **MuJoCo** (1 kHz), comparing
three ways to keep a constant contact force on parts whose pose, stiffness and defects are
unknown:

1. **Arm only**: Cartesian impedance control + PI force loop, rigid tool;
2. **Arm + active contact flange**: a light, force-controlled tool head on a 25 mm slide,
   as used in industrial polishing cells, with classical control;
3. **Residual reinforcement learning (SAC)** on top of either controller.

Every controller is compared against well-tuned classical alternatives on the same held-out
randomized parts, including a material-removal (Preston) model as an end-of-task quality
measure. ROS 2 integration (KUKA `lbr_fri_ros2_stack`) is the next milestone.

![Polishing cell](docs/images/scene.png)

> **Status: work in progress.** Simulation, both classical controllers, the evaluation
> protocol and the RL pipeline are done. Full-length RL training and evaluation are in
> progress; the RL numbers quoted below come from short check runs. All results are from
> simulation.

## Why this problem

Polishing, grinding and deburring need a constant contact force on parts whose exact pose,
stiffness and surface defects are not known in advance. Steady sliding is easy for a well-tuned
force controller; the transients are hard:

* **first contact**: the moving robot carries momentum into the part and the force spikes;
* **burrs / weld seams**: a 1 mm bump causes a force spike and a short loss of contact;
* **unknown conditions**: part pose errors of a few mm, stiffness from compliant pads to hard
  metal, friction coefficients from 0.1 to 0.8.

## Main findings so far

| 50 held-out randomized parts, mean ± 95 % CI | arm only, two-stage approach | arm + flange, classical |
|---|---|---|
| force RMSE during sweep [N] | 0.44 ± 0.13 | **0.08 ± 0.01** |
| impact peak at first contact [N] (reference 10 N) | 15.2 ± 1.8 | **10.3 ± 0.01** |
| peak force during sweep (burrs) [N] | 23.3 ± 5.4 | **10.8 ± 0.25** |
| contact loss during sweep [ms] | 7.1 ± 2.2 | **0** |
| approach time [s] | 1.15 ± 0.08 | **0.50 ± 0.02** |
| polishing unevenness (removal CV) | 1.6 % | 1.6 % |

1. **With the arm alone, the transients are limited by physics, not by tuning.** The impact
   depends almost only on approach speed (stiff part: 10 N at 0.5 cm/s, 48 N at 2 cm/s,
   90 N at 4 cm/s), and a simple hand-tuned two-stage approach already halves it. Burr spikes
   and contact loss barely change when the force-loop gains are varied by a factor of 8,
   on soft or stiff parts: a 30 kg arm cannot follow a 1 mm bump within milliseconds.
2. **An active contact flange removes these limits.** The moving mass at the contact drops to
   0.3 kg, so impacts stay at the reference force, burr spikes shrink from 23 N to 11 N, the
   tool never lifts off, and the approach can be twice as fast.
3. **Residual RL found little to add so far.** On the arm alone, short check runs reached a
   better impact/cycle-time trade-off than the constant-speed controller, but not better than
   the two-stage approach, and no action available to the policy changes burr spikes. On the
   flange, where the classical controller is already near the reference, a 50k-step check run
   was on par (impact 10.2 N, unevenness 1.5 %) but approached more slowly and tracked the
   force slightly less tightly. Full-length runs are next.
4. **Short force spikes hardly change the polishing result.** Material removal integrates the
   force over the time the pad passes a point, so millisecond spikes average out; removal
   unevenness is about 1.6 % with both setups. Spikes still matter for surface damage, so both
   peak force and removal are reported.

The useful lesson for a real cell: choose the compliance of the hardware first; a learned
controller on top of a stiff system cannot recover what the mechanics prevent.

## Control architecture

```
                 50/100 Hz                              1 kHz
 F/T sensor,  ┌────────────┐  Δforce, 2 gains,   ┌───────────────────────────────┐  torques  ┌───────────────┐
 encoders,    │ SAC policy │  approach speed ──► │ PI force loop (surface normal) │ ────────► │ iiwa 14       │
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
  and stroke-regulation gain, 0.5–2×) and approach speed (0.35–2.8×). An all-zero action is
  exactly the classical controller. The observation contains only signals a real cell has
  (F/T sensor, joint encoders, flange stroke, nominal path from CAD).
* **Reward**: force-tracking error, quadratic penalty on force spikes above 1.2× the
  reference, contact loss, approach time, residual size after contact and action jumps.
  Spikes count in every phase: the first-contact impact peaks a few ms *before* contact is
  detected, and an early version that only counted spikes after detection taught the policy
  to rush into the part (40 N impacts). Rate-based terms are scaled with the policy period.

## Task, randomization and metrics

Approach the part from 2 cm, establish 10 N contact, then sweep 30 cm sideways over a curved
workpiece at 5 cm/s. Every episode draws new, hidden conditions:

| parameter | range |
|---|---|
| curvature radius | 0.3 – 1.0 m |
| part pose error (normal / along path) | ±5 mm / ±5 mm |
| contact stiffness (MuJoCo time constant 5–40 ms) | ~90 – 5600 N/mm |
| friction coefficient | 0.1 – 0.8 |
| burr / weld seam (50 % of episodes) | 0.3 – 1.5 mm high, random position |
| F/T sensor noise (std) | 0.1 – 0.4 N |

Test parts use seeds that are never used in training, and all controllers see exactly the
same parts and sensor noise. Force metrics use the true contact force from the simulator.

**Material removal (Preston's law).** The removal rate is proportional to pressure × relative
speed. With a rotating pad the relative speed is constant, so the depth removed at a point of
the path is proportional to the contact force integrated over the time the pad (10 mm wide)
passes it. The profile is normalized to an ideal pass (1.0 = nominal), the first and last
3 cm (lead-in/out) are excluded, and the episode reports the unevenness (coefficient of
variation), the share of the path outside ±20 %, and the least and most polished spots.

## Detailed baseline results

**Arm only** (50 test parts): constant approach at 2 cm/s, and the hand-tuned two-stage
approach (4 cm/s, then 1 or 0.75 cm/s in the last 8 mm above the nominal surface).

| metric | constant 2 cm/s | two-stage 4 → 1 cm/s | two-stage 4 → 0.75 cm/s |
|---|---|---|---|
| force RMSE during sweep [N] | 0.44 ± 0.13 | 0.44 ± 0.13 | 0.44 ± 0.13 |
| impact peak at first contact [N] | 26.5 ± 4.0 | 15.2 ± 1.8 | 12.4 ± 0.9 |
| peak force during sweep (burrs) [N] | 23.2 ± 5.4 | 23.3 ± 5.4 | 23.1 ± 5.4 |
| contact loss during sweep [ms] | 7.1 ± 2.3 | 7.1 ± 2.2 | 7.1 ± 2.3 |
| approach time [s] | 1.03 ± 0.04 | 1.15 ± 0.08 | 1.43 ± 0.11 |
| removal unevenness (CV) | 1.64 % | 1.64 % | 1.64 % |
| least / most polished spot | 0.94 / 1.08 | 0.94 / 1.08 | 0.94 / 1.08 |

**Arm + flange, classical** (same 50 test parts): approach at 2, 4 or 8 cm/s.

| metric | approach 2 cm/s | approach 4 cm/s | approach 8 cm/s |
|---|---|---|---|
| force RMSE during sweep [N] | 0.081 ± 0.011 | 0.080 ± 0.011 | 0.079 ± 0.011 |
| impact peak at first contact [N] | 10.4 ± 0.01 | 10.3 ± 0.01 | 12.6 ± 1.2 |
| peak force during sweep (burrs) [N] | 10.8 ± 0.25 | 10.8 ± 0.25 | 10.8 ± 0.24 |
| contact loss during sweep [ms] | 0 | 0 | 0 |
| approach time [s] | 1.02 ± 0.04 | 0.50 ± 0.02 | 0.25 ± 0.02 |
| removal unevenness (CV) | 1.57 % | 1.57 % | 1.55 % |
| least / most polished spot | 0.94 / 1.07 | 0.94 / 1.07 | 0.94 / 1.07 |

![Arm only](docs/images/baseline_episode.png)

![With flange](docs/images/baseline_episode_flange.png)

*Same stiff part with a 1 mm burr. Arm only (top): impact spike at first contact and a spike
plus loss of contact at the burr (t ≈ 5 s). With the flange (bottom): the head retracts by
about 0.7 mm at the burr and the force stays close to 10 N.*

## Getting started

Python 3.10+ on Linux, Windows or macOS.

```bash
pip install -e ".[rl,dev]"                       # or: pip install -r requirements.txt
pytest -q                                         # 15 fast checks (~20 s)
python scripts/view.py --burr 0.001 [--flange]    # interactive 3D viewer
python scripts/run_baseline.py --burr 0.001 --stiff [--flange]   # one episode + plot in results/
python scripts/evaluate.py --episodes 50 --two-stage [--flange]  # classical controllers
python scripts/train_sac.py --steps 300000 --n-envs 14 --control-hz 100 [--flange] --out runs/<name>
python scripts/evaluate.py --episodes 100 --two-stage [--flange] --policy runs/<name>/final_model.zip [--shift]
```

Install in editable mode (`-e`): the package loads the robot models from the `models/` folder.
Without the `rl` extra (no PyTorch) the simulation, controllers and tests still work. Use as
many training environments as CPU cores minus two; one PyTorch thread (the default) is fastest
for this small network. `--shift` evaluates on conditions outside the training ranges.
Outputs go to `results/` and `runs/`, which are not tracked by Git.

## Repository layout

```
models/
  kuka_iiwa_14/              MuJoCo Menagerie model (BSD-3, unchanged)
  iiwa14_torque.xml          torque-controlled iiwa 14 + rigid polishing tool + wrist F/T sensor
  iiwa14_flange.xml          same robot with the active contact flange
  polishing_scene*.xml       cells with the randomized workpiece and burr
iiwa_polish/
  geometry.py                workpiece surface and path
  controller.py              Cartesian impedance controller, PI force loop
  task.py                    1 kHz simulation, phases, flange control, randomization, friction
  env.py                     Gymnasium environment for the residual policy
  metrics.py                 episode metrics, material removal, mean ± 95 % CI
scripts/                     view, run_baseline, train_sac, evaluate
tests/                       pytest checks (incl. regression tests for modelling pitfalls)
docs/                        README images, baseline evaluation tables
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
- [x] Reward rework, 100 Hz policy option, hand-tuned two-stage baselines
- [x] Active contact flange with classical control; material-removal metric
- [ ] Full-length SAC training on arm and flange, nominal and shifted conditions
- [ ] ROS 2 (Jazzy): controller and policy as nodes with `lbr_fri_ros2_stack` /
      `ros2_control`, loop-timing measurements
- [ ] Demo: force arrow and colored polishing trail in the viewer, side-by-side video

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
