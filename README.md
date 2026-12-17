# Residual RL for Force-Controlled Robotic Polishing (KUKA LBR iiwa 14)

[![tests](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml/badge.svg)](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml)

Robotic sanding/polishing with a torque-controlled KUKA LBR iiwa 14 in **MuJoCo** (1 kHz):
a random-orbit sander with an **80 mm foam pad** sweeps over curved parts whose pose, tilt,
foam hardness and defects are unknown, and the controller has to keep a constant contact
force *and* an even pressure under the pad. Three setups are compared:

1. **Arm only**: Cartesian impedance control + PI force loop + tilt alignment, rigid mount;
2. **Arm + active contact flange**: a light, force-controlled tool head on a 25 mm slide,
   as used in industrial polishing cells, with classical control;
3. **Residual reinforcement learning (SAC)**: a learned correction on top of the classical
   flange controller, active once the tool touches the part.

All controllers are compared on the same 100 held-out randomized parts, with paired
statistics and a 2D material-removal (Preston) map as an end-of-task quality measure.
ROS 2 integration (KUKA `lbr_fri_ros2_stack`) is the next milestone.

![Polishing cell](docs/images/scene.png)

> All results are from simulation. **Version 2 (foam pad)**: classical results below; the
> RL residual for the pad is being retrained. Version 1 used a ball-shaped tool; its results,
> including the RL residual, are kept in [Version 1](#version-1-ball-tool).

## Why this problem

Sanding, polishing and deburring need a constant contact force on parts whose exact pose and
surface defects are not known in advance. With a flat pad, the force alone is not enough:

* **pad alignment**: a part tilted by 2° lifts one edge of an 80 mm pad off the surface, and
  the other edge does all the work (uneven finish), although the total force is correct;
* **curvature**: a flat pad on a curved part only touches along a strip, more so on tight curves;
* **first contact**: the moving robot carries momentum into the part and the force spikes;
* **burrs / weld seams**: the pad presses harder on the ridge and lifts off around it;
* **unknown conditions**: pose errors of a few mm, foam hardness (wear), friction 0.1–0.8.

## Main results (foam pad, classical control)

100 held-out randomized parts, mean ± 95 % CI. Full tables:
[arm only](docs/eval_pad_arm_nominal.md) · [arm + flange](docs/eval_pad_flange_nominal.md).

| | arm only, 2 cm/s | arm only, 4 cm/s | arm + flange, 4 cm/s | arm + flange, 8 cm/s |
|---|---|---|---|---|
| force RMSE during sweep [N] | 0.079 ± 0.006 | 0.089 ± 0.006 | **0.054 ± 0.004** | 0.053 ± 0.004 |
| impact peak at first contact [N] (reference 10 N) | 11.9 | 14.5 | **10.5** | 13.6 ± 0.9 |
| peak force during sweep [N] | 10.2 | 10.4 | **10.1** | 10.2 |
| cycle time [s] | 7.96 | 7.45 | **7.45** | 7.16 |
| left/right removal imbalance | 0.24 % | 0.24 % | 0.29 % | 0.29 % |
| polishing unevenness along the path (CV) | 2.2 % | 2.2 % | 2.2 % | 2.2 % |

**Tilt alignment** (paired on the same 100 parts, arm + flange):

| | without tilt alignment | with tilt alignment |
|---|---|---|
| left/right removal imbalance | 122 % ± 14 % | **0.29 %** |
| offset of the pressure centre from the pad centre [mm] | 11.7 ± 1.2 | **0.6** |
| polishing unevenness along the path (CV) | **1.7 %** | 2.2 % |
| path outside ±20 % removal | **0 %** | 0.45 % |
| force RMSE [N] | 0.054 | 0.055 |

![Removal map](docs/images/removal_tilt_alignment.png)

*Material removal on a part tilted by 2° with a 1 mm burr (1.0 = nominal; dashed: evaluated
strip). Top: without tilt alignment the pad polishes only one side. Bottom: with tilt
alignment the strip is even; the burr ridge gets extra removal, as it should.*

### Findings

1. **With a flat pad, the pad's orientation matters as much as the force.** On randomly
   tilted parts (±2°), the force controller alone keeps 10 N but the pressure centre sits
   12 mm off-centre on average and one side of the strip is polished more than twice as much
   as the other. Measuring the contact moment with the wrist F/T sensor and turning the tool
   until it vanishes removes the imbalance almost completely (122 % → 0.3 %).
2. **Tilt alignment has a cost, and it is a good target for learning.** When the pad crosses a
   burr, the ridge produces a moment too, and the alignment turns the pad away from it. This
   makes the removal along the path less even (CV 1.7 % → 2.2 %). A fixed gain cannot avoid
   this: higher gains centre the pressure faster but react more to burrs (scanned 0.25–4×).
   The residual policy now gets the alignment gain as an action.
3. **The foam takes most of the impact.** With the ball tool, the arm alone produced 25 N
   impacts at 2 cm/s; with the foam pad it stays at 12 N. The flange still keeps the force
   lower and steadier (RMSE −32 %) and allows a 4 cm/s approach without any extra impact.
4. **Material removal shows what force plots miss.** The total force was correct in every
   case above, yet the finish differed a lot. The 2D removal map is the end-of-task quality
   measure.

## Control architecture

```
                 100 Hz                                  1 kHz
 F/T sensor,  ┌────────────┐  Δforce, gains,       ┌───────────────────────────────┐  torques  ┌───────────────┐
 encoders,    │ SAC policy │  tilt-align gain  ─►  │ PI force loop (surface normal) │ ────────► │ iiwa 14       │
 stroke,      └────────────┘  (after contact)      │ + tilt alignment (F/T moment)  │           │ + [flange]    │
 nominal path                                      │ + Cartesian impedance (arm)    │ ◄──────── │ + foam pad    │
                                                   │ + flange force / stroke reg.   │ q,q̇,F/T,s │ (MuJoCo)      │
                                                   └───────────────────────────────┘           └───────────────┘
```

* **Arm** (`iiwa_polish/controller.py`): Cartesian impedance control with separate tangential
  and normal stiffness/damping, orientation control, gravity and Coriolis compensation and a
  nullspace posture task, sent as joint torques (as on the real iiwa through FRI). An outer PI
  loop on the measured normal force (wrist F/T sensor, tared, low-pass filtered) sets the force.
* **Tilt alignment** (`iiwa_polish/task.py`): the contact moment about the pad centre is
  computed from the wrist F/T force and torque (minus the tool's weight, which depends on the
  tool orientation), filtered at 20 Hz, and integrated into a small orientation correction
  (moment → rotation rate, at most 4°). The arm is stiff in rotation (150 Nm/rad) while the foam
  produces at most ~0.4 Nm, so the pad cannot align passively; this outer loop does it.
* **Active contact flange** (`--flange`): housing on the wrist, 0.45 kg sander head on a 25 mm
  slide, force actuator with a 5 ms lag. While approaching, the head is pushed against its
  outer end stop with 2 N; contact is detected when it is pushed in. Then the flange produces
  the force (PI command + gravity compensation of the head − virtual damping), and the arm
  only positions the housing, keeping the head at mid-stroke.
* **Residual policy** (`iiwa_polish/env.py`): 5 actions in [-1, 1] at 50 or 100 Hz — extra
  force (±50 %), two gain scalings (arm: normal stiffness and damping; flange: flange damping
  and stroke-regulation gain, 0.5–2×), approach speed (unused in hybrid mode) and the
  tilt-alignment gain (0.25–4×). An all-zero action is exactly the classical controller. The
  observation contains only signals a real cell has (F/T force and moment, joint encoders,
  flange stroke, nominal path from CAD).
* **Reward**: force-tracking error, quadratic penalty on force spikes above 1.2× the
  reference (in every phase: the impact peaks a few ms *before* contact is detected), contact
  loss, approach time, residual size after contact and action jumps.
* **Training**: Stable-Baselines3 SAC, two hidden layers of 256, 14 parallel environments,
  one gradient update per sample.

## Task, randomization and metrics

Approach the part from 2 cm, establish 10 N contact, then sweep 30 cm sideways over a curved
workpiece at 5 cm/s. Every episode draws new, hidden conditions:

| parameter | training / nominal range | out-of-range test (`--shift`) |
|---|---|---|
| curvature radius | 0.3 – 1.0 m | 0.3 – 1.0 m |
| part pose error (normal / along path) | ±5 mm / ±5 mm | ±8 mm / ±8 mm |
| part tilt (one side higher) | ±2° | ±3° |
| foam compression modulus (pad hardness, wear) | 20 – 60 kPa (10 – 30 N/mm) | 60 – 100 kPa |
| friction coefficient | 0.1 – 0.8 | 0.6 – 1.0 |
| burr / weld seam | 0.3 – 1.5 mm, 50 % of parts | 1 – 2 mm, every part |
| F/T sensor noise (std) | 0.1 – 0.4 N | 0.3 – 0.6 N |

Test parts use seeds that are never used in training, and all controllers see exactly the
same parts and sensor noise, so differences are evaluated pairwise (bootstrap CI of the mean
difference and the share of parts on which one controller is better). Force metrics use the
true contact force from the simulator.

**Foam pad contact** (`iiwa_polish/pad.py`). The pad is a bed of independent springs (a
*Winkler foundation*, the standard model for compliant polishing pads): 150 points of equal
area on the pad face, each pushing back with `a · E/h · (δ + τ·δ̇)` when compressed by δ
(E: foam modulus, h = 10 mm thickness), plus regularized Coulomb friction per point. The sum
of the point forces and moments is applied to the tool body as an external wrench, so the
wrist F/T sensor measures it like a real sensor. Curvature, tilt and burrs change the
pressure distribution by themselves.

**Material removal (Preston's law).** Removal rate ∝ pressure × relative speed; with a
random-orbit sander the relative speed is set by the orbit and nearly constant, so the depth
at a point of the part is the pressure integrated over time. It is accumulated on a 2 mm grid
on the part (1.0 = nominal force spread evenly over the pad width). Metrics on the strip
|u| ≤ 30 mm, without the first and last 5 cm: unevenness along the path (CV), left/right
imbalance (|right − left| / mean of the two 15 mm side bands), share outside ±20 %, least
and most polished spots, and the extra removal on the burr ridge (the ridge itself is left out
of the evenness metrics: removing it is the point of deburring).

![Episode with the flange](docs/images/pad_episode_flange.png)

*One episode with the flange on a part tilted by 2° with a 1 mm burr at t ≈ 5 s. Bottom: at
first contact the pressure centre sits 36 mm off-centre (only the edge of the pad touches);
the tilt alignment turns the tool by 2° within about 0.5 s and the pressure stays centred.*

## Version 1: ball tool

The first version used a 24 mm ball as the polishing tool (single contact point), with MuJoCo
soft contacts and part stiffness from compliant to hard (90 – 5600 N/mm). It is still
available with `--tool ball`, and its results are reproducible. Real sanding cells use flat
pads, which is why version 2 switched to the foam pad.

| (100 test parts) | arm only (two-stage approach) | arm + flange (classical) | arm + flange + RL residual |
|---|---|---|---|
| force RMSE during sweep [N] | 0.45 ± 0.09 | 0.082 ± 0.008 | **0.068 ± 0.006** |
| impact peak at first contact [N] | 14.8 ± 1.2 | 10.3 | 10.3 |
| peak force during sweep (burrs) [N] | 23.6 ± 3.8 | 10.8 ± 0.2 | 10.8 ± 0.2 |
| contact loss during sweep [ms] | 7.3 ± 1.6 | 0 | 0 |
| polishing unevenness (removal CV) | 1.72 % | 1.64 % | **1.43 %** |
| cycle time [s] | 8.08 | **7.45** | **7.45** |

* With the arm alone, transients were limited by physics, not tuning: a 30 kg arm cannot
  follow a 1 mm bump within milliseconds; burr spikes barely changed when the force gains
  were varied by 8×. The active flange (0.3 kg moving mass) removed these limits.
* The RL residual on top of the flange (hybrid mode: classical approach, residual after
  contact) reduced the force error by 17 % [14, 20 %] and the removal unevenness by 13 %
  [10, 15 %] at equal cycle time, paired on the same 100 parts; on out-of-range parts by
  18 % and 14 %. Letting the policy also control the approach made it learn a slow approach
  for no benefit, hence the hybrid mode.

Full tables: [arm only](docs/eval_arm_nominal.md) ·
[flange, nominal](docs/eval_flange_nominal.md) · [flange, out-of-range](docs/eval_flange_shifted.md).
Stored policy: `models/policies/sac_flange_200k` (ball tool, flange, 100 Hz, hybrid).

## Getting started

Python 3.10+ on Linux, Windows or macOS.

```bash
pip install -e ".[rl,dev]"                       # or: pip install -r requirements.txt
pytest -q                                         # 29 fast checks (~1 min)
python scripts/view.py --tilt 2 --burr 0.001 [--flange]          # interactive 3D viewer
python scripts/run_baseline.py --tilt 2 --burr 0.001 [--flange] [--no-align]   # plots in results/

# classical comparison, foam pad (about 15 min each)
python scripts/evaluate.py --episodes 100 --two-stage [--flange] [--shift]

# train the residual policy for the pad (hybrid mode, classical approach at 4 cm/s)
python scripts/train_sac.py --steps 200000 --n-envs 14 --control-hz 100 --flange --rl-after-contact --approach-speed 0.04 --out runs/sac_pad_flange
python scripts/evaluate.py --episodes 100 --flange --two-stage --policy runs/sac_pad_flange/final_model.zip

# version 1 (ball tool) with the stored policy
python scripts/evaluate.py --episodes 100 --flange --two-stage --hybrid --tool ball --policy models/policies/sac_flange_200k/policy.zip
```

Install in editable mode (`-e`): the package loads the robot models from the `models/` folder.
Without the `rl` extra (no PyTorch) the simulation, controllers and tests still work. Use as
many training environments as CPU cores minus two; one PyTorch thread (the default) is fastest
for this small network. Outputs go to `results/` and `runs/`, which are not tracked by Git.

## Repository layout

```
models/
  kuka_iiwa_14/              MuJoCo Menagerie model (BSD-3, unchanged)
  iiwa14_pad.xml             torque-controlled iiwa 14 + orbital sander with 80 mm foam pad + wrist F/T
  iiwa14_pad_flange.xml      same robot with the active contact flange carrying the sander head
  iiwa14_torque.xml, iiwa14_flange.xml   version 1 (ball tool)
  polishing_scene*.xml       cells with the randomized workpiece and burr
  policies/sac_flange_200k/  trained residual policy of version 1 (ball tool)
iiwa_polish/
  geometry.py                workpiece surface (tilt, burr ridge) and path
  controller.py              Cartesian impedance controller, PI force loop
  pad.py                     foam pad contact model (Winkler foundation), 2D removal map
  task.py                    1 kHz simulation, phases, flange control, tilt alignment, randomization
  env.py                     Gymnasium environment for the residual policy (incl. hybrid mode)
  metrics.py                 episode metrics, material removal, CIs, paired comparison
scripts/                     view, run_baseline, train_sac, evaluate
tests/                       pytest checks (incl. regression tests for modelling pitfalls)
docs/                        README images, full evaluation tables
```

## Modelling notes

* **Robot**: MuJoCo Menagerie `kuka_iiwa_14` with position servos replaced by torque motors
  (iiwa 14 R820 torque limits), plus small joint damping and rotor armature.
* **Pad contact outside MuJoCo's solver**: many rigid contact points of a flat disc on a curved
  part are prone to solver artefacts, and MuJoCo has no distributed compliant contact. The
  foam model computes the wrench itself and applies it to the tool body; a test checks that
  the wrist sensor measures it. The orbit of the sander is not simulated (it sets the relative
  speed in Preston's law, see above).
* **Part tilt pivots about the top line of the part**, so the polished strip stays in the path
  plane; a first version tilted about the cylinder axis and shifted the strip sideways.
* **Friction (ball tool)**: normal contact uses MuJoCo soft contacts; sliding friction is
  applied as a regularized Coulomb force at the tool tip. MuJoCo's built-in frictional contact
  made the rigid spherical tip bounce at ~50 Hz while sliding, a simulation artefact.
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
- [x] Version 2: 80 mm foam pad (distributed contact), part tilt, tilt alignment from the F/T
      moment, 2D removal map
- [ ] Residual SAC for the foam pad (incl. tilt-alignment gain); out-of-range evaluation
- [ ] ROS 2 (Jazzy): controller and policy as nodes with `lbr_fri_ros2_stack` /
      `ros2_control`, loop-timing measurements
- [ ] Demo: force arrow and the removal map as a colored trail in the viewer, side-by-side video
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
