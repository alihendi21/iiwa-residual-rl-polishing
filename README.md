# Residual RL for Force-Controlled Robotic Polishing (KUKA LBR iiwa 14)

[![tests](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml/badge.svg)](https://github.com/alihendi21/iiwa-residual-rl-polishing/actions/workflows/tests.yml)

A classical Cartesian impedance / force controller for robotic surface finishing,
extended with a **residual reinforcement-learning policy (SAC)** that adapts the
controller online. Simulated in **MuJoCo** at 1 kHz; ROS 2 integration
(KUKA `lbr_fri_ros2_stack`) is the next milestone.

![Polishing cell](docs/images/scene.png)

> **Status: work in progress.** The simulation, the classical baseline, the
> evaluation protocol and the RL training pipeline are done. RL training runs
> and their results follow (see [Roadmap](#roadmap)). All numbers below are from
> simulation.

## Why this problem

Polishing, grinding and deburring need a constant contact force on parts whose
exact pose, stiffness and surface defects are not known in advance. A
well-tuned force controller handles steady sliding very well, but transients
remain hard:

* **first contact**: the arm's momentum produces a force spike when it meets the part;
* **burrs / weld seams**: a 1 mm bump at 5 cm/s causes spikes of several times the
  reference force followed by brief loss of contact;
* **unknown conditions**: part pose errors of a few mm, stiffness from compliant pads to
  hard metal, friction coefficients from 0.1 to 0.8.

The idea of *residual* RL is to keep the classical controller (safe, interpretable,
already good) and let a policy learn only a correction on top of it. An all-zero
residual is exactly the baseline.

## Control architecture

```
                 50 Hz                                  1 kHz
 F/T sensor,  ┌────────────┐  Δf_ff, k_n scale,   ┌──────────────────────────────┐  joint    ┌──────────┐
 encoders ──► │ SAC policy │  d_n scale, v_app ──►│ PI force loop (surface normal)│ torques ─►│ iiwa 14  │
 nominal path └────────────┘    (residual)        │ + Cartesian impedance         │           │ (MuJoCo) │
                                                  │ + gravity/Coriolis comp.      │◄──────────│          │
                                                  │ + nullspace posture           │  q, q̇, F/T└──────────┘
                                                  └──────────────────────────────┘
```

* **Classical layer** (`iiwa_polish/controller.py`): Cartesian impedance control with
  separate tangential and normal stiffness/damping, orientation control, gravity and
  Coriolis compensation and a nullspace posture task, sent as joint torques (as on the
  real iiwa through FRI). An outer PI loop on the measured normal force (wrist F/T
  sensor, tared, low-pass filtered) adds a force feed-forward along the surface normal.
* **Residual policy** (`iiwa_polish/env.py`): 4 actions in [-1, 1] at 50 Hz —
  extra force feed-forward (±50 %), normal stiffness and damping scaling (0.5–2×), and
  approach-speed scaling (0.35–2.8×). The observation contains only signals a real cell
  has (F/T sensor, joint encoders, nominal path from CAD); no ground truth.
* **Reward**: force-tracking error, penalties for force spikes, contact loss,
  approach time (cycle time) and action jumps.

## Task and domain randomization

Approach the part from 2 cm, establish 10 N contact, then sweep 30 cm sideways over
a curved workpiece at 5 cm/s. Every episode draws new, hidden conditions:

| parameter | range |
|---|---|
| curvature radius | 0.3 – 1.0 m |
| part pose error (normal / along path) | ±5 mm / ±5 mm |
| contact stiffness (MuJoCo time constant 5–40 ms) | ~90 – 5600 N/mm |
| friction coefficient | 0.1 – 0.8 |
| burr / weld seam (50 % of episodes) | 0.3 – 1.5 mm high, random position |
| F/T sensor noise (std) | 0.1 – 0.4 N |

## Baseline results

Classical controller alone, 50 randomized test episodes (test seeds are never used
for training), mean ± 95 % CI. Force metrics use the true contact force from the
simulator, not the sensor signal.

| metric | classical baseline |
|---|---|
| force RMSE during sweep [N] | 0.44 ± 0.13 |
| share of sweep within ±20 % of 10 N | 99.6 % |
| impact peak at first contact [N] | 25.6 ± 3.6 |
| peak force during sweep (burrs) [N] | 23.2 ± 5.4 |
| contact loss during sweep [ms] | 7.1 ± 2.3 |
| approach time [s] | 1.03 |
| max. lateral path error [mm] | 0.38 |

Steady-state force tracking is already very good; the gap is in the transients
(impact ≈ 2.5× the reference force, burr spikes, contact loss). That is what the
residual policy is trained on. The impact peak depends mostly on approach speed
(stiff part: 10 N at 0.5 cm/s, 48 N at 2 cm/s, 90 N at 4 cm/s), so the policy has to
trade cycle time against impact force; stiffness/damping scaling alone barely changes it.

![Baseline episode](docs/images/baseline_episode.png)

*Baseline on a stiff part with a 1 mm burr: impact spike at first contact (t ≈ 1 s),
spike and short loss of contact at the burr (t ≈ 5 s).*

## Getting started

Python 3.10+ on Linux, Windows or macOS.

```bash
pip install -e ".[rl,dev]"                       # or: pip install -r requirements.txt
pytest -q                                         # 8 fast checks (~10 s)
python scripts/run_baseline.py --burr 0.001 --stiff   # one episode + plot in results/
python scripts/view.py --burr 0.001               # interactive 3D viewer
python scripts/evaluate.py --episodes 50          # baseline statistics
python scripts/train_sac.py --steps 300000 --n-envs 4
python scripts/evaluate.py --episodes 100 --policy runs/sac_residual/final_model.zip
python scripts/evaluate.py --episodes 100 --policy runs/sac_residual/final_model.zip --shift
```

Install in editable mode (`-e`): the package loads the robot models from the `models/`
folder of the repository. Without the `rl` extra (no PyTorch) the simulation, baseline
and tests still work. Scripts write their outputs to `results/` and `runs/`, which are
not tracked by Git.

`--shift` evaluates on conditions outside the training ranges (stiffer part, larger
pose errors, higher friction, burrs in every episode, more sensor noise).

## Repository layout

```
models/
  kuka_iiwa_14/           MuJoCo Menagerie model (BSD-3, unchanged)
  iiwa14_torque.xml       torque-controlled iiwa 14 + polishing tool + wrist F/T sensor
  polishing_scene.xml     cell with the randomized workpiece and burr
iiwa_polish/
  geometry.py             workpiece surface and path
  controller.py           Cartesian impedance controller, PI force loop
  task.py                 1 kHz simulation, phases, randomization, friction model, logging
  env.py                  Gymnasium environment for the residual policy
  metrics.py              episode metrics, mean ± 95 % CI
scripts/                  run_baseline, view, train_sac, evaluate
tests/                    pytest checks (incl. regression tests for contact handling)
docs/                     images for this README, baseline evaluation table
.github/workflows/        runs the tests on every push
pyproject.toml            package definition and dependencies
```

## Modelling notes

* **Robot**: MuJoCo Menagerie `kuka_iiwa_14` with position servos replaced by torque
  motors (iiwa 14 R820 torque limits), plus small joint damping and rotor armature.
* **Friction**: normal contact uses MuJoCo soft contacts; sliding friction is applied
  as a regularized Coulomb force at the tool tip. MuJoCo's built-in frictional contact
  (condim 3) made the rigid spherical tip bounce at ~50 Hz while sliding, a simulation
  artefact rather than real chatter.
* **Collision midphase disabled**: the workpiece is resized and moved at every reset,
  and MuJoCo's precomputed per-body bounding volumes would then miss contacts. A
  regression test checks for it.
* **No sim-to-real claim**: everything here is simulation. The KUKA ROS 2 stack has the
  same torque interface, so the controller structure carries over; real-robot results
  would need hardware.

## Roadmap

- [x] Week 1 — MuJoCo cell, classical baseline, randomization, metrics, Gymnasium env, SAC pipeline
- [ ] Week 2 — full SAC training, residual vs. baseline on nominal and shifted conditions,
      ablations (which residual channels matter, with/without randomization),
      a stronger hand-tuned baseline (two-stage approach speed)
- [ ] Week 3 — ROS 2 (Jazzy): controller and policy as nodes with `lbr_fri_ros2_stack`
      / `ros2_control`, loop-timing measurements, demo video
- [ ] Later — material-removal model for deburring, tests on a real iiwa

## References

* A. Ranjbar et al., *Residual Feedback Learning for Contact-Rich Manipulation Tasks with
  Uncertainty*, IROS 2021, arXiv:2106.04306
* E. Cramer, L. Jäschke, S. Trimpe, *CHEQ-ing the Box: Safe Variable Impedance Learning for
  Robotic Polishing*, arXiv:2501.07985
* T. Johannink et al., *Residual Reinforcement Learning for Robot Control*, ICRA 2019
* M. Huber et al., *LBR-Stack: ROS 2 and Python Integration of KUKA FRI for Med and IIWA
  Robots*, JOSS 9(103), 2024
* MuJoCo Menagerie, Google DeepMind

## License

Code: MIT (see `LICENSE`). The robot model in `models/kuka_iiwa_14` is from MuJoCo
Menagerie and keeps its BSD-3-Clause license.
