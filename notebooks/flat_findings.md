# Flat terrain: summary of runs and findings (for notebook 02)

Status: 2026-12-04. Variant runs are **seed 42 only** so far; seeds 1 and 2 are still to be trained.
All numbers come from quick analysis scripts (not yet from `metrics.py`), so treat them as
reference values to check against once `metrics.py` is implemented.

## 1. Setup shared by every run

- Go2, mjlab + rsl_rl PPO, 4096 envs, **500 iterations**, policy 50 Hz, physics 200 Hz, episodes 20 s.
- Commands: vx, vy ∈ [−1, 1] m/s, ωz ∈ [−1, 1] rad/s, resampled every 10 s, 10 % standing robots (`rel_standing_envs=0.1`).
- Actor (45 dims) has no base linear velocity; critic = actor obs + base linear velocity.
- **Evaluation** (`collect_rollouts`, name `command_grid`, checkpoint `model_499`): grid vx, vy, ωz ∈ {−1, 0, 1}
  (27 commands) × 10 robots × 10 s, eval seed 42 for every run.
- "At rest" metrics use the zero command (0, 0, 0) and ignore the first 2 s (settling), so they cover 8 s.

## 2. Baseline v2 (frozen, git tag `baseline_flat_v1`)

Reward terms (9): track_linear_velocity 1.0, track_angular_velocity 0.5 (std √0.25), vertical_velocity −1.0,
flat_orientation −1.0, action_rate −0.01, joint_torques_l2 −2e-4, joint_power −5e-4, joint_acc_l2 −2.5e-7,
feet_air_time 0.03 (project version, window 0.05–0.3 s, gated at command > 0.1).

| Run folder | Seed |
|---|---|
| `2026-12-03_02-08-02_baseline` | 42 |
| `2026-12-03_15-42-18_baseline` | 1 |
| `2026-12-03_16-17-33_baseline` | 2 |

**Walking (range over the 3 seeds)**

| Metric | Value |
|---|---|
| Survival | 98.9–100 % (falls only on 3-axis commands with lateral + turn) |
| Lin. velocity error, 1-axis / 2-axis / 3-axis commands | 0.091–0.101 / 0.160–0.165 / 0.216–0.226 m/s |
| Yaw-rate error, 1-axis / all | 0.033–0.036 / 0.043–0.050 rad/s |
| Gait | trot (FL–RR, FR–RL in phase), 3.59–3.71 steps/s per foot, stance ≈ 120 ms, swing ≈ 150–160 ms, duty ≈ 0.44 |
| All 4 feet in the air | 4.4–5.5 % of the time |
| Mechanical power (moving) / CoT | 54–56 W / 0.050–0.053 |
| Peak GRF (p99) | 1.49–1.54 × body weight |

**At rest (zero command)**

| Metric | s42 | s1 | s2 |
|---|---|---|---|
| Steps after settling (10 robots, 8 s) | 9 | 40 | 0 |
| Time with all 4 feet down | 99.7 % | 44 % | 100 % |
| Position drift | 0.5 cm | 1.3 cm | 0.3 cm |
| Yaw rotation in 8 s (mean / max) | 3.6° / 7.9° | 2.8° / 5.7° | 10.0° / 11.7° |
| Mean distance from default pose (per joint) | 0.15 rad | 0.16 rad | 0.18 rad |
| Load on the heavier diagonal (vertical GRF share) | 77 % | 72 % | 53 % |

**Main limitation:** the robot stops stepping (mostly), but slowly rotates (≈ 0.4–1.2 °/s), creeps,
and rests in an asymmetric pose with most of its weight on one diagonal ("diagonal freeze").
This is a known issue of velocity-tracking policies (legged_gym ships a `stand_still` term, mjlab uses `variable_posture`).

**Tuning history before the freeze (for the 2.1 discussion):** the Rudin-style touchdown air-time reward gave
continuous foot tapping at rest; adding `joint_acc_l2` was what stopped the stepping at rest and smoothed the gait.

## 3. Controlled experiment (1.5): standing-still rewards

Question: *can a reward term make the robot stand truly still at zero command, without hurting walking and turning?*
Every variant = baseline v2 + **one** added term, everything else identical (checked by diffing `params/env.yaml`).

### 3a. Preliminary: negative velocity penalty at standstill (moved to `logs/flat_tuning/`)

`joint_vel_at_standstill`: −w · Σ|q̇|, active only when the command total ≤ 0.1.

| Weight | Result |
|---|---|
| −0.1 (`2026-12-04_00-38-31_add_stand_still_vel`) | **Collapse**: 0/10 robots survive the zero command (they fall on purpose), tracking reward 0.69 |
| −0.02 (`2026-12-04_00-56-38_add_stand_still_vel`) | No benefit at rest (creep and rotation not better), gait slightly worse |

Explanation: during training the action noise (std ≈ 0.4–0.7) makes even a "standing" robot move, so the
penalty makes the standing return negative, and falling (episode ends, no more penalty) becomes the better option.
Lesson: use a **positive, bounded** reward instead.

### 3b. Main experiment: positive gated posture reward, sensitivity on the weight

`posture_at_standstill` (in `src/lr_project/mdp/rewards.py`): w · exp(−mean((q − q_default)²) / 0.25²), only when
command total ≤ 0.1. Weights 0.05 / 0.1 / 0.25 / 0.5.

| Run folder (seed 42) | Weight |
|---|---|
| `2026-12-04_19-44-08_posture_pilot_0.05` | 0.05 |
| `2026-12-04_19-17-53_posture_pilot_0.1` | 0.1 |
| `2026-12-04_18-52-04_posture_pilot_0.25` | 0.25 |
| `2026-12-04_18-31-35_posture_pilot` | 0.5 |

(Planned rename on gnoto to `..._posture_0.05`, `_0.1`, `_0.25`, `_0.5` so that seeds share the variant name.)

| Metric | Baseline v2 (3 seeds) | 0.05 | 0.1 | 0.25 | 0.5 |
|---|---|---|---|---|---|
| Survival | 98.9–100 % | 100 % | 97.8 % (6/10 fall on turn +1) | 99.3 % | 100 % |
| Lin. error, 1-axis | 0.091–0.101 | 0.101 | 0.106 | 0.102 | 0.110 |
| Yaw error, 1-axis | 0.033–0.036 | 0.036 | 0.045 | 0.055 | 0.070 |
| Turn in place +1 / −1 reached | ≈ 1.0 / ≈ −1.0 | 0.99 / −0.99 | 0.95 (falls) / −1.02 | 1.00 / −0.94 (bobbing) | 0.87 (shuffling, slipping) / −1.03 |
| Rest: steps after settling | 0–40 | 55 | 54 | 9 | 0 |
| Rest: yaw rotation in 8 s (mean) | 2.8–10° | 3.6° | 2.3° | **1.2°** | 2.7° |
| Rest: distance from default pose | 0.15–0.18 rad | 0.10 | 0.13 | 0.07 | **0.06** |
| Rest: heavier diagonal | 53–77 % | 76 % | 68 % | 60 % | 69 % |

Findings (single seed, to confirm with seeds 1 and 2):
- 0.05 is too weak: behaves like the baseline.
- 0.25–0.5 make the pose much closer to the default and the robot stiller, **but turning in place degrades**
  (shuffling and slipping, bobbing, or falls) and yaw tracking gets 60–100 % worse.
- Even with near-symmetric joint angles, the **load stays on one diagonal**: the reward constrains angles, not forces.
- Proposed mechanism: with an on/off gate, (0, 0, 0) and turning in place (0, 0, ±1) look almost identical to the
  policy but require opposite behaviours, so the policy must learn a sharp mode switch, which leaks into turning.

### 3c. Follow-up: always-on posture reward (mjlab `variable_posture`)

`2026-12-04_20-10-19_mj_pose` (seed 42): baseline v2 + `mjlab.tasks.velocity.mdp.variable_posture`, weight 0.5,
std (hip, thigh / calf) = 0.1 / 0.15 when command total < 0.05, 0.3 / 0.6 otherwise. Never switches off.

| Metric | Baseline v2 (3 seeds) | mj_pose |
|---|---|---|
| Survival | 98.9–100 % | 100 % |
| Lin. error 1-axis / 3-axis | 0.091–0.101 / 0.216–0.226 | **0.090 / 0.212** |
| Yaw error, 1-axis | 0.033–0.036 | 0.038 |
| Turn in place +1 / −1 | ≈ 1.0 / ≈ −1.0 | 1.01 / −1.01, most stable of all runs |
| Learning speed (episode length at iteration 50) | ≈ 285 (s42) | **887** |
| Steps/s per foot, stance / swing | 3.59–3.71, ≈ 120 / 150 ms | **4.19**, 103 / 135 ms |
| All 4 feet in the air | 4.4–5.5 % | 8.7 % |
| Action rate, Σ τ², CoT | 0.61–0.67, 160–173, 0.050–0.053 | **0.97, 213, 0.065** |
| Peak GRF (p99) | 1.49–1.54 | 1.33 |
| Rest: steps / 4 feet down | 0–40 / 44–100 % | 0 / 100 % |
| Rest: rotation in 8 s / drift | 2.8–10° / 0.3–1.3 cm | 4.1° / 2.1 cm |
| Rest: distance from default pose / heavier diagonal | 0.15–0.18 rad / 53–77 % | 0.05 rad / 79 % |

Findings:
- Without the on/off switch, **turning is no longer damaged**, which supports the mode-switch explanation.
- Cost: the gait is pulled toward the default pose (0.09 vs 0.17 rad while walking), giving shorter, quicker
  steps, +50 % action rate and +25 % energy.
- Rotation and diagonal loading at rest are **not** fixed: they seem independent of posture terms.

## 4. Overall conclusions so far

1. Baseline v2 is the best overall compromise (natural, efficient trot, good tracking); its standing is imperfect but
   this is common in the literature.
2. Every standing fix tried costs something else:
   negative penalty → falls; gated posture → turning in place; always-on posture → gait quality and energy.
3. None fixes the slow rotation or the uneven diagonal load at rest. Possible next steps: a term on base velocity or
   foot slip at rest, symmetry augmentation (Mittal et al., ICRA 2024), or a separate stand mode at deployment.

## 5. To do

- [ ] Seeds 1 and 2 for each posture weight (and for mj_pose if it is kept in the analysis).
- [ ] Rename the posture runs so each weight has one variant name.
- [ ] Implement `metrics.py` and recompute these numbers in notebook 02 (mean ± range over seeds).

## References

- Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep RL", CoRL 2021 (legged_gym, `stand_still` term).
- mjlab velocity task, `variable_posture` (`mjlab/tasks/velocity/mdp/rewards.py`, Go1 config).
- Margolis & Agrawal, "Walk These Ways", CoRL 2022 (gait-conditioned policies step in place at zero command).
- Mittal et al., "Symmetry Considerations for Learning Task Symmetric Robot Policies", ICRA 2024.
- Henderson et al., "Deep Reinforcement Learning that Matters", AAAI 2018 (seeds and variance).
