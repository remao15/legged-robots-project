# Stairs: summary of runs and findings (notebook 03)

Status: 2026-12-07. Seed 42 only so far.

## 1. Setup shared by every run

- Go2, mjlab + rsl_rl PPO, 4096 envs, **1000 iterations** (~33 min on a V100), policy 50 Hz, episodes 20 s.
- Terrain: 10 rows (step height 0 to 20 cm) x 2 columns (`stairs_down` pyramid, `stairs_up` inverted pyramid).
  Curriculum `terrain_levels_vel`: promote if the robot reaches the edge or walks > 6 m, demote if it walks
  < half the commanded distance. Robots that clear the last level are sent back to a random level.
- Commands: forward only (`rel_forward_envs=1.0`), vx in [0.3, 0.8] m/s, vy = wz = 0.
- **Evaluation** (`evaluate_stairs` in notebook 03): 200 robots (100 up, 100 down), constant command vx = 0.5,
  every row at the same difficulty (0.5 = ~10 cm steps, 1.0 = 20 cm steps), first episode only, 20 s, seed 42,
  deterministic policy. Success = terrain edge reached (5.7 m from the start), fall = failure termination,
  stuck = neither after 20 s, progress = fraction of the way to the edge, lateral = max sideways
  distance from the start line. Also: fall type (tipping = bad_orientation, body contact = base_contact),
  mean body height above the feet, mean nose-down angle.
- Re-running the same evaluation (same seed) changes results by 2-6 points (GPU simulation is not bit-exact):
  differences below ~5 points are not meaningful.

## 2. Baseline (`2026-12-07_03-12-07_baseline`, seed 42)

Rewards: track_linear_velocity 1.0, track_angular_velocity 0.5, vertical_velocity -0.1, flat_orientation -0.4,
action_rate -0.01, joint_torques_l2 -2e-4, feet_air_time 0.03, joint_power -5e-4, joint_acc_l2 -2.5e-7.
Observations: flat-terrain terms + terrain scan (54 rays), with noise on the actor.

**Training curves**
- Curriculum mean peaks at ~7.2 (it. ~480), then settles at ~6.0. Falls (bad_orientation, base_contact) are high
  between it. 200 and 480, then drop sharply after it. 500.
- Reading: robots pile up on levels 8-9 and fall, then learn to clear them; robots that clear level 9 are recycled
  to a random level, so the mean drops to ~6 (= value expected if every level is cleared) while the policy improves.
- At it. 999: terrain edge ~86 % of episode ends, time-out ~12 %, falls ~2 %.

**Evaluation (vx = 0.5)**

| Model | Steps | Direction | Success | Fall | Stuck | Progress | Lateral max | Time to edge |
|---|---|---|---|---|---|---|---|---|
| model_500 | ~10 cm | down | 0 % | 0 % | 100 % | - | 0.16 m | - |
| model_500 | ~10 cm | up | 0 % | 0 % | 100 % | - | 2.9 m | - |
| model_500 | 20 cm | down | 0 % | 6 % | 94 % | - | 0.7 m | - |
| model_500 | 20 cm | up | 0 % | 9 % | 91 % | - | 1.7 m | - |
| model_999 | ~10 cm | down | 100 % | 0 % | 0 % | 99.5 % | 1.3 m | 15.5 s |
| model_999 | ~10 cm | up | 48 % | 0 % | 52 % | 97.5 % | 5.3 m | 19.3 s |
| model_999 | 20 cm | down | 89 % | 2 % | 9 % | 96.9 % | 3.0 m | 17.4 s |
| model_999 | 20 cm | up | 4 % | 1 % | 95 % | 90.4 % | 5.0 m | 19.6 s |

**Viewer observations (model_999)**
- Climbing: natural-looking gait, but strongly diagonal.
- After climbing (flat top): "crawling", very short steps, body close to the ground.
- Descending: the hind legs drag (brake), almost in line with the body, the front legs catch the body.
  Looks odd but works (89 % at 20 cm).

**Findings**
1. model_999 is far better than model_500: the efficiency vs climbing trade-off hypothesis is rejected.
2. Descending works, **climbing is the weak point** (4 % at 20 cm). Visual impression said the opposite.
3. Very large sideways drift when climbing (~5 m for a 5.7 m edge): robots go off at 45 deg or more, and the ones
   that succeed arrive just before 20 s.
4. Dragging the hind legs is "free" for our reward (it measures motor power, not foot friction), but risky
   on a real robot (feet catching step edges, wear, depends on the simulated friction).
5. Climbing robots are not blocked: they cover 90-97 % of the way but run out of time. Consistent with the
   diagonal path (~8 m instead of 5.7 m): the heading drift is the main suspect.

## 3. Experiment A: heading command

Question: *does correcting the heading drift improve climbing?*
Single change: `heading_command=True`, target heading 0 (start direction). The yaw-rate command becomes
1.0 x (target heading - current heading), clipped to [-1, 1] rad/s, instead of always 0. Rewards unchanged.
Prediction: lateral drift drops. If success up also rises, the drift was a defect. If it drops, the diagonal
was a climbing strategy.

Run: `2026-12-07_18-33-04_heading` (seed 42). Evaluated with the heading controller on (`keep_heading_control=True`).

| Steps | Direction | Variant | Success | Fall | Stuck | Progress | Lateral max | Time to edge |
|---|---|---|---|---|---|---|---|---|
| ~10 cm | up | baseline | 48 % | 0 % | 52 % | 97.5 % | 5.3 m | 19.3 s |
| ~10 cm | up | heading | 100 % | 0 % | 0 % | 99.5 % | 0.6 m | 15.2 s |
| 20 cm | up | baseline | 4 % | 1 % | 95 % | 90.4 % | 5.0 m | 19.6 s |
| 20 cm | up | heading | 100 % | 0 % | 0 % | 99.5 % | 0.3 m | 15.3 s |
| ~10 cm | down | baseline | 100 % | 0 % | 0 % | 99.5 % | 1.3 m | 15.5 s |
| ~10 cm | down | heading | 42 % | 1 % | 57 % | 95.3 % | 0.2 m | 18.9 s |
| 20 cm | down | baseline | 89 % | 2 % | 9 % | 96.9 % | 3.0 m | 17.4 s |
| 20 cm | down | heading | 67 % | 28 % | 5 % | 80.5 % | 0.4 m | 17.7 s |

**Posture check (20 cm, model_999, second evaluation run)**

| Variant | Direction | Success | Fall | by tipping | by body contact | Body height above feet | Nose-down |
|---|---|---|---|---|---|---|---|
| baseline | down | 87 % | 2 % | 2 % | 0 % | 17.6 cm | 1.4 deg |
| heading | down | 61 % | 29 % | 29 % | 0 % | 24.5 cm | 3.6 deg |
| baseline | up | 3 % | 1 % | 0 % | 1 % | 23.9 cm | -7.8 deg |
| heading | up | 99 % | 1 % | 0 % | 1 % | 29.3 cm | -10.0 deg |

**Training curves:** after it. ~600, time-outs drop (~0.25 vs ~0.75) and terrain edge rises (~6 vs ~5.2);
falls and curriculum levels similar. Reward curves look lower for heading, but episode sums are divided by
the max episode length (20 s): shorter episodes (edge reached sooner) give smaller sums, so they are not
directly comparable between variants.

**Viewer (heading):** no more diagonal, climbing looks even smoother, no more crawling on the flat top, body kept
high. Descent slower with small steps, legs still rub. Descent looked similar to the eye, but see the falls.

**Findings**
1. Climbing is solved: 4 % -> 99-100 % at 20 cm, drift 5 m -> 0.3 m, edge reached in ~15 s instead of ~19.6 s.
   The drift was a defect when climbing.
2. Descending got worse: at 20 cm, 87-89 % -> 61-67 % success and falls 2 % -> 28-29 %; at ~10 cm many robots
   run out of time (57 %, at 95 % progress).
3. Interpretation: the diagonal had opposite roles. Defect when climbing (longer path), but possibly a safety
   strategy when descending (legs reach the lower step one after the other). The eye missed the falls.
4. Overall at 20 cm (mean of up and down): ~84 % vs ~47 % for the baseline.
5. Single seed: differences are far above the evaluation noise, but seeds 1 and 2 are still needed.
6. The heading policy keeps its body ~7 cm higher when descending (+40 %), and all its descent falls are
   tipping over (bad_orientation), none body contact. Consistent with the hypothesis: higher centre of mass
   and no more hind legs used as a brake -> tips forward. But two things changed at once (body height and
   straight descent), so the cause is not isolated.
7. No posture-related reward was changed, so the posture change is unexplained: to check with seed 1
   before trying to fix the descent.

## 4. Experiment B: foot-slip penalty (1000 iterations, heading controller on)

Question: *the descent falls come with dragging hind legs: does penalizing foot slip help?*
Single change vs heading: `feet_slip` penalty.

- `2026-12-10_20-01-38_noslip` (weight -0.5): failed. Stuck at curriculum level 0 until it. ~600, started
  recovering, stopped at ~728. A large unbounded penalty makes ending the episode (falling) the cheapest option.
- `2026-12-10_20-23-28_noslip_0.1` (weight -0.1), model_999, heading controller on:

| Steps | Direction | baseline | heading | noslip_0.1 |
|---|---|---|---|---|
| ~10 cm | down | 100 % | 41 % | 100 % |
| ~10 cm | up | 48 % | 100 % | 100 % |
| 20 cm | down | 85 % | 64 % (29 % falls) | 36 % (64 % tipping falls, nose-down 6.8 deg) |
| 20 cm | up | 5 % | 100 % | 100 % |

Hind-foot slip: 7.3 / 10.7 cm/s (heading 13.6 / 16.6). Slip halved, but 20 cm descent much worse:
the dragging hind legs were acting as a brake.

**Controller ON/OFF test (noslip_0.1):** ON: 100 % at ~10 cm. OFF (yaw-rate command forced to 0):
0 % everywhere, robots turn 157-175 deg. The heading controller was hiding a strong yaw bias.

## 5. Change of rules (2026-12-11)

- Notebook 01 says `max_iterations=500  # DO NOT INCREASE`. Group decision: runs already done at 1000 are kept,
  **all new runs use 500 iterations**.
- Notebook 03: forward locomotion only (vy = wz = 0). Group decision: **assume the heading controller is not
  allowed**. It stays in the notebook, but every evaluation from here on is done **without** it.
- Checked with grep: the only written rules are `max_iterations` and "do not change `ang_vel_z`". Section 3.2
  *recommends* (does not require) keeping the PPO parameters.
- New priority: go straight without a controller, and cross step edges with the deterministic policy at 500 it.

## 6. Diagnosis at 500 iterations (no controller)

- Baseline checkpoints at ~10 cm (down / up): model_500 0 / 0 %, 600 59 / 0 %, 700 100 / 24 %,
  800 100 / 17 %, 900 100 / 15 %. Up drift 5.4-5.5 m, 66-83 deg.
- Baseline model_500 at ~10 cm with Gaussian noise added to the actions (0 / 0.3 / 0.5):
  down 0 / 66 / 99 %, up 0 / 31 / 98 %. **The deterministic policy freezes at the first step edge;
  the exploration noise is what carries it over during training.**

## 7. Experiments D-I (500 iterations, seed 42, no controller, deterministic evaluation)

| Run | Change | ~10 cm down / up | 20 cm down / up | Max yaw | Note |
|---|---|---|---|---|---|
| D `02-55-38_yaw_0.5` | baseline + heading_alignment +0.5 (exp, no heading obs) | 0 / 0 % | 0 / 0 % | 8-21 deg | barely moves (progress 6-13 %) |
| E `04-00-33_std0.5` | baseline + init_std 0.5 | 0 / 0 % | 0 / 0 % | - | std rises back to ~0.55; first try crashed (NaN obs, it. 366) |
| F `04-26-01_touchdown` | `feet_air_time` -> `feet_air_time_touchdown` 0.5 (thr 0.15 s) | 53 / 3 % | 30 / 2 % | 29-77 deg | moves well, drifts 1.5-5.2 m |
| G `04-48-58_straight` | F + heading obs (sin/cos yaw) + heading_alignment +0.5 | 0 / 0 % | 0 / 0 % | 7-10 deg | straight, but over-cautious (tiny steps) |
| H `05-18-16_straight_pen` | F + heading obs + penalty -0.5 (1 - exp(-yaw^2/0.25)) | 0 / 0 % | 0 / 0 % | 6-9 deg | straight; progress 44 / 78 % |
| H + action noise 0.3 | (evaluation only) | 100 / 100 % | 99 / 0 % | 8-10 deg | the policy CAN walk, it relies on noise |
| I `05-50-04_straight_pen_ent` | H + entropy_coef 0.01 -> 0.003 | **100 / 100 %** | 87 / 0 % | 6-9 deg | std 0.5 -> 0.25, smoother actions |

**Findings**
1. Without seeing its heading, the policy cannot correct drift (D). The heading observation fixes it (G, H).
2. A positive per-step reward (D, G) acts as a survival bonus: the robot becomes over-cautious.
   A bounded penalty equal to 0 when aligned (H) does not.
3. An unbounded penalty (noslip -0.5, flat 3a) teaches the robot to fall on purpose.
4. The deterministic freeze is caused by the policy relying on exploration noise. Lowering `entropy_coef`
   lets the std shrink during training (0.5 -> 0.25), and the mean action alone becomes decisive (H -> I:
   0 % -> 100 % at ~10 cm, the only change).
5. I fails to climb 20 cm: 96 % falls by body contact, legs touch the steps 19 % of the time.

## 8. Common base with Rémi (2026-12-11)

Rémi's values (dev branch) adopted for everything except the rewards, via `to_common_base(cfg)`:
vx in [0.3, 0.6]; observation noise ang. vel. ±0.2, joint vel. ±1.5, terrain scan ±0.05 (the values of
Rudin et al.); reset x, y ±0.25 m, z 0-0.03 m, roll/pitch ±0.05; base CoM offset x, y ±2.5 cm, z ±3 cm.
Kept from our side: heading observation + bounded penalty, entropy_coef 0.003.
All runs below are evaluated in the common-base environment.

| Run | ~10 cm down / up | 15 cm down / up | 20 cm down / up | Max lateral | Note |
|---|---|---|---|---|---|
| I (old base) | 100 / 99 % | 100 / 99 % | 99 / 0 % (88 % falls) | 0.1-0.5 m | robust to the extra noise |
| base_I `06-52-02_base_I` | 100 / 99 % | 100 / 100 % | 87 / 0 % (92 % stuck) | 0.2-1.05 m | nose up ~23 deg when stuck |
| base_J `07-03-22_base_J` | 100 / 98 % | 100 / 99 % | 94 / 0 % (84 % stuck) | 0.25-0.9 m | base_I + Rémi's energy weights (torques -1e-4, power -2.5e-4) |

(`07-23-35_base_I` is an accidental run with only model_0: select runs that contain model_499.pt.)

**Findings**
1. Up to 15 cm, both directions are solved (~100 %), with no controller and realistic sensor noise.
2. The remaining wall is climbing 20 cm: robots no longer fall, they stay stuck with the front legs on the
   upper step. Stuck still earns 37 % of the velocity-tracking reward (exp(-0.5^2 / 0.25)), which may make
   trying not worth the fall risk.
3. base_I and base_J are within evaluation noise; base_J is kept as reference (simpler common base).

## 9. Running / to do

- [ ] K (`base_K`): base_J + track_linear_velocity std sqrt(0.25) -> sqrt(0.125) (being stuck pays 13 % instead of 37 %).
- [ ] L (`base_L`): base_J without `vertical_velocity` (the notebook asks whether it makes sense when climbing).
- [ ] Seeds 1 and 2 for the final configuration.
- [ ] Notebook clean-up ([ANSWER] cells, every number from an executed cell), videos, best run log folder
      (without model_0.pt).