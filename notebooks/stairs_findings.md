# Stairs: summary of runs and findings (notebook 03)

Status: 2026-12-11. Seed 42 for every run, except the seed checks (sections 11 and 12).
Code of every run: `notebooks/03_stairs.ipynb` (one function per experiment, phases 1 to 6).

## 0. The path in one table

Goal: walk forward up and down 10, 15 and 20 cm stairs. Success = % of robots that reach the end of the terrain.

| Step | Question | Answer | Section |
|---|---|---|---|
| Baseline (1000 it.) | Does the configuration of 3.1 cross stairs? | Descends well, but climbs diagonally: 4 % up at 20 cm | 2 |
| A, B (1000 it.) | Does steering straight help? | Heading controller: climb 4 -> 100 %, but worse descent, and it hides a turning bias (0 % when switched off) | 3, 4 |
| Rules | - | 500 iterations max, no heading controller | 5 |
| Diagnosis | Why does the 500-it. baseline stop at the edges? | It crosses steps only with its exploration noise | 6 |
| D to I | Walk straight without the controller | Heading observation + bounded penalty; entropy 0.01 -> 0.003 makes the deterministic policy decisive | 7 |
| base_I, J, K | Same base as Rémi | 10 and 15 cm solved both ways; 20 cm up: 0 % | 8, 9 |
| M to M6, N, O, P | Can rewards unlock the 20 cm climb? | No (10 variants, even 1000 it.); M4 most robust | 9 |
| Q1 to Q5 | Leg collisions, more exploration | Entropy 0.006 (Q3): first 20 cm climb (98 %), but timid descent; 1 seed out of 3 | 10, 11 |
| R1, R2, R3 | Explore, then lower the entropy (annealing) | Descent fixed; the climb needs 600 it. (R3: 6/6 tests) | 12 |
| Final choice | | R2 within the rule; R3 if 600 it. are accepted | 13 |

## 1. Setup shared by every run

- Go2, mjlab + rsl_rl PPO, 4096 envs, policy 50 Hz, episodes 20 s. Baseline, heading and noslip: 1000 iterations
  (~33 min on a V100); every run from section 5 on: **500 iterations** (group rule, see section 5).
- Terrain: 10 rows (step height 0 to 20 cm) x 2 columns (`stairs_down` pyramid, `stairs_up` inverted pyramid).
  Curriculum `terrain_levels_vel`: promote if the robot reaches the edge or walks > 6 m, demote if it walks
  < half the commanded distance. Robots that clear the last level are sent back to a random level.
- Commands: forward only (`rel_forward_envs=1.0`), vx in [0.3, 0.8] m/s ([0.3, 0.6] from section 8), vy = wz = 0.
- **Evaluation** (`evaluate_stairs` in notebook 03): 200 robots (100 up, 100 down), constant command vx = 0.5,
  every row at the same difficulty (0.5 = ~10 cm steps, 1.0 = 20 cm steps), first episode only, 20 s, seed 42,
  deterministic policy. Success = terrain edge reached (5.7 m from the start), fall = failure termination,
  stuck = neither after 20 s, progress = fraction of the way to the edge, lateral = max sideways
  distance from the start line. Also: fall type (tipping = bad_orientation, body contact = base_contact),
  mean body height above the feet, mean nose-down angle. Added later: foot slip, hind feet on the ground
  (`hind_ground_%`), thigh/hip/calf touching the terrain (`leg_touch_%`), largest heading deviation
  (`max_yaw_deg`), and an `action_noise` option (Gaussian noise on the actions, to mimic training).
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
5. Single seed: differences are far above the evaluation noise. Not repeated with other seeds, because the heading
   controller was abandoned (section 5).
6. The heading policy keeps its body ~7 cm higher when descending (+40 %), and all its descent falls are
   tipping over (bad_orientation), none body contact. Consistent with the hypothesis: higher centre of mass
   and no more hind legs used as a brake -> tips forward. But two things changed at once (body height and
   straight descent), so the cause is not isolated.
7. No posture-related reward was changed, so the posture change is unexplained. Not investigated further, since
   the heading controller was abandoned (section 5).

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

## 9. Rewards to climb 20 cm steps (500 iterations, entropy 0.003, common base)

K `07-45-24_base_K` = base_J + track_linear_velocity std sqrt(0.25) -> sqrt(0.125): being stuck now pays 13 %
of the tracking reward instead of 37 %. Every other run of this section starts from K.

| Run | Change vs K | ~10 cm d / u | 15 cm d / u | 20 cm down | 20 cm up | Max lateral | Note |
|---|---|---|---|---|---|---|---|
| K | - | 100 / 99 % | 100 / 100 % | 97 % | 0 % (34 % falls, 66 % stuck, progress 36 %) | 0.52-0.66 m | straightest; tries more than J (more falls, fewer stuck) |
| M `08-37-28_base_M` | + penalty if a moving foot is < 8 cm above the terrain (-0.2) | - | - | - | - | - | collapsed: robots stop stepping (progress 2 %, ~50 % body-contact falls) |
| M2 `09-08-54_base_M2` | + positive clearance reward +0.1 (target 8 cm) | 100 / 100 % | 100 / 100 % | 97 % | 0 % (45 % falls) | up to 1.28 m | feet higher but fidgets (reward grows with foot speed) |
| N `09-39-31_base_N` | flat_orientation -> terrain_orientation -0.4 (plane fitted on the scan) | 98 / 100 % | 100 / 100 % | 92 % | 0 % (90 % stuck) | 0.67-0.96 m | body-contact falls 31 -> 0 %, nose -27.5 deg, leg touch 26 % |
| M3 `10-05-17_base_M3` | + clearance reward v2 +0.2 (target 12 cm, swing feet only, bounded) | 100 / 100 % | 100 / 100 % | 99 % | 0 % (21 % falls, progress 20 %) | 0.65-0.95 m | |
| **M4** `10-16-50_base_M4` | M3 + foot acceleration penalty -1e-6 (Rémi's idea) | 100 / 98 % | 100 / 100 % | **100 %** | 0 % (4 % falls, 96 % stuck, progress 39 %) | 0.83-1.04 m | most robust, lowest foot slip, leg touch 35 % at 20 cm up |
| O `10-49-04_base_O` | action scale thigh/calf 0.65 -> 0.8 | 100 / 99 % | 100 / 98 % | 95 % | 0 % | up to 1.48 m | |
| P `11-00-22_base_P` | N + M3 + leg splay -0.1 + trot sync -0.05 | 100 / 99 % | 100 / 100 % | 97 % | 0 % (17 % falls) | 0.91-1.26 m | leg touch in descent < 1 % |
| M4_1000 `11-26-48_base_M4_1000` | M4, **1000 iterations** (control run) | 100 / 100 % | 100 / 100 % | 100 % | 0 % (97 % stuck) | 0.55-0.62 m (down) | hind feet on the ground 82 %: stops at the step |
| M5 `12-04-41_base_M5` | M4 with adaptive clearance target (obstacle ahead + 5 cm) | 100 / 100 % | 100 / 100 % | 98 % | 0 % (progress 40 %) | 0.76-1.16 m | leg touch 63 % (legs pushed against the riser) |
| M6 `12-24-04_base_M6` | M5, clearance weight 0.5 + terrain_orientation -0.1 | 100 / 100 % | 100 / 100 % | 100 % | 0 % (12 % falls) | 0.77-1.05 m | fastest (10.9 s) |

L (no `vertical_velocity`) was not run as such; see Q5 in section 10.

**Findings**
1. Ten reward variants, all 0 % at 20 cm up: robots reach the first step and stop.
2. Doubling the iterations (M4_1000) does not help: with entropy 0.003, the 500-iteration budget is not what
   blocks the 20 cm climb. (The 1000-iteration heading run did climb, but with the heading controller, the old base
   and entropy 0.01.) With more exploration (0.006), the budget does matter: section 12.
3. Penalizing a low swing foot (M) penalizes stepping itself: the robot stops stepping. Positive bounded terms are
   safer than penalties.
4. M4 (foot acceleration penalty) is the most robust variant: 100 % everywhere except 20 cm up, few falls.
5. `mdp.sensors_acc_norm` is buggy (subtracts gravity on foot index 2 instead of the z axis, wrong output shape):
   we use `mdp.sensors_acc_l2`.

## 10. Leg collisions and exploration (Q, 500 iterations)

Q1 = M4 without `feet_clearance` (it overlaps with feet_air_time_touchdown) + `leg_collision`
(`any_contacts_penalty` on thighs, hips and calves, -0.3, bounded: pressing a leg against the step costs more than
the 0.13 earned by standing still). Q2 = Q1 with flat_orientation -> terrain_orientation -0.4.
Q3 = Q2 with entropy_coef 0.003 -> 0.006. Q4 = Q3 + tracking weight 1.0 -> 1.5. Q5 = Q3 without vertical_velocity.

| Run | Entropy | ~10 cm d / u | 15 cm d / u | 20 cm down | 20 cm up | Max lateral |
|---|---|---|---|---|---|---|
| Q1 `12-53-48` | 0.003 | 100 / 100 % | 100 / 100 % | 93 % (7 % falls) | 0 % (42 % falls, 58 % stuck) | 0.28-0.75 m |
| Q2 `13-37-12` | 0.003 | 100 / 100 % | 96 / 100 % | 96 % | 0 % (93 % stuck) | 0.27-0.80 m |
| **Q3** `13-48-43` | **0.006** | 16 / 99 % | 38 / 100 % | 43 % (11 % falls, 46 % stuck) | **98 %** | 0.64-0.89 m |
| Q4 | 0.006 | 16 / 93 % | 25 / 100 % | 12 % (57 % falls) | 0 % (82 % stuck) | 0.20-1.02 m |
| Q5 `15-16-17` | 0.006 | 49 / 99 % | 63 / 100 % | 30 % (48 % falls) | 0 % (95 % stuck) | **0.21-0.51 m** |

(`13-05-07_base_Q2` is a partial run stopped by a GPU out-of-memory error: select runs that contain model_499.pt.)

**Findings**
1. **Q3 is the first policy that climbs 20 cm steps (98 %).** Q2 and Q3 have identical rewards: only the
   entropy coefficient changed. Q3's policy std stays at ~0.42 at the end of training (~0.24 for the 0.003 runs):
   it kept exploring and found the climbing motion. Leg touch while climbing 20 cm: 3 % (M4: 35 %).
2. Q3 descends slowly: few falls, but robots reach only 87-92 % of the way in 20 s (time to edge 18-19 s,
   vs ~13 s for Q2). Hypothesis: as in section 7 (H vs I), it learned to step down *with* its exploration noise
   and hesitates with the deterministic policy. Confirmed in section 11 (check 1).
3. Q4 (faster tracking) descends worse and no longer climbs. Q5 descends better at 10-15 cm and drifts the least
   of all runs, but tips over at 20 cm down and no longer climbs.
4. With entropy 0.006, 1 run out of 3 climbs 20 cm steps: the climb may be fragile, or seed luck.
   **Seeds 1 and 2 of Q3 decide whether it is reproducible** (section 11).

## 11. Q3: seed check and action-noise check

**Seeds** (same configuration, seeds 1 and 2 for both the environment and the network; ranges = two evaluations):

| Run | ~10 cm d / u | 15 cm d / u | 20 cm down | 20 cm up |
|---|---|---|---|---|
| Q3 seed 42 `13-48-43` | 17-18 / 98-100 % | 36-38 / 99-100 % | 49-50 % | **95-99 %** |
| Q3 seed 1 `16-21-12_base_Q3_seed1` | 55-60 / 99-100 % | 44-47 / 99 % | 54-60 % (tipping falls) | 0 % |
| Q3 seed 2 `16-32-44_base_Q3_seed2` | 99 / 99-100 % | 89-90 / 100 % | 80 % | 0 % |

**Check 1: Q3 with Gaussian noise 0.4 added to its actions** (close to its training std of ~0.42):

| Steps | Direction | Noise 0 | Noise 0.4 |
|---|---|---|---|
| ~10 cm | down | 16 % (time to edge 19.2 s) | **100 %** (10.9 s) |
| 20 cm | down | 43 % | **97 %** |
| 20 cm | up | 99 % | 76 % (24 % falls) |

**Findings**
1. The 20 cm climb is **not reproducible**: 1 seed out of 3. Entropy 0.006 makes it possible, not certain.
2. Seeds 1 and 2 also descend poorly with the deterministic policy: the slow descent comes with entropy 0.006,
   not with seed 42.
3. Check 1 confirms the hypothesis of section 10: Q3 learned to step down **with** its exploration noise.
   With that noise it descends perfectly. Its mean action alone is too timid (robots stuck, not falling).

## 12. Entropy annealing (R)

Idea: keep Q3's exploration (0.006) to learn, then train 100 more iterations with less entropy, so the policy std
shrinks and the mean action becomes decisive. The runs are started from a Q3 checkpoint with `resume_from`
(actor and critic weights, including the std; optimizer and iteration counter restart, so the last checkpoint is
`model_99.pt`).

| Run | Start from | Then | Total | ~10 cm d / u | 15 cm d / u | 20 cm down | 20 cm up |
|---|---|---|---|---|---|---|---|
| Q3 `13-48-43` | - | - | 500 | 19 / 100 % | 37 / 100 % | 50 % (36 % stuck) | 98 % |
| R1 `17-00-23_base_R1` | Q3 model_400 | 100 it., entropy 0 | 500 | 99 / 100 % | 100 / 100 % | 98 % | 0 % |
| R2 `17-02-46_base_R2` | Q3 model_400 | 100 it., entropy 0.003 | 500 | 100 / 100 % | 99-100 / 100 % | 95-98 % | 0 % (98 % stuck) |
| **R3** `17-24-23_base_R3_600` | Q3 model_499 | 100 it., entropy 0.003 | **600** | **100 / 100 %** | **100 / 100 %** | **99 %** | **100 %** |

Details (same evaluation as the table): time to edge, sideways drift and heading drift.

| Run | Time to edge | Max lateral | Max yaw |
|---|---|---|---|
| Q3 | 15.5-19.2 s | 63-91 cm | ~11.7 deg |
| R2 | 12.1-13.7 s | 45-65 cm | ~10 deg |
| R3 | 12.1-12.9 s | 32-50 cm | ~7.8 deg |

**Iteration test (Q3 checkpoints, 20 cm steps):**

| Checkpoint | 20 cm up | 20 cm down |
|---|---|---|
| model_300 | 0 % | 72 % |
| model_400 | 0 % (82 % stuck) | 9 % |
| model_499 | 98 % | 50 % |

**Findings**
1. Annealing fixes the descent: 100 iterations at entropy 0 or 0.003 bring it back to 95-100 % at every height.
2. R1 and R2 lose the 20 cm climb because they start from model_400, and **Q3 learns to climb 20 cm steps only
   between iterations 400 and 499**. Within 500 iterations, there is no room for both exploring and annealing.
3. R3 (500 + 100 iterations) is the **only policy that passes all 6 tests**, and it is also the fastest and the
   straightest of all runs without controller. It is outside the 500-iteration rule, and seed 42 only (seeds 1 and
   2 of Q3 never learned to climb, so annealing them cannot give a climb).
4. A drift remains even for R3: 30-50 cm sideways and ~8 deg over 5.7 m.
5. R2 seed check (`base_R2_seed1`, `base_R2_seed2`, from Q3 seeds 1 and 2 model_400): cells ready in phase 6,
   not run yet.

## 13. Final choice

- **Within the group rule (500 iterations): R2.** 95-100 % down at every height and up to 15 cm; 0 % up at 20 cm
  (it stops in front of the step, it does not fall). Pending: its seed check.
- **R3 (600 iterations)** is the best policy (6/6 tests), but it breaks the 500-iteration rule. To decide with the
  group (and the TA if needed): final policy, or control run shown next to R2.
- Story for the report: rewards alone (10 variants) did not unlock the 20 cm climb; more exploration did (Q3, but
  1 seed in 3), at the cost of a timid deterministic descent; lowering the exploration at the end (annealing)
  fixes the descent.

## 14. To do

- [ ] Run the R2 seed check (notebook phase 6), then the results table of 3.4.
- [ ] Group decision on R3 (600 iterations); ask the TA if needed.
- [ ] Videos for the slides: baseline (diagonal climb), heading (straight climb), M4 (stops at 20 cm),
      Q3 or R3 (20 cm climb), R2.
- [ ] Log folder of the final run without model_0.pt.
- [ ] Tell Rémi: the foot acceleration idea made M4 the most robust variant; `mdp.sensors_acc_norm` is buggy.