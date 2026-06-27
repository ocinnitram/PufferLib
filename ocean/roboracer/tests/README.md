# Roboracer dynamics tests — rung 1 (numeric gate)

The faithfulness gate from `docs/HANDOFF.md` §5: confirm the C dynamics match
the thesis Python *before* training. Replaces the lost `/tmp/conv_study.py`.

## Run
```bash
bash ocean/roboracer/tests/run.sh
```
No raylib / pufferlib needed — `raylib.h` here is a local no-op stub and the
build deliberately omits the real raylib include path, so the dynamics compile
standalone.

## How it works
`reference.py` is the **single source of truth**. numba / f110_gym aren't
installed, so it can't `import` the thesis — instead it copies the pure-math
bodies *verbatim* from the authoritative sources (`vehicle_model_patch.py`,
`actuator_patch.py`, f110_gym `dynamic_models.py`, `simulator_params.yaml`),
computes expected outputs in float64, and writes them into `fixtures.h`.
`test_dynamics.c` includes the user's `roboracer.h` + `fixtures.h`, runs the
same cases in float32, and checks against the baked expectations.

Tolerance: `|err| <= 1e-3 + 1e-4*|ref|` (atol floors f32 noise; rtol scales
with derivatives that span O(1)..O(100)).

## Suites
Three independent gates, each with its own runner:

| Runner | Suite | Covers |
|---|---|---|
| `run.sh`     | `test_dynamics.c` | rung 1: per-step physics vs thesis |
| `run_edt.sh` | `test_edt.c`      | track blob load + signed-EDT sampling |
| `run_env.sh` | `test_env.c`      | rung 2: raytrace, reward, collision, progress, obs, clamps |

Run all three:
```bash
bash ocean/roboracer/tests/run.sh && \
bash ocean/roboracer/tests/run_edt.sh && \
bash ocean/roboracer/tests/run_env.sh
```

## Dynamics checks (test_dynamics.c)
- **T1 `dynamics()`** — per-state derivative vs `_dynamics_with_lagged_forces`.
  Held tire forces are fed in as `z.fy_f/fy_r` (the test does not check the
  relaxation derivative — see note below). Covers low-speed (kinematic) and
  high-speed (dynamic/Kamm/saturation) branches.
- **T2 `get_inputs()`** — actuator cascade vs `better_pid`, dt pinned to 1 ms.
- **T3 `rk4_step()`** — integrator self-convergence, 1 ms vs 0.1 ms over 1 s.
- **T4 full-trajectory C-vs-thesis** — runs the C per-tick loop (`get_inputs` +
  `rk4_step`, carrying `fy` as RK4 states) against `reference.py`'s
  `thesis_trajectory` (Euler-lag forces OUTSIDE RK4, the thesis scheme) for a
  0.5 s steer+accel hold into the slip regime. Compares pose at 5 checkpoints
  (yaw angularly, since thesis wraps `[0,2π)` and C wraps `[-π,π]`). Gate
  `TRAJ_TOL = 5 mm`. **Observed drift: 0.037 mm** — the two tyre-lag schemes are
  empirically equivalent at 1 ms.

## EDT checks (test_edt.c)
- **H1** blob header round-trips; **H2** bilinear matches numpy at 6652 pts;
  **H3** every raceline point reads clearance > 0; **H4** off-map → −1.0 sentinel.

## Env checks (test_env.c)
- **E1 `raytrace()`** — beams stay in `[-1,1]`, never report a hit in open
  space (the through-wall regression), and never hit closer than the origin
  clearance. ~4.8k beams across 6 poses.
- **E2 `get_reward()`** — progress scale, backward→0 clamp, collision/lap signs,
  COMPLETE = bonus with no collision penalty.
- **E3 `check_done()`** — on-track→NOT_DONE, interior wall cell→COLLISION,
  off-map→COLLISION.
- **E4 `get_s_norm()`** — lookup returns the raceline `s_norm`, picks the nearest
  index, monotonic along the line.
- **E5 `construct_observation()`** — 26-float layout / passthrough + lidar
  subsample stride.
- **E6 `c_step()` clamps** — out-of-range actions clip to `[-1,1]` in the stored
  prev-action obs; step does not spuriously terminate; all obs finite.
- **E7 lap counting** — forces a finish-line wrap (`s_norm` ~1 → ~0) by seeding
  `rl_ndx` at the last raceline point with the car at the start: asserts
  `current_lap` increments, the lap-completion bonus is paid, a single lap is
  not terminal, and wrapping the final lap (`LAPS_TO_FINISH`) trips COMPLETE.

## Current findings (2026-06-26)
- **All three suites green**: dynamics 47/47, EDT 6664/6664, env 59/59.
- **FIXED — the spurious `cos(beta)` is gone.** The low-speed branch now uses
  `v*cos(psi)`, `v*sin(psi)`, `v/lwb*tan(delta)` (roboracer.h `vehicle_dynamics_ks`,
  ~L437). T1 — which previously FAILED on this — now passes. Pose update matches
  the thesis f110 `vehicle_dynamics_ks`.
- **PASS** — dynamic-branch force/moment balance (all 4 cases, 7 comps each).
- **PASS** — actuator cascade (`get_inputs`).
- **PASS** — RK4 convergence: 0.058 mm / 1 s (thesis aim ~0.02 mm).
- **PASS** — raytrace no longer shoots through walls (E1 regression for the
  off-map-vs-wall-penetration fix).

## Relaxation-lag scheme (RESOLVED — was a known scope gap)
The tyre **relaxation lag** is integrated differently between the two ports: the
thesis Euler-steps `F_yf/F_yr` once per dt *outside* RK4 (held constant across
substages, `lag_alpha` clamped to 1); the C treats `fy_f/fy_r` as RK4 states and
re-targets the steady state at each substage. This was flagged as a structural
divergence "needing a design decision before a full-trajectory test is
meaningful."

T4 now **measures** it: over a 0.5 s slip-regime maneuver the schemes drift by
**0.037 mm / 9e-5 rad / 1.7e-6 m/s**. Decision: **keep the C's RK4-state scheme.**
It is continuous-time-consistent and the divergence from the thesis is ~3 orders
of magnitude below the 5 mm regression gate — i.e. empirically equivalent at the
1 ms physics step. No change to `roboracer.h` warranted.

## Remaining scope notes
- T4 is a single open-loop maneuver, not an exhaustive trajectory sweep; it is a
  *regression* gate (catches a reintroduced `cos(beta)`-class bug), not a proof
  of equivalence across all states.
- E7 exercises the wrap arithmetic by seeding `rl_ndx`, not by physically driving
  three laps — the per-lap dynamics are covered by T1–T4, the wrap logic by E7.
