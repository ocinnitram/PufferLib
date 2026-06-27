/* test_env.c — higher-level env behaviour gate (rung 2).
 *
 * The dynamics gate (test_dynamics.c) proves the per-step physics; the EDT gate
 * (test_edt.c) proves the distance field. This suite covers everything BETWEEN
 * those and the policy — the parts that shape the RL signal and were never
 * tested before:
 *
 *   E1  raytrace()           : beams hit walls (not through them), stay in [-1,1]
 *   E2  get_reward()         : progress/collision/lap sign + scale
 *   E3  check_done()         : on-track vs wall vs off-map collision logic
 *   E4  get_s_norm()         : raceline progress lookup + monotonicity
 *   E5  construct_observation: 26-float obs layout / passthrough
 *   E6  c_step() clamps      : out-of-range actions clipped to [-1,1] in obs
 *
 * Uses the SAME baked track blob as test_edt (EDT_BLOB_PATH). raylib stubbed
 * locally; no pufferlib needed. Build via run_env.sh.
 */
#include <stdio.h>
#include <math.h>
#include <string.h>

#include "roboracer.h"
#include "fixtures_edt.h"   // EDT_BLOB_PATH (+ unused EDT fixtures)

#define ATOL 1e-4f

static int g_fail = 0;
static int g_checks = 0;

static void expect(const char *grp, const char *what, int cond) {
    g_checks++;
    if (!cond) { g_fail++; printf("  \x1b[31mFAIL\x1b[0m %-4s %s\n", grp, what); }
}
static void near(const char *grp, const char *what, float got, float ref, float tol) {
    g_checks++;
    if (fabsf(got - ref) > tol) {
        g_fail++;
        printf("  \x1b[31mFAIL\x1b[0m %-4s %-22s got=% .6g ref=% .6g |err|=%.3g\n",
               grp, what, got, ref, fabsf(got - ref));
    }
}

/* Populate a realistic env from the DEPLOYMENT constants (config/roboracer.ini).
 * Mirrors binding.c::my_init's derived quantities so the env behaves exactly as
 * it does in training. The track blob is loaded here. */
static void setup_env(Roboracer *env) {
    memset(env, 0, sizeof(*env));
    if (load_track_blob(env, EDT_BLOB_PATH) != 0) {
        printf("\x1b[31mFATAL\x1b[0m load_track_blob failed\n");
        exit(1);
    }
    env->num_agents = 1;

    env->chassis = (Chassis){ .m=3.74f, .inertia=0.04712f, .lf=0.15875f, .lr=0.17145f,
        .h=0.074f, .ego_l=0.5f, .ego_w=0.29f, .r_inscribed=0.145f,
        .r_circumscribed=0.289f, .lidar_mount_offset=0.10355f };

    env->limits = (Limits){ .s_min=-0.4189f, .s_max=0.4189f, .sv_min=-3.2f, .sv_max=3.2f,
        .v_switch=7.319f, .a_max=3.48f, .v_min=0.0f, .v_max=4.0f,
        .tau_v=0.118f, .tau_a=0.061f, .t_vd=0.020f, .t_sd=0.060f,
        .tau_delta=0.075f, .tau_delta_dot=0.027f, .steer_gamma=0.622f, .delta_th=0.033f,
        .yaw_max=3.142f, .r_max=2.618f };

    env->tyre = (Tyre){ .mu=0.42f, .c_sf=4.718f, .c_sr=5.4562f, .s=1.20f };
    env->tyre.c_curve = 2.0f*((float)M_PI - asinf(1.0f/env->tyre.s)) / (float)M_PI;
    env->tyre.b_r     = tanf((float)M_PI/(2.0f*env->tyre.c_curve)) / 0.16f;  // alpha_pk

    env->perception.fov = 4.712389f;
    env->perception.max_range = 10.0f;
    env->perception.n_beams = 811;
    env->perception.lidar_dist = env->chassis.lidar_mount_offset;
    env->perception.angle_min = -env->perception.fov / 2.0f;
    env->perception.angle_inc = env->perception.fov / (env->perception.n_beams - 1);
    init_beam_tables(&env->perception);

    env->time = (Timing){ .control_period=67, .lidar_period=67, .odom_period=20, .compute_latency=6 };
    env->reward = (Reward){ .progress=20.0f, .collision=-1.0f, .lap_completion_bonus=1.0f };

    init(env);  // actuator delay-buffer lengths from t_sd/t_vd
}

/* place the car on raceline index i (free-space, faces along the line) */
static void place_on_rline(Roboracer *env, int i) {
    env->state = (State){0};
    env->state.x   = env->track.rline[i*10 + 0];
    env->state.y   = env->track.rline[i*10 + 1];
    env->state.yaw = env->track.rline[i*10 + 4];
}

/* ---- E1: raytrace hits walls, never through them ---- */
static void test_raytrace(void) {
    printf("\nE1  raytrace() beams hit walls (regression: not through them)\n");
    Roboracer env; setup_env(&env);
    float lidar[MAX_BEAMS];
    const int idxs[] = {0, 80, 160, 240, 320, 400};
    int n_hit_total = 0;
    int f0 = g_fail;

    for (int ii = 0; ii < 6; ii++) {
        place_on_rline(&env, idxs[ii]);
        raytrace(&env.state, &env.chassis, &env.track, &env.perception, lidar);

        float cpsi = cosf(env.state.yaw), spsi = sinf(env.state.yaw);
        float ox = env.state.x + env.chassis.lidar_mount_offset * cpsi;
        float oy = env.state.y + env.chassis.lidar_mount_offset * spsi;
        float clear0 = bilinear_sample_edt(&env.track, ox, oy);
        expect("E1", "lidar origin on track (clearance>0)", clear0 > 0.0f);

        for (int b = 0; b < env.perception.n_beams; b++) {
            float nrm = lidar[b];
            if (!isfinite(nrm) || nrm < -1.0001f || nrm > 1.0001f) {
                expect("E1", "beam normalized in [-1,1]", 0); break;
            }
            float range = (nrm + 1.0f) * 0.5f * env.perception.max_range;
            // beam world direction = yaw + (angle_min + b*angle_inc)
            float c = cpsi*env.perception.beam_cos[b] - spsi*env.perception.beam_sin[b];
            float s = spsi*env.perception.beam_cos[b] + cpsi*env.perception.beam_sin[b];

            // lower bound: cannot hit a wall closer than the origin clearance
            if (range < clear0 - 0.06f) {
                expect("E1", "no premature hit (range >= clearance)", 0);
            }
            // through-wall regression: if it claims a hit, that point must be at
            // (or inside) a wall, NOT out in open space.
            if (range < env.perception.max_range * 0.999f) {
                n_hit_total++;
                float hx = ox + range * c, hy = oy + range * s;
                float dhit = bilinear_sample_edt(&env.track, hx, hy);
                if (dhit > 0.15f) {   // open space at the claimed hit => through-wall
                    expect("E1", "hit point is at a wall (not open space)", 0);
                }
            }
        }
    }
    expect("E1", "some beams hit (enclosed track)", n_hit_total > 0);
    printf("  %d beams hit across 6 poses   %s\n", n_hit_total,
           g_fail == f0 ? "\x1b[32mok\x1b[0m" : "\x1b[31mhad failures\x1b[0m");
    unload_track_blob(&env);
}

/* ---- E2: reward sign + scale ---- */
static void test_reward(void) {
    printf("\nE2  get_reward() sign + scale\n");
    Reward r = { .progress=20.0f, .collision=-1.0f, .lap_completion_bonus=1.0f };
    int f0 = g_fail;
    near("E2", "forward progress",      get_reward(&r, 0.01f, NOT_DONE,  false), 0.20f, ATOL);
    near("E2", "backward clamped to 0", get_reward(&r, -0.5f, NOT_DONE,  false), 0.00f, ATOL);
    near("E2", "collision penalty",     get_reward(&r, 0.00f, COLLISION, false), -1.00f, ATOL);
    near("E2", "progress + lap bonus",  get_reward(&r, 0.01f, NOT_DONE,  true),  1.20f, ATOL);
    near("E2", "complete = bonus only", get_reward(&r, 0.00f, COMPLETE,  true),  1.00f, ATOL);
    printf("  %s\n", g_fail == f0 ? "\x1b[32mok\x1b[0m" : "\x1b[31mhad failures\x1b[0m");
}

/* ---- E3: collision detection ---- */
static void test_collision(void) {
    printf("\nE3  check_done() on-track / wall / off-map\n");
    Roboracer env; setup_env(&env);
    int f0 = g_fail;

    place_on_rline(&env, 0);
    expect("E3", "on raceline => NOT_DONE", check_done(&env.state, &env.track, &env.chassis) == NOT_DONE);

    State off = {0}; off.x = 1e6f; off.y = 1e6f;
    expect("E3", "off-map => COLLISION", check_done(&off, &env.track, &env.chassis) == COLLISION);

    // find an interior cell strictly inside a wall (signed EDT < 0) and aim there
    int W = env.track.W, H = env.track.H;
    int found = 0;
    for (int iy = 1; iy < H-1 && !found; iy++)
        for (int ix = 1; ix < W-1 && !found; ix++)
            if (env.track.edt[iy*W + ix] < -0.001f) {
                State w = {0};
                w.x = env.track.origin_x + ix * env.track.res;
                w.y = env.track.origin_y + iy * env.track.res;
                expect("E3", "inside wall => COLLISION",
                       check_done(&w, &env.track, &env.chassis) == COLLISION);
                found = 1;
            }
    expect("E3", "found a wall cell to test", found);
    printf("  %s\n", g_fail == f0 ? "\x1b[32mok\x1b[0m" : "\x1b[31mhad failures\x1b[0m");
    unload_track_blob(&env);
}

/* ---- E4: raceline progress lookup ---- */
static void test_progress(void) {
    printf("\nE4  get_s_norm() lookup + monotonic\n");
    Roboracer env; setup_env(&env);
    int f0 = g_fail;

    int idxs[] = {0, 100, 300};
    for (int k = 0; k < 3; k++) {
        int i = idxs[k];
        place_on_rline(&env, i);
        int ndx = i;
        float s = get_s_norm(&env.state, &env.track, &ndx);
        near("E4", "s_norm == rline s at point", s, env.track.rline[i*10 + 3], 1e-3f);
        expect("E4", "nearest index is the point", ndx == i);
    }
    // s_norm increases along the line (away from the wrap at the end)
    int mono = 1;
    for (int i = 0; i < 50; i++)
        if (env.track.rline[(i+1)*10 + 3] <= env.track.rline[i*10 + 3]) mono = 0;
    expect("E4", "s_norm monotonic increasing along line", mono);
    printf("  %s\n", g_fail == f0 ? "\x1b[32mok\x1b[0m" : "\x1b[31mhad failures\x1b[0m");
    unload_track_blob(&env);
}

/* ---- E5: observation construction ---- */
static void test_observation(void) {
    printf("\nE5  construct_observation() 26-float layout\n");
    Roboracer env; setup_env(&env);
    float obs[26]; memset(obs, 0, sizeof(obs));
    env.observations = obs;
    int f0 = g_fail;

    Observation o = {0};
    o.odom.s_norm = 0.11f; o.odom.r_norm = 0.22f; o.odom.v_norm = 0.33f; o.odom.yaw_norm = 0.44f;
    o.prev_delta = 0.55f; o.prev_v = 0.66f;
    for (int i = 0; i < MAX_BEAMS; i++) o.lidar[i] = i * 0.001f;

    construct_observation(&env, &o);

    near("E5", "obs[0] s_norm",   obs[0], 0.11f, ATOL);
    near("E5", "obs[1] r_norm",   obs[1], 0.22f, ATOL);
    near("E5", "obs[2] v_norm",   obs[2], 0.33f, ATOL);
    near("E5", "obs[3] yaw_norm", obs[3], 0.44f, ATOL);
    float stride = env.perception.n_beams / (float)NUM_LIDAR_DOWNSAMPLE;
    for (int b = 0; b < NUM_LIDAR_DOWNSAMPLE; b++)
        near("E5", "obs lidar subsample", obs[4 + b], o.lidar[(int)(b * stride)], ATOL);
    near("E5", "obs[24] prev_delta", obs[24], 0.55f, ATOL);
    near("E5", "obs[25] prev_v",     obs[25], 0.66f, ATOL);
    printf("  %s\n", g_fail == f0 ? "\x1b[32mok\x1b[0m" : "\x1b[31mhad failures\x1b[0m");
    env.observations = NULL;  // don't let unload touch our stack buffer
    unload_track_blob(&env);
}

/* ---- E6: c_step action clamps ---- */
static void test_clamps(void) {
    printf("\nE6  c_step() clamps out-of-range actions into obs\n");
    Roboracer env; setup_env(&env);
    float obs[26], act[2], rew[1], term[1];
    env.observations = obs; env.actions = act; env.rewards = rew; env.terminals = term;
    int f0 = g_fail;

    c_reset(&env);

    // way past +1: stored prev-action obs must clamp to +1, and the step must
    // not have early-terminated (which would reset prev_delta_norm to 0).
    env.actions[0] = 5.0f; env.actions[1] = -3.0f;
    c_step(&env);
    near("E6", "prev_delta clamped to +1", env.act.prev_delta_norm, 1.0f, ATOL);
    near("E6", "prev_v clamped to -1",     env.act.prev_v_norm,    -1.0f, ATOL);
    expect("E6", "step did not early-terminate", env.tick > 0);

    // way below -1
    env.actions[0] = -9.0f; env.actions[1] = 4.0f;
    c_step(&env);
    near("E6", "prev_delta clamped to -1", env.act.prev_delta_norm, -1.0f, ATOL);
    near("E6", "prev_v clamped to +1",     env.act.prev_v_norm,      1.0f, ATOL);

    int finite = 1;
    for (int i = 0; i < 26; i++) if (!isfinite(obs[i])) finite = 0;
    expect("E6", "all 26 obs finite after steps", finite);
    printf("  %s\n", g_fail == f0 ? "\x1b[32mok\x1b[0m" : "\x1b[31mhad failures\x1b[0m");

    env.observations = NULL; env.actions = NULL; env.rewards = NULL; env.terminals = NULL;
    unload_track_blob(&env);
}

/* ---- E7: lap-wrap counting + COMPLETE terminal ---- */
static void test_lap_counting(void) {
    printf("\nE7  c_step() finish-line wrap -> lap count / COMPLETE\n");
    Roboracer env; setup_env(&env);
    float obs[26], act[2], rew[1], term[1];
    env.observations = obs; env.actions = act; env.rewards = rew; env.terminals = term;
    int f0 = g_fail;
    int last = env.track.n_rline - 1;

    // Single wrap: car sits at the start (s_norm~0) but we tell the env its
    // PREVIOUS progress index was the last raceline point (s_norm~1). The first
    // odom tick sees ds = s_now - s_prev ~ -1 < -0.5 => finish-line crossing.
    c_reset(&env);
    env.rl_ndx = last;
    env.tick = 0;
    env.current_lap = 0;
    env.actions[0] = 0.0f; env.actions[1] = -1.0f;   // v_cmd=0 -> stays put, no crash
    c_step(&env);
    expect("E7", "wrap increments current_lap 0->1", env.current_lap == 1);
    expect("E7", "single lap is not terminal", env.terminals[0] == 0);
    expect("E7", "lap-completion bonus paid", env.rewards[0] > 0.9f);

    // Final wrap: one lap short of the finish -> wrapping triggers COMPLETE,
    // which sets the terminal and resets (so we assert via the terminal flag).
    c_reset(&env);
    env.rl_ndx = last;
    env.tick = 0;
    env.current_lap = LAPS_TO_FINISH - 1;
    env.actions[0] = 0.0f; env.actions[1] = -1.0f;
    c_step(&env);
    expect("E7", "completing final lap => terminal", env.terminals[0] == 1);

    printf("  %s\n", g_fail == f0 ? "\x1b[32mok\x1b[0m" : "\x1b[31mhad failures\x1b[0m");
    env.observations = NULL; env.actions = NULL; env.rewards = NULL; env.terminals = NULL;
    unload_track_blob(&env);
}

int main(void) {
    printf("roboracer env behaviour tests\n");
    printf("=============================\n");
    test_raytrace();
    test_reward();
    test_collision();
    test_progress();
    test_observation();
    test_clamps();
    test_lap_counting();
    printf("\n-----------------------------\n");
    if (g_fail == 0) printf("\x1b[32mALL PASSED\x1b[0m (%d checks)\n", g_checks);
    else             printf("\x1b[31m%d / %d checks FAILED\x1b[0m\n", g_fail, g_checks);
    return g_fail ? 1 : 0;
}
