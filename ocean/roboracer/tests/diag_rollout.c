/* diag_rollout.c — DIAGNOSTIC (not a pass/fail gate).
 *
 * Question we are answering: is the flat-at--0.96 training a real ENV BUG
 * (obs/reward don't reflect behaviour) or a LEARNING-SIGNAL problem (env is
 * fine, but every rollout returns the same so there is no gradient)?
 *
 * Method: drive the C env directly with several DIFFERENT hand-set action
 * policies and print, per episode: total return, steps survived, max s_norm
 * progress, peak speed. Then dump one straight-driving trace.
 *
 *   - if every policy returns ~ the same  -> obs/reward broken (env bug)
 *   - if returns differ a lot by policy   -> env fine, it's exploration/variance
 *
 * Reuses setup_env() conventions from test_env.c. Build via run_diag.sh.
 */
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "roboracer.h"
#include "fixtures_edt.h"   // EDT_BLOB_PATH

#define OBS_N 26
#define STEP_CAP 2000       // hard cap on c_step calls per episode

/* identical to test_env.c::setup_env (deployment constants) */
static void setup_env(Roboracer *env) {
    memset(env, 0, sizeof(*env));
    if (load_track_blob(env, EDT_BLOB_PATH) != 0) { printf("FATAL blob\n"); exit(1); }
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
    env->tyre.b_r     = tanf((float)M_PI/(2.0f*env->tyre.c_curve)) / 0.16f;
    env->perception.fov = 4.712389f;
    env->perception.max_range = 10.0f;
    env->perception.n_beams = 811;
    env->perception.lidar_dist = env->chassis.lidar_mount_offset;
    env->perception.angle_min = -env->perception.fov / 2.0f;
    env->perception.angle_inc = env->perception.fov / (env->perception.n_beams - 1);
    init_beam_tables(&env->perception);
    env->time = (Timing){ .control_period=67, .lidar_period=67, .odom_period=20, .compute_latency=6 };
    env->reward = (Reward){ .progress=50.0f, .collision=-1.0f, .lap_completion_bonus=1.0f }; // match .ini progress=50
    init(env);
}

/* run one episode with a constant action, return summary by out-params */
static void run_episode(Roboracer *env, float a_delta, float a_v, int randomize,
                        float *ret, int *steps, float *max_s, float *peak_v,
                        int *pos_steps, int trace) {
    c_reset(env);
    *ret = 0; *steps = 0; *max_s = env->observations[0]; *peak_v = -1; *pos_steps = 0;
    float s0 = env->observations[0];
    for (int k = 0; k < STEP_CAP; k++) {
        if (randomize) {
            env->actions[0] = 2.0f*((float)rand()/RAND_MAX) - 1.0f;
            env->actions[1] = 2.0f*((float)rand()/RAND_MAX) - 1.0f;
        } else {
            env->actions[0] = a_delta;
            env->actions[1] = a_v;
        }
        c_step(env);
        *ret += env->rewards[0];
        (*steps)++;
        if (env->rewards[0] > 0) (*pos_steps)++;
        // after a non-terminal step obs reflects current state; on terminal it's
        // already the reset obs, so only sample when not terminal
        if (env->terminals[0] == 0) {
            float s = env->observations[0];
            float v = env->observations[2];
            if (s > *max_s) *max_s = s;
            if (v > *peak_v) *peak_v = v;
            if (trace && (k % 8 == 0))
                printf("    k=%-4d s_norm=%.4f  v_norm=%+.3f  r=%+.4f\n",
                       k, s, v, env->rewards[0]);
        }
        if (env->terminals[0]) break;
    }
    (void)s0;
}

/* standard normal via Box-Muller — replicates the policy's Normal(mean,std) sampling */
static float randn(void) {
    float u1 = ((float)rand()+1.0f)/((float)RAND_MAX+2.0f);
    float u2 = ((float)rand()+1.0f)/((float)RAND_MAX+2.0f);
    return sqrtf(-2.0f*logf(u1)) * cosf(2.0f*(float)M_PI*u2);
}
static inline float clampf(float x){ return x<-1?-1:(x>1?1:x); }

/* one episode driven by a GAUSSIAN policy: a = clamp(mean + std*randn), like PufferLib's
 * decoder (mean from a head, std=exp(logstd)). This is the regime PPO ACTUALLY samples. */
static float run_gauss(Roboracer *env, float mu_d, float mu_v, float std, int *steps_out) {
    c_reset(env);
    float ret = 0; int steps = 0;
    for (int k = 0; k < STEP_CAP; k++) {
        env->actions[0] = clampf(mu_d + std*randn());
        env->actions[1] = clampf(mu_v + std*randn());
        c_step(env);
        ret += env->rewards[0]; steps++;
        if (env->terminals[0]) break;
    }
    if (steps_out) *steps_out = steps;
    return ret;
}

int main(void) {
    Roboracer env; setup_env(&env);
    float obs[OBS_N], act[2], rew[1], term[1];
    env.observations = obs; env.actions = act; env.rewards = rew; env.terminals = term;
    srand(12345);

    /* --- 0. sanity: is the obs vector actually informative? --- */
    c_reset(&env);
    printf("OBS at reset (start pose):\n");
    printf("  s_norm=%.4f r=%.4f v=%.4f yaw=%.4f\n", obs[0], obs[1], obs[2], obs[3]);
    printf("  lidar[4..23]:");
    float lmin=1e9, lmax=-1e9; int lfinite=1;
    for (int i = 4; i < 24; i++) {
        printf(" %+.2f", obs[i]);
        if (!isfinite(obs[i])) lfinite=0;
        if (obs[i]<lmin) lmin=obs[i]; if (obs[i]>lmax) lmax=obs[i];
    }
    printf("\n  lidar finite=%d  spread(max-min)=%.3f  (flat spread => blind agent)\n",
           lfinite, lmax-lmin);
    printf("  prev_delta=%.3f prev_v=%.3f\n\n", obs[24], obs[25]);

    /* --- 1. does return depend on the action policy? --- */
    struct { const char *name; float d, v; int rnd; } pol[] = {
        {"zero      (delta 0,  v cmd 2.0)", 0.0f,  0.0f, 0},
        {"straight  (delta 0,  v cmd 4.0)", 0.0f, +1.0f, 0},
        {"slow      (delta 0,  v cmd 1.0)", 0.0f, -0.5f, 0},
        {"hard-left (delta-max,v cmd 4.0)", -1.0f,+1.0f, 0},
        {"hard-right(delta+max,v cmd 4.0)", +1.0f,+1.0f, 0},
        {"random    (uniform every step) ", 0.0f,  0.0f, 1},
    };
    printf("Return by FIXED policy (if all ~equal -> env bug; if varied -> exploration):\n");
    printf("  %-34s %8s %7s %8s %8s %8s\n", "policy", "return", "steps", "max_s", "peakV", "+steps");
    for (unsigned i = 0; i < sizeof(pol)/sizeof(pol[0]); i++) {
        float ret, max_s, peak_v; int steps, pos;
        run_episode(&env, pol[i].d, pol[i].v, pol[i].rnd, &ret, &steps, &max_s, &peak_v, &pos, 0);
        printf("  %-34s %+8.3f %7d %8.4f %+8.3f %8d\n",
               pol[i].name, ret, steps, max_s, peak_v, pos);
    }

    /* --- 2. trace one straight-driving episode --- */
    printf("\nTrace: straight, v cmd 4.0 (every 8th c_step):\n");
    float ret, max_s, peak_v; int steps, pos;
    run_episode(&env, 0.0f, +1.0f, 0, &ret, &steps, &max_s, &peak_v, &pos, 1);
    printf("  -> return=%+.3f steps=%d max_s=%.4f peakV=%+.3f pos_steps=%d\n",
           ret, steps, max_s, peak_v, pos);

    /* --- 3. GAUSSIAN policy sweep: does the trainer's actual sampling regime
     *        (a = clamp(mean + std*randn)) reproduce the flat -0.90, and how much
     *        does the RETURN VARY across rollouts? Low variance => no advantage. --- */
    printf("\nGaussian-policy batches (N=%d each). 'std' = exp(logstd); Puffer inits logstd=0 -> std=1.\n", 200);
    printf("  %-26s %9s %9s %9s %9s\n", "mean=(d,v)  std", "ret_mean", "ret_std", "ret_min", "ret_max");
    struct { float md, mv, std; } gp[] = {
        {0.0f, 0.0f, 1.0f},   // fresh policy: zero mean, std=1 (Puffer default init)
        {0.0f, 0.0f, 0.5f},   // half std
        {0.0f, 0.0f, 0.2f},   // small std (post-collapse)
        {0.0f, 0.0f, 0.05f},  // near-deterministic: gentle forward
        {0.0f,+0.5f, 0.2f},   // bias toward more speed, small noise
    };
    for (unsigned g = 0; g < sizeof(gp)/sizeof(gp[0]); g++) {
        int N = 200; float sum=0, sum2=0, lo=1e9, hi=-1e9;
        for (int e = 0; e < N; e++) {
            int st; float r = run_gauss(&env, gp[g].md, gp[g].mv, gp[g].std, &st);
            sum += r; sum2 += r*r; if (r<lo) lo=r; if (r>hi) hi=r;
        }
        float m = sum/N; float v = sum2/N - m*m; if (v<0) v=0;
        char lab[40]; snprintf(lab,sizeof lab,"(%.1f,%+.1f)  s=%.2f", gp[g].md, gp[g].mv, gp[g].std);
        printf("  %-26s %+9.3f %9.4f %+9.3f %+9.3f\n", lab, m, sqrtf(v), lo, hi);
    }
    printf("\nKEY: if ret_std ~ 0 for the std=1 row -> every rollout returns the same -> ZERO\n"
           "     advantage -> approx_kl=0 (matches the trainer). If ret_std is large, the env\n"
           "     gives signal and the bug is in the RL plumbing, not exploration.\n");

    return 0;
}
