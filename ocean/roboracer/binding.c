/* Binding: tells Python/PyTorch the shapes & dtypes of the shared buffers,
 * and how to construct/log the env. This is where the "data corruption /
 * NaN loss" bugs come from if the numbers here disagree with roboracer.h.
 *
 *   OBS_SIZE     = number of elements in ONE agent's observation
 *   NUM_ATNS     = number of action heads
 *   ACT_SIZES    = discrete options per head (here: 5 = noop/up/down/left/right)
 *   OBS_TENSOR_T = obs dtype. ByteTensor matches `unsigned char* observations`.
 *                  Use FloatTensor if you switch obs to float.
 */
#include "roboracer.h"
#define OBS_SIZE 26          // odom(4) + lidar(20) + prev_action(2). UPDATE if obs layout changes.
#define NUM_ATNS 2           // steer, speed
#define ACT_SIZES {1,1}      // two continuous heads
#define OBS_TENSOR_T FloatTensor

#define Env Roboracer
#include "vecenv.h"

// Called once per env instance at construction. Pull config from the .ini here.
void my_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;

    // limits (get_inputs + normalisation)
    env->limits.s_min = dict_get(kwargs, "s_min")->value;
    env->limits.s_max = dict_get(kwargs, "s_max")->value;
    env->limits.sv_min = dict_get(kwargs, "sv_min")->value;
    env->limits.sv_max = dict_get(kwargs, "sv_max")->value;
    env->limits.v_switch = dict_get(kwargs, "v_switch")->value;
    env->limits.a_max = dict_get(kwargs, "a_max")->value;
    env->limits.v_min = dict_get(kwargs, "v_min")->value;
    env->limits.v_max = dict_get(kwargs, "v_max")->value;
    env->limits.tau_v = dict_get(kwargs, "tau_v")->value;
    env->limits.tau_a = dict_get(kwargs, "tau_a")->value;
    env->limits.t_vd = dict_get(kwargs, "t_vd")->value;
    env->limits.t_sd = dict_get(kwargs, "t_sd")->value;
    env->limits.tau_delta = dict_get(kwargs, "tau_delta")->value;
    env->limits.tau_delta_dot = dict_get(kwargs, "tau_delta_dot")->value;
    env->limits.steer_gamma = dict_get(kwargs, "steer_gamma")->value;
    env->limits.delta_th = dict_get(kwargs, "delta_th")->value;
    env->limits.yaw_max = dict_get(kwargs, "yaw_max")->value;
    env->limits.r_max = dict_get(kwargs, "r_max")->value;

    // chassis (integrator, RK4, collision)
    env->chassis.m = dict_get(kwargs, "m")->value;
    env->chassis.inertia = dict_get(kwargs, "i")->value;
    env->chassis.lf = dict_get(kwargs, "lf")->value;
    env->chassis.lr = dict_get(kwargs, "lr")->value;
    env->chassis.h = dict_get(kwargs, "h")->value;
    env->chassis.ego_l = dict_get(kwargs, "ego_l")->value;
    env->chassis.ego_w = dict_get(kwargs, "ego_w")->value;
    env->chassis.r_circumscribed = dict_get(kwargs, "r_circumscribed")->value;
    env->chassis.r_inscribed = dict_get(kwargs, "r_inscribed")->value;
    env->chassis.lidar_mount_offset = dict_get(kwargs, "lidar_mount_offset")->value;

    // tyre: read the params + peak scale, then derive the Pacejka curve shape
    // (matches set_tyre_shape() so the Phase-2 tyre-DR stays consistent)
    env->tyre.mu = dict_get(kwargs, "mu")->value;
    env->tyre.c_sf = dict_get(kwargs, "c_sf")->value;
    env->tyre.c_sr = dict_get(kwargs, "c_sr")->value;
    env->tyre.s = dict_get(kwargs, "tyre_s")->value;
    float alpha_pk = dict_get(kwargs, "alpha_pk")->value;
    env->tyre.c_curve = 2.0f*((float)M_PI - asinf(1.0f/env->tyre.s)) / (float)M_PI;
    env->tyre.b_r = tanf((float)M_PI/(2.0f*env->tyre.c_curve)) / alpha_pk;

    // timing (integer 1 ms tick counts)
    env->time.control_period = (int)dict_get(kwargs, "control_period")->value;
    env->time.lidar_period = (int)dict_get(kwargs, "lidar_period")->value;
    env->time.odom_period = (int)dict_get(kwargs, "odom_period")->value;
    env->time.compute_latency = (int)dict_get(kwargs, "compute_latency")->value;

    // perception: scalars, then build the full-resolution beam LUT
    env->perception.fov = dict_get(kwargs, "lidar_fov")->value;
    env->perception.max_range = dict_get(kwargs, "lidar_max_range")->value;
    env->perception.lidar_dist = dict_get(kwargs, "lidar_mount_offset")->value;
    env->perception.n_beams = dict_get(kwargs, "lidar_num_scans")->value;
    env->perception.angle_min = -env->perception.fov / 2.0f;
    env->perception.angle_inc = env->perception.fov / (env->perception.n_beams - 1);
    init_beam_tables(&env->perception);   // single source of truth (roboracer.h)

    // reward design knobs (seeded in .ini, explored by [sweep.env.*])
    env->reward.progress = dict_get(kwargs, "progress_reward")->value;
    env->reward.collision = dict_get(kwargs, "collision_reward")->value;
    env->reward.lap_completion_bonus = dict_get(kwargs, "lap_completion_reward")->value;

    init(env);     // actuator delay lengths, now that limits.t_sd/t_vd are set
    c_init(env);   // mmap the track blob (EDT + raceline)
}

// Maps your Log struct fields to the metrics shown in the training dashboard.
void my_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
}
