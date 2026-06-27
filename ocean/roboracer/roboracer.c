/* Pure C demo / viewer for Roboracer. Build the standalone with:
 *   bash build.sh roboracer --local   (debug + AddressSanitizer)
 *   bash build.sh roboracer --fast    (optimized)
 *
 * Two ways to drive the car:
 *   - Manual: hold ARROW keys (LEFT/RIGHT steer, UP accelerate, DOWN brake).
 *   - Policy: if resources/roboracer/roboracer_weights.bin exists it is loaded
 *     and the trained net drives. Hold SPACE to override and drive manually.
 *
 * Unlike the Python path, this binary never calls my_init(), so it loads the
 * SAME [env] params from config/roboracer.ini itself (load_ini below mirrors
 * binding.c::my_init). Override the file with ROBORACER_CONFIG, the track blob
 * with ROBORACER_TRACK.
 */

#include "roboracer.h"
#include "puffernet.h"

#define OBS_SIZE 26   // must match binding.c
#define NUM_ATNS 2    // steer, speed (both continuous, [-1,1])

// Minimal [env]-section .ini reader. Mirrors the kwarg assignments in
// binding.c::my_init so standalone dynamics match the trained env exactly.
static int load_ini(const char* path, Roboracer* env) {
    FILE* f = fopen(path, "r");
    if (!f) { perror("config: open"); return -1; }

    char line[256];
    bool in_env = false;
    float alpha_pk = 0.0f;
    while (fgets(line, sizeof(line), f)) {
        char* hash = strchr(line, '#');      // strip inline comments
        if (hash) *hash = '\0';
        char* lb = strchr(line, '[');        // section header?
        if (lb) { in_env = (strncmp(lb, "[env]", 5) == 0); continue; }
        if (!in_env) continue;
        char* eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char key[64] = {0};
        if (sscanf(line, "%63s", key) != 1) continue;   // trims whitespace
        float v = (float)atof(eq + 1);

        // chassis
        if      (!strcmp(key, "m"))               env->chassis.m = v;
        else if (!strcmp(key, "i"))               env->chassis.inertia = v;
        else if (!strcmp(key, "lf"))              env->chassis.lf = v;
        else if (!strcmp(key, "lr"))              env->chassis.lr = v;
        else if (!strcmp(key, "h"))               env->chassis.h = v;
        else if (!strcmp(key, "ego_w"))           env->chassis.ego_w = v;
        else if (!strcmp(key, "ego_l"))           env->chassis.ego_l = v;
        else if (!strcmp(key, "r_inscribed"))     env->chassis.r_inscribed = v;
        else if (!strcmp(key, "r_circumscribed")) env->chassis.r_circumscribed = v;
        else if (!strcmp(key, "lidar_mount_offset")) env->chassis.lidar_mount_offset = v;
        // tyre
        else if (!strcmp(key, "mu"))              env->tyre.mu = v;
        else if (!strcmp(key, "c_sf"))            env->tyre.c_sf = v;
        else if (!strcmp(key, "c_sr"))            env->tyre.c_sr = v;
        else if (!strcmp(key, "tyre_s"))          env->tyre.s = v;
        else if (!strcmp(key, "alpha_pk"))        alpha_pk = v;
        // limits
        else if (!strcmp(key, "v_switch"))        env->limits.v_switch = v;
        else if (!strcmp(key, "tau_v"))           env->limits.tau_v = v;
        else if (!strcmp(key, "tau_a"))           env->limits.tau_a = v;
        else if (!strcmp(key, "a_max"))           env->limits.a_max = v;
        else if (!strcmp(key, "t_vd"))            env->limits.t_vd = v;
        else if (!strcmp(key, "t_sd"))            env->limits.t_sd = v;
        else if (!strcmp(key, "tau_delta"))       env->limits.tau_delta = v;
        else if (!strcmp(key, "tau_delta_dot"))   env->limits.tau_delta_dot = v;
        else if (!strcmp(key, "steer_gamma"))     env->limits.steer_gamma = v;
        else if (!strcmp(key, "delta_th"))        env->limits.delta_th = v;
        else if (!strcmp(key, "s_min"))           env->limits.s_min = v;
        else if (!strcmp(key, "s_max"))           env->limits.s_max = v;
        else if (!strcmp(key, "sv_min"))          env->limits.sv_min = v;
        else if (!strcmp(key, "sv_max"))          env->limits.sv_max = v;
        else if (!strcmp(key, "v_max"))           env->limits.v_max = v;
        else if (!strcmp(key, "v_min"))           env->limits.v_min = v;
        else if (!strcmp(key, "r_max"))           env->limits.r_max = v;
        else if (!strcmp(key, "yaw_max"))         env->limits.yaw_max = v;
        // perception
        else if (!strcmp(key, "lidar_num_scans")) env->perception.n_beams = v;
        else if (!strcmp(key, "lidar_fov"))       env->perception.fov = v;
        else if (!strcmp(key, "lidar_max_range")) env->perception.max_range = v;
        // timing (integer 1 ms ticks)
        else if (!strcmp(key, "control_period"))  env->time.control_period = (int)v;
        else if (!strcmp(key, "lidar_period"))    env->time.lidar_period = (int)v;
        else if (!strcmp(key, "odom_period"))     env->time.odom_period = (int)v;
        else if (!strcmp(key, "compute_latency")) env->time.compute_latency = (int)v;
        // reward
        else if (!strcmp(key, "progress_reward"))       env->reward.progress = v;
        else if (!strcmp(key, "collision_reward"))      env->reward.collision = v;
        else if (!strcmp(key, "lap_completion_reward")) env->reward.lap_completion_bonus = v;
    }
    fclose(f);

    // Derived quantities my_init computes after reading the raw kwargs.
    env->tyre.c_curve = 2.0f*((float)M_PI - asinf(1.0f/env->tyre.s)) / (float)M_PI;
    env->tyre.b_r     = tanf((float)M_PI/(2.0f*env->tyre.c_curve)) / alpha_pk;

    env->perception.lidar_dist = env->chassis.lidar_mount_offset;
    env->perception.angle_min  = -env->perception.fov / 2.0f;
    env->perception.angle_inc  = env->perception.fov / (env->perception.n_beams - 1);
    init_beam_tables(&env->perception);
    return 0;
}

void demo() {
    Roboracer env = {0};
    env.num_agents = 1;
    env.observations = (float*)calloc(OBS_SIZE, sizeof(float));
    env.actions      = (float*)calloc(NUM_ATNS, sizeof(float));
    env.rewards      = (float*)calloc(1, sizeof(float));
    env.terminals    = (float*)calloc(1, sizeof(float));

    const char* cfg = getenv("ROBORACER_CONFIG");
    if (!cfg) cfg = "config/roboracer.ini";
    if (load_ini(cfg, &env) != 0) { fprintf(stderr, "demo: cannot load %s\n", cfg); return; }

    init(&env);     // actuator delay lengths (needs limits.t_sd/t_vd)
    c_init(&env);   // mmap the track blob (needs nothing from limits)

    // Optional trained policy. Continuous heads => logit_sizes all 1.
    Weights* weights = load_weights("resources/roboracer/roboracer_weights.bin");
    int logit_sizes[NUM_ATNS] = {1, 1};
    PufferNet* net = NULL;
    if (weights) net = make_puffernet(weights, 1, OBS_SIZE, 128, 1, logit_sizes, NUM_ATNS);
    else fprintf(stderr, "demo: no weights found -> manual drive only\n");

    c_reset(&env);
    c_render(&env);
    while (!WindowShouldClose()) {
        bool manual = (net == NULL) || IsKeyDown(KEY_SPACE);
        if (manual) {
            // Continuous actions in [-1,1]; c_step denormalises them.
            float steer = 0.0f;                       // +s_max = left
            if (IsKeyDown(KEY_LEFT)  || IsKeyDown(KEY_A)) steer += 0.6f;
            if (IsKeyDown(KEY_RIGHT) || IsKeyDown(KEY_D)) steer -= 0.6f;
            float speed = -1.0f;                       // (-1) -> 0 m/s, (+1) -> v_max
            if (IsKeyDown(KEY_UP)    || IsKeyDown(KEY_W)) speed =  1.0f;
            if (IsKeyDown(KEY_DOWN)  || IsKeyDown(KEY_S)) speed = -1.0f;
            env.actions[0] = steer;
            env.actions[1] = speed;
        } else {
            // forward_puffernet writes the Gaussian MEAN -> deterministic playback
            forward_puffernet(net, env.observations, env.actions);
        }
        c_step(&env);
        c_render(&env);
    }

    if (net) free_puffernet(net);
    if (weights) free(weights);
    free(env.observations);
    free(env.actions);
    free(env.rewards);
    free(env.terminals);
    c_close(&env);
}

int main() {
    demo();
    return 0;
}
