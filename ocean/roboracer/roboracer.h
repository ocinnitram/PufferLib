/* Roboracer: single-agent env scaffold.
 * Copied from Ocean's `squared` grid template so it compiles and trains
 * immediately. The four "Required function" hooks below (c_reset, c_step,
 * c_render, c_close) are the contract Ocean's vecenv harness calls — keep
 * their signatures, rewrite their bodies with your car/track dynamics.
 */

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include "raylib.h"
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

#define GRAVITY 9.81f
#define SIGMA_FY 0.03f
#define SIGMA_V_FLOOR 0.5f
#define TAU_BETA_KIN 0.15f
#define DT_SIM 0.001f
#define DELAY_MAX 100
#define MAX_TICKS 30000 // Max 30s episode
#define NUM_LIDAR_DOWNSAMPLE 20
#define EPS_LIDAR_HIT 0.01f
#define CAP_RAYTRACE_ITER 128
#define WINDOW_S 5
#define MAX_BEAMS 811
#define LAPS_TO_FINISH 3

// Flags for checking done
#define NOT_DONE 0
#define COLLISION 1
#define COMPLETE 2

// Required struct. Only use floats!
typedef struct {
    float perf; // Recommended 0-1 normalized single real number perf metric
    float score; // Recommended unnormalized single real number perf metric
    float episode_return; // Recommended metric: sum of agent rewards over episode
    float episode_length; // Recommended metric: number of steps of agent episode
    // Any extra fields you add here may be exported in binding.c
    float n; // Required as the last field
} Log;

typedef struct {
    float delta_dot, accel;
    float prev_delta_norm, prev_v_norm;
    float v_cmd[DELAY_MAX], delta_cmd[DELAY_MAX];
    int head_delta;
    int head_v;
    size_t n_delta;
    size_t n_v;
} Actuator;

// For returning the saturated tyre forces
typedef struct {
     float fx_f, fy_f, fx_r, fy_r, fx_transmitted;
} AxleForces;

typedef struct {
    float x, y, delta, v, yaw, r, beta, fy_f, fy_r;
} State;

typedef struct {
    float fy_f, fy_r;
} LateralForces;

typedef struct{
float mu, c_sf, c_sr, s, c_curve, b_r;// was Params(3) + Pacejka(3)
} Tyre;

typedef struct {
    float progress, collision, lap_completion_bonus;
} Reward;

typedef struct {
    float m, inertia, lf, lr, h, ego_l, ego_w;  // integrator, RK4, collision
    float r_circumscribed, r_inscribed;
    float lidar_mount_offset; // The lidar offset from the COG of the vehicle
} Chassis;

typedef struct{
    float s_min,s_max, sv_min,sv_max, v_switch, a_max, v_min,v_max,
          tau_v,tau_a, t_vd,t_sd, tau_delta,tau_delta_dot, steer_gamma, delta_th,
          yaw_max, r_max;
} Limits; // get_inputs + normalization

typedef struct{
     float fov, max_range, lidar_dist;
     float n_beams; //811
     float angle_min; // -2.356194
     float angle_inc; // 0.00581718
     float beam_cos[MAX_BEAMS];  // cos(phi_i), body frame
     float beam_sin[MAX_BEAMS];  // sin(phi_i)

} Perception; // raytrace (writes clean from day one)

typedef struct{
    float sv, accl;
} Inputs;

typedef struct{
    int control_period;
    int lidar_period;
    int odom_period;
    int compute_latency;
} Timing;

// Normalised states for the RL
typedef struct {
    float s_norm, yaw_norm, r_norm, v_norm;
} Odom;

// The observation for the agent
typedef struct{
    float lidar[MAX_BEAMS];
    Odom odom;
    float prev_delta, prev_v; // To retain the MDP property
} Observation;

typedef struct{
    void* blob_base; size_t blob_len; float* edt;
    float* rline; int W, H, n_rline; float res, origin_x, origin_y;
} Track;

// Required that you have some struct for your env
typedef struct {
    Log log; // Required field. Env binding code uses this to aggregate logs
    float* observations; // Required. You can use any obs type, but make sure it matches in Python!
    float* actions; // Required
    float* rewards; // Required
    float* terminals; // Required
    int num_agents;
    int size;
    int tick;
    int r;
    int c;
    int rl_ndx; // The cached last ndx from the reference line
    unsigned int rng;
    int8_t current_lap;
    int lap_start_tick;   // tick at the last finish-line crossing (0 at episode start)
    float last_lap_time;  // seconds of the most recently completed lap (0 if none)
    State state;
    Tyre tyre;
    Chassis chassis;
    Limits limits;
    Actuator act;
    Timing time;
    Track track;
    Perception perception;
    Reward reward;
} Roboracer;


void add_log(Roboracer* env) {
    env->log.n++;
    env->log.perf += (env->current_lap > 0) ? 1 : 0;
    env->log.score += env->last_lap_time;
}

static void init(Roboracer *env){
    int n_delta = (int)ceil((double)env->limits.t_sd / DT_SIM); // Compute in double
    int n_v =  (int)ceil((double)env->limits.t_vd / DT_SIM);
    assert(n_delta >= 0 && n_delta <= DELAY_MAX); // Ensure we are below the available array limit
    assert(n_v >= 0 && n_v <= DELAY_MAX);
    env->act.n_delta = n_delta;
    env->act.n_v = n_v;
}

// --- rendering (visual only; touches no dynamics state) ---------------------
// All render state is file-static here (invisible to the Cython binding / vecenv
// path, which never calls c_render anyway). ONE coordinate model is used by every
// overlay: world (metres, y-up) -> screen (pixels, y-down), with a single y-flip
// in world space and a uniform scale + centering offsets computed once on init.
// raytrace() is defined further down; declare it so c_render can sample beams.
static void raytrace(State*, Chassis*, Track*, Perception*, float*);

#define RENDER_WIN_W 1200
#define RENDER_WIN_H 760
#define HUD_H   96      // bottom strip pixels
#define MARGIN  24      // pixel border around the map

static Texture2D g_track_tex;
static bool  g_tex_ready = false;
static int   g_win_w = RENDER_WIN_W, g_win_h = RENDER_WIN_H;
static float g_S = 0.0f;        // screen pixels per metre (uniform, aspect-locked)
static float g_off_x = 0.0f;    // px offset to center the map horizontally
static float g_off_y = 0.0f;    // px offset to center the map vertically
static float g_map_w_m = 0.0f;  // world map width  (m)
static float g_map_h_m = 0.0f;  // world map height (m)

// world (m, y-up) -> screen (px, y-down). The single flip lives here: measure the
// world y-offset from the map BOTTOM (origin_y) and invert against the map's own
// world height, so world +y maps to smaller screen-y (i.e. upward). Offsets center.
static inline Vector2 world_to_screen(const Track* t, float wx, float wy){
    return (Vector2){
        (wx - t->origin_x) * g_S + g_off_x,
        (g_map_h_m - (wy - t->origin_y)) * g_S + g_off_y
    };
}

// Bake the EDT grid into one texture, ONE time per track. dark = wall/off-track,
// lighter = clearance. Rows are flipped so the texture's top row = world +y,
// matching the same y-up convention world_to_screen assumes.
static void build_track_texture(const Track* t){
    Color* px = (Color*)malloc((size_t)t->W * t->H * sizeof(Color));
    for (int r = 0; r < t->H; r++){
        int iy = t->H - 1 - r;                 // texture row r  <-> world row iy
        for (int ix = 0; ix < t->W; ix++){
            float d = t->edt[iy * t->W + ix];  // metres to nearest wall
            Color c;
            if (d <= 0.0f){
                c = (Color){26, 26, 32, 255};                 // wall / off-track (d<=0)
            } else if (d <= t->res){
                c = (Color){64, 72, 84, 255};                 // 1-cell rim: crisp wall edge
            } else {
                c = (Color){120, 132, 145, 255};              // drivable surface (flat)
            }
            px[r * t->W + ix] = c;
        }
    }
    Image img = { .data = px, .width = t->W, .height = t->H, .mipmaps = 1,
                  .format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 };
    g_track_tex = LoadTextureFromImage(img);   // raylib copies to GPU; safe to free
    free(px);
    g_tex_ready = true;
}

// Required function. Should handle creating the client on first call
void c_render(Roboracer* env) {
    Track* t = &env->track;   // single source for the whole draw body

    if (!IsWindowReady()) {
        InitWindow(g_win_w, g_win_h, "PufferLib Roboracer");
        SetTargetFPS(60);

        // fit the (aspect-locked) map into the content area, center the slack
        g_map_w_m = t->W * t->res;
        g_map_h_m = t->H * t->res;
        float avail_w = g_win_w - 2*MARGIN;
        float avail_h = g_win_h - HUD_H - 2*MARGIN;
        float sx = avail_w / g_map_w_m, sy = avail_h / g_map_h_m;
        g_S = sx < sy ? sx : sy;
        g_off_x = MARGIN + (avail_w - g_map_w_m * g_S) * 0.5f;
        g_off_y = MARGIN + (avail_h - g_map_h_m * g_S) * 0.5f;

        build_track_texture(t);
    }

    if (IsKeyDown(KEY_ESCAPE)) exit(0);   // Ocean env convention

    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});

    // 1) track: stretch the baked EDT texture to the centered map rect
    if (g_tex_ready){
        Rectangle src = {0, 0, (float)t->W, (float)t->H};
        Rectangle dst = {g_off_x, g_off_y, g_map_w_m * g_S, g_map_h_m * g_S};
        DrawTexturePro(g_track_tex, src, dst, (Vector2){0, 0}, 0.0f, WHITE);
    }

    // 2) raceline: each point packs 10 floats (x,y,s,s_norm,yaw,...)
    for (int i = 0; i < t->n_rline; i++){
        Vector2 a = world_to_screen(t, t->rline[i*10+0], t->rline[i*10+1]);
        DrawCircleV(a, 1.5f, (Color){0, 130, 130, 180});
    }

    // 3) LIDAR fan: the 20 downsampled beams the policy actually observes.
    //    raytrace writes normalized 2*(range/max)-1; invert back to metres.
    {
        float lid[MAX_BEAMS];
        raytrace(&env->state, &env->chassis, t, &env->perception, lid);
        float lox = env->state.x + env->chassis.lidar_mount_offset * cosf(env->state.yaw);
        float loy = env->state.y + env->chassis.lidar_mount_offset * sinf(env->state.yaw);
        Vector2 o = world_to_screen(t, lox, loy);
        float stride = env->perception.n_beams / NUM_LIDAR_DOWNSAMPLE;
        for (int b = 0; b < NUM_LIDAR_DOWNSAMPLE; b++){
            int beam  = (int)(b * stride);
            float ang = env->perception.angle_min + beam * env->perception.angle_inc;
            float rng = (lid[beam] + 1.0f) * 0.5f * env->perception.max_range;
            float ex  = lox + rng * cosf(env->state.yaw + ang);
            float ey  = loy + rng * sinf(env->state.yaw + ang);
            DrawLineV(o, world_to_screen(t, ex, ey), (Color){200, 80, 80, 110});
        }
    }

    // 4) car body (oriented rectangle) + heading line. Body corners rotated by
    //    yaw into world coords, then projected. y-down screen sign handled by
    //    world_to_screen, so the same rotation math the sim uses still applies.
    {
        float cyaw = cosf(env->state.yaw), syaw = sinf(env->state.yaw);
        float hl = env->chassis.ego_l / 2.0f, hw = env->chassis.ego_w / 2.0f;
        const float bx[4] = { +hl, +hl, -hl, -hl };   // FR, FL, RL, RR
        const float by[4] = { -hw, +hw, +hw, -hw };
        Vector2 c[4];
        for (int i = 0; i < 4; i++){
            float wx = env->state.x + bx[i]*cyaw - by[i]*syaw;
            float wy = env->state.y + bx[i]*syaw + by[i]*cyaw;
            c[i] = world_to_screen(t, wx, wy);
        }
        for (int i = 0; i < 4; i++)
            DrawLineEx(c[i], c[(i+1)%4], 2.0f, (Color){255, 200, 0, 255});
        Vector2 ctr  = world_to_screen(t, env->state.x, env->state.y);
        Vector2 nose = world_to_screen(t, env->state.x + hl*cyaw, env->state.y + hl*syaw);
        DrawLineEx(ctr, nose, 2.0f, RED);
        DrawCircleV(ctr, 3.0f, (Color){255, 200, 0, 255});
    }

    // 5) HUD
    DrawText(TextFormat("lap %d/%d   tick %d   v %.2f m/s   yaw %.2f   rew %.3f",
             env->current_lap, LAPS_TO_FINISH, env->tick, env->state.v,
             env->state.yaw, env->rewards[0]), 10, 10, 20, RAYWHITE);
    DrawFPS(g_win_w - 90, 10);

    // 6) OBSERVATION panel: EXACTLY the 26 floats the policy receives this step.
    //    Layout mirrors construct_observation: [0]s [1]r [2]v [3]yaw,
    //    [4..23] lidar (downsampled, normalized 2*range/max-1), [24]prev_d [25]prev_v.
    {
        const float* o = env->observations;
        int y0 = g_win_h - HUD_H + 4;
        DrawText(TextFormat("OBS  s %+.2f  r %+.2f  v %+.2f  yaw %+.2f   |   prev d %+.2f v %+.2f   |   act d %+.2f v %+.2f",
                 o[0], o[1], o[2], o[3], o[24], o[25], env->actions[0], env->actions[1]),
                 10, y0, 16, (Color){170, 200, 215, 255});

        // 20 LIDAR beams as vertical bars: full bar = max range (open), short = wall close.
        int bw = 12, gap = 4, bx0 = 10, base = g_win_h - 6;
        int bh = HUD_H - 32;
        for (int i = 0; i < NUM_LIDAR_DOWNSAMPLE; i++){
            float frac = (o[4 + i] + 1.0f) * 0.5f;          // [-1,1] -> [0,1] range fraction
            if (frac < 0.0f) frac = 0.0f; if (frac > 1.0f) frac = 1.0f;
            int h = (int)(frac * bh);
            int x = bx0 + i*(bw + gap);
            DrawRectangleLines(x, base - bh, bw, bh, (Color){55, 65, 75, 255});
            DrawRectangle(x, base - h, bw, h, (Color){210, 130, 80, 255});
        }
    }

    EndDrawing();
}

static Inputs make_inputs(float sv, float accl){
    return (Inputs){sv, accl};
}

static void init_beam_tables(Perception *p){
     for (int i = 0; i < p->n_beams; i++){
         float phi = p->angle_min + i * p->angle_inc;   // body-frame beam angle
         p->beam_cos[i] = cosf(phi);
         p->beam_sin[i] = sinf(phi);
     }
 }

// Vehicle Dynamics
static AxleForces axle_forces(float fx_total, float f_yf0, float f_yr0, float mu, float fz_f, float fz_r, float s) {
    // Kamm circle returning saturated forces

    float fx_f = fx_total * fz_f/(fz_f +fz_r);
    float fx_r = fx_total - fx_f;
    float cap_f = s * mu * fz_f; // These are the friciton circle caps
    float cap_r = s * mu * fz_r;
    float n_f = sqrtf(fx_f*fx_f + f_yf0*f_yf0);
    float n_r = sqrtf(fx_r*fx_r + f_yr0*f_yr0);
    float s_f = (n_f > cap_f) ? cap_f / n_f : 1.0f; // forces are lower then if outside the kamm circle
    float s_r = (n_r >  cap_r) ? cap_r / n_r : 1.0f;
    AxleForces out;
    out.fx_f = fx_f*s_f;
    out.fy_f = f_yf0 * s_f;
    out.fx_r = fx_r*s_r;
    out.fy_r = f_yr0 * s_r;
    out.fx_transmitted =  fx_f*s_f + fx_r*s_r; // The total x forces summed
    return out;
}

// Lateral forces of the vehicle based on the state and acceleration input
static LateralForces calculate_lateral_forces(State z, float accl, Chassis *chas, Tyre *tyre){
    //Lateral forces of the vehicle
    if (z.v*cosf(z.beta) < SIGMA_V_FLOOR) return (LateralForces){0.f, 0.f};

    // Slip angle geometry
    float vx = z.v * cosf(z.beta);
    float vy_f = z.v * sinf(z.beta) + chas->lf * z.r;
    float vy_r = z.v * sinf(z.beta) - chas->lr * z.r;
    float alpha_f = z.delta - atan2f(vy_f, vx);
    float alpha_r = -atan2f(vy_r, vx);

    // Normal loads with longitudinal force transfer
    const float wb = chas->lf + chas->lr;
    float fz_f = chas->m * (GRAVITY * chas->lr - accl *chas->h) / wb;
    float fz_r = chas->m * (GRAVITY * chas->lf + accl *chas->h) / wb;

    // Pure slip lateral forces
    float d_f = tyre->s * tyre->mu * fz_f;
    float d_r = tyre->s * tyre->mu * fz_r;
    float b_f = tyre->b_r * tyre->c_sf/tyre->c_sr; // scale according to the stiffness of the vehicle
    float fy_f = d_f * sinf(tyre->c_curve * atanf(b_f * alpha_f));
    float fy_r = d_r * sinf(tyre->c_curve * atanf(tyre->b_r * alpha_r));

    return (LateralForces) {fy_f, fy_r};
}

static void steering_constraint(float delta, float *sv, const Limits *l) {
    // Steering velocity cannot be more than max rate so limit it

    if (((delta <= l->s_min) && (*sv <= 0)) || ((delta >= l->s_max) && (*sv >= 0))){
        *sv = 0.0f;
    } else if (*sv < l->sv_min) {
        *sv =l->sv_min;
    } else if (*sv > l->sv_max) {
        *sv = l->sv_max;
    }
}

static void accl_constraint(float v, float *accl, const Limits *lim){
    // Acceleration limit clamp
    float pos_limit = (v > lim->v_switch) ? (lim->a_max * lim->v_switch / v) : lim->a_max;

    if (((v <= lim->v_min) && (*accl <= 0)) || ((v >= lim->v_max) && (*accl >=0))){
        *accl = 0;
    } else if (*accl <= -lim->a_max){
        *accl = -lim->a_max;
    } else if (*accl >= pos_limit){
        *accl = pos_limit;
    }
}

static void vehicle_dynamics_ks(State *dz, State z, Inputs *inputs, Chassis *chas){
    // Kindematic with beta also being calculated as well
    float wb = chas->lr + chas->lf;

    dz->x = z.v * cosf(z.yaw);
    dz->y = z.v * sinf(z.yaw);
    dz->delta = inputs->sv;
    dz->v = inputs->accl;
    dz->yaw = z.v / wb * tanf(z.delta);
    dz->r = inputs->accl / wb * tanf(z.delta) + z.v / (wb * cosf(z.delta)*cosf(z.delta)) * inputs->sv;
    dz->beta = -z.beta / TAU_BETA_KIN;
}

// The main dynamics loop to integrate through
static State dynamics(State z, Inputs inputs, Chassis *chas, const Limits *lim, Tyre *tyre){
    // Constrain the limits so that the accel and sv is not too large
    steering_constraint(z.delta, &inputs.sv, lim);
    accl_constraint(z.v, &inputs.accl, lim);

    State dz = {0};
    LateralForces ss = calculate_lateral_forces(z, inputs.accl, chas, tyre);
    float tau = SIGMA_FY / fmaxf(z.v * cosf(z.beta), SIGMA_V_FLOOR); // use the lag
    dz.fy_f = (ss.fy_f - z.fy_f) / tau;
    dz.fy_r = (ss.fy_r - z.fy_r) / tau;  // Steady state FOL

    //kinematic update for low velocities
    if (z.v * cosf(z.beta) < SIGMA_V_FLOOR){
        vehicle_dynamics_ks(&dz, z, &inputs, chas);
        return dz;
    }

    //dynamic with slip
    float vx = z.v * cosf(z.beta), vy = z.v * sinf(z.beta);
    float wb = chas->lf +chas->lr;
    float fz_f = chas->m * (GRAVITY * chas->lr - inputs.accl * chas->h)/wb;
    float fz_r = chas->m * (GRAVITY * chas->lf + inputs.accl * chas->h)/wb;

    // Combined-slip saturation of the longitudinal demand
    AxleForces af = axle_forces(chas->m * inputs.accl, z.fy_f, z.fy_r, tyre->mu,
        fz_f, fz_r, tyre->s);

    // Force/moment balance. The +vy*r / -vx*r terms are the rotating-frame
    float cd = cosf(z.delta), sd = sinf(z.delta);
    float vx_dot = ((af.fx_f * cd) - (af.fy_f * sd) + af.fx_r)/chas->m + vy*z.r;
    float vy_dot = ((af.fx_f * sd) + (af.fy_f * cd) + af.fy_r)/chas->m  - vx*z.r;
    dz.r = (chas->lf*(af.fy_f*cd + af.fx_f*sd) - chas->lr*af.fy_r) / chas->inertia;

    // Body frame to the state
    dz.v = (vx * vx_dot + vy * vy_dot) / z.v;
    dz.beta = (vx*vy_dot - vy*vx_dot) / (z.v * z.v);
    dz.x = z.v*cosf(z.beta+z.yaw);
    dz.y = z.v*sinf(z.beta+z.yaw);
    dz.yaw = z.r;
    dz.delta = inputs.sv;

    return dz;
}

static State zak(State z, float a, State k){
    State out;
    out.x    = z.x    + a * k.x;
    out.y    = z.y    + a * k.y;
    out.delta= z.delta+ a * k.delta;
    out.v    = z.v    + a * k.v;
    out.yaw  = z.yaw  + a * k.yaw;
    out.r    = z.r    + a * k.r;
    out.beta = z.beta + a * k.beta;
    out.fy_f = z.fy_f + a * k.fy_f;
    out.fy_r = z.fy_r + a * k.fy_r;
    return out;
 }

 // RK4 integration
static State rk4_step(State z, Inputs inputs, float dt, Chassis *chas, Limits *lim, Tyre *tyre){
    State k1 = dynamics(z, inputs, chas, lim, tyre);
    State k2 = dynamics(zak(z,dt/2.0f,k1), inputs, chas, lim, tyre);
    State k3 = dynamics(zak(z,dt/2.0f,k2), inputs, chas, lim, tyre);
    State k4 = dynamics(zak(z,dt,k3), inputs, chas, lim, tyre);
    State wsum = zak(zak(zak(k1, 2.0f, k2), 2.0f, k3), 1.0f, k4);
    State z_next = zak(z, dt/6.0f, wsum);

    return z_next;
}

static Inputs get_inputs(Roboracer *env, float delayed_delta_cmd, float delayed_speed_cmd){
    // Convert the inputs to acceleration and steering velocity commands to integrate the physics over
    // Steering conversion
    float delayed_delta_cmd_sq = delayed_delta_cmd * delayed_delta_cmd;
    float delayed_delta_cmd_cb = delayed_delta_cmd_sq * delayed_delta_cmd;
    float delta_th_sq = env->limits.delta_th * env->limits.delta_th;
    float delta_target = delayed_delta_cmd_cb / ((delayed_delta_cmd_sq + delta_th_sq)*
        (1 + env->limits.steer_gamma * delayed_delta_cmd_sq));
    float delta_dot_des = (delta_target - env->state.delta) / env->limits.tau_delta;
    float delta_ddot = (delta_dot_des - env->act.delta_dot) / env->limits.tau_delta_dot;
    float sv =  env->act.delta_dot + DT_SIM * delta_ddot;
    if (sv > env->limits.sv_max){
        sv = env->limits.sv_max;
    } else if (sv < env->limits.sv_min){
        sv = env->limits.sv_min;
    }
    // Acceleration
    float a_des = (delayed_speed_cmd - env->state.v ) / env->limits.tau_v;
    if (a_des > env->limits.a_max){
        a_des = env->limits.a_max;
    }
    else if (a_des < -env->limits.a_max){
        a_des = -env->limits.a_max;
    }

    // check that the acceleration is not changing too fast
    float accl = env->act.accel + DT_SIM * ((a_des - env->act.accel) / env->limits.tau_a);
    if (accl > env->limits.a_max){
        accl = env->limits.a_max;
    } else if (accl < -env->limits.a_max){
        accl = -env->limits.a_max;
    }
    return make_inputs(sv, accl);
}

static float push_delay(float *buf, int *head, size_t n, float cmd){
    if (n == 0) return cmd; // No using any buffer
    float delayed_cmd = buf[*head]; // Oldest value which is returned
    buf[*head] = cmd; //Overwrite this element with the new command
    *head = (*head + 1) % n; // Shift the head to the next delayed element
    return delayed_cmd;
}

static inline float normalise_yaw(float yaw){
    yaw = fmodf(yaw + (float)M_PI, 2.0f*(float)M_PI);
    if (yaw < 0.0f) yaw += 2.0f*(float)M_PI;
    yaw -= (float)M_PI;
    return yaw;
}

// static float get_s;
// static void construct_odom;
// static void construct_obs;

static void reset_actuator_buffers(Actuator *act){
     memset(act->delta_cmd, 0, sizeof(act->delta_cmd));
     memset(act->v_cmd,     0, sizeof(act->v_cmd));
     act->head_delta = 0;
     act->head_v     = 0;
     act->delta_dot  = 0.0f;
     act->accel      = 0.0f;
 }

// Required function. Should clean up anything you allocated
// Do not free env->observations, actions, rewards, terminals
static void unload_track_blob(Roboracer* env); // defined below; declared for c_close
void c_close(Roboracer* env) {
    if (env->track.blob_base) unload_track_blob(env); // free the mmap'd track
    if (g_tex_ready) { UnloadTexture(g_track_tex); g_tex_ready = false; }
    if (IsWindowReady()) {
        CloseWindow();
    }
}

static void construct_observation(Roboracer *env, Observation *observation){
    int8_t k = 0;
    env->observations[k++] = observation->odom.s_norm; // 0
    env->observations[k++] = observation->odom.r_norm; // 1
    env->observations[k++] = observation->odom.v_norm; // 2
    env->observations[k++] = observation->odom.yaw_norm; // 3
    float stride = env->perception.n_beams / NUM_LIDAR_DOWNSAMPLE;   // Get the 20 beams spaced
    for (int b = 0; b < NUM_LIDAR_DOWNSAMPLE; b++){
        env->observations[k++] = observation->lidar[(int)(b * stride)];
    }
    env->observations[k++] = observation->prev_delta; // 24
    env->observations[k++] = observation->prev_v; // 25
}

static int8_t load_track_blob(Roboracer *env, const char* path){
    // Load the track binary data to do the edt and raytracing etc.

    int fd = open(path, O_RDONLY); // file descripter
    if (fd == -1) {
        perror("track blob: open");
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) == -1){
        perror("track blob: fstat");
        close(fd);
        return -1;
    }
    env->track.blob_len = sb.st_size;
     uint8_t *base = mmap(NULL, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0); // Read the file once into memory
    close(fd);
    if (base == MAP_FAILED){
        perror("mmap failed.");
        return -1;
    }
    if (memcmp(base, "RRBC", 4) != 0){
        fprintf(stderr, "track blob: bad magic in %s\n", path);
        munmap(base, sb.st_size);
        return -1;
    }

    env->track.blob_base = base;
    env->track.W = *(int32_t*)(base + 8);
    env->track.H = *(int32_t*)(base + 12);
    env->track.res = *(float*)(base + 16);
    env->track.origin_x = *(float*)(base + 20);
    env->track.origin_y = *(float*)(base + 24);
    env->track.n_rline = *(int32_t*)(base + 28);
    int32_t edt_offset   = *(int32_t*)(base + 32);
    int32_t rline_offset = *(int32_t*)(base + 36);
    env->track.edt   = (float*)(base + edt_offset);
    env->track.rline = (float*)(base + rline_offset);

    return 0;
}

static void unload_track_blob(Roboracer* env){
    munmap(env->track.blob_base, env->track.blob_len);
}

static float bilinear_sample_edt(Track *track, float wx, float wy){
    //Bilinear interpolation to get the distance from a point
    // Convert metres to cells world to grid where everything is 1 apart
    float gx = (wx - track->origin_x)/track->res;
    float gy = (wy - track->origin_y)/track->res;

    int ix = (int)floorf(gx);
    int iy = (int)floorf(gy);
    float a = gx-ix;
    float b = gy-iy;
    if (ix < 0 || iy < 0 || ix+1 >= track->W || iy+1 >=track->H) {
        return -1.0f;
    }
    float q11 = track->edt[iy * track->W + ix];
    float q21 = track->edt[iy * track->W + (ix+1)];
    float q12 = track->edt[(iy+1) * track->W + ix];
    float q22 = track->edt[(iy+1)* track->W + (ix+1)];

    float r1 = q11 * (1-a) + q21 * a;
    float r2 = q12 * (1-a) + q22 * a;
    float interp = r1 * (1 - b)+ r2 * b;

    return interp;
}

static float get_s_norm(State *state, Track *track, int *rl_ndx){
    int n = track->n_rline;

    float min_dist = INFINITY;
    int min_ndx = 0;
    for (int j = -WINDOW_S; j <= WINDOW_S; ++j) {
        int ndx = (*rl_ndx + j + n) % n;
        float dx = track->rline[ndx*10 + 0] - state->x;
        float dy = track->rline[ndx*10 + 1] - state->y;
        float dist_sq = dx*dx + dy*dy;
        if (dist_sq<min_dist){
            min_dist = dist_sq;
            min_ndx = ndx;
        }
    }

    *rl_ndx = min_ndx;
    return track->rline[min_ndx*10 + 3];
}

static void raytrace(State *state, Chassis *chas, Track *track, Perception *p, float *lidar){
    // Efficient raycasting using the populated array
    float cpsi = cosf(state->yaw), spsi = sinf(state->yaw);
    float ox = state->x + chas->lidar_mount_offset * cpsi;
    float oy = state->y + chas->lidar_mount_offset * spsi;
    for (int i = 0; i < p->n_beams; i++){
         float range = p->max_range;  // reset PER BEAM
         float c = cpsi*p->beam_cos[i] - spsi*p->beam_sin[i];
         float s = spsi*p->beam_cos[i] + cpsi*p->beam_sin[i];
         float x = ox, y = oy;
         float d = bilinear_sample_edt(track, x, y);
         float total = d;
         int k = 0;
         while (d > EPS_LIDAR_HIT && total <= p->max_range && k < CAP_RAYTRACE_ITER){
             x += d*c;  y += d*s;
             d = bilinear_sample_edt(track, x, y);
             if (d <= -0.5f) break;  // off-map sentinel (-1.0) → genuine miss, range stays max
             if (d <= EPS_LIDAR_HIT){ range = fmaxf(0.0f, total + d); break; }  // hit, incl. slight wall penetration (signed EDT > -0.1)
             total += d;
             k++;
         }
         lidar[i] = 2 * (range/p->max_range) - 1;
     }
}

static int8_t check_done(State *state, Track *track, Chassis *chas){
    // check if the episode is complet: 0 = no, 1=collide, 2=complete
    // - Signed-EDT inscribed-reject → 4-corner check (TRACK.md §5). Inscribed 0.145, circumscribed 0.289.
    // - Return 1 = collide, 2 = complete (lap done via s), 0 otherwise.
    // - Wire into c_step (the done call already exists at line 558).
    float p = bilinear_sample_edt(track, state->x, state->y); // Get the edt distnace

    if (p>chas->r_circumscribed){
        return NOT_DONE;
    } else if ((p<=chas->r_inscribed)){
        return COLLISION;
    } else {
        float cyaw = cosf(state->yaw), syaw = sinf(state->yaw);
        float hl = chas->ego_l / 2.0f;   // half length (body +x = forward)
        float hw = chas->ego_w / 2.0f;   // half width  (body +y = left)

        // body-frame corners: FR, FL, RL, RR
        const float bx[4] = { +hl, +hl, -hl, -hl };
        const float by[4] = { -hw, +hw, +hw, -hw };

        for (int i = 0; i < 4; i++) {
            float wx = state->x + bx[i]*cyaw - by[i]*syaw;
            float wy = state->y + bx[i]*syaw + by[i]*cyaw;
            float d  = bilinear_sample_edt(track, wx, wy);
            if (d <= 0.0f) return COLLISION;   // -1.0 off-map also trips this
        }
        return NOT_DONE;
    }
}

static float get_reward(Reward *reward, float ds, int8_t done, bool lap_done){
    return  reward->progress*fmaxf(0,ds)  +  (done==COLLISION ? reward->collision : 0)  +  (lap_done ? reward->lap_completion_bonus : 0);
}



void c_init(Roboracer *env){
    const char* path = getenv("ROBORACER_TRACK");
    if (!path) path = "/puffertank/inputs/robmech2.bin";   // sane container default
    load_track_blob(env, path); // Load the track binary data on init for the environment
    env->current_lap = 0;
}

// Required function
void c_reset(Roboracer *env) {
    // Needs to reset and build the first observation for the agent after which the agent will step throguh the environment.
    env->state = (State){0};
    env->state.x   = env->track.rline[0*10 + 0];
    env->state.y   = env->track.rline[0*10 + 1];
    env->state.yaw = env->track.rline[0*10 + 4];
    reset_actuator_buffers(&env->act);
    env->tick = 0;
    env->act.prev_delta_norm = 0.0f; // Start with no steering
    env->act.prev_v_norm = -1.0f; // Start with zero velicity
    env->rl_ndx = 0; // The start ndx
    env->current_lap = 0; //reset lap
    env->lap_start_tick = 0;
    env->last_lap_time = 0.0f;

    // Build the observation
    Observation observation = {0};
    observation.odom.s_norm = get_s_norm(&env->state, &env->track,&env->rl_ndx);
    observation.odom.r_norm = 0.0f;
    observation.odom.v_norm = -1.0f;
    observation.odom.yaw_norm = env->state.yaw / env->limits.yaw_max;
    observation.prev_v = -1.0;
    observation.prev_delta = 0.0f;
    raytrace(&env->state, &env->chassis, &env->track, &env->perception, observation.lidar);
    construct_observation(env, &observation);
}

// Runs a step for the agent in the environemnt returning the next observation and taking in a command.
// Actions are stacked over the control period for every physics step DT_SIM
void c_step(Roboracer *env) {
    // Clip the (unbounded Gaussian) actions to [-1,1] BEFORE use, so the command
    // maps cleanly onto the intended range and the stored prev-action obs stays
    // normalised. PPO is unaffected: the log-prob uses the raw sampled action.
    float a_delta = fmaxf(-1.0f, fminf(1.0f, env->actions[0]));
    float a_v     = fmaxf(-1.0f, fminf(1.0f, env->actions[1]));

    // Read the action from the env and denormalise it so it can be applied to the env
    float delta_cmd = a_delta * env->limits.s_max;
    float v_cmd = (a_v + 1)/2 * env->limits.v_max;

    env->terminals[0] = 0;
    env->rewards[0] = 0; // reset the reward
    env->terminals[0] = 0;

    Observation observation; // build the observation that the agent sees
    observation.prev_delta = env->act.prev_delta_norm, observation.prev_v = env->act.prev_v_norm; // Set the previous action to the one desired already
    float s_norm_prev = env->track.rline[env->rl_ndx*10 + 3];
    // One control step with the physics loop running at a faster rate

    for (int i=0; i<env->time.control_period;i+=(int)(DT_SIM*1000)){
        // Get the delayed command to execute
        float d_delta = push_delay(env->act.delta_cmd, &env->act.head_delta, env->act.n_delta, delta_cmd);
        float d_v= push_delay(env->act.v_cmd, &env->act.head_v, env->act.n_v, v_cmd);
        Inputs inputs = get_inputs(env, d_delta, d_v); // Get the sv, a values
        env->act.delta_dot = inputs.sv; // current inputs written to the env states
        env->act.accel = inputs.accl;
        env->state = rk4_step(env->state, inputs, DT_SIM, &env->chassis,&env->limits, &env->tyre);
        env->state.yaw = normalise_yaw(env->state.yaw); // Normalise the yaw value

        float ds = 0.0f;
        bool  lap_done = false;
        if ((env->tick % env->time.odom_period) == 0){
            // Get all the observation values for the current odom tick
            observation.odom.s_norm = get_s_norm(&env->state, &env->track, &env->rl_ndx);
            ds = observation.odom.s_norm - s_norm_prev;
            if (ds < -0.5f){  // finish line wrapping
                 ds += 1.0f;
                 lap_done = true;
                 env->current_lap++;
                 env->last_lap_time = (env->tick - env->lap_start_tick) * DT_SIM; // seconds
                 env->lap_start_tick = env->tick;
            }
            s_norm_prev = observation.odom.s_norm;
            observation.odom.r_norm = env->state.r / env->limits.r_max;
            observation.odom.v_norm = (env->state.v / env->limits.v_max)*2 - 1;
            observation.odom.yaw_norm = env->state.yaw / env->limits.yaw_max;
        }
        int8_t done = check_done(&env->state, &env->track, &env->chassis);
        if (done == NOT_DONE && lap_done && env->current_lap >= LAPS_TO_FINISH){
             done = COMPLETE; // race finished on this lap wrap
        }
        env->rewards[0] += get_reward(&env->reward, ds, done, lap_done); // Add the reward for the tick
        // Break if there is a collision or the episode is complete
        if ((done > 0) || (env->tick > MAX_TICKS)){
            env->terminals[0] = 1;
            add_log(env);
            env->log.episode_return += env->rewards[0];
            env->log.episode_length += 1;
            c_reset(env);
            return;
        }
        env->tick += (int)(DT_SIM*1000); // Increase the tick count
    }

    raytrace(&env->state, &env->chassis, &env->track, &env->perception, observation.lidar);

    // update the observation
    construct_observation(env, &observation);

    env->act.prev_delta_norm = a_delta; // update for next step (clipped → obs stays in [-1,1])
    env->act.prev_v_norm = a_v;
    env->log.episode_return += env->rewards[0];
    env->log.episode_length += 1;
}
