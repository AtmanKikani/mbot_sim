/* Host build of the MBot control loop, for the simulator.
 *
 * heading_filter.c, wheel_desat.c and wheel_pid.c are compiled straight from mbot_firmware_ros, so the sim runs the
 * robot's own code (and changes when it changes). This file only mirrors the glue in mbot_classic_ros.c: mbot_loop(),
 * calibrated_pwm_from_vel_cmd() and the odometry update. If mbot_loop() changes, change this too.
 *
 * Frames: "wheel frame" as in the firmware: forward is + on the left wheel and - on the right. Duties are in the same
 * frame (after motor polarity). */
#include <math.h>
#include <string.h>
#include "heading_filter.h"
#include "wheel_desat.h"
#include "wheel_pid.h"

#define TWO_PI 6.283185307179586f
#define TICKS_PER_REV (78.0f * 48.0f)
#define CMD_TIMEOUT_S 1.0f          /* MBOT_TIMEOUT_US */
#define VBATT_LPF_TAU_S 0.5f

typedef struct {
    float r, B;                     /* DIFF_WHEEL_RADIUS, DIFF_BASE_RADIUS: what the firmware believes */
    float ff_m_pos[2], ff_b_pos[2], ff_m_neg[2], ff_b_neg[2];   /* FRAM feedforward, raw motor sign */
    float polarity[2];
    float kp, ki, kd, tf, lpf_tau;
    int   control_mode;             /* 0 FF, 1 PID, 2 FF+PID */
    int   fused_heading;            /* MBOT_ODOM_FUSED_HEADING */
    int   desat_on;                 /* MBOT_WHEEL_DESAT */
} fw_cfg_t;

typedef struct {
    float x, y, theta, vx, wz_wheels, rate, bias, gx, gy, gtheta;
    float wheel_vel[2], pwm[2], desat_k, vbatt_filt;
} fw_out_t;

typedef struct {
    fw_cfg_t c; fw_out_t o;
    heading_filter_t hf; wheel_desat_config_t ds; wheel_pid_t pid[2];
    float lpf[2]; int was_vel_mode;
} fw_t;

int fw_sizeof(void) { return (int)sizeof(fw_t); }

void fw_init(fw_t* f, const fw_cfg_t* c) {
    memset(f, 0, sizeof *f);
    f->c = *c;
    heading_filter_config_t h = heading_filter_default_config();
    heading_filter_init(&f->hf, &h);
    f->ds = wheel_desat_default_config();
    for (int i = 0; i < 2; ++i) wheel_pid_init(&f->pid[i], c->kp, c->ki, c->kd, c->tf, 0.01f);
    f->o.desat_k = 1.0f;
}

void fw_reset_odometry(fw_t* f) {   /* the learnt gyro bias is kept, as on the robot */
    f->o.x = f->o.y = f->o.theta = f->o.gx = f->o.gy = f->o.gtheta = 0.0f;
    heading_filter_set_heading(&f->hf, 0.0f);
}

static float ff_pwm(const fw_cfg_t* c, float w, int i) {
    if (w > 0.0f) return w * c->ff_m_pos[i] + c->ff_b_pos[i];
    if (w < 0.0f) return w * c->ff_m_neg[i] + c->ff_b_neg[i];
    return 0.0f;
}

static float wrap(float a) {
    while (a > 0.5f * TWO_PI) a -= TWO_PI;
    while (a <= -0.5f * TWO_PI) a += TWO_PI;
    return a;
}

/* mode: 0 = direct duty (cmd = duty L, R), 1 = wheel speeds (rad/s), 2 = body velocity (vx, wz) */
void fw_step(fw_t* f, float dt, int dticks_l, int dticks_r, float gyro_z, float vbatt,
             int mode, float cmd0, float cmd1, float cmd_age, fw_out_t* out) {
    fw_cfg_t* c = &f->c; fw_out_t* o = &f->o;
    const float conv = TWO_PI / TICKS_PER_REV;
    o->wheel_vel[0] = conv * dticks_l / dt;
    o->wheel_vel[1] = conv * dticks_r / dt;
    o->vx = c->r * (o->wheel_vel[0] - o->wheel_vel[1]) / 2.0f;
    o->wz_wheels = c->r * (-o->wheel_vel[0] - o->wheel_vel[1]) / (2.0f * c->B);
    if (o->vbatt_filt <= 0.0f) o->vbatt_filt = vbatt;
    o->vbatt_filt += (dt / (VBATT_LPF_TAU_S + dt)) * (vbatt - o->vbatt_filt);

    const float th0 = f->hf.theta;
    heading_filter_step(&f->hf, gyro_z, dt, dticks_l == 0 && dticks_r == 0);
    o->rate = f->hf.rate; o->bias = f->hf.bias;
    if (c->fused_heading) {
        const float mid = th0 + 0.5f * wrap(f->hf.theta - th0);
        o->x += o->vx * dt * cosf(mid); o->y += o->vx * dt * sinf(mid); o->theta = f->hf.theta;
    } else {
        o->x += o->vx * dt * cosf(o->theta); o->y += o->vx * dt * sinf(o->theta);
        o->theta = wrap(o->theta + o->wz_wheels * dt); o->rate = o->wz_wheels;
    }
    o->gx += o->vx * dt * cosf(o->gtheta); o->gy += o->vx * dt * sinf(o->gtheta);
    o->gtheta = wrap(o->gtheta + gyro_z * dt);

    float pwm[2] = {0.0f, 0.0f};
    const int fresh = cmd_age < CMD_TIMEOUT_S, vel_mode = fresh && mode != 0;
    o->desat_k = 1.0f;
    if (!vel_mode || !f->was_vel_mode) { wheel_pid_reset(&f->pid[0]); wheel_pid_reset(&f->pid[1]); }
    f->was_vel_mode = vel_mode;
    if (fresh && mode == 0) { pwm[0] = cmd0; pwm[1] = cmd1; }
    else if (fresh) {
        float w[2] = {cmd0, cmd1};
        if (mode == 2) { w[0] = (cmd0 - c->B * cmd1) / c->r; w[1] = (-cmd0 - c->B * cmd1) / c->r; }
        if (c->desat_on) { o->desat_k = wheel_desat_scale(&f->ds, w[0], w[1], o->vbatt_filt); w[0] *= o->desat_k; w[1] *= o->desat_k; }
        for (int i = 0; i < 2; ++i) {
            /* firmware: raw = ff(polarity*w) + polarity*pid; wheel-frame duty = polarity*raw */
            const float ff = c->polarity[i] * ff_pwm(c, c->polarity[i] * w[i], i);
            const float pid = wheel_pid_step(&f->pid[i], w[i] - o->wheel_vel[i]);
            pwm[i] = c->control_mode == 0 ? ff : c->control_mode == 1 ? pid : ff + pid;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (c->lpf_tau > 0.0f) { const float a = dt / c->lpf_tau; f->lpf[i] = a * pwm[i] + (1.0f - a) * f->lpf[i]; }
        else f->lpf[i] = pwm[i];
        o->pwm[i] = f->lpf[i];      /* published before the driver clips it, like /motor_pwm */
    }
    *out = *o;
}
