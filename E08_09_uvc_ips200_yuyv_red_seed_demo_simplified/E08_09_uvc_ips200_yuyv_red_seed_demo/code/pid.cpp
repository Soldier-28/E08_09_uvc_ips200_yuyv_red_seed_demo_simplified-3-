#include "my_headfile.hpp"
#include <math.h>

CascadePID Speed_PID;
CascadePID Steer_Angle_PID;
CascadePID Steer_Gyro_PID;

/**
 * 实现说明：
 * 1. 按输入参数写入比例、积分、微分系数与限幅阈值。
 * 2. 同时清零当前误差、历史误差和积分累加器，避免沿用上一次运行状态。
 * 注意：该函数不会验证系数是否合理，调用方需保证标定值可用。
 * 副作用：会覆盖传入 PID 结构体中的全部运行态字段。
 */
void PID_Init(CascadePID *pid, float p, float i, float d, float max_i, float max_out) {
    pid->kp = p; 
    pid->ki = i; 
    pid->kd = d;
    pid->error = 0; 
    pid->last_error = 0; 
    pid->prev_error = 0;
    pid->sum_error = 0;
    pid->integral_limit = max_i;
    pid->out_limit = max_out;
    pid->current = 0;
    pid->out = 0;
    PID_ClearDebug(pid);
}

void PID_ClearDebug(CascadePID *pid) {
    pid->debug_target = 0.0f;
    pid->debug_current = 0.0f;
    pid->debug_error_before = 0.0f;
    pid->debug_error = 0.0f;
    pid->debug_sum_before = 0.0f;
    pid->debug_sum_after_unclamped = 0.0f;
    pid->debug_effective_ki = 0.0f;
    pid->debug_p_term = 0.0f;
    pid->debug_i_term = 0.0f;
    pid->debug_d_term = 0.0f;
    pid->debug_raw_out = 0.0f;
    pid->debug_integral_clamped = 0;
    pid->debug_output_clamped = 0;
    pid->debug_nan_guard = 0;
}

/**
 * 实现说明：
 * 1. 先计算目标与反馈的误差，并把当前反馈缓存到 PID 结构体中。
 * 2. 积分项不是固定 `ki`，而是根据误差绝对值通过指数衰减，以减轻大误差场景下的积分饱和。
 * 3. 最后组合比例、积分和微分项，更新历史误差并执行输出限幅。
 * 注意：根据上下文推断，这里采用的是位置式 PID 变体，适合当前串级控制结构。
 * 副作用：会修改 PID 的 `current`、`error`、`sum_error`、`last_error`、`prev_error` 和 `out`。
 */
float PID_Realize(CascadePID *pid, float target, float current) {
    pid->debug_target = target;
    pid->debug_current = current;
    pid->debug_sum_before = pid->sum_error;
    pid->debug_integral_clamped = 0;
    pid->debug_output_clamped = 0;
    pid->debug_nan_guard = 0;

    if((target != target) || (current != current) ||
       (pid->kp != pid->kp) || (pid->ki != pid->ki) || (pid->kd != pid->kd) ||
       (pid->sum_error != pid->sum_error))
    {
        pid->debug_nan_guard = 1;
        target = 0.0f;
        current = 0.0f;
        if(pid->sum_error != pid->sum_error)
        {
            pid->sum_error = 0.0f;
        }
    }

    pid->current = current;
    pid->error = target - current;
    pid->debug_error_before = pid->error;
    pid->debug_error = pid->error;

    // 如果误差超过 60 (意味着速度掉了非常多，通常是因为急弯或被卡住)
    // if (pid->kp == 20.0f) { // 简单判断是否为速度环(你可以加个标志位更严谨)
    //     if (pid->error > 60.0f) pid->error = 60.0f; 
    //     if (pid->error < -60.0f) pid->error = -60.0f; 
    // }

    // 
    // 无论误差是正还是负，只要绝对值很大，就利用 exp() 衰减积分作用，彻底消除积分饱和与过冲！
    float current_ki = pid->ki * exp(-0.02f * fabs(pid->error));
    if(current_ki != current_ki)
    {
        current_ki = 0.0f;
        pid->debug_nan_guard = 1;
    }
    pid->debug_effective_ki = current_ki;

    pid->sum_error += current_ki * pid->error;
    pid->debug_sum_after_unclamped = pid->sum_error;

    // 积分限幅
    if (pid->sum_error > pid->integral_limit) {
        pid->sum_error = pid->integral_limit;
        pid->debug_integral_clamped = 1;
    }
    if (pid->sum_error < -pid->integral_limit) {
        pid->sum_error = -pid->integral_limit;
        pid->debug_integral_clamped = -1;
    }

    pid->debug_p_term = pid->kp * pid->error;
    pid->debug_i_term = pid->sum_error;
    pid->debug_d_term = pid->kd * (pid->error - pid->last_error);

    // PID 输出计算
    float out = pid->debug_p_term + 
                pid->debug_i_term + 
                pid->debug_d_term;
    pid->debug_raw_out = out;
    if(out != out)
    {
        out = 0.0f;
        pid->debug_nan_guard = 1;
    }

    // 更新历史误差
    pid->prev_error = pid->last_error;
    pid->last_error = pid->error;

    // 最终输出限幅
    if (out > pid->out_limit) {
        out = pid->out_limit;
        pid->debug_output_clamped = 1;
    }
    if (out < -pid->out_limit) {
        out = -pid->out_limit;
        pid->debug_output_clamped = -1;
    }

    pid->out = out;
    return out;
}




