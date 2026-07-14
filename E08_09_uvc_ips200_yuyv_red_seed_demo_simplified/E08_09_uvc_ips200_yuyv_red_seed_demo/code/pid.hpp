#ifndef __PID_H__
#define __PID_H__

/*
 * 基础 PID 数据结构。
 * 速度环、视觉外环、陀螺仪内环都共用这一份实现。
 */

#include "zf_common_headfile.hpp"

// 统一的串级 PID 结构体
typedef struct {
    float kp;
    float ki;
    float kd;

    float error;
    float last_error;
    float prev_error;

    float sum_error;       // 积分累加器
    float integral_limit;  // 积分限幅
    float out_limit;       // 输出限幅

    float current;         
    float out;

    float debug_target;
    float debug_current;
    float debug_error_before;
    float debug_error;
    float debug_sum_before;
    float debug_sum_after_unclamped;
    float debug_effective_ki;
    float debug_p_term;
    float debug_i_term;
    float debug_d_term;
    float debug_raw_out;
    int debug_integral_clamped;
    int debug_output_clamped;
    int debug_nan_guard;
} CascadePID;

// 外部声明三个核心控制器
extern CascadePID Speed_PID;
extern CascadePID Steer_Angle_PID;
extern CascadePID Steer_Gyro_PID;

/**
 * 功能：初始化一个 PID 控制器的系数、限幅与历史状态。
 * 参数：
 * - pid：待初始化的 PID 对象指针。
 * - p：比例系数。
 * - i：积分系数。
 * - d：微分系数。
 * - max_i：积分项限幅。
 * - max_out：总输出限幅。
 * 返回：无。
 * 说明：调用后会清空误差历史和积分累加器，适合上电或重新标定时使用。
 */
void PID_Init(CascadePID *pid, float p, float i, float d, float max_i, float max_out);
/**
 * 功能：根据目标值与当前值计算一次 PID 输出。
 * 参数：
 * - pid：参与计算的 PID 对象指针。
 * - target：本周期目标值。
 * - current：本周期反馈值。
 * 返回：本次计算得到的限幅输出。
 * 说明：当前实现带有积分衰减机制，适合速度环和姿态环共用。
 */
float PID_Realize(CascadePID *pid, float target, float current);
void PID_ClearDebug(CascadePID *pid);

#endif
