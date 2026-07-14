#ifndef __MOTOR_H__
#define __MOTOR_H__

/*
 * 电机执行层接口。
 * 控制模块算出的左右轮 PWM 最终都从这里下发到底层驱动。
 */

#include "zf_common_headfile.hpp" // 确保包含基础头文件

extern zf_driver_pwm esc_pwm;

typedef struct
{
    int16 MAX;
    int16 MIN;
} limit;

extern int16 L_pwm_out;
extern int16 R_pwm_out;

/**
 * 功能：初始化电机 PWM 驱动的能力参数。
 * 参数：无。
 * 返回：无。
 * 说明：主要读取底层设备的占空比范围，为后续左右轮输出做限幅准备。
 */
void motor_init(void);
/**
 * 功能：把左右轮控制量转换为底层方向位与 PWM 占空比并下发。
 * 参数：
 * - motor_L：左轮目标输出，符号表示方向，绝对值表示力度。
 * - motor_R：右轮目标输出，符号表示方向，绝对值表示力度。
 * 返回：无。
 * 说明：该接口是控制层到执行层的唯一常规出口，会自动处理限幅与重复命令抑制。
 */
void motor_contorl(int16 motor_L, int16 motor_R);

/**
 * 功能：初始化风扇或 ESC 所对应的 PWM 输出通道。
 * 参数：无。
 * 返回：无。
 * 说明：调用后可通过 `fan_set_speed` 设置百分比形式的转速命令。
 */
void fan_init(void);
/**
 * 功能：按百分比设置风扇 PWM 占空比。
 * 参数：
 * - duty_percent：期望输出百分比，推荐范围 0 到 100。
 * 返回：无。
 * 说明：接口内部会做边界裁剪并映射到当前 ESC 控制脉宽。
 */
void fan_set_speed(float duty_percent);

/**
 * 功能：按标准电调高电平脉宽设置第 1 路风扇 PWM。
 * 参数：
 * - pulse_us：目标高电平脉宽，单位 us，推荐 1000 到 2000。
 * 返回：实际设置后 PWM 频率是否保持在 50Hz 且设备能力有效。
 * 说明：该接口会打印设置后的 freq、duty、duty_max 与换算脉宽，便于启动异常排查。
 */
bool fan_set_pulse_us(uint32 pulse_us);

/**
 * 功能：初始化新增的第 2 路 ESC PWM 输出通道。
 * 参数：无。
 * 返回：无。
 * 说明：该通道使用主板舵机接口 PWM，可用于第 2 路无刷风扇控制。
 */
void fan2_init(void);
/**
 * 功能：按百分比设置新增第 2 路 ESC 的 PWM 占空比。
 * 参数：
 * - duty_percent：期望输出百分比，推荐范围 0 到 100。
 * 返回：无。
 * 说明：映射规则与 `fan_set_speed` 保持一致，便于多路电调统一控制。
 */
void fan2_set_speed(float duty_percent);

/**
 * 功能：按标准电调高电平脉宽设置第 2 路风扇 PWM。
 * 参数：
 * - pulse_us：目标高电平脉宽，单位 us，推荐 1000 到 2000。
 * 返回：实际设置后 PWM 频率是否保持在 50Hz 且设备能力有效。
 * 说明：第 2 路当前使用主板舵机接口 PWM，日志格式与第 1 路保持一致。
 */
bool fan2_set_pulse_us(uint32 pulse_us);

void my_fan_set_speed(float duty_percent);
#endif
