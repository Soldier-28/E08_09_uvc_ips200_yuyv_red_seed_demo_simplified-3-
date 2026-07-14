#ifndef _CAR_CONTROL_HPP_
#define _CAR_CONTROL_HPP_

/*
 * 底盘控制接口。
 *
 * 当前控制链路只保留 PID：
 * 1. 固定目标速度 -> 速度 PID -> 基础 PWM
 * 2. 视觉误差 -> 转向外环 PID -> 目标角速度
 * 3. 目标角速度 -> 陀螺仪内环 PID -> 差速 PWM
 */

extern float AimSpeed;

/**
 * 功能：初始化底盘控制链路依赖的 PID 参数、两路无刷风扇与 IMU 设备。
 * 参数：无。
 * 返回：无。
 * 说明：应在控制线程进入周期循环前调用一次，完成后风扇保持默认转速，速度环、转向外环和陀螺仪内环即可参与闭环控制。
 */
void Car_Control_Init(void);
/**
 * 功能：执行一次底盘控制周期，输出当前帧对应的左右轮 PWM。
 * 参数：无。
 * 返回：无。
 * 说明：依赖图像模块已经更新 `pure_angle` 等全局状态，通常由固定周期线程持续调用。
 */
void Car_Control_Loop(void);

#endif
