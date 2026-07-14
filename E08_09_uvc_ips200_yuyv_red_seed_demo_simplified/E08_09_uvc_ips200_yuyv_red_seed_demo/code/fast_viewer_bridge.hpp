#ifndef _FAST_VIEWER_BRIDGE_HPP_
#define _FAST_VIEWER_BRIDGE_HPP_

#include "zf_common_typedef.hpp"

#include <cstddef>
#include <cstdint>

#define FAST_VIEWER_CHUNK_SIZE_DEFAULT 1400
#define FAST_VIEWER_CHUNK_SIZE_MIN     900
#define FAST_VIEWER_CHUNK_SIZE_MAX     1450
// Match the higher default image cadence so the browser can promote more
// same-frame image/metadata pairs without relying on CLI overrides.
#define FAST_VIEWER_METADATA_STEP_DEFAULT 1

/**
 * 功能：初始化快速上位机桥接链路。
 * 参数：
 * - viewer_ip：接收端 IP 地址字符串。
 * - viewer_port：接收端 UDP 端口。
 * - chunk_size_bytes：分片发送时每包负载大小。
 * 返回：`0` 表示成功，非零表示初始化失败。
 * 说明：成功后才能发送图像帧、控制量和同步元数据。
 */
int  fast_viewer_bridge_init(const char *viewer_ip, uint32_t viewer_port, size_t chunk_size_bytes);
/**
 * 功能：释放快速上位机桥接链路占用的资源。
 * 参数：无。
 * 返回：无。
 * 说明：程序退出前调用，用于关闭 socket 和清空内部状态。
 */
void fast_viewer_bridge_deinit(void);
/**
 * 功能：查询桥接链路当前是否已成功启用。
 * 参数：无。
 * 返回：`true` 表示可以继续发送数据。
 * 说明：常用于决定是否跳过 viewer 发布逻辑。
 */
bool fast_viewer_bridge_is_enabled(void);

struct FastViewerPidDebugSnapshot
{
    float kp;
    float ki;
    float kd;
    float target;
    float current;
    float error_before;
    float error;
    float sum_before;
    float sum_after_unclamped;
    float sum_error;
    float integral_limit;
    float out_limit;
    float effective_ki;
    float p_term;
    float i_term;
    float d_term;
    float raw_out;
    float out;
    int16_t flags;
};

struct FastViewerSpeedDecisionDebug
{
    float aim_speed;
    float selected_target_speed;
    float min_speed;
    float guide;
    float guide_up;
    float pure_angle;
    float speed_scale;
    float curve_left_target_speed;
    float curve_right_target_speed;
    float curve_outer_target_speed;
    float curve_inner_target_speed;
    float curve_inner_target_ratio;
    int16_t dynamic_speed_active;
    int16_t speed_integral_action;
    int16_t steer_integral_action;
    int16_t reserved;
    int16_t curve_target_active;
    int16_t curve_outer_wheel;
    int16_t curve_inner_wheel;
    int16_t reserved_curve_target;
};

/**
 * 功能：发布当前控制回路关键量，供上位机实时显示。
 * 参数：
 * - vision_angle：视觉引导角。
 * - target_yaw_rate：目标角速度。
 * - real_yaw_rate：实测角速度。
 * - target_speed：目标速度。
 * - real_speed：实测速度。
 * - steer_output：转向内环输出。
 * - left_pwm：左轮 PWM。
 * - right_pwm：右轮 PWM。
 * 返回：无。
 * 说明：该接口只更新内部缓存，不直接发送整帧图像。
 */
void fast_viewer_bridge_publish_control(
    float vision_angle,
    float target_yaw_rate,
    float real_yaw_rate,
    float target_speed,
    float real_speed,
    float steer_output,
    float left_pwm,
    float right_pwm);

/**
 * 功能：发布电机混控中间量，供离线包判断内外轮差速是否合理。
 * 参数：
 * - base_pwm：速度环输出。
 * - turn_pwm：转向内环输出。
 * - raw_left_pwm/raw_right_pwm：进入非线性混控前的线性差速 PWM。
 * - mixed_left_pwm/mixed_right_pwm：非线性混控后的浮点 PWM，限幅前。
 * - mixer_blend：混控融合权重，0 表示原始线性，1 表示完全进入非线性混控。
 * - outer_base_scale/outer_turn_scale/inner_turn_scale：当前内外轮公式系数。
 * - mixer_active：是否启用非线性混控。
 * - outer_wheel/inner_wheel：内外轮映射，0=无，1=左轮，2=右轮。
 * 返回：无。
 * 说明：该接口只更新内部缓存，不直接发送整帧图像。
 */
void fast_viewer_bridge_publish_motor_mixer_debug(
    float base_pwm,
    float turn_pwm,
    float raw_left_pwm,
    float raw_right_pwm,
    float mixed_left_pwm,
    float mixed_right_pwm,
    float mixer_blend,
    float outer_base_scale,
    float outer_turn_scale,
    float inner_turn_scale,
    int mixer_active,
    int outer_wheel,
    int inner_wheel);

/**
 * 功能：一次性发布控制量和电机混控中间量。
 * 说明：用于避免上位机元数据采样到“新控制量 + 旧混控量”的中间状态。
 */
void fast_viewer_bridge_publish_control_with_motor_mixer_debug(
    float vision_angle,
    float target_yaw_rate,
    float real_yaw_rate,
    float target_speed,
    float real_speed,
    float steer_output,
    float left_pwm,
    float right_pwm,
    float base_pwm,
    float turn_pwm,
    float raw_left_pwm,
    float raw_right_pwm,
    float mixed_left_pwm,
    float mixed_right_pwm,
    float mixer_blend,
    float outer_base_scale,
    float outer_turn_scale,
    float inner_turn_scale,
    int mixer_active,
    int outer_wheel,
    int inner_wheel);

/**
 * 功能：发布 PID 计算过程和动态速度决策调试量。
 * 说明：字段只用于上位机离线包分析，不参与控制输出。
 */
void fast_viewer_bridge_publish_pid_debug(
    const FastViewerPidDebugSnapshot &speed_pid,
    const FastViewerPidDebugSnapshot &steer_angle_pid,
    const FastViewerPidDebugSnapshot &steer_gyro_pid,
    const FastViewerSpeedDecisionDebug &speed_decision);

/**
 * 功能：一次性发布控制量、混控中间量、PID 计算过程和动态速度决策。
 * 说明：用于避免上位机元数据采样到不同控制周期的调试字段。
 */
void fast_viewer_bridge_publish_control_with_motor_mixer_and_pid_debug(
    float vision_angle,
    float target_yaw_rate,
    float real_yaw_rate,
    float target_speed,
    float real_speed,
    float steer_output,
    float left_pwm,
    float right_pwm,
    float base_pwm,
    float turn_pwm,
    float raw_left_pwm,
    float raw_right_pwm,
    float mixed_left_pwm,
    float mixed_right_pwm,
    float mixer_blend,
    float outer_base_scale,
    float outer_turn_scale,
    float inner_turn_scale,
    int mixer_active,
    int outer_wheel,
    int inner_wheel,
    const FastViewerPidDebugSnapshot &speed_pid,
    const FastViewerPidDebugSnapshot &steer_angle_pid,
    const FastViewerPidDebugSnapshot &steer_gyro_pid,
    const FastViewerSpeedDecisionDebug &speed_decision);

/**
 * 功能：发布当前图像处理耗时。
 * 参数：
 * - compute_ms：单帧计算耗时，单位毫秒。
 * 返回：无。
 * 说明：上位机可结合控制量与帧发送数据展示端到端负载。
 */
void fast_viewer_bridge_publish_compute_ms(double compute_ms);

/**
 * 功能：发送一帧 MJPG 编码图像到快速 viewer。
 * 参数：
 * - frame_id：帧号。
 * - width：图像宽度。
 * - height：图像高度。
 * - frame_ptr：JPEG 数据指针。
 * - frame_size：JPEG 数据长度。
 * - packet_count：返回实际发送的分片数量。
 * 返回：`true` 表示整帧发送成功。
 * 说明：内部会按 chunk 大小自动分片并附带帧级元数据。
 */
bool fast_viewer_bridge_send_mjpg_frame(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    const uint8_t *frame_ptr,
    size_t frame_size,
    uint32_t &packet_count);

/**
 * 功能：发送一帧 Gray8 原始灰度图到快速 viewer。
 * 参数：
 * - frame_id：帧号。
 * - width：图像宽度。
 * - height：图像高度。
 * - frame_ptr：灰度图缓冲区指针。
 * - frame_size：灰度数据长度。
 * - packet_count：返回实际发送的分片数量。
 * 返回：`true` 表示发送成功。
 * 说明：适合直接查看赛道灰度图和叠加标注结果。
 */
bool fast_viewer_bridge_send_gray8_frame(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    const uint8_t *frame_ptr,
    size_t frame_size,
    uint32_t &packet_count);

/**
 * 功能：发送一份与当前帧相关的调试元数据。
 * 参数：
 * - frame_id：关联帧号。
 * - width：图像宽度。
 * - height：图像高度。
 * - packet_count：返回元数据分片数量。
 * 返回：`true` 表示发送成功。
 * 说明：内容通常包括边线、目标框、状态量和控制调试数据。
 */
bool fast_viewer_bridge_send_metadata(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    uint32_t &packet_count);

/**
 * 功能：发送一份需要与图像帧严格同步的精简元数据。
 * 参数：
 * - frame_id：关联帧号。
 * - width：图像宽度。
 * - height：图像高度。
 * - packet_count：返回分片数量。
 * 返回：`true` 表示发送成功。
 * 说明：适用于 viewer 按帧重建控制量和目标状态的同步展示。
 */
bool fast_viewer_bridge_send_sync_metadata(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    uint32_t &packet_count);

#endif
