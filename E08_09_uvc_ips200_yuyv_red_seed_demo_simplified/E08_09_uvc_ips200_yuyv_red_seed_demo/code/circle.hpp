#ifndef _CIRCLE_HPP_
#define _CIRCLE_HPP_

/*
 * 圆环模块。
 * 负责圆环的状态识别与入环 / 出环期间的特殊循迹策略。
 */

#include "my_headfile.hpp"

enum circle_type_e {
    CIRCLE_NONE = 0,
    CIRCLE_LEFT_BEGIN,    // 发现左环特征
    CIRCLE_RIGHT_BEGIN,   // 发现右环特征
    CIRCLE_LEFT_IN,       // 准备入左环
    CIRCLE_RIGHT_IN,      // 准备入右环
    CIRCLE_LEFT_RUNNING,  // 左环内巡线
    CIRCLE_RIGHT_RUNNING, // 右环内巡线
    CIRCLE_LEFT_OUT,      // 准备出左环
    CIRCLE_RIGHT_OUT,     // 准备出右环
    CIRCLE_LEFT_END,      // 出环结束
    CIRCLE_RIGHT_END      // 出环结束
};

extern enum circle_type_e circle_type;
// track_type 描述当前主要依赖哪一侧边线做中线生成。
extern int track_type; // 0=TRACK_LEFT, 1=TRACK_RIGHT 
// 圆环 IN 状态编码器超时阈值；小于等于 0 表示关闭该保护。
extern int32_t circle_in_timeout_encoder_threshold;

enum circle_white_peak_preference_e {
    CIRCLE_WHITE_PEAK_GLOBAL = 0,
    CIRCLE_WHITE_PEAK_FIRST = 1,
    CIRCLE_WHITE_PEAK_SECOND = 2
};

// Longest-white 双峰选择偏好。run_circle() 只在实际圆环补线后置位，供下一帧起点搜索使用。
extern int circle_tc264_white_peak_preference;

enum circle_debug_patch_kind_e {
    CIRCLE_DEBUG_PATCH_NONE = 0,
    CIRCLE_DEBUG_PATCH_LEFT_IN_RIGHT = 1,
    CIRCLE_DEBUG_PATCH_LEFT_OUT_RIGHT = 2,
    CIRCLE_DEBUG_PATCH_RIGHT_IN_LEFT = 3,
    CIRCLE_DEBUG_PATCH_RIGHT_OUT_LEFT = 4
};

enum circle_debug_patch_start_source_e {
    CIRCLE_DEBUG_PATCH_SOURCE_NONE = 0,
    CIRCLE_DEBUG_PATCH_SOURCE_LEFT_BIRD = 1,
    CIRCLE_DEBUG_PATCH_SOURCE_LEFT_RAW = 2,
    CIRCLE_DEBUG_PATCH_SOURCE_HISTORY = 3,
    CIRCLE_DEBUG_PATCH_SOURCE_FALLBACK = 4,
    CIRCLE_DEBUG_PATCH_SOURCE_CORNER = 5,
    CIRCLE_DEBUG_PATCH_SOURCE_NEAR_LINE = 6,
    CIRCLE_DEBUG_PATCH_SOURCE_LEGACY = 7,
    CIRCLE_DEBUG_PATCH_SOURCE_RAW_LEFT = 8,
    CIRCLE_DEBUG_PATCH_SOURCE_FAR_LINE = 9
};

extern int circle_debug_patch_active;
extern int circle_debug_patch_kind;
extern int circle_debug_patch_start_source;
extern int circle_debug_patch_target_idx;
extern int circle_debug_patch_steps;
extern float circle_debug_patch_start_x;
extern float circle_debug_patch_start_y;
extern float circle_debug_patch_end_x;
extern float circle_debug_patch_end_y;
extern float circle_debug_patch_ctrl_x;
extern float circle_debug_patch_ctrl_y;
extern float circle_debug_patch_curve_factor;
extern float circle_debug_patch_dist;

// 左圆环出环专用：记录最近一次有效右角点，供 RIGHT_OUT 远线从角点上方继续搜索。
extern int circle_left_out_right_corner_history_valid;
extern int circle_left_out_right_corner_raw_x;
extern int circle_left_out_right_corner_raw_y;
extern float circle_left_out_right_corner_ipm_x;
extern float circle_left_out_right_corner_ipm_y;

// 右圆环出环专用：严格镜像 LEFT_OUT，记录最近一次有效左角点，供 RIGHT_OUT 左远线从角点上方继续搜索。
extern bool g_circle_right_out_left_corner_history_valid;
extern int g_circle_right_out_left_corner_raw_x;
extern int g_circle_right_out_left_corner_raw_y;
extern float g_circle_right_out_left_corner_ipm_x;
extern float g_circle_right_out_left_corner_ipm_y;

/**
 * 功能：检查当前帧是否满足左圆环或右圆环的触发条件。
 * 参数：无。
 * 返回：无。
 * 说明：只负责把普通巡线状态切换到圆环状态机入口，不负责真正补线和出环控制。
 */
void check_circle(void);
/**
 * 功能：执行圆环状态机，并在入环、环内、出环阶段调整补线和巡线策略。
 * 参数：无。
 * 返回：无。
 * 说明：应在识别完成后按帧调用，依赖边线点集、远线结果和编码器等全局状态。
 */
void run_circle(void);

#endif
