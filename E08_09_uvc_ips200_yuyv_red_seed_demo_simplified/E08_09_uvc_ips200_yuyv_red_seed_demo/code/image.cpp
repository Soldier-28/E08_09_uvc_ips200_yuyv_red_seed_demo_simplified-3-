/*
 * 图像主处理模块。
 *
 * 阅读建议：
 * 1. 先看全局变量，理解原图、鸟瞰图、边线、中线这几组数据。
 * 2. 再看 generate_center_line() 和 calculate_control_error()，
 *    它们负责把“赛道几何”变成“控制误差”。
 * 3. 最后看 image_handle()，它串起整帧视觉流程。
 */

#include "my_headfile.hpp"
#include "openCV_find_red.hpp"
#include "perf_profile.hpp"
#include "zebra.hpp"

#include <chrono>
#include <math.h>
#include <stdarg.h>
#include <stdio.h> // 用于 sprintf

zf_device_ips200 ips200;
zf_device_uvc uvc_dev;

float control_debug_current_pure_angle = 0.0f;
int control_debug_weak_geometry = 0;
float control_debug_centerline_y_span = 0.0f;
float control_debug_centerline_max_gap = 0.0f;
int control_debug_aim_idx = -1;

namespace
{
    // 图像线程里是否开启目标检测。
    // 关闭后仍可保留纯循迹能力。
    bool g_enable_target_detect = true;
    constexpr bool kEnableLeftLineDebugLog = false;
    constexpr float kTargetBypassOutwardShift = 6.0f;
    constexpr uint32_t TARGET_DETECT_FRAME_STEP_PER_FRAME = 1U;
    constexpr int kTargetCurveSideMinReferencePoints = 24;
    constexpr int kTargetCurveSideNearIndex = 3;
    constexpr int kTargetCurveSideFarIndex = 18;
    constexpr int kTargetCurveSideSampleWindow = 5;
    constexpr float kTargetCurveSideDeltaThresholdPx = 6.0f;
    constexpr int kTargetCurveScanWidenExtraHeight = 28;
    constexpr int kTargetCurveScanWidenExtraWidth = 24;
    constexpr int kControlCenterlineHardMinPts = 3;
    constexpr float kControlAimForwardMin = 6.0f;
    constexpr float kControlAimForwardFallbackMin = 1.5f;
    constexpr int kControlHistoryHoldMaxFrames = 8;
    constexpr float kControlHistoryDecayStepDeg = 3.0f;
    constexpr float kControlHistoryDecayGuideStep = 12.0f;
    constexpr float kControlHistoryDecayDebugStepPx = 3.0f;
    constexpr float kControlCenterlineFirstYMaxJumpPx = 10.0f;
    constexpr float kControlCenterlineFirstYTrimTolerancePx = 6.0f;
    constexpr int kControlCenterlineFirstYHoldMaxFrames = 3;
    constexpr int kControlCenterlineSmoothPasses = 1;
    constexpr float kControlMonotonicReverseYGrowTolerance = 0.5f;
    constexpr int kOutOfBoundsZeroHeightFramesToLock = 3; // 出界保护连续确认

    bool g_control_error_history_valid = false;
    float g_control_error_history_angle = 0.0f;
    float g_control_error_history_angle_up = 0.0f;
    float g_control_error_history_angle_up_up = 0.0f;
    float g_control_error_history_guide_up = 0.0f;
    float g_control_error_history_guide_up_up = 0.0f;
    float g_control_error_history_dx = 0.0f;
    float g_control_error_history_dy = 0.0f;
    float g_control_error_history_dn = 0.0f;
    int g_control_error_history_aim_x = 0;
    int g_control_error_history_aim_y = 0;
    int g_control_history_hold_frames = 0;
    bool g_control_centerline_first_anchor_valid = false;
    int g_control_centerline_first_anchor_circle = -1;
    int g_control_centerline_first_anchor_track = -1;
    float g_control_centerline_first_anchor_x = 0.0f;
    float g_control_centerline_first_anchor_y = 0.0f;
    int g_control_centerline_first_anchor_hold_frames = 0;

    /**
     * 实现说明：
     * 1. 返回当前图像线程采用的目标检测帧步长。
     * 2. 首次调用时顺带打印一次相机实际帧率和步长配置，便于核对异步检测节奏。
     * 注意：
     * 该函数只负责提供配置值，不修改任何检测状态。
     */
    uint32_t get_target_detect_frame_step()
    {
        static bool printed = false;
        if (!printed)
        {
            const double actual_fps = uvc_dev.get_frame_fps();
            std::printf(
                "target detect step : %u (per-frame async tracking, camera fps=%.3f)\n",
                TARGET_DETECT_FRAME_STEP_PER_FRAME,
                (actual_fps > 0.0) ? actual_fps : static_cast<double>(UVC_FPS));
            printed = true;
        }
        return TARGET_DETECT_FRAME_STEP_PER_FRAME;
    }

    /**
     * 实现说明：
     * 1. 以当前稳态时钟减去阶段起点时间，换算得到单个阶段耗时。
     * 2. 统一返回毫秒浮点值，供图像链路各阶段性能统计复用。
     */
    double image_perf_stage_elapsed_ms(
        const std::chrono::steady_clock::time_point &begin_time)
    {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - begin_time)
            .count();
    }

    /**
     * 实现说明：
     * 1. 汇总图像主流程里已经枚举过的性能阶段耗时。
     * 2. 结果用于与总耗时对比，粗略判断还有多少时间落在未单独计量的步骤上。
     * 注意：
     * 根据上下文推断，本函数只统计“已知阶段”，不会自动覆盖新增枚举项。
     */
    double image_perf_known_stage_total_ms(const perf_stage_accumulator &perf_acc)
    {
        double known_total_ms = 0.0;
        const perf_stage_id image_stage_ids[] = {
            PERF_STAGE_IMAGE_BGR_DECODE,
            PERF_STAGE_IMAGE_GRAY_DECODE,
            PERF_STAGE_IMAGE_GRAY_COPY,
            PERF_STAGE_IMAGE_TARGET_POLL_ASYNC_DETECTION,
            PERF_STAGE_IMAGE_START_POINT,
            PERF_STAGE_IMAGE_LEFT_SCAN,
            PERF_STAGE_IMAGE_RIGHT_SCAN,
            PERF_STAGE_IMAGE_TARGET_DETECT,
            PERF_STAGE_IMAGE_TARGET_CAPTURE_LANE_SNAPSHOT,
            PERF_STAGE_IMAGE_TARGET_SUBMIT_ASYNC_DETECTION,
            PERF_STAGE_IMAGE_ROTATE,
            PERF_STAGE_IMAGE_BLUR_LEFT,
            PERF_STAGE_IMAGE_BLUR_RIGHT,
            PERF_STAGE_IMAGE_RESAMPLE_LEFT,
            PERF_STAGE_IMAGE_RESAMPLE_RIGHT,
            PERF_STAGE_IMAGE_ANGLE_LEFT,
            PERF_STAGE_IMAGE_ANGLE_RIGHT,
            PERF_STAGE_IMAGE_NMS_LEFT,
            PERF_STAGE_IMAGE_NMS_RIGHT,
            PERF_STAGE_IMAGE_FIND_CORNERS,
            PERF_STAGE_IMAGE_CHECK_ROAD,
            PERF_STAGE_IMAGE_CHECK_CIRCLE,
            PERF_STAGE_IMAGE_CHECK_CROSS,
            PERF_STAGE_IMAGE_RUN_CIRCLE,
            PERF_STAGE_IMAGE_RUN_CROSS,
            PERF_STAGE_IMAGE_GENERATE_CENTER_LINE,
            PERF_STAGE_IMAGE_CALC_CONTROL_ERROR,
            PERF_STAGE_IMAGE_LCD_DISPLAY,
        };

        for (perf_stage_id stage_id : image_stage_ids)
        {
            known_total_ms += perf_acc.total_ms[static_cast<size_t>(stage_id)];
        }
        return known_total_ms;
    }

    /**
     * 实现说明：
     * 1. 在指定起点附近取一个固定窗口，对边线 X 坐标做局部均值。
     * 2. 通过裁剪索引避免越界，为后续弯侧判断提供更稳定的参考值。
     */
    float average_line_x_window(
        const float pts[][2],
        int num,
        int begin_index,
        int sample_window)
    {
        if ((nullptr == pts) || (num <= 0) || (sample_window <= 0))
        {
            return 0.0f;
        }

        const int clamped_begin = clip(begin_index, 0, num - 1);
        const int clamped_end = clip(clamped_begin + sample_window - 1, 0, num - 1);
        float sum_x = 0.0f;
        int count = 0;
        for (int index = clamped_begin; index <= clamped_end; ++index)
        {
            sum_x += pts[index][0];
            ++count;
        }
        return (count > 0) ? (sum_x / static_cast<float>(count)) : 0.0f;
    }

    /**
     * 实现说明：
     * 1. 分别比较左右边线近端和远端的横向位移变化。
     * 2. 若均值明显向左或向右偏移，则据此判定当前绕行几何更像左弯还是右弯。
     * 注意：
     * 当参考点不足时返回未知，避免瞬时残缺边线误导绕行状态。
     */
    target_curve_side_e detect_curve_side_from_geometry()
    {
        float delta_sum = 0.0f;
        int valid_count = 0;

        if (rpts0s_num >= kTargetCurveSideMinReferencePoints)
        {
            const float near_x = average_line_x_window(
                rpts0s,
                rpts0s_num,
                kTargetCurveSideNearIndex,
                kTargetCurveSideSampleWindow);
            const float far_x = average_line_x_window(
                rpts0s,
                rpts0s_num,
                kTargetCurveSideFarIndex,
                kTargetCurveSideSampleWindow);
            delta_sum += (near_x - far_x);
            ++valid_count;
        }

        if (rpts1s_num >= kTargetCurveSideMinReferencePoints)
        {
            const float near_x = average_line_x_window(
                rpts1s,
                rpts1s_num,
                kTargetCurveSideNearIndex,
                kTargetCurveSideSampleWindow);
            const float far_x = average_line_x_window(
                rpts1s,
                rpts1s_num,
                kTargetCurveSideFarIndex,
                kTargetCurveSideSampleWindow);
            delta_sum += (near_x - far_x);
            ++valid_count;
        }

        if (valid_count <= 0)
        {
            return CURVE_SIDE_UNKNOWN;
        }

        const float mean_delta = delta_sum / static_cast<float>(valid_count);
        if (mean_delta > kTargetCurveSideDeltaThresholdPx)
        {
            return CURVE_SIDE_LEFT;
        }
        if (mean_delta < -kTargetCurveSideDeltaThresholdPx)
        {
            return CURVE_SIDE_RIGHT;
        }
        return CURVE_SIDE_UNKNOWN;
    }

    /**
     * 实现说明：
     * 1. 将一条参考线按原顺序拷贝到输出缓存。
     * 2. 主要给绕行时直接复用单边线生成中线时使用，避免原数组被后续处理覆盖。
     */
    int copy_reference_line(
        const float pts_in[][2],
        int num,
        float pts_out[][2])
    {
        if ((nullptr == pts_in) || (nullptr == pts_out) || (num <= 0))
        {
            return 0;
        }

        for (int index = 0; index < num; ++index)
        {
            pts_out[index][0] = pts_in[index][0];
            pts_out[index][1] = pts_in[index][1];
        }
        return num;
    }

    int copy_shifted_bypass_line(
        const float pts_in[][2],
        int num,
        float pts_out[][2],
        target_bypass_turn_dir_e turn_dir,
        float shift_dist,
        int step)
    {
        if ((nullptr == pts_in) || (nullptr == pts_out) || (num <= 0))
        {
            return 0;
        }
        if (shift_dist <= 0.0f)
        {
            return copy_reference_line(pts_in, num, pts_out);
        }

        for (int i = 0; i < num; ++i)
        {
            int c_step = step;
            if (i < c_step)
                c_step = i;
            if (num - 1 - i < c_step)
                c_step = num - 1 - i;

            int p = i - c_step;
            int n = i + c_step;
            if (p == n)
            {
                p = (i > 0) ? i - 1 : 0;
                n = (i < num - 1) ? i + 1 : num - 1;
            }

            const float dx = pts_in[n][0] - pts_in[p][0];
            const float dy = pts_in[n][1] - pts_in[p][1];
            float nx = 0.0f;
            float ny = 0.0f;
            float fallback_nx = 0.0f;
            if (turn_dir == BYPASS_TURN_LEFT)
            {
                nx = dy;
                ny = -dx;
                fallback_nx = -1.0f;
            }
            else
            {
                nx = -dy;
                ny = dx;
                fallback_nx = 1.0f;
            }

            const float len = sqrtf(nx * nx + ny * ny);
            if (len > 1e-3f)
            {
                nx /= len;
                ny /= len;
            }
            else
            {
                nx = fallback_nx;
                ny = 0.0f;
            }

            pts_out[i][0] = pts_in[i][0] + nx * shift_dist;
            pts_out[i][1] = pts_in[i][1] + ny * shift_dist;
        }
        return num;
    }

    /**
     * 实现说明：
     * 1. 过滤掉从近到远过程中 Y 明显反向变大的点，保留近似水平和轻微抖动。
     * 2. 用于重采样前清理异常回摆点，避免把有效的上边界/补线片段误删到只剩极短中线。
     */
    int sanitize_monotonic_path(float pts[][2], int num)
    {
        if ((nullptr == pts) || (num <= 1))
        {
            return num;
        }

        int write_index = 1;
        for (int index = 1; index < num; ++index)
        {
            if (pts[index][1] <= (pts[write_index - 1][1] + kControlMonotonicReverseYGrowTolerance))
            {
                pts[write_index][0] = pts[index][0];
                pts[write_index][1] = pts[index][1];
                ++write_index;
            }
        }
        return write_index;
    }

    void smooth_centerline_path(float pts[][2], int num, int passes)
    {
        if ((nullptr == pts) || (num <= 2) || (passes <= 0))
        {
            return;
        }

        float tmp[MT9V03X_HH][2];
        for (int pass = 0; pass < passes; ++pass)
        {
            tmp[0][0] = pts[0][0];
            tmp[0][1] = pts[0][1];
            for (int index = 1; index < num - 1; ++index)
            {
                tmp[index][0] = (pts[index - 1][0] + pts[index][0] * 2.0f + pts[index + 1][0]) * 0.25f;
                tmp[index][1] = (pts[index - 1][1] + pts[index][1] * 2.0f + pts[index + 1][1]) * 0.25f;
            }
            tmp[num - 1][0] = pts[num - 1][0];
            tmp[num - 1][1] = pts[num - 1][1];
            for (int index = 0; index < num; ++index)
            {
                pts[index][0] = tmp[index][0];
                pts[index][1] = tmp[index][1];
            }
        }
    }

    /**
     * 实现说明：
     * 1. 单边线法向平移后，近端点可能被法向的 y 分量推到车体后方。
     * 2. 使用当前 crop 后真实边线起点的鸟瞰 y 作为基准，裁掉平移产生的近端尾段。
     */
    int align_single_shifted_centerline_bottom(float pts[][2], int num, float reference_y)
    {
        if ((nullptr == pts) || (num <= 1))
        {
            return num;
        }

        int best_index = 0;
        const float first_diff = fabsf(pts[0][1] - reference_y);
        float best_diff = first_diff;
        for (int index = 1; index < num; ++index)
        {
            const float diff = fabsf(pts[index][1] - reference_y);
            if (diff < best_diff)
            {
                best_diff = diff;
                best_index = index;
            }
        }

        if (best_index <= 0 ||
            (first_diff - best_diff) < 1.0f ||
            (num - best_index) < kControlCenterlineHardMinPts)
        {
            return num;
        }

        const int new_num = num - best_index;
        for (int index = 0; index < new_num; ++index)
        {
            pts[index][0] = pts[best_index + index][0];
            pts[index][1] = pts[best_index + index][1];
        }
        return new_num;
    }

    int trim_centerline_prefix(float pts[][2], int num, int begin_index)
    {
        if ((nullptr == pts) || (num <= 0) || (begin_index <= 0))
        {
            return num;
        }
        if (begin_index >= num)
        {
            return 0;
        }

        const int new_num = num - begin_index;
        for (int index = 0; index < new_num; ++index)
        {
            pts[index][0] = pts[begin_index + index][0];
            pts[index][1] = pts[begin_index + index][1];
        }
        return new_num;
    }

    bool circle_out_direct_farline_centerline_active()
    {
        if (circle_debug_patch_active == 0)
        {
            return false;
        }

        const bool source_is_direct_farline =
            circle_debug_patch_start_source == CIRCLE_DEBUG_PATCH_SOURCE_FAR_LINE ||
            (circle_debug_patch_start_source == CIRCLE_DEBUG_PATCH_SOURCE_HISTORY &&
             fabsf(circle_debug_patch_curve_factor) < 1e-4f);
        if (!source_is_direct_farline)
        {
            return false;
        }

        return (circle_type == CIRCLE_LEFT_OUT &&
                track_type == 2 &&
                circle_debug_patch_kind == CIRCLE_DEBUG_PATCH_LEFT_OUT_RIGHT) ||
               (circle_type == CIRCLE_RIGHT_OUT &&
                track_type == 1 &&
                circle_debug_patch_kind == CIRCLE_DEBUG_PATCH_RIGHT_OUT_LEFT);
    }

    int constrain_circle_out_centerline_first_anchor(float pts[][2], int num)
    {
        if ((nullptr == pts) || (num <= 0))
        {
            return num;
        }

        const int current_circle_type = static_cast<int>(circle_type);
        const bool circle_out_track_active =
            (circle_type == CIRCLE_LEFT_OUT && track_type == 2) ||
            (circle_type == CIRCLE_RIGHT_OUT && track_type == 1);
        if (!circle_out_track_active)
        {
            g_control_centerline_first_anchor_valid = false;
            g_control_centerline_first_anchor_hold_frames = 0;
            return num;
        }

        const bool same_state =
            g_control_centerline_first_anchor_valid &&
            g_control_centerline_first_anchor_circle == current_circle_type &&
            g_control_centerline_first_anchor_track == track_type;

        if (same_state)
        {
            const float first_y_jump = fabsf(pts[0][1] - g_control_centerline_first_anchor_y);
            if (first_y_jump > kControlCenterlineFirstYMaxJumpPx &&
                g_control_centerline_first_anchor_hold_frames < kControlCenterlineFirstYHoldMaxFrames)
            {
                int best_index = 0;
                float best_diff = first_y_jump;
                for (int index = 1; index < num; ++index)
                {
                    if ((num - index) < kControlCenterlineHardMinPts)
                    {
                        break;
                    }
                    const float diff = fabsf(pts[index][1] - g_control_centerline_first_anchor_y);
                    if (diff < best_diff)
                    {
                        best_diff = diff;
                        best_index = index;
                    }
                }

                if (best_index > 0 && best_diff <= kControlCenterlineFirstYTrimTolerancePx)
                {
                    num = trim_centerline_prefix(pts, num, best_index);
                }
                else
                {
                    pts[0][0] = g_control_centerline_first_anchor_x;
                    pts[0][1] = g_control_centerline_first_anchor_y;
                }
                ++g_control_centerline_first_anchor_hold_frames;
            }
            else
            {
                g_control_centerline_first_anchor_hold_frames = 0;
            }
        }
        else
        {
            g_control_centerline_first_anchor_hold_frames = 0;
        }

        if (num > 0)
        {
            g_control_centerline_first_anchor_valid = true;
            g_control_centerline_first_anchor_circle = current_circle_type;
            g_control_centerline_first_anchor_track = track_type;
            g_control_centerline_first_anchor_x = pts[0][0];
            g_control_centerline_first_anchor_y = pts[0][1];
        }
        return num;
    }

    void control_reset_debug_geometry(int weak_geometry)
    {
        control_debug_current_pure_angle = 0.0f;
        control_debug_weak_geometry = weak_geometry;
        control_debug_centerline_y_span = 0.0f;
        control_debug_centerline_max_gap = 0.0f;
        control_debug_aim_idx = -1;
    }

    /**
     * 实现说明：
     * 1. 把目标绕行状态枚举压缩成短字符串，供调试面板显示。
     * 2. 该版本只关注 viewer 可读性，因此直绕与弯绕都显示为同一类缩写。
     */
    const char *target_state_name_local(target_state_e state)
    {
        switch (state)
        {
        case TARGET_NONE:
            return "NONE";
        case TARGET_FOUND:
            return "FOUND";
        case TARGET_STRAIGHT_BYPASS:
            return "BYP";
        case TARGET_CURVE_BYPASS:
            return "BYP";
        case TARGET_PASSING:
            return "PASS";
        case TARGET_DONE:
            return "DONE";
        default:
            return "?";
        }
    }

    /**
     * 实现说明：
     * 1. 每帧同步当前转向误差，并在弯道绕行模式下刷新弯侧判定。
     * 2. 非弯道场景会按状态清空或保持弯侧缓存，避免旧判定污染后续逻辑。
     * 副作用：
     * 会修改全局的 `current_steer_error` 与 `bypass_curve_side`。
     */
    void update_bypass_geometry_state()
    {
        current_steer_error = pure_angle;

        if (bypass_mode != BYPASS_MODE_CURVE)
        {
            if ((target_state != TARGET_CURVE_BYPASS) && (target_state != TARGET_PASSING))
            {
                bypass_curve_side = CURVE_SIDE_UNKNOWN;
            }
            return;
        }

        const target_curve_side_e detected_curve_side = detect_curve_side_from_geometry();
        if ((detected_curve_side != CURVE_SIDE_UNKNOWN) ||
            ((target_state != TARGET_CURVE_BYPASS) && (target_state != TARGET_PASSING)))
        {
            bypass_curve_side = static_cast<int32_t>(detected_curve_side);
        }
    }
}

/**
 * 实现说明：
 * 1. 统一修改图像线程内的目标检测开关。
 * 2. 关闭后仅停止本帧目标检测调度，不影响基础循迹流程。
 */
void image_set_target_detect_enabled(bool enabled)
{
    g_enable_target_detect = enabled;
}

/**
 * 实现说明：
 * 1. 返回当前图像线程是否允许触发目标检测。
 * 2. 供外部状态机或调试命令读取，不做额外副作用。
 */
bool image_is_target_detect_enabled(void)
{
    return g_enable_target_detect;
}

bool image_out_of_bounds_is_locked(void)
{
    return image_out_of_bounds_locked != 0;
}

int image_get_out_of_bounds_zero_height_frames(void)
{
    return image_out_of_bounds_zero_height_frames;
}

// ====================== 0. 宏定义与配置 ======================
#ifdef MIN
#undef MIN
#endif
#define MIN(a, b) (((a) < (b)) ? (a) : (b))

#ifndef PI
#define PI 3.1415926535f
#endif

// 颜色定义 (RGB565)
#ifndef RGB565_RED
#define RGB565_RED 0xF800
#define RGB565_GREEN 0x07E0
#define RGB565_BLUE 0x001F
#define RGB565_YELLOW 0xFFE0
#define RGB565_CYAN 0x07FF
#define RGB565_MAGENTA 0xF81F
#define RGB565_WHITE 0xFFFF
#define RGB565_BLACK 0x0000
#define RGB565_GRAY 0x8410
#endif

// 显示坐标配置 (IPS200用的)
#define RAW_Y 0
#define IPM_Y 140
#define TXT_Y 280

// ====================== 全局变量 ======================
// 这一段变量可按“边线 -> 鸟瞰图 -> 中线 -> 控制量”来理解。
float rptsn[MT9V03X_HH][2];
int rptsn_num = 0;
float pure_angle = 0.0f;
float aim_distance = 0.30f;

#define CBH_MULTIPLIER 10000
int CBH_THRESHOLD = 5000; // 默认值，稍后会被自动整定覆盖
#define CBH_STEP 2

int Lpt0_found = 0;
int Lpt1_found = 0;
int Lpt0_rpts0s_id = 0;
int Lpt1_rpts1s_id = 0;
bool is_straight0 = false, is_straight1 = false;
bool Ypt0_found = false, Ypt1_found = false;
int Ypt0_rpts0s_id = 0, Ypt1_rpts1s_id = 0;
int cross_debug_right_corner_valid_count = 0;
int cross_debug_right_corner_first_id = -1;
int cross_debug_right_corner_best_id = -1;
int cross_debug_right_corner_pick_id = -1;
int cross_debug_right_corner_pick_source = 0;
float cross_debug_right_corner_first_angle_deg = 0.0f;
float cross_debug_right_corner_first_conf_deg = 0.0f;
float cross_debug_right_corner_first_thres_deg = 0.0f;
float cross_debug_right_corner_first_dx = 0.0f;
float cross_debug_right_corner_first_dy = 0.0f;
float cross_debug_right_corner_best_angle_deg = 0.0f;
float cross_debug_right_corner_best_conf_deg = 0.0f;
float cross_debug_right_corner_best_thres_deg = 0.0f;
float cross_debug_right_corner_best_dx = 0.0f;
float cross_debug_right_corner_best_dy = 0.0f;
int cross_debug_right_corner_recheck_ok = 0;
float cross_debug_right_corner_recheck_angle_deg = 0.0f;
float cross_debug_right_corner_recheck_dx = 0.0f;
float cross_debug_right_corner_recheck_dy = 0.0f;

// 用于缓存真实的角点物理坐标，防止被补线函数篡改
float true_Lpt0_x = 0, true_Lpt0_y = 0;
float true_Lpt1_x = 0, true_Lpt1_y = 0;

extern int cross_enc_count;
extern int far_ipts0[MT9V03X_HH][2];
extern int far_ipts1[MT9V03X_HH][2];
extern int far_ipts0_num;
extern int far_ipts1_num;
extern int far_Lpt0_rpts0s_id;
extern int far_Lpt1_rpts1s_id;

extern bool debug_target_found;
extern int debug_roi_x;
extern int debug_roi_y;
extern int debug_roi_w;

// ：接收底层传来的透视梯形四个顶点坐标
extern float target_trap_x[4];
extern float target_trap_y[4];

int block_size = 13;
int clip_value = 8;
float sample_dist = 0.02f; // 2cm采样间距
int pixel_per_meter = 55;  // 100cm对应55像素，换算成每米像素数
float angle_dist = 0.1f;
int line_blur_kernel = 7;
int nms_kernel = 5;
float ROAD_WIDTH = 0.45f;
#ifndef E08_DISABLE_CIRCLE_TRIGGER_FOR_TARGET_TEST
#define E08_DISABLE_CIRCLE_TRIGGER_FOR_TARGET_TEST 0
#endif
constexpr bool kDisableCircleTriggerForTargetTest = (E08_DISABLE_CIRCLE_TRIGGER_FOR_TARGET_TEST != 0);
constexpr bool kDisableZebraTriggerForTargetTest = false;

// 参数说明: 图像尺寸=320x240, 摄像头物理中点=173

// 1. 透视变换矩阵 (原图 -> 鸟瞰图)
float rot[3][3] = {
    {-7.308707f, 0.000000f, 281.741425f}, // Row 0: Cal Bird Y
    {-6.167546f, -0.883905f, 309.459103f}, // Row 1: Cal Bird X
    {-0.038259f, 0.000000f, 1.000000f}  // Row 2: Scale Factor
};

// 2. 逆透视变换矩阵 (鸟瞰图 -> 原图，用于绘图或插值)
float inv_rot[3][3] = {
    {-0.136823f, -0.000000f, 38.548736f}, 
    {-0.877978f, 0.537184f, 81.126354f}, 
    {-0.005235f, -0.000000f, 1.000000f}  
};
int ipts0[MT9V03X_HH][2];
int ipts1[MT9V03X_HH][2];         // 原始图像坐标系下的边线坐标   ipts0左边线 ipts1右边线
int ipts0_num = 0, ipts1_num = 0; // 原图像边线数量
float rpts0[MT9V03X_HH][2];
float rpts1[MT9V03X_HH][2];       // 鸟瞰图坐标系下的边线坐标   rpts0左边线 rpts1右边线
int rpts0_num = 0, rpts1_num = 0; // 鸟瞰图边线数量
float rpts0b[MT9V03X_HH][2];
float rpts1b[MT9V03X_HH][2];
int rpts0b_num = 0, rpts1b_num = 0;
float rpts0s[MT9V03X_HH][2];
float rpts1s[MT9V03X_HH][2];
int rpts0s_num = 0, rpts1s_num = 0;

uint8 mt9v03x_image[MT9V03X_H][MT9V03X_W];
image_t img_raw = {.data = NULL, .width = MT9V03X_W, .height = MT9V03X_H, .step = MT9V03X_W};
int image_line_scan_begin_y = 0;
bool image_zebra_triggered = false;
int image_left_search_start_x = 0;
int image_left_search_start_y = 0;
int image_right_search_start_x = 0;
int image_right_search_start_y = 0;
int image_tc264_longest_white_x = -1;
int image_tc264_longest_white_top_y = -1;
int image_tc264_longest_white_scan_y = -1;
int image_tc264_longest_white_height = 0;
int image_tc264_white_peak_preference_used = CIRCLE_WHITE_PEAK_GLOBAL;
int image_tc264_white_peak_sample_count = 0;
int image_tc264_white_peak_accepted_count = 0;
int image_tc264_white_peak_selected_rank = -1;
int image_tc264_white_peak_fallback_to_global = 0;
int image_tc264_white_peak_global_x = -1;
int image_tc264_white_peak_global_top_y = -1;
int image_tc264_white_peak_global_height = 0;
int image_tc264_white_peak_first_x = -1;
int image_tc264_white_peak_first_top_y = -1;
int image_tc264_white_peak_first_height = 0;
int image_tc264_white_peak_second_x = -1;
int image_tc264_white_peak_second_top_y = -1;
int image_tc264_white_peak_second_height = 0;
int image_out_of_bounds_zero_height_frames = 0;
int image_out_of_bounds_locked = 0;

// 在 image.cpp 顶部的全局变量区加入：
extern bool debug_target_found;
extern int debug_roi_x;
extern int debug_roi_y;
extern int debug_roi_w;

// ====================== 上位机相关全局变量 ======================
zf_driver_tcp_client tcp_client_dev;

// 320x240 的大缓冲区
uint16 image_copy[TCP_TOTAL_H][TCP_TOTAL_W];

/**
 * 实现说明：
 * 1. 对底层 TCP 发送接口做一层薄封装，便于直接交给上位机助手库注册。
 * 2. 不增加任何协议逻辑，保持发送路径最短。
 */
uint32 tcp_send_wrap(const uint8 *buf, uint32 len) { return tcp_client_dev.send_data(buf, len); }
/**
 * 实现说明：
 * 1. 从 TCP 客户端读取数据，并在读到内容时原样打印十六进制调试日志。
 * 2. 该日志主要用于观察上位机下发的控制命令或握手报文。
 * 副作用：
 * 成功读取后会向标准输出打印一行原始字节流。
 */
uint32 tcp_read_wrap(uint8 *buf, uint32 len)
{
    uint32 read_len = tcp_client_dev.read_data(buf, len);

    // 如果真的读到了数据，瞬间将其以 16 进制打印出来
    if (read_len > 0)
    {
        POLL_PRINTF("[TCP_RECV] Len: %d | Raw Data: ", read_len);
        for (uint32 i = 0; i < read_len; i++)
        {
            POLL_PRINTF("%02X ", buf[i]);
        }
        POLL_PRINTF("\n");
    }
    return read_len;
}

// ====================== 图像控制相关全局变量 ======================
// 这些量最终会被控制模块直接读取。
float cx = 0, cy = 0;
float Guide = 0;
float Guide_up = 0;
float Guide_up_up = 0; // 第三级
float pure_angle_up = 0;
float pure_angle_up_up = 0;      // 第三级角度
float AIM_DISTANCE_UP = 0.8f;    // 中端预瞄距离
float AIM_DISTANCE_UP_UP = 2.0f; // 远端预瞄距离 (长直道预警)
constexpr bool kEnableRightCrossTerminalDebug = false;

// 用于可视化 Debug 的中间变量
float debug_dx = 0;  // 横向边长
float debug_dy = 0;  // 纵向边长
float debug_dn = 0;  // 斜边长
int debug_aim_x = 0; // 近端预瞄点X坐标
int debug_aim_y = 0; // 近端预瞄点Y坐标

extern int target_override_track_type;
extern float target_shift_offset;

void debug_right_cross_farline_flicker(uint32_t frame_id)
{
    if (!kEnableRightCrossTerminalDebug)
    {
        return;
    }
    static int last_cross_type = -1;
    static int last_blind_patch = -1;
    static int last_source = -1;
    static int last_corner_ok = -1;
    static int last_lpt1_found = -1;
    static int last_lpt1_id = -1;
    static int last_seed_found = -1;
    static int last_far_found = -1;
    static int last_far_num = -1;
    static int last_start_x = -999;
    static int last_start_y = -999;
    static int last_hit_x = -999;
    static int last_hit_y = -999;
    static int seq = 0;

    const bool relevant =
        (cross_type == CROSS_HALF_RIGHT) ||
        ((cross_type == CROSS_NONE) && (Lpt1_found || far_Lpt1_found || start1_x > 0));
    if (!relevant)
    {
        return;
    }

    ++seq;
    const int blind_patch_value = blind_patch_active ? 1 : 0;
    const int lpt1_value = Lpt1_found ? 1 : 0;
    const int far_found_value = far_Lpt1_found ? 1 : 0;
    const int lpt1_id_value = Lpt1_found ? Lpt1_rpts1s_id : -1;
    const bool print_now =
        (cross_type != last_cross_type) ||
        (blind_patch_value != last_blind_patch) ||
        (cross_debug_right_farline_source != last_source) ||
        (cross_debug_right_farline_corner_ok != last_corner_ok) ||
        (lpt1_value != last_lpt1_found) ||
        (lpt1_id_value != last_lpt1_id) ||
        (cross_debug_right_farline_seed_found != last_seed_found) ||
        (far_found_value != last_far_found) ||
        (far_rpts1s_num != last_far_num) ||
        (abs(start1_x - last_start_x) >= 6) ||
        (abs(start1_y - last_start_y) >= 6) ||
        (cross_debug_right_farline_hit_x != last_hit_x) ||
        (cross_debug_right_farline_hit_y != last_hit_y) ||
        ((seq % 6) == 0);
    if (!print_now)
    {
        return;
    }

    int lpt1_raw_x = -1;
    int lpt1_raw_y = -1;
    if (Lpt1_found)
    {
        lpt1_raw_x = image_project_ipm_to_raw_x(true_Lpt1_x, true_Lpt1_y);
        lpt1_raw_y = image_project_ipm_to_raw_y(true_Lpt1_x, true_Lpt1_y);
    }

    int ipts_head_x = -1;
    int ipts_head_y = -1;
    int ipts_tail_x = -1;
    int ipts_tail_y = -1;
    if (ipts1_num > 0)
    {
        ipts_head_x = ipts1[0][0];
        ipts_head_y = ipts1[0][1];
        ipts_tail_x = ipts1[ipts1_num - 1][0];
        ipts_tail_y = ipts1[ipts1_num - 1][1];
    }

    std::fprintf(
        stdout,
        "[cross_r_dbg] frame=%u type=%d blind=%d lpt1=%d id=%d raw=(%d,%d) corner_ok=%d src=%d start=(%d,%d) near_pts=%d bird_pts=%d near_head=(%d,%d) near_tail=(%d,%d) seed=%d hit=(%d,%d) far_pts=%d far_found=%d far_id=%d hist=%d flat=%d nx=%.2f ny=%.2f state=%s\n",
        frame_id,
        static_cast<int>(cross_type),
        blind_patch_value,
        lpt1_value,
        lpt1_id_value,
        lpt1_raw_x,
        lpt1_raw_y,
        cross_debug_right_farline_corner_ok,
        cross_debug_right_farline_source,
        start1_x,
        start1_y,
        ipts1_num,
        rpts1s_num,
        ipts_head_x,
        ipts_head_y,
        ipts_tail_x,
        ipts_tail_y,
        cross_debug_right_farline_seed_found,
        cross_debug_right_farline_hit_x,
        cross_debug_right_farline_hit_y,
        far_rpts1s_num,
        far_found_value,
        far_Lpt1_found ? far_Lpt1_rpts1s_id : -1,
        cross_debug_right_farline_history_count,
        cross_debug_right_farline_flat_cnt,
        cross_debug_right_farline_nx,
        cross_debug_right_farline_ny,
        cross_state_info);
    std::fflush(stdout);

    last_cross_type = cross_type;
    last_blind_patch = blind_patch_value;
    last_source = cross_debug_right_farline_source;
    last_corner_ok = cross_debug_right_farline_corner_ok;
    last_lpt1_found = lpt1_value;
    last_lpt1_id = lpt1_id_value;
    last_seed_found = cross_debug_right_farline_seed_found;
    last_far_found = far_found_value;
    last_far_num = far_rpts1s_num;
    last_start_x = start1_x;
    last_start_y = start1_y;
    last_hit_x = cross_debug_right_farline_hit_x;
    last_hit_y = cross_debug_right_farline_hit_y;
}

void debug_right_corner_status(uint32_t frame_id)
{
    if (!kEnableRightCrossTerminalDebug)
    {
        return;
    }
    static int last_lpt1_found = -1;
    static int last_pick_id = -999;
    static int last_first_id = -999;
    static int last_best_id = -999;
    static int last_recheck_ok = -1;
    static int last_valid_count = -1;
    static int last_raw_x = -999;
    static int last_raw_y = -999;
    static int seq = 0;

    const bool relevant =
        (cross_type == CROSS_HALF_RIGHT) ||
        blind_patch_active ||
        Lpt1_found ||
        (cross_debug_right_corner_valid_count > 0);
    if (!relevant)
    {
        return;
    }

    ++seq;
    int raw_x = -1;
    int raw_y = -1;
    if (Lpt1_found && Lpt1_rpts1s_id >= 0 && Lpt1_rpts1s_id < rpts1s_num)
    {
        raw_x = image_project_ipm_to_raw_x(true_Lpt1_x, true_Lpt1_y);
        raw_y = image_project_ipm_to_raw_y(true_Lpt1_x, true_Lpt1_y);
    }

    const bool print_now =
        (Lpt1_found != last_lpt1_found) ||
        (cross_debug_right_corner_pick_id != last_pick_id) ||
        (cross_debug_right_corner_first_id != last_first_id) ||
        (cross_debug_right_corner_best_id != last_best_id) ||
        (cross_debug_right_corner_recheck_ok != last_recheck_ok) ||
        (cross_debug_right_corner_valid_count != last_valid_count) ||
        (raw_x != last_raw_x) ||
        (raw_y != last_raw_y) ||
        ((seq % 6) == 0);
    if (!print_now)
    {
        return;
    }

    std::fprintf(
        stdout,
        "[corner_r_dbg] frame=%u type=%d blind=%d near_pts=%d bird_pts=%d straight=%d ypt=%d yid=%d lpt1=%d pick=%d src=%d raw=(%d,%d) valid=%d first=%d a1=%.1f c1=%.1f t1=%.1f dx1=%.1f dy1=%.1f best=%d a2=%.1f c2=%.1f t2=%.1f dx2=%.1f dy2=%.1f reok=%d ra=%.1f rdx=%.1f rdy=%.1f state=%s\n",
        frame_id,
        static_cast<int>(cross_type),
        blind_patch_active ? 1 : 0,
        ipts1_num,
        rpts1s_num,
        is_straight1 ? 1 : 0,
        Ypt1_found ? 1 : 0,
        Ypt1_found ? Ypt1_rpts1s_id : -1,
        Lpt1_found ? 1 : 0,
        Lpt1_found ? Lpt1_rpts1s_id : -1,
        cross_debug_right_corner_pick_source,
        raw_x,
        raw_y,
        cross_debug_right_corner_valid_count,
        cross_debug_right_corner_first_id,
        cross_debug_right_corner_first_angle_deg,
        cross_debug_right_corner_first_conf_deg,
        cross_debug_right_corner_first_thres_deg,
        cross_debug_right_corner_first_dx,
        cross_debug_right_corner_first_dy,
        cross_debug_right_corner_best_id,
        cross_debug_right_corner_best_angle_deg,
        cross_debug_right_corner_best_conf_deg,
        cross_debug_right_corner_best_thres_deg,
        cross_debug_right_corner_best_dx,
        cross_debug_right_corner_best_dy,
        cross_debug_right_corner_recheck_ok,
        cross_debug_right_corner_recheck_angle_deg,
        cross_debug_right_corner_recheck_dx,
        cross_debug_right_corner_recheck_dy,
        cross_state_info);
    std::fflush(stdout);

    last_lpt1_found = Lpt1_found;
    last_pick_id = cross_debug_right_corner_pick_id;
    last_first_id = cross_debug_right_corner_first_id;
    last_best_id = cross_debug_right_corner_best_id;
    last_recheck_ok = cross_debug_right_corner_recheck_ok;
    last_valid_count = cross_debug_right_corner_valid_count;
    last_raw_x = raw_x;
    last_raw_y = raw_y;
}

// ====================== 初始化函数  ======================
// 负责显示链路准备以及目标检测器热身。
void display_init(void)
{
    Warmup_Target_Board_Detector();
    if (DISPLAY_MODE == 0)
    {
        if (tcp_client_dev.init("192.168.5.12", 8086) == 0)
        // if(tcp_client_dev.init("172.20.10.3", 8086) == 0)
        {
            printf("TCP Client Online\n");
            seekfree_assistant_interface_init(tcp_send_wrap, tcp_read_wrap);

            // [CRITICAL FIX] 这里必须告诉上位机我们发的是 TCP_TOTAL_W (320) 宽的图像！
            // 之前填的是 MT9V03X_W (160)，导致显示错位覆盖。
            seekfree_assistant_camera_information_config(SEEKFREE_ASSISTANT_SCC8660, (uint8 *)image_copy[0], TCP_TOTAL_W, TCP_TOTAL_H);
        }
        else
        {
            printf("TCP Client Error\n");
        }
    }
}

// ... (保留 clip, Cal_rot_x 等数学函数，内容不变，此处省略以节省篇幅) ...
// 请务必保留原 image.cpp 中第 135 行到 450 行左右的所有算法函数
/**
 * 实现说明：
 * 1. 将整数裁剪到给定上下界之间。
 * 2. 作为图像坐标和索引的公共保护函数，避免大量手写边界判断。
 */
int clip(int x, int low, int up) { return x > up ? up : (x < low ? low : x); }
#undef AT
#undef AT_CLIP
#define AT(img, x, y) ((img)->data[(y) * (img)->step + (x)])
#define AT_CLIP(img, x, y) AT(img, clip(x, 0, (img)->width - 1), clip(y, 0, (img)->height - 1))
/**
 * 实现说明：
 * 1. 使用原图到鸟瞰图的透视矩阵求解目标点在 IPM 中的 X 坐标。
 * 2. 先计算齐次分母并做防零保护，再完成投影变换。
 */
float Cal_rot_x(float x, float y)
{
    float d = rot[2][0] * y + rot[2][1] * x + rot[2][2];
    if (fabs(d) < 1e-4f)
        d = (d > 0) ? 1e-4f : -1e-4f; // 防除零
    return (rot[1][0] * y + rot[1][1] * x + rot[1][2]) / d;
}
/**
 * 实现说明：
 * 1. 使用同一透视矩阵求解目标点在鸟瞰图中的 Y 坐标。
 * 2. 与 `Cal_rot_x` 对称，统一复用分母稳定化逻辑。
 */
float Cal_rot_y(float x, float y)
{
    float d = rot[2][0] * y + rot[2][1] * x + rot[2][2];
    if (fabs(d) < 1e-4f)
        d = (d > 0) ? 1e-4f : -1e-4f;
    return (rot[0][0] * y + rot[0][1] * x + rot[0][2]) / d;
}
/**
 * 实现说明：
 * 1. 将鸟瞰图点逆投影回原图 X 坐标。
 * 2. 用于调试绘图和中线回投时保持与正向透视一致的边界处理。
 */
float Cal_inv_rot_x(float x, float y)
{
    float d = inv_rot[2][0] * y + inv_rot[2][1] * x + 1.0f;
    if (fabs(d) < 1e-4f)
        d = (d > 0) ? 1e-4f : -1e-4f;
    return (inv_rot[1][0] * y + inv_rot[1][1] * x + inv_rot[1][2]) / d;
}
/**
 * 实现说明：
 * 1. 将鸟瞰图点逆投影回原图 Y 坐标。
 * 2. 主要服务于上位机可视化，把鸟瞰结果叠回灰度原图。
 */
float Cal_inv_rot_y(float x, float y)
{
    float d = inv_rot[2][0] * y + inv_rot[2][1] * x + 1.0f;
    if (fabs(d) < 1e-4f)
        d = (d > 0) ? 1e-4f : -1e-4f;
    return (inv_rot[0][0] * y + inv_rot[0][1] * x + inv_rot[0][2]) / d;
}

/**
 * 实现说明：
 * 1. 对目标点左右两个相邻像素做亮度差分，输出归一化后的对比度分数。
 * 2. `direction` 决定期待亮边出现在哪一侧，方向不符时直接判 0。
 */
int calc_contrast(image_t *img, int x, int y, int direction)
{
    if (x < 2 || x > img->width - 3)
        return 0;
    int sum_left = 0, sum_right = 0;
    sum_left = AT_CLIP(img, x - 1, y);
    sum_right = AT_CLIP(img, x, y);
    int sum = sum_left + sum_right;
    if (sum == 0)
        return 0;
    int diff = 0;
    if (direction == 0)
    {
        if (sum_right > sum_left)
            diff = sum_right - sum_left;
        else
            return 0;
    }
    else
    {
        if (sum_left > sum_right)
            diff = sum_left - sum_right;
        else
            return 0;
    }
    return (diff * CBH_MULTIPLIER) / sum;
}
/**
 * 实现说明：
 * 1. 按半车道宽将整条边线平移到理论中心线位置。
 * 2. `side=0` 视为左线右移，其他值视为右线左移。
 * 注意：
 * 这里采用固定宽度平移，不额外考虑曲率补偿。
 */
void shift_line(float pts_in[][2], int num, float pts_out[][2], int *num_out, int side)
{
    *num_out = num;
    float shift = (side == 0) ? -(ROAD_WIDTH * pixel_per_meter / 2.0f) : (ROAD_WIDTH * pixel_per_meter / 2.0f);
    for (int i = 0; i < num; i++)
    {
        pts_out[i][0] = pts_in[i][0] + shift;
        pts_out[i][1] = pts_in[i][1];
    }
}
// =================================================================
// [测试工具] 左边线单边平移深度诊断仪
// =================================================================
/**
 * 实现说明：
 * 1. 抽取左边线若干关键点，打印切向量、法向量和最终平移结果。
 * 2. 用于人工排查“单边补线后中线方向不对”的问题。
 * 副作用：
 * 该函数只做串口调试输出，不参与正式控制闭环。
 */
void debug_left_translation(float shift_dist, int step)
{
    POLL_PRINTF("\n========== LEFT LINE TRANSLATION DEBUG ==========\n");
    POLL_PRINTF("Config: rpts0s_num = %d, shift_dist = %.2f, step = %d\n", rpts0s_num, shift_dist, step);

    if (rpts0s_num <= step * 2)
    {
        POLL_PRINTF("ERROR: rpts0s_num (%d) is too small to calculate normals!\n", rpts0s_num);
        return;
    }

    // 抽样检查 3 个关键点：起点、中点、终点。防止打印太多刷屏
    int sample_indices[] = {step, rpts0s_num / 2, rpts0s_num - 1 - step};

    for (int k = 0; k < 3; k++)
    {
        int i = sample_indices[k];
        if (i < 0 || i >= rpts0s_num)
            continue;

        int idx_prev = clip(i - step, 0, rpts0s_num - 1);
        int idx_next = clip(i + step, 0, rpts0s_num - 1);

        float p_prev_x = rpts0s[idx_prev][0];
        float p_prev_y = rpts0s[idx_prev][1];
        float p_curr_x = rpts0s[i][0];
        float p_curr_y = rpts0s[i][1];
        float p_next_x = rpts0s[idx_next][0];
        float p_next_y = rpts0s[idx_next][1];

        // 1. 切线向量
        float dx = p_next_x - p_prev_x;
        float dy = p_next_y - p_prev_y;

        // 2. 原始法向量 (左线向右平移的经典公式)
        float nx_raw = -dy;
        float ny_raw = dx;

        // 3. 归一化
        float len = sqrtf(nx_raw * nx_raw + ny_raw * ny_raw);
        float nx_norm = 0, ny_norm = 0;
        if (len > 0.001f)
        {
            nx_norm = nx_raw / len;
            ny_norm = ny_raw / len;
        }
        else
        {
            nx_norm = 1.0f;
            ny_norm = 0.0f; // 长度为0时的兜底
        }

        // 4. 强制符号纠正 (模拟您代码里的 if (nx < 0) )
        float nx_final = nx_norm;
        float ny_final = ny_norm;
        bool sign_flipped = false;
        if (nx_final < 0)
        {
            nx_final = -nx_final;
            ny_final = -ny_final;
            sign_flipped = true;
        }

        // 5. 最终平移结果
        float translated_x = p_curr_x + nx_final * shift_dist;
        float translated_y = p_curr_y + ny_final * shift_dist;

        POLL_PRINTF("\n--- Sample Point [Index: %d] ---\n", i);
        POLL_PRINTF("1. Raw Pts : Prev(%.1f, %.1f) -> Curr(%.1f, %.1f) -> Next(%.1f, %.1f)\n",
                    p_prev_x, p_prev_y, p_curr_x, p_curr_y, p_next_x, p_next_y);
        POLL_PRINTF("2. Vector  : dx = %.2f, dy = %.2f\n", dx, dy);
        POLL_PRINTF("3. Normal  : nx_raw = %.2f, ny_raw = %.2f | length = %.2f\n", nx_raw, ny_raw, len);
        POLL_PRINTF("4. Norm'd  : nx_norm = %.3f, ny_norm = %.3f\n", nx_norm, ny_norm);
        POLL_PRINTF("5. Correct : nx_final = %.3f, ny_final = %.3f (Flipped? %s)\n", nx_final, ny_final, sign_flipped ? "YES" : "NO");
        POLL_PRINTF("6. Result  : Shifted_X = %.1f, Shifted_Y = %.1f (Offset: dx=%+.1f, dy=%+.1f)\n",
                    translated_x, translated_y, nx_final * shift_dist, ny_final * shift_dist);
    }
    POLL_PRINTF("=================================================\n\n");
}
// 由左右边线生成最终控制中线。
// 双线正常时取中点，单边丢失时做法向平移补偿，最后统一重采样。
void generate_center_line(void)
{
    float temp_line[MT9V03X_HH][2];
    int temp_num = 0;

    const float default_shift = 12.5f;
    int current_track_type = track_type;
    const int step = 5;
    const bool bypass_active = target_bypass_is_active();
    const target_bypass_turn_dir_e active_turn_dir =
        static_cast<target_bypass_turn_dir_e>(bypass_turn_dir);
    bool is_single_shifted = false;
    float single_shift_reference_y = 0.0f;
    bool keep_circle_nonmonotonic_path = false;
    const bool direct_farline_centerline =
        circle_out_direct_farline_centerline_active();

    bypass_centerline_rule = TARGET_CENTERLINE_RULE_NORMAL;
    bypass_centerline_valid = false;
    target_shift_offset = 0.0f;

    if (bypass_active)
    {
        // 绕行时在原有单边线基础上向外平移，避免压到目标图片。
        if ((active_turn_dir == BYPASS_TURN_LEFT) && (rpts0s_num > 2))
        {
            temp_num = copy_shifted_bypass_line(
                rpts0s,
                rpts0s_num,
                temp_line,
                active_turn_dir,
                kTargetBypassOutwardShift,
                step);
            bypass_centerline_rule = TARGET_CENTERLINE_RULE_STRAIGHT_LEFT_EDGE;
            bypass_centerline_valid = (temp_num > 0);
            target_shift_offset = (temp_num > 0) ? kTargetBypassOutwardShift : 0.0f;
        }
        else if ((active_turn_dir == BYPASS_TURN_RIGHT) && (rpts1s_num > 2))
        {
            temp_num = copy_shifted_bypass_line(
                rpts1s,
                rpts1s_num,
                temp_line,
                active_turn_dir,
                kTargetBypassOutwardShift,
                step);
            bypass_centerline_rule = TARGET_CENTERLINE_RULE_STRAIGHT_RIGHT_EDGE;
            bypass_centerline_valid = (temp_num > 0);
            target_shift_offset = (temp_num > 0) ? kTargetBypassOutwardShift : 0.0f;
        }
    }

    if (temp_num <= 0)
    {
        if (bypass_active)
        {
            bypass_centerline_rule = TARGET_CENTERLINE_RULE_FALLBACK;
        }

        if (current_track_type == 1 || (current_track_type == 0 && rpts0s_num > 10 && ipts0_num - ipts1_num > 90))
        {
            if (rpts0s_num > 2)
            {
                temp_num = rpts0s_num;
                for (int i = 0; i < rpts0s_num; i++)
                {
                    // 对称求导：防止端点法向量乱转
                    int c_step = step;
                    if (i < c_step)
                        c_step = i;
                    if (rpts0s_num - 1 - i < c_step)
                        c_step = rpts0s_num - 1 - i;

                    int p = i - c_step;
                    int n = i + c_step;
                    if (p == n)
                    {
                        p = (i > 0) ? i - 1 : 0;
                        n = (i < rpts0s_num - 1) ? i + 1 : rpts0s_num - 1;
                    }

                    float dx = rpts0s[n][0] - rpts0s[p][0];
                    float dy = rpts0s[n][1] - rpts0s[p][1];

                    // 【大道至简】：左线逆时针求法向，永远向右内侧指，绝不翻转！
                    float nx = -dy;
                    float ny = dx;

                    float len = sqrtf(nx * nx + ny * ny);
                    if (len > 1e-3)
                    {
                        nx /= len;
                        ny /= len;
                    }
                    else
                    {
                        nx = 1.0f;
                        ny = 0.0f;
                    }

                    temp_line[i][0] = rpts0s[i][0] + nx * default_shift;
                    temp_line[i][1] = rpts0s[i][1] + ny * default_shift;
                }
                is_single_shifted = true;
                single_shift_reference_y = rpts0s[0][1];
                keep_circle_nonmonotonic_path =
                    circle_type == CIRCLE_RIGHT_RUNNING ||
                    (direct_farline_centerline && circle_type == CIRCLE_RIGHT_OUT);
            }
        }
        // =================================================================
        // 2. 强制右线平移 (或混合模式退化为右线)
        // =================================================================
        else if (current_track_type == 2 || (current_track_type == 0 && rpts1s_num > 10 && ipts1_num - ipts0_num > 90))
        {
            if (rpts1s_num > 2)
            {
                temp_num = rpts1s_num;
                for (int i = 0; i < rpts1s_num; i++)
                {
                    // 对称求导：防止端点法向量乱转
                    int c_step = step;
                    if (i < c_step)
                        c_step = i;
                    if (rpts1s_num - 1 - i < c_step)
                        c_step = rpts1s_num - 1 - i;

                    int p = i - c_step;
                    int n = i + c_step;
                    if (p == n)
                    {
                        p = (i > 0) ? i - 1 : 0;
                        n = (i < rpts1s_num - 1) ? i + 1 : rpts1s_num - 1;
                    }

                    float dx = rpts1s[n][0] - rpts1s[p][0];
                    float dy = rpts1s[n][1] - rpts1s[p][1];

                    // 【大道至简】：右线顺时针求法向，永远向左内侧指，绝不翻转！
                    float nx = dy;
                    float ny = -dx;

                    float len = sqrtf(nx * nx + ny * ny);
                    if (len > 1e-3)
                    {
                        nx /= len;
                        ny /= len;
                    }
                    else
                    {
                        nx = -1.0f;
                        ny = 0.0f;
                    }

                    temp_line[i][0] = rpts1s[i][0] + nx * default_shift;
                    temp_line[i][1] = rpts1s[i][1] + ny * default_shift;
                }
                is_single_shifted = true;
                single_shift_reference_y = rpts1s[0][1];
                keep_circle_nonmonotonic_path =
                    circle_type == CIRCLE_LEFT_RUNNING ||
                    (direct_farline_centerline && circle_type == CIRCLE_LEFT_OUT);
            }
        }
        // =================================================================
        // 3. 混合模式 (正常双线合成)
        // =================================================================
        else if (current_track_type == 0 && rpts0s_num > 10 && rpts1s_num > 10 && abs(ipts0_num - ipts1_num) <= 90)
        {
            temp_num = MIN(rpts0s_num, rpts1s_num);
            for (int i = 0; i < temp_num; i++)
            {
                temp_line[i][0] = (rpts0s[i][0] + rpts1s[i][0]) / 2.0f;
                temp_line[i][1] = (rpts0s[i][1] + rpts1s[i][1]) / 2.0f;
            }
        }
    }

    if (is_single_shifted && temp_num > 1)
    {
        temp_num = align_single_shifted_centerline_bottom(
            temp_line,
            temp_num,
            single_shift_reference_y);
    }

    if (temp_num > 1 && !keep_circle_nonmonotonic_path)
    {
        temp_num = sanitize_monotonic_path(temp_line, temp_num);
    }

    if (is_single_shifted && temp_num > 2)
    {
        smooth_centerline_path(temp_line, temp_num, kControlCenterlineSmoothPasses);
        if (temp_num > 1 && !keep_circle_nonmonotonic_path)
        {
            temp_num = sanitize_monotonic_path(temp_line, temp_num);
        }
    }

    if (temp_num > 1)
    {
        temp_num = constrain_circle_out_centerline_first_anchor(temp_line, temp_num);
    }

    if (temp_num <= 1)
    {
        rptsn_num = 0;
        return;
    }

    rptsn_num = MT9V03X_HH;
    resample_points(temp_line, temp_num, rptsn, &rptsn_num, sample_dist * pixel_per_meter);
}

float control_centerline_y_span()
{
    if (rptsn_num <= 0)
    {
        return 0.0f;
    }
    float min_y = rptsn[0][1];
    float max_y = rptsn[0][1];
    for (int i = 1; i < rptsn_num; ++i)
    {
        if (rptsn[i][1] < min_y)
        {
            min_y = rptsn[i][1];
        }
        if (rptsn[i][1] > max_y)
        {
            max_y = rptsn[i][1];
        }
    }
    return max_y - min_y;
}

float control_centerline_max_gap()
{
    float max_gap = 0.0f;
    for (int i = 1; i < rptsn_num; ++i)
    {
        const float dx = rptsn[i][0] - rptsn[i - 1][0];
        const float dy = rptsn[i][1] - rptsn[i - 1][1];
        const float gap = sqrtf(dx * dx + dy * dy);
        if (gap > max_gap)
        {
            max_gap = gap;
        }
    }
    return max_gap;
}

bool control_select_forward_aim_index(int preferred_idx, float min_forward_gap, int *selected_idx)
{
    if (selected_idx == nullptr || rptsn_num <= 0)
    {
        return false;
    }

    preferred_idx = clip(preferred_idx, 0, rptsn_num - 1);
    for (int i = preferred_idx; i < rptsn_num; ++i)
    {
        if ((cy - rptsn[i][1]) >= min_forward_gap)
        {
            *selected_idx = i;
            return true;
        }
    }
    for (int i = preferred_idx - 1; i >= 0; --i)
    {
        if ((cy - rptsn[i][1]) >= min_forward_gap)
        {
            *selected_idx = i;
            return true;
        }
    }
    int best_index = -1;
    float best_forward_gap = -1000000.0f;
    for (int i = 0; i < rptsn_num; ++i)
    {
        const float forward_gap = cy - rptsn[i][1];
        if (forward_gap > best_forward_gap)
        {
            best_forward_gap = forward_gap;
            best_index = i;
        }
    }
    if (best_index >= 0 && best_forward_gap >= kControlAimForwardFallbackMin)
    {
        *selected_idx = best_index;
        return true;
    }
    return false;
}

float control_angle_from_index(int aim_idx, float *out_dx, float *out_dy, float *out_dn)
{
    aim_idx = clip(aim_idx, 0, rptsn_num - 1);
    float dx = rptsn[aim_idx][0] - cx;
    float dy = cy - rptsn[aim_idx][1];
    if (dy < 0.01f)
    {
        dy = 0.01f;
    }
    const float dn2 = dx * dx + dy * dy;
    if (out_dx != nullptr)
    {
        *out_dx = dx;
    }
    if (out_dy != nullptr)
    {
        *out_dy = dy;
    }
    if (out_dn != nullptr)
    {
        *out_dn = sqrtf(dn2);
    }
    if (dn2 > 0.001f)
    {
        return atanf(dx / dy) * 180.0f / PI;
    }
    return 0.0f;
}

void control_store_error_history()
{
    g_control_error_history_valid = true;
    g_control_error_history_angle = pure_angle;
    g_control_error_history_angle_up = pure_angle_up;
    g_control_error_history_angle_up_up = pure_angle_up_up;
    g_control_error_history_guide_up = Guide_up;
    g_control_error_history_guide_up_up = Guide_up_up;
    g_control_error_history_dx = debug_dx;
    g_control_error_history_dy = debug_dy;
    g_control_error_history_dn = debug_dn;
    g_control_error_history_aim_x = debug_aim_x;
    g_control_error_history_aim_y = debug_aim_y;
    g_control_history_hold_frames = 0;
}

void control_apply_zero_error()
{
    pure_angle = 0.0f;
    pure_angle_up = 0.0f;
    pure_angle_up_up = 0.0f;
    Guide = 0.0f;
    Guide_up = 0.0f;
    Guide_up_up = 0.0f;
    debug_dx = 0.0f;
    debug_dy = 0.0f;
    debug_dn = 0.0f;
    debug_aim_x = 0;
    debug_aim_y = 0;
}

float control_step_toward_zero(float value, float max_step)
{
    if (value > max_step)
    {
        return value - max_step;
    }
    if (value < -max_step)
    {
        return value + max_step;
    }
    return 0.0f;
}

void control_apply_history_or_zero()
{
    if (g_control_error_history_valid &&
        g_control_history_hold_frames < kControlHistoryHoldMaxFrames)
    {
        ++g_control_history_hold_frames;
        pure_angle = g_control_error_history_angle;
        pure_angle_up = g_control_error_history_angle_up;
        pure_angle_up_up = g_control_error_history_angle_up_up;
        Guide = clip(pure_angle, -150.0f, 150.0f);
        Guide_up = g_control_error_history_guide_up;
        Guide_up_up = g_control_error_history_guide_up_up;
        debug_dx = g_control_error_history_dx;
        debug_dy = g_control_error_history_dy;
        debug_dn = g_control_error_history_dn;
        debug_aim_x = g_control_error_history_aim_x;
        debug_aim_y = g_control_error_history_aim_y;
        return;
    }
    if (g_control_error_history_valid)
    {
        pure_angle = control_step_toward_zero(
            g_control_error_history_angle,
            kControlHistoryDecayStepDeg);
        pure_angle_up = control_step_toward_zero(
            g_control_error_history_angle_up,
            kControlHistoryDecayStepDeg);
        pure_angle_up_up = control_step_toward_zero(
            g_control_error_history_angle_up_up,
            kControlHistoryDecayStepDeg);
        Guide = clip(pure_angle, -150.0f, 150.0f);
        Guide_up = control_step_toward_zero(
            g_control_error_history_guide_up,
            kControlHistoryDecayGuideStep);
        Guide_up_up = control_step_toward_zero(
            g_control_error_history_guide_up_up,
            kControlHistoryDecayGuideStep);
        debug_dx = control_step_toward_zero(
            g_control_error_history_dx,
            kControlHistoryDecayDebugStepPx);
        debug_dy = g_control_error_history_dy;
        debug_dn = g_control_error_history_dn;
        debug_aim_x = g_control_error_history_aim_x;
        debug_aim_y = g_control_error_history_aim_y;

        g_control_error_history_angle = pure_angle;
        g_control_error_history_angle_up = pure_angle_up;
        g_control_error_history_angle_up_up = pure_angle_up_up;
        g_control_error_history_guide_up = Guide_up;
        g_control_error_history_guide_up_up = Guide_up_up;
        g_control_error_history_dx = debug_dx;
        g_control_history_hold_frames = kControlHistoryHoldMaxFrames;

        if (pure_angle == 0.0f &&
            pure_angle_up == 0.0f &&
            pure_angle_up_up == 0.0f &&
            Guide_up == 0.0f &&
            Guide_up_up == 0.0f &&
            debug_dx == 0.0f)
        {
            g_control_error_history_valid = false;
            g_control_history_hold_frames = 0;
            control_apply_zero_error();
        }
        return;
    }
    control_apply_zero_error();
}

/**
 * 实现说明：
 * 1. 读取中线在近、中、远三组预瞄点处的几何关系，转成控制模块直接使用的角度/引导量。
 * 2. 盲跑状态下优先输出绕行模块给定的固定指令；正常状态下则使用透视坐标实时计算。
 * 3. 有当前帧有效预瞄点时直接输出本帧纯跟踪角；无有效点时才短暂保持历史。
 * 副作用：
 * 会更新 `Guide`、`pure_angle`、`cx/cy` 以及多组调试变量。
 */
// 把中线几何关系转成控制层使用的视觉误差。
// 近 / 中 / 远三组预瞄量都会在这里同步更新。
void calculate_control_error(void)
{
    control_reset_debug_geometry(0);

    // =======================================================
    // 盲跑霸王条款！
    // 只要处于盲跑状态，直接无视摄像头，强行输出差速并退出函数！
    // 绝对不能让丢线逻辑打断盲跑！
    // =======================================================
    if (target_is_blind_passing)
    {
        Guide = target_blind_guide;
        pure_angle = target_blind_guide; // 同步纯跟踪角度
        Guide_up = target_blind_guide;   // 占位，防止突变
        Guide_up_up = target_blind_guide;
        debug_dn = 0;
        control_debug_current_pure_angle = target_blind_guide;
        return; // 💥 拿着盲跑数据，直接强行退出！
    }

    // 【关键修复】：无论中线是否足够，都先刷新车体参考点，避免丢线帧沿用旧 car_pos。
    const float raw_bottom_reference_y = static_cast<float>(image_get_effective_bottom_row());
    cx = Cal_rot_x(MT9V03X_W / 2.0f, raw_bottom_reference_y);
    cy = Cal_rot_y(MT9V03X_W / 2.0f, raw_bottom_reference_y);

    // =======================================================
    // 正常循迹：丢线保护逻辑
    // =======================================================
    if (rptsn_num < kControlCenterlineHardMinPts)
    {
        control_reset_debug_geometry(1);
        control_apply_history_or_zero();
        return;
    }

    // =======================================================
    // 正常循迹：偏差计算逻辑
    // =======================================================
    // 确定近端、中端、远端的预瞄点索引
    const int preferred_aim_idx = (int)clip(roundf(aim_distance / sample_dist), 0, rptsn_num - 1);
    const int preferred_aim_idx_up = (int)clip(roundf(AIM_DISTANCE_UP / sample_dist), 0, rptsn_num - 1);
    const int preferred_aim_idx_up_up = (int)clip(roundf(AIM_DISTANCE_UP_UP / sample_dist), 0, rptsn_num - 1);

    int aim_idx = preferred_aim_idx;
    if (!control_select_forward_aim_index(preferred_aim_idx, kControlAimForwardMin, &aim_idx))
    {
        aim_idx = preferred_aim_idx;
    }

    const float centerline_y_span = control_centerline_y_span();
    const float centerline_max_gap = control_centerline_max_gap();
    control_debug_centerline_y_span = centerline_y_span;
    control_debug_centerline_max_gap = centerline_max_gap;
    control_debug_weak_geometry = 0;
    control_debug_aim_idx = aim_idx;

    // -------------------------------------------------------
    // 1. 近端预瞄计算 (主转向依据)
    // -------------------------------------------------------
    debug_aim_x = (int)rptsn[aim_idx][0];
    debug_aim_y = (int)rptsn[aim_idx][1];

    float dx = 0.0f;
    float dy = 0.0f;
    float dn = 0.0f;
    pure_angle = control_angle_from_index(aim_idx, &dx, &dy, &dn);
    control_debug_current_pure_angle = pure_angle;
    debug_dx = dx;
    debug_dy = dy;
    debug_dn = dn;

    // 非盲跑状态下，正常使用视觉算法计算出的偏差
    Guide = pure_angle;
    Guide = clip(Guide, -150.0f, 150.0f);

    // -------------------------------------------------------
    // 2. 中端预瞄计算 (用于前瞻与曲率预判)
    // -------------------------------------------------------
    int aim_idx_up = preferred_aim_idx_up;
    if (!control_select_forward_aim_index(preferred_aim_idx_up, kControlAimForwardMin, &aim_idx_up))
    {
        aim_idx_up = aim_idx;
    }
    float dx_up = 0.0f;
    pure_angle_up = control_angle_from_index(aim_idx_up, &dx_up, nullptr, nullptr);

    Guide_up = dx_up * fabs(pure_angle_up);
    Guide_up = clip(Guide_up, -150.0f, 150.0f);

    // -------------------------------------------------------
    // 3. 远端预瞄计算 (用于长直道加速预警等)
    // -------------------------------------------------------
    int aim_idx_up_up = preferred_aim_idx_up_up;
    if (!control_select_forward_aim_index(preferred_aim_idx_up_up, kControlAimForwardMin, &aim_idx_up_up))
    {
        aim_idx_up_up = aim_idx_up;
    }
    float dx_up_up = 0.0f;
    pure_angle_up_up = control_angle_from_index(aim_idx_up_up, &dx_up_up, nullptr, nullptr);

    Guide_up_up = dx_up_up * fabs(pure_angle_up_up);
    Guide_up_up = clip(Guide_up_up, -150.0f, 150.0f);

    control_store_error_history();
}
/**
 * 实现说明：
 * 1. 根据上下文推断，这里原本用于执行局部自适应阈值分割。
 * 2. 当前工程中保留为空壳实现，调用方实际采用手写跟线过程里的即时局部阈值。
 * 注意：
 * 该函数没有业务逻辑，仅作为占位接口保留。
 */
void adaptiveThreshold(uint8 *img_data, uint8 *output_data, int width, int height, int block, uint8 clip_val) { /*...*/ }
/**
 * 实现说明：
 * 1. 从给定左线起点出发，按左手法则在局部阈值图上追踪边缘。
 * 2. 每步都重新计算窗口阈值，并用防原地打转检测提前终止异常闭环。
 * 注意：
 * 搜线过程严格依赖起点位于赛道边缘附近，否则可能很快终止。
 */
void findline_lefthand_adaptive(image_t *img, int block_size, int clip_value, int x, int y, int pts[][2], int *num)
{
    int half = block_size / 2;
    int step = 0;
    int dir = 0;
    int turn = 0;
    const int dir_front[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
    const int dir_frontleft[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};

    while (step < *num && half < x && x <= img->width - half - 1 && y > half + 1 && y <= img->height - half - 1 && turn < 4)
    {
        int local_thres = 0;
        for (int dy = -half; dy <= half; dy++)
            for (int dx = -half; dx <= half; dx++)
                local_thres += AT(img, x + dx, y + dy);

        local_thres = local_thres / (block_size * block_size) - clip_value;

        // 底线保护！防止在纯黑阴影中将噪点判定为赛道
        // 如果局部平均阈值低于 45（可微调），强制设定为 45
        if (local_thres < 45)
            local_thres = 45;

        int f = AT(img, x + dir_front[dir][0], y + dir_front[dir][1]);          // x+0,y-1 上方像素 AT获取灰度值函数  获取（x+0,y-1）的灰度值=f
        int fl = AT(img, x + dir_frontleft[dir][0], y + dir_frontleft[dir][1]); // AT获取灰度值函数  获取（x-1,y-1）的灰度值=f1

        if (f < local_thres)
        {
            dir = (dir + 1) % 4;
            turn++;
        } // 如果前方像素小于局部平均阈值，说明前方是赛道，向右转（顺时针）90度，准备继续往前走
        else if (fl < local_thres)
        {
            x += dir_front[dir][0];
            y += dir_front[dir][1];
            pts[step][0] = x;
            pts[step][1] = y;
            step++;
            turn = 0;
        }
        else
        {
            x += dir_frontleft[dir][0];
            y += dir_frontleft[dir][1];
            dir = (dir + 3) % 4;
            pts[step][0] = x;
            pts[step][1] = y;
            step++;
            turn = 0;
        }

        // 防原地转圈检测 (Anti-Looping)
        // 每收集满 20 个点，检查一次物理位移
        if (step > 0 && step % 20 == 0)
        {
            int dx = pts[step - 1][0] - pts[step - 20][0];
            int dy = pts[step - 1][1] - pts[step - 20][1];
            // 如果 20 个点的直线物理位移不到 5 个像素，说明 100% 掉进了死循环
            if (dx * dx + dy * dy < 25)
            {
                break; // 果断打断循环，结束搜线
            }
        }
    }
    *num = step;
}
/**
 * 实现说明：
 * 1. 与左线函数对称，按右手法则向前追踪右边线。
 * 2. 同样使用局部均值减偏置构造阈值，并在疑似自旋时中断。
 */
void findline_righthand_adaptive(image_t *img, int block_size, int clip_value, int x, int y, int pts[][2], int *num)
{
    int half = block_size / 2;
    int step = 0;
    int dir = 0;
    int turn = 0;
    const int dir_front[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
    const int dir_frontright[4][2] = {{1, -1}, {1, 1}, {-1, 1}, {-1, -1}};

    while (step < *num && half < x && x < img->width - half - 1 && y > half + 1 && y < img->height - half - 1 && turn < 4)
    {
        int local_thres = 0;
        for (int dy = -half; dy <= half; dy++)
            for (int dx = -half; dx <= half; dx++)
                local_thres += AT(img, x + dx, y + dy);

        local_thres = local_thres / (block_size * block_size) - clip_value;

        // 右线底线保护
        if (local_thres < 45)
            local_thres = 45;

        int f = AT(img, x + dir_front[dir][0], y + dir_front[dir][1]);
        int fr = AT(img, x + dir_frontright[dir][0], y + dir_frontright[dir][1]);

        if (f < local_thres)
        {
            dir = (dir + 3) % 4;
            turn++;
        }
        else if (fr < local_thres)
        {
            x += dir_front[dir][0];
            y += dir_front[dir][1];
            pts[step][0] = x;
            pts[step][1] = y;
            step++;
            turn = 0;
        }
        else
        {
            x += dir_frontright[dir][0];
            y += dir_frontright[dir][1];
            dir = (dir + 1) % 4;
            pts[step][0] = x;
            pts[step][1] = y;
            step++;
            turn = 0;
        }

        // 右线防原地转圈检测
        if (step > 0 && step % 20 == 0)
        {
            int dx = pts[step - 1][0] - pts[step - 20][0];
            int dy = pts[step - 1][1] - pts[step - 20][1];
            if (dx * dx + dy * dy < 25)
            {
                break;
            }
        }
    }
    *num = step;
}
// 替换这个矩阵转换函数
/**
 * 实现说明：
 * 1. 将原图中的左右边线点批量透视到鸟瞰图坐标系。
 * 2. 每个点都独立完成齐次归一化，并同步更新鸟瞰线点数量。
 */
void rot_img_process(void)
{
    for (int i = 0; i < ipts0_num; i++)
    {
        float d = rot[2][0] * ipts0[i][1] + rot[2][1] * ipts0[i][0] + rot[2][2];
        if (fabs(d) < 1e-4f)
            d = (d > 0) ? 1e-4f : -1e-4f; // 防除零
        rpts0[i][0] = (rot[1][0] * ipts0[i][1] + rot[1][1] * ipts0[i][0] + rot[1][2]) / d;
        rpts0[i][1] = (rot[0][0] * ipts0[i][1] + rot[0][1] * ipts0[i][0] + rot[0][2]) / d;
    }
    rpts0_num = ipts0_num;
    for (int i = 0; i < ipts1_num; i++)
    {
        float d = rot[2][0] * ipts1[i][1] + rot[2][1] * ipts1[i][0] + rot[2][2];
        if (fabs(d) < 1e-4f)
            d = (d > 0) ? 1e-4f : -1e-4f; // 防除零
        rpts1[i][0] = (rot[1][0] * ipts1[i][1] + rot[1][1] * ipts1[i][0] + rot[1][2]) / d;
        rpts1[i][1] = (rot[0][0] * ipts1[i][1] + rot[0][1] * ipts1[i][0] + rot[0][2]) / d;
    }
    rpts1_num = ipts1_num;
}
/**
 * 实现说明：
 * 1. 对离散路径做一维三角权重平滑，压低局部抖动。
 * 2. 首尾点通过裁剪索引复用边界样本，避免访问越界。
 */
void blur_points(float pts_in[][2], int num, float pts_out[][2], int kernel)
{
    int half = kernel / 2;
    for (int i = 0; i < num; i++)
    {
        pts_out[i][0] = 0;
        pts_out[i][1] = 0;
        for (int j = -half; j <= half; j++)
        {
            float weight = half + 1 - fabs(j);
            int idx = clip(i + j, 0, num - 1);
            pts_out[i][0] += pts_in[idx][0] * weight;
            pts_out[i][1] += pts_in[idx][1] * weight;
        }
        float s = (half + 1) * (half + 1);
        pts_out[i][0] /= s;
        pts_out[i][1] /= s;
    }
}
/**
 * 实现说明：
 * 1. 沿原始折线按固定物理距离重新插值采样，得到更均匀的路径点列。
 * 2. 会跳过长度近似为零的退化线段，防止把零长度当除数。
 */
void resample_points(float pts_in[][2], int num1, float pts_out[][2], int *num2, float dist)
{
    if (num1 <= 0)
    {
        *num2 = 0;
        return;
    }
    pts_out[0][0] = pts_in[0][0];
    pts_out[0][1] = pts_in[0][1];
    int len = 1;
    float dist_acc = 0.0f;
    float dist_next = dist;

    for (int i = 0; i < num1 - 1 && len < *num2; i++)
    {
        float x0 = pts_in[i][0];
        float y0 = pts_in[i][1];
        float x1 = pts_in[i + 1][0];
        float y1 = pts_in[i + 1][1];
        float seg_len = sqrtf((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0));

        // 如果两点重合，线段长度为0，直接跳过，绝对不能作除数！
        if (seg_len < 1e-4f)
        {
            continue;
        }

        while (dist_acc + seg_len >= dist_next)
        {
            float t = (dist_next - dist_acc) / seg_len;
            pts_out[len][0] = x0 + (x1 - x0) * t;
            pts_out[len][1] = y0 + (y1 - y0) * t;
            len++;
            dist_next += dist;
            if (len >= *num2)
                break;
        }
        dist_acc += seg_len;
    }
    *num2 = len;
}
/**
 * 实现说明：
 * 1. 以前后固定距离的点构造两段向量，计算每个路径点的局部转角变化。
 * 2. 结果会归一化到 `[-pi, pi]`，供角点检测和直道判断复用。
 */
void local_angle_points(float pts_in[][2], int num, float angle_out[], int dist)
{ // 求出每个点的局部航向角变化量，dist 是前后取点的距离，单位是点数
    for (int i = 0; i < MT9V03X_HH; i++)
    {
        angle_out[i] = 0.0f;
    }

    for (int i = 0; i < num; i++)
    {
        if (num < 2 * dist + 1)
            continue;
        if (i < dist || i >= num - dist)
        {
            angle_out[i] = 0.0f;
            continue;
        }
        float dx1 = pts_in[i][0] - pts_in[i - dist][0];
        float dy1 = pts_in[i][1] - pts_in[i - dist][1];
        float dx2 = pts_in[i + dist][0] - pts_in[i][0];
        float dy2 = pts_in[i + dist][1] - pts_in[i][1];
        float a1 = atan2f(dy1, dx1); // 前半段向量的角度
        float a2 = atan2f(dy2, dx2); // 后半段向量的角度
        angle_out[i] = a2 - a1;      // 航向角变化量 = 后半段角度 - 前半段角度
        while (angle_out[i] > 3.14159f)
            angle_out[i] -= 6.28318f;
        while (angle_out[i] < -3.14159f)
            angle_out[i] += 6.28318f;
    }
}
/**
 * 实现说明：
 * 1. 对局部角度响应做一维非极大值抑制，仅保留窗口内最显著的角点候选。
 * 2. 若邻域存在绝对值更大的响应，则当前位置被清零。
 */
void nms_angle(float angle_in[], int num, float angle_out[], int kernel)
{
    int half = kernel / 2;
    for (int i = 0; i < num; i++)
    {
        angle_out[i] = angle_in[i];
        for (int j = -half; j <= half; j++)
        {
            if (i + j < 0 || i + j >= num)
                continue;
            if (fabsf(angle_in[i + j]) > fabsf(angle_out[i]))
            {
                angle_out[i] = 0.0f;
                break;
            }
        }
    }
}

// ==================================================================
// [测试工具] 内凹角 vs 外凸角 诊断函数
// ==================================================================

/**
 * 实现说明：
 * 1. 分别扫描左右鸟瞰边线的高角度点，判断其更像外凸角还是内凹角。
 * 2. 仅用于开发阶段串口观察角点几何是否符合预期，不影响正式状态机。
 */
void debug_concave_check(float *rpts0an, float *rpts1an)
{
    int k_step = (int)roundf(angle_dist / sample_dist);

    POLL_PRINTF("\n=== [Geometry Check Debug] ===\n");

    // --- 1. 分析左线 (rpts0s) ---
    for (int i = 0; i < MIN(rpts0s_num, 70); i++)
    {
        // 只分析那些“比较像角点”的点 (角度 > 40度)
        float angle_val = fabs(rpts0an[i]) * 180.0f / PI;
        if (angle_val < 40.0f)
            continue;

        int im1 = clip(i - k_step, 0, rpts0s_num - 1); // 近端点
        int ip1 = clip(i + k_step, 0, rpts0s_num - 1); // 远端点

        float x_close = rpts0s[im1][0];
        float x_far = rpts0s[ip1][0];

        bool is_convex = (x_close > x_far);
        float x_diff = x_close - x_far;

        POLL_PRINTF("[Left Line] ID:%2d | Ang:%4.1f | X_diff:%+5.1f | ", i, angle_val, x_diff);

        if (is_convex)
        {
            POLL_PRINTF("TYPE: [Normal-L] (Turns Left)\n");
        }
        else
        {
            POLL_PRINTF("TYPE: >>> CONCAVE <<< (Turns Right/Inward) WARNING!\n");
        }
    }

    // --- 2. 分析右线 (rpts1s) ---
    for (int i = 0; i < MIN(rpts1s_num, 70); i++)
    {
        float angle_val = fabs(rpts1an[i]) * 180.0f / PI;
        if (angle_val < 40.0f)
            continue;

        int im1 = clip(i - k_step, 0, rpts1s_num - 1);
        int ip1 = clip(i + k_step, 0, rpts1s_num - 1);

        float x_close = rpts1s[im1][0];
        float x_far = rpts1s[ip1][0];

        bool is_convex = (x_close < x_far);
        float x_diff = x_far - x_close;

        POLL_PRINTF("[RightLine] ID:%2d | Ang:%4.1f | X_diff:%+5.1f | ", i, angle_val, x_diff);

        if (is_convex)
        {
            POLL_PRINTF("TYPE: [Normal-L] (Turns Right)\n");
        }
        else
        {
            POLL_PRINTF("TYPE: >>> CONCAVE <<< (Turns Left/Inward) WARNING!\n");
        }
    }
}

// ============================================================
// 1. 定义动态阈值计算函数
// ============================================================
// 假设：
// i = 0  (最近), 阈值需要 70度 (看得很清，要求必须像直角)
// i = 60 (最远), 阈值只要 50度 (看不清，有点像角就行)
// 公式：threshold = base - (k * index)

/**
 * 实现说明：
 * 1. 根据角点距离远近动态放宽判定阈值，近处要求更像直角，远处适当宽松。
 * 2. 返回值直接转成弧度，便于和角度响应数组比较。
 */
float get_dynamic_threshold(int index)
{
    float base_threshold = 72.0f; // 近端基准阈值 (度)
    float decay_rate = 0.4f;      // 随距离衰减系数 (每增加1个索引，阈值降低0.4度)

    float thres = base_threshold - (decay_rate * (float)index);

    // 限制最低阈值，防止把直线当角点 (比如最低不能低于 45度)
    if (thres < 50.0f)
        thres = 50.0f;

    return thres * PI / 180.0f; // 转换为弧度返回
}

bool image_right_corner_u_tip_geometry_ok(int i, int k_step, int im1, int ip1, float x_diff, float y_diff)
{
    if (circle_type != CIRCLE_LEFT_RUNNING && circle_type != CIRCLE_LEFT_OUT)
    {
        return false;
    }
    if (i <= 0 || i >= rpts1s_num)
    {
        return false;
    }

    const int recover_idx = clip(i + k_step * 2, 0, rpts1s_num - 1);
    const float tip_x = rpts1s[i][0];
    const float near_to_tip_x = rpts1s[im1][0] - tip_x;
    const float tip_to_recover_x = rpts1s[recover_idx][0] - tip_x;
    const float tip_forward_y = rpts1s[im1][1] - rpts1s[recover_idx][1];

    return y_diff > 3.0f &&
           fabsf(x_diff) <= 2.5f &&
           near_to_tip_x >= 3.0f &&
           tip_to_recover_x >= 6.0f &&
           tip_forward_y >= 6.0f;
}

constexpr int kRightCornerTailRawPtsMin = 90;
constexpr int kRightCornerTailSearchPts = 64;
constexpr int kRightCornerTailMinAfterPts = 3;
constexpr int kRightCornerTailBeforeProbePts = 12;
constexpr int kRightCornerTailMinApproachX = 6;
constexpr int kRightCornerTailMinTurnbackX = 4;
constexpr int kRightCornerTailMinForwardY = 3;
constexpr float kRightCornerTailNearestMaxDist = 7.0f;

struct right_corner_tail_candidate_t
{
    bool valid = false;
    int rpts_id = -1;
    int raw_id = -1;
    int raw_x = 0;
    int raw_y = 0;
    float ipm_x = 0.0f;
    float ipm_y = 0.0f;
    int turnback_x = 0;
    int forward_y = 0;
};

right_corner_tail_candidate_t image_find_right_corner_tail_turnback()
{
    right_corner_tail_candidate_t candidate;
    if (circle_type != CIRCLE_LEFT_RUNNING && circle_type != CIRCLE_LEFT_OUT)
    {
        return candidate;
    }
    if (ipts1_num < kRightCornerTailRawPtsMin || rpts1s_num <= 2)
    {
        return candidate;
    }

    const int tail_idx = ipts1_num - 1;
    const int search_begin = (ipts1_num > kRightCornerTailSearchPts)
                                 ? (ipts1_num - kRightCornerTailSearchPts)
                                 : 0;
    int min_idx = search_begin;
    for (int index = search_begin + 1; index < ipts1_num; ++index)
    {
        if (ipts1[index][0] < ipts1[min_idx][0])
        {
            min_idx = index;
        }
    }
    if ((tail_idx - min_idx) < kRightCornerTailMinAfterPts)
    {
        return candidate;
    }

    const int before_idx = (min_idx - kRightCornerTailBeforeProbePts > search_begin)
                               ? (min_idx - kRightCornerTailBeforeProbePts)
                               : search_begin;
    const int approach_x = ipts1[before_idx][0] - ipts1[min_idx][0];
    const int turnback_x = ipts1[tail_idx][0] - ipts1[min_idx][0];
    const int forward_y = ipts1[min_idx][1] - ipts1[tail_idx][1];
    if (approach_x < kRightCornerTailMinApproachX ||
        turnback_x < kRightCornerTailMinTurnbackX ||
        forward_y < kRightCornerTailMinForwardY)
    {
        return candidate;
    }

    const float ipm_x = Cal_rot_x(static_cast<float>(ipts1[min_idx][0]), static_cast<float>(ipts1[min_idx][1]));
    const float ipm_y = Cal_rot_y(static_cast<float>(ipts1[min_idx][0]), static_cast<float>(ipts1[min_idx][1]));
    int best_id = -1;
    float best_dist = 1000000.0f;
    for (int index = 0; index < rpts1s_num; ++index)
    {
        const float dx = rpts1s[index][0] - ipm_x;
        const float dy = rpts1s[index][1] - ipm_y;
        const float dist = sqrtf(dx * dx + dy * dy);
        if (dist < best_dist)
        {
            best_dist = dist;
            best_id = index;
        }
    }
    if (best_id < 0 || best_dist > kRightCornerTailNearestMaxDist)
    {
        return candidate;
    }

    candidate.valid = true;
    candidate.rpts_id = best_id;
    candidate.raw_id = min_idx;
    candidate.raw_x = ipts1[min_idx][0];
    candidate.raw_y = ipts1[min_idx][1];
    candidate.ipm_x = ipm_x;
    candidate.ipm_y = ipm_y;
    candidate.turnback_x = turnback_x;
    candidate.forward_y = forward_y;
    return candidate;
}

// ==================================================================
// 优化的角点检测函数
// ==================================================================
/**
 * 实现说明：
 * 1. 在左右边线上综合角度响应、几何方向和距离约束搜索 L/Y 型角点。
 * 2. 同时更新直道标志与真实角点缓存，供十字、圆环和补线逻辑使用。
 * 注意：
 * 该函数会重置并重写多组全局标志位，是元素识别前的重要状态入口。
 */
void find_corners_strict(float *rpts0a, float *rpts0an, float *rpts1a, float *rpts1an)
{
    static int last_right_corner_id = -1;
    static int last_right_corner_hold_frames = 0;

    // 1. 重置所有标志位
    Ypt0_found = false;
    Ypt1_found = false;
    Lpt0_found = false;
    Lpt1_found = false;
    Ypt0_rpts0s_id = 0;
    Ypt1_rpts1s_id = 0;
    Lpt0_rpts0s_id = 0;
    Lpt1_rpts1s_id = 0;
    cross_debug_right_corner_valid_count = 0;
    cross_debug_right_corner_first_id = -1;
    cross_debug_right_corner_best_id = -1;
    cross_debug_right_corner_pick_id = -1;
    cross_debug_right_corner_pick_source = 0;
    cross_debug_right_corner_first_angle_deg = 0.0f;
    cross_debug_right_corner_first_conf_deg = 0.0f;
    cross_debug_right_corner_first_thres_deg = 0.0f;
    cross_debug_right_corner_first_dx = 0.0f;
    cross_debug_right_corner_first_dy = 0.0f;
    cross_debug_right_corner_best_angle_deg = 0.0f;
    cross_debug_right_corner_best_conf_deg = 0.0f;
    cross_debug_right_corner_best_thres_deg = 0.0f;
    cross_debug_right_corner_best_dx = 0.0f;
    cross_debug_right_corner_best_dy = 0.0f;

    // 直道判断逻辑
    int straight_thres_num = (int)(1.5f / sample_dist);
    is_straight0 = rpts0s_num > straight_thres_num;
    is_straight1 = rpts1s_num > straight_thres_num;

    int k_step = (int)roundf(angle_dist / sample_dist);

    // =================================================================
    // Part 1: 左线搜索 (Lpt0) - 带 DEBUG
    // =================================================================
    // 搜索范围放宽到 70，以捕获远端角点
    for (int i = 0; i < MIN(rpts0s_num, 70); i++)
    {
        if (rpts0an[i] == 0)
            continue;

        int im1 = clip(i - k_step, 0, rpts0s_num - 1);
        int ip1 = clip(i + k_step, 0, rpts0s_num - 1);

        // 计算角点置信度
        float conf1 = fabs(rpts0an[i]) - (fabs(rpts0a[im1]) + fabs(rpts0a[ip1])) / 2.0f;
        // --- 2. L角点检查 (动态阈值) ---

        // [动态阈值计算]
        float base_deg = 70.0f;
        float decay = 0.60;
        float thres_deg = base_deg - (decay * (float)i);
        if (thres_deg < 50.0f)
            thres_deg = 50.0f; // 最低不低于50度

        float dynamic_thres_rad = thres_deg / 180.0f * PI;
        float max_angle_rad = 135.0f / 180.0f * PI; // 放宽最大角度

        // 宽松要求：只要是往远处延伸即可 (Y轴检查)，去掉 X 轴限制
        // 既然角度已经高达 50~70 度，它不可能是直道，方向即使抖动也无所谓
        bool geometry_check = (rpts0s[im1][1] > rpts0s[ip1][1]);

        // [DEBUG] 只打印看起来像角点(>40度)的点，避免刷屏
        // if (conf1_deg > 40.0f) {
        //     printf("[Lpt0] ID:%d | Ang:%.1f | Thres:%.1f | ", i, conf1_deg, thres_deg);

        //     if (Lpt0_found) {
        //         printf("SKIP (Already Found)\n");
        //     }
        //     else if (i >= 65) {
        //         printf("FAIL (Too Far > 65)\n");
        //     }
        //     else if (!geometry_check) {
        //         printf("FAIL (Geo Error)\n");
        //     }
        //     else if (conf1 > max_angle_rad) {
        //         printf("FAIL (Too Large > 135)\n");
        //     }
        //     else if (conf1 < dynamic_thres_rad) {
        //         printf("FAIL (Too Small < Thres)\n");
        //     }
        //     else {
        //         printf("SUCCESS -> FOUND!\n");
        //     }
        // }

        // [判定逻辑]
        if (!Lpt0_found &&
            conf1 > dynamic_thres_rad && // 大于动态阈值
            conf1 < max_angle_rad &&     // 小于最大角度
            i < 65 &&                    // 距离限制
            geometry_check)              // 几何方向正确
        {
            Lpt0_rpts0s_id = i;
            Lpt0_found = true;

            // 立即锁死真实的物理坐标
            true_Lpt0_x = rpts0s[i][0];
            true_Lpt0_y = rpts0s[i][1];
        }

        // 更新直道标志
        if (conf1 > (15.0f / 180.0f * PI) && i < straight_thres_num)
            is_straight0 = false;

        if (Lpt0_found)
            break;
    }

    // =================================================================
    // Part 2: 右线搜索 (Lpt1) - 对称逻辑
    // =================================================================
    int best_Lpt1_id = -1;
    float best_Lpt1_conf = -1.0f;
    int best_relaxed_Lpt1_id = -1;
    float best_relaxed_Lpt1_conf = -1.0f;
    float best_relaxed_Lpt1_thres_deg = 0.0f;
    float best_relaxed_Lpt1_angle_deg = 0.0f;
    float best_relaxed_Lpt1_dx = 0.0f;
    float best_relaxed_Lpt1_dy = 0.0f;
    int best_track_Lpt1_id = -1;
    float best_track_Lpt1_conf = -1.0f;
    for (int i = 0; i < MIN(rpts1s_num, 70); i++)
    {
        if (rpts1an[i] == 0)
            continue;
        int im1 = clip(i - k_step, 0, rpts1s_num - 1);
        int ip1 = clip(i + k_step, 0, rpts1s_num - 1);

        float conf2 = fabs(rpts1an[i]) - (fabs(rpts1a[im1]) + fabs(rpts1a[ip1])) / 2.0f;
        // float conf2_deg = conf2 * 180.0f / PI;

        if (!Ypt1_found && conf2 > (40.0f / 180.0f * PI) && conf2 < (66.0f / 180.0f * PI) && i < (int)(0.7f / sample_dist))
        {
            Ypt1_rpts1s_id = i;
            Ypt1_found = true;
        }

        // 动态阈值 (右线同理)
        float base_deg = 68.0f;
        float decay = 0.30f;
        float thres_deg = base_deg - (decay * (float)i);
        if (thres_deg < 48.0f)
            thres_deg = 48.0f;

        float dynamic_thres_rad = thres_deg / 180.0f * PI;
        float max_angle_rad = 135.0f / 180.0f * PI;
        const float x_close = rpts1s[im1][0];
        const float x_far = rpts1s[ip1][0];
        const float y_close = rpts1s[im1][1];
        const float y_far = rpts1s[ip1][1];
        // 右侧近角点必须同时满足：
        // 1. 沿边线向远处确实在“往上走”；
        // 2. 局部形态是右侧外凸角，而不是赛道内部的内凹折点。
        // 否则很容易把白色赛道内部那条假折线误锁成 Lpt1。
        const bool normal_geometry_check = (y_close > y_far) && ((x_far - x_close) > 2.0f);
        const bool u_tip_geometry_check =
            image_right_corner_u_tip_geometry_ok(i, k_step, im1, ip1, x_far - x_close, y_close - y_far);
        const bool geometry_check = normal_geometry_check || u_tip_geometry_check;
        const float signed_angle_deg = rpts1an[i] * 180.0f / PI;
        const float conf2_deg = conf2 * 180.0f / PI;
        const float x_diff = x_far - x_close;
        const float y_diff = y_close - y_far;

        if (conf2 < max_angle_rad && i < 65 && geometry_check && conf2 > best_relaxed_Lpt1_conf)
        {
            best_relaxed_Lpt1_id = i;
            best_relaxed_Lpt1_conf = conf2;
            best_relaxed_Lpt1_thres_deg = thres_deg;
            best_relaxed_Lpt1_angle_deg = signed_angle_deg;
            best_relaxed_Lpt1_dx = x_diff;
            best_relaxed_Lpt1_dy = y_diff;
        }
        if (last_right_corner_id >= 0 &&
            conf2 < max_angle_rad &&
            i < 65 &&
            geometry_check &&
            abs(i - last_right_corner_id) <= 4 &&
            conf2 > best_track_Lpt1_conf)
        {
            best_track_Lpt1_id = i;
            best_track_Lpt1_conf = conf2;
        }

        if (conf2 > dynamic_thres_rad &&
            conf2 < max_angle_rad &&
            i < 65 &&
            geometry_check)
        {
            if (cross_debug_right_corner_first_id < 0)
            {
                cross_debug_right_corner_first_id = i;
                cross_debug_right_corner_first_angle_deg = signed_angle_deg;
                cross_debug_right_corner_first_conf_deg = conf2_deg;
                cross_debug_right_corner_first_thres_deg = thres_deg;
                cross_debug_right_corner_first_dx = x_diff;
                cross_debug_right_corner_first_dy = y_diff;
            }
            cross_debug_right_corner_valid_count++;

            if (conf2 > best_Lpt1_conf)
            {
                best_Lpt1_id = i;
                best_Lpt1_conf = conf2;
                cross_debug_right_corner_best_id = i;
                cross_debug_right_corner_best_angle_deg = signed_angle_deg;
                cross_debug_right_corner_best_conf_deg = conf2_deg;
                cross_debug_right_corner_best_thres_deg = thres_deg;
                cross_debug_right_corner_best_dx = x_diff;
                cross_debug_right_corner_best_dy = y_diff;
            }
        }

        if (conf2 > (15.0f / 180.0f * PI) && i < straight_thres_num)
            is_straight1 = false;
        if (Ypt1_found && best_Lpt1_id >= 0 && !is_straight1)
            break;
    }

    if (cross_debug_right_corner_best_id < 0 && best_relaxed_Lpt1_id >= 0)
    {
        cross_debug_right_corner_best_id = best_relaxed_Lpt1_id;
        cross_debug_right_corner_best_angle_deg = best_relaxed_Lpt1_angle_deg;
        cross_debug_right_corner_best_conf_deg = best_relaxed_Lpt1_conf * 180.0f / PI;
        cross_debug_right_corner_best_thres_deg = best_relaxed_Lpt1_thres_deg;
        cross_debug_right_corner_best_dx = best_relaxed_Lpt1_dx;
        cross_debug_right_corner_best_dy = best_relaxed_Lpt1_dy;
    }

    const right_corner_tail_candidate_t tail_Lpt1 = image_find_right_corner_tail_turnback();
    if (cross_debug_right_corner_best_id < 0 && tail_Lpt1.valid)
    {
        cross_debug_right_corner_best_id = tail_Lpt1.rpts_id;
        cross_debug_right_corner_best_angle_deg = 0.0f;
        cross_debug_right_corner_best_conf_deg =
            static_cast<float>(tail_Lpt1.turnback_x + tail_Lpt1.forward_y);
        cross_debug_right_corner_best_thres_deg =
            static_cast<float>(kRightCornerTailMinTurnbackX + kRightCornerTailMinForwardY);
        cross_debug_right_corner_best_dx = static_cast<float>(tail_Lpt1.turnback_x);
        cross_debug_right_corner_best_dy = static_cast<float>(tail_Lpt1.forward_y);
    }

    int chosen_Lpt1_id = -1;
    if (cross_debug_right_corner_first_id >= 0)
    {
        chosen_Lpt1_id = cross_debug_right_corner_first_id;
        cross_debug_right_corner_pick_source = 1;
    }
    else if (tail_Lpt1.valid)
    {
        chosen_Lpt1_id = tail_Lpt1.rpts_id;
        cross_debug_right_corner_pick_source = 3;
    }
    else if (last_right_corner_hold_frames > 0 &&
             best_track_Lpt1_id >= 0 &&
             best_track_Lpt1_conf * 180.0f / PI >= (cross_debug_right_corner_best_thres_deg - 6.0f))
    {
        chosen_Lpt1_id = best_track_Lpt1_id;
        cross_debug_right_corner_pick_source = 2;
    }

    if (chosen_Lpt1_id >= 0)
    {
        Lpt1_rpts1s_id = chosen_Lpt1_id;
        Lpt1_found = true;
        if (tail_Lpt1.valid && chosen_Lpt1_id == tail_Lpt1.rpts_id)
        {
            true_Lpt1_x = tail_Lpt1.ipm_x;
            true_Lpt1_y = tail_Lpt1.ipm_y;
        }
        else
        {
            true_Lpt1_x = rpts1s[chosen_Lpt1_id][0];
            true_Lpt1_y = rpts1s[chosen_Lpt1_id][1];
        }
        cross_debug_right_corner_pick_id = chosen_Lpt1_id;
        last_right_corner_id = chosen_Lpt1_id;
        last_right_corner_hold_frames = 2;
    }
    else
    {
        if (last_right_corner_hold_frames > 0)
        {
            last_right_corner_hold_frames--;
        }
        else
        {
            last_right_corner_id = -1;
        }
    }

    // =================================================================
    // Part 3: 后处理
    // =================================================================
    if (Ypt0_found && Ypt1_found)
    {
        float dx = rpts0s[Ypt0_rpts0s_id][0] - rpts1s[Ypt1_rpts1s_id][0];
        float dy = rpts0s[Ypt0_rpts0s_id][1] - rpts1s[Ypt1_rpts1s_id][1];
        float dn = sqrtf(dx * dx + dy * dy);
        bool width_ok = fabs(dn - ROAD_WIDTH * pixel_per_meter) < (0.15f * pixel_per_meter);
        if (!width_ok)
        {
            Ypt0_found = false;
            Ypt1_found = false;
        }
    }

    if (Ypt0_found && !Ypt1_found && rpts1s_num > 30)
        Ypt0_found = false;
    if (Ypt1_found && !Ypt0_found && rpts0s_num > 30)
        Ypt1_found = false;
}

// ====================== 绘图与字库 ======================

/**
 * 实现说明：
 * 1. 将 RGB565 颜色做高低字节交换，以适配当前 TCP 显示链路的端序要求。
 * 2. 主要在写入 `image_copy` 缓冲时调用。
 */
inline uint16 swap_bytes(uint16 color)
{
    return ((color & 0xFF) << 8) | ((color >> 8) & 0xFF);
}

const uint8 font_6x8[][6] = {
    {0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, // space
    {0x00, 0x00, 0x5F, 0x00, 0x00, 0x00}, // !
    {0x00, 0x07, 0x00, 0x07, 0x00, 0x00}, // "
    {0x14, 0x7F, 0x14, 0x7F, 0x14, 0x00}, // #
    {0x24, 0x2A, 0x7F, 0x2A, 0x12, 0x00}, // $
    {0x23, 0x13, 0x08, 0x64, 0x62, 0x00}, // %
    {0x36, 0x49, 0x55, 0x22, 0x50, 0x00}, // &
    {0x00, 0x05, 0x03, 0x00, 0x00, 0x00}, // '
    {0x00, 0x1C, 0x22, 0x41, 0x00, 0x00}, // (
    {0x00, 0x41, 0x22, 0x1C, 0x00, 0x00}, // )
    {0x14, 0x08, 0x3E, 0x08, 0x14, 0x00}, // *
    {0x08, 0x08, 0x3E, 0x08, 0x08, 0x00}, // +
    {0x00, 0x50, 0x30, 0x00, 0x00, 0x00}, // ,
    {0x08, 0x08, 0x08, 0x08, 0x08, 0x00}, // -
    {0x00, 0x60, 0x60, 0x00, 0x00, 0x00}, // .
    {0x20, 0x10, 0x08, 0x04, 0x02, 0x00}, // /
    {0x3E, 0x51, 0x49, 0x45, 0x3E, 0x00}, // 0
    {0x00, 0x42, 0x7F, 0x40, 0x00, 0x00}, // 1
    {0x42, 0x61, 0x51, 0x49, 0x46, 0x00}, // 2
    {0x21, 0x41, 0x45, 0x4B, 0x31, 0x00}, // 3
    {0x18, 0x14, 0x12, 0x7F, 0x10, 0x00}, // 4
    {0x27, 0x45, 0x45, 0x45, 0x39, 0x00}, // 5
    {0x3C, 0x4A, 0x49, 0x49, 0x30, 0x00}, // 6
    {0x01, 0x71, 0x09, 0x05, 0x03, 0x00}, // 7
    {0x36, 0x49, 0x49, 0x49, 0x36, 0x00}, // 8
    {0x06, 0x49, 0x49, 0x29, 0x1E, 0x00}, // 9
    {0x00, 0x36, 0x36, 0x00, 0x00, 0x00}, // :
    {0x00, 0x56, 0x36, 0x00, 0x00, 0x00}, // ;
    {0x08, 0x14, 0x22, 0x41, 0x00, 0x00}, // <
    {0x14, 0x14, 0x14, 0x14, 0x14, 0x00}, // =
    {0x00, 0x41, 0x22, 0x14, 0x08, 0x00}, // >
    {0x02, 0x01, 0x51, 0x09, 0x06, 0x00}, // ?
    {0x32, 0x49, 0x79, 0x41, 0x3E, 0x00}, // @
    {0x7E, 0x11, 0x11, 0x11, 0x7E, 0x00}, // A
    {0x7F, 0x49, 0x49, 0x49, 0x36, 0x00}, // B
    {0x3E, 0x41, 0x41, 0x41, 0x22, 0x00}, // C
    {0x7F, 0x41, 0x41, 0x22, 0x1C, 0x00}, // D
    {0x7F, 0x49, 0x49, 0x49, 0x41, 0x00}, // E
    {0x7F, 0x09, 0x09, 0x09, 0x01, 0x00}, // F
    {0x3E, 0x41, 0x49, 0x49, 0x7A, 0x00}, // G
    {0x7F, 0x08, 0x08, 0x08, 0x7F, 0x00}, // H
    {0x00, 0x41, 0x7F, 0x41, 0x00, 0x00}, // I
    {0x20, 0x40, 0x41, 0x3F, 0x01, 0x00}, // J
    {0x7F, 0x08, 0x14, 0x22, 0x41, 0x00}, // K
    {0x7F, 0x40, 0x40, 0x40, 0x40, 0x00}, // L
    {0x7F, 0x02, 0x0C, 0x02, 0x7F, 0x00}, // M
    {0x7F, 0x04, 0x08, 0x10, 0x7F, 0x00}, // N
    {0x3E, 0x41, 0x41, 0x41, 0x3E, 0x00}, // O
    {0x7F, 0x09, 0x09, 0x09, 0x06, 0x00}, // P
    {0x3E, 0x41, 0x51, 0x21, 0x5E, 0x00}, // Q
    {0x7F, 0x09, 0x19, 0x29, 0x46, 0x00}, // R
    {0x46, 0x49, 0x49, 0x49, 0x31, 0x00}, // S
    {0x01, 0x01, 0x7F, 0x01, 0x01, 0x00}, // T
    {0x3F, 0x40, 0x40, 0x40, 0x3F, 0x00}, // U
    {0x1F, 0x20, 0x40, 0x20, 0x1F, 0x00}, // V
    {0x3F, 0x40, 0x38, 0x40, 0x3F, 0x00}, // W
    {0x63, 0x14, 0x08, 0x14, 0x63, 0x00}, // X
    {0x07, 0x08, 0x70, 0x08, 0x07, 0x00}, // Y
    {0x61, 0x51, 0x49, 0x45, 0x43, 0x00}, // Z
    {0x00, 0x7F, 0x41, 0x41, 0x00, 0x00}, // [
    {0x02, 0x04, 0x08, 0x10, 0x20, 0x00}, // \ .
    {0x00, 0x41, 0x41, 0x7F, 0x00, 0x00}, // ]
    {0x04, 0x02, 0x01, 0x02, 0x04, 0x00}, // ^
    {0x40, 0x40, 0x40, 0x40, 0x40, 0x00}  // _
};

/**
 * 实现说明：
 * 1. 按内置 6x8 点阵字库将单个字符绘制到 TCP 大图缓冲。
 * 2. 小写字母会先转大写，非法字符退回空格，背景色同步填充。
 */
void draw_char(int x, int y, char c, uint16 color, uint16 bg_color)
{
    if (c >= 'a' && c <= 'z')
        c -= 32;
    if (c < 32 || c > 95)
        c = 32;
    int index = c - 32;
    for (int i = 0; i < 6; i++)
    {
        uint8 col = font_6x8[index][i];
        for (int j = 0; j < 8; j++)
        {
            if (x + i < TCP_TOTAL_W && y + j < TCP_TOTAL_H)
            {
                if ((col >> j) & 0x01)
                {
                    image_copy[y + j][x + i] = swap_bytes(color);
                }
                else
                {
                    image_copy[y + j][x + i] = swap_bytes(bg_color);
                }
            }
        }
    }
}

/**
 * 实现说明：
 * 1. 将字符串逐字符写入 TCP 预览画布。
 * 2. 每个字符固定占用 6 像素宽度，默认黑底。
 */
void draw_string_tcp(int x, int y, const char *str, uint16 color)
{
    uint16 bg_color = RGB565_BLACK;
    while (*str)
    {
        draw_char(x, y, *str, color, bg_color);
        x += 6;
        str++;
    }
}

// TCP专用绘图辅助函数

/**
 * 实现说明：
 * 1. 向 TCP 图像缓冲写入单个像素。
 * 2. 坐标越界时直接忽略，避免调试绘图破坏内存。
 */
static void draw_pixel_tcp(int x, int y, uint16 color)
{
    if (x >= 0 && x < TCP_TOTAL_W && y >= 0 && y < TCP_TOTAL_H)
    {
        image_copy[y][x] = swap_bytes(color);
    }
}

/**
 * 实现说明：
 * 1. 以中心点为基准绘制 3x3 的高亮点。
 * 2. 用于标出起点、角点和目标框顶点等关键调试位置。
 */
static void draw_big_point_tcp(int cx, int cy, uint16 color)
{
    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            draw_pixel_tcp(cx + dx, cy + dy, color);
        }
    }
}

// TCP 简易画线函数 (用于绘制三角形边线)
/**
 * 实现说明：
 * 1. 使用 Bresenham 风格的整数步进算法在 TCP 画布上连线。
 * 2. 主要服务于透视梯形、分隔线和调试辅助图元的绘制。
 */
static void draw_line_tcp(int x1, int y1, int x2, int y2, uint16 color)
{
    int dx = abs(x2 - x1), sx = x1 < x2 ? 1 : -1;
    int dy = abs(y2 - y1), sy = y1 < y2 ? 1 : -1;
    int err = (dx > dy ? dx : -dy) / 2, e2;
    for (;;)
    {
        draw_pixel_tcp(x1, y1, color);
        if (x1 == x2 && y1 == y2)
            break;
        e2 = err;
        if (e2 > -dx)
        {
            err -= dy;
            x1 += sx;
        }
        if (e2 < dy)
        {
            err += dx;
            y1 += sy;
        }
    }
}

// 引入外部透传的 OpenCV 掩码
extern uint8_t final_cv_mask[240][320];

// 暴露圆环底层的计数器变量，用于上位机监控
extern int none_left_line;
extern int none_right_line;
extern int have_left_line;
extern int have_right_line;

// 暴露盲跑里程计变量
extern int32_t target_debug_enc_diff;
extern int g_target_lost_frames;

/**
 * 实现说明：
 * 1. 统一绘制原图、鸟瞰图、目标框、元素状态和控制量等所有调试画面。
 * 2. 当显示模式为 TCP 时，会先刷新整张缓冲，再叠加各类几何和文本信息。
 * 副作用：
 * 会写满 `image_copy` 并向上位机发送整帧调试图像。
 */
void LCD_Display_All(float *rpts0an, float *rpts1an)
{
    if (DISPLAY_MODE == 0)
    {
        const int OFFSET_IPM = MT9V03X_H - 30;
        const int TEXT_START_X = 330;

        // === 1. 背景填充与 OpenCV 识别区叠加可视化 ===
        for (int y = 0; y < TCP_TOTAL_H; y++)
        {
            for (int x = 0; x < TCP_TOTAL_W; x++)
            {
                if (x < MT9V03X_W && y < MT9V03X_H)
                {
                    // 【核心可视化】：如果在 OpenCV 的最终确认遮罩内，直接画成显眼的红色！
                    if (final_cv_mask[y][x] > 0)
                    {
                        image_copy[y][x] = swap_bytes(RGB565_RED);
                    }
                    else
                    {
                        // 否则画出原图的灰度背景
                        uint8 gray = mt9v03x_image[y][x];
                        uint16 r = (gray >> 3) << 11;
                        uint16 g = (gray >> 2) << 5;
                        uint16 b = (gray >> 3);
                        image_copy[y][x] = swap_bytes(r | g | b);
                    }
                }
                else
                {
                    image_copy[y][x] = swap_bytes(RGB565_BLACK);
                }
            }
        }

        // 画左右面板分隔线 (第一条，隔开图像与中间文字区)
        for (int y = 0; y < TCP_TOTAL_H; y++)
            draw_pixel_tcp(320, y, RGB565_WHITE);
        // 画上下半区分隔线
        for (int x = 0; x < MT9V03X_W; x++)
            draw_pixel_tcp(x, OFFSET_IPM, RGB565_WHITE);

        // 画出红色目标搜索走廊的上下边界，便于在上位机上直接核对漏检位置。
        const int corridor_bottom_row = image_map_legacy_bottom_relative_row(TARGET_CORRIDOR_Y_BOTTOM);
        draw_line_tcp(0, TARGET_CORRIDOR_Y_TOP, 319, TARGET_CORRIDOR_Y_TOP, RGB565_YELLOW);
        draw_line_tcp(0, corridor_bottom_row, 319, corridor_bottom_row, RGB565_YELLOW);

        // === 2. 左上：原图绘图 ===
        for (int i = 0; i < ipts0_num; i++)
            draw_pixel_tcp(ipts0[i][0], ipts0[i][1], RGB565_GREEN);
        for (int i = 0; i < ipts1_num; i++)
            draw_pixel_tcp(ipts1[i][0], ipts1[i][1], RGB565_GREEN);
        for (int i = 0; i < far_ipts0_num; i++)
            draw_pixel_tcp(far_ipts0[i][0], far_ipts0[i][1], RGB565_YELLOW);
        for (int i = 0; i < far_ipts1_num; i++)
            draw_pixel_tcp(far_ipts1[i][0], far_ipts1[i][1], RGB565_YELLOW);

        for (int i = 0; i < rptsn_num; i++)
        {
            int x = image_project_ipm_to_raw_x(rptsn[i][0], rptsn[i][1]);
            int y = image_project_ipm_to_raw_y(rptsn[i][0], rptsn[i][1]);
            draw_pixel_tcp(x, y, RGB565_CYAN);
        }

        if (Lpt0_found && Lpt0_rpts0s_id < rpts0s_num)
        {
            int ix = image_project_ipm_to_raw_x(true_Lpt0_x, true_Lpt0_y);
            int iy = image_project_ipm_to_raw_y(true_Lpt0_x, true_Lpt0_y);
            if (ix >= 0 && ix < MT9V03X_W && iy >= 0 && iy < MT9V03X_H)
                draw_big_point_tcp(ix, iy, RGB565_RED);
        }
        if (Lpt1_found && Lpt1_rpts1s_id < rpts1s_num)
        {
            int ix = image_project_ipm_to_raw_x(true_Lpt1_x, true_Lpt1_y);
            int iy = image_project_ipm_to_raw_y(true_Lpt1_x, true_Lpt1_y);
            if (ix >= 0 && ix < MT9V03X_W && iy >= 0 && iy < MT9V03X_H)
                draw_big_point_tcp(ix, iy, RGB565_RED);
        }
        if (far_Lpt0_found && far_Lpt0_rpts0s_id < far_rpts0s_num)
        {
            int ix = image_project_ipm_to_raw_x(far_rpts0s[far_Lpt0_rpts0s_id][0], far_rpts0s[far_Lpt0_rpts0s_id][1]);
            int iy = image_project_ipm_to_raw_y(far_rpts0s[far_Lpt0_rpts0s_id][0], far_rpts0s[far_Lpt0_rpts0s_id][1]);
            if (ix >= 0 && ix < MT9V03X_W && iy >= 0 && iy < MT9V03X_H)
                draw_big_point_tcp(ix, iy, RGB565_GREEN);
        }
        if (far_Lpt1_found && far_Lpt1_rpts1s_id < far_rpts1s_num)
        {
            int ix = image_project_ipm_to_raw_x(far_rpts1s[far_Lpt1_rpts1s_id][0], far_rpts1s[far_Lpt1_rpts1s_id][1]);
            int iy = image_project_ipm_to_raw_y(far_rpts1s[far_Lpt1_rpts1s_id][0], far_rpts1s[far_Lpt1_rpts1s_id][1]);
            if (ix >= 0 && ix < MT9V03X_W && iy >= 0 && iy < MT9V03X_H)
                draw_big_point_tcp(ix, iy, RGB565_GREEN);
        }

        if (start0_x > 0)
            draw_big_point_tcp(start0_x, start0_y, RGB565_YELLOW);
        if (start1_x > 0)
            draw_big_point_tcp(start1_x, start1_y, RGB565_BLUE);

        // ==============================================================
        // 🚀 【核心画图修改】：绘制真正的透视畸变梯形
        // ==============================================================
        if (debug_target_found)
        {
            float scale = 1.0f;

            for (int i = 0; i < 4; i++)
            {
                int next_i = (i + 1) % 4; // 闭环连线：0连1, 1连2, 2连3, 3连0

                int px1 = clip((int)(target_trap_x[i] * scale), 0, MT9V03X_W - 1);
                int py1 = clip((int)(target_trap_y[i] * scale), 0, MT9V03X_H - 1);
                int px2 = clip((int)(target_trap_x[next_i] * scale), 0, MT9V03X_W - 1);
                int py2 = clip((int)(target_trap_y[next_i] * scale), 0, MT9V03X_H - 1);

                // 画出真正的蓝色透视梯形框！
                draw_line_tcp(px1, py1, px2, py2, RGB565_BLUE);

                // 2. 描绘角点，用不同颜色区分，方便 Debug 几何推演的姿态！
                // i=0: 左上/远端左侧 (红色)
                // i=1: 右上/远端右侧 (黄色)
                // i=2: 右下/近端右侧 (紫色)
                // i=3: 左下/近端左侧 (青色)
                uint16 corner_color = RGB565_WHITE;
                if (i == 0)
                    corner_color = RGB565_RED;
                else if (i == 1)
                    corner_color = RGB565_YELLOW;
                else if (i == 2)
                    corner_color = RGB565_MAGENTA;
                else if (i == 3)
                    corner_color = RGB565_CYAN;

                // 画出醒目的大圆点
                draw_big_point_tcp(px1, py1, corner_color);
            }
        }

        // ==============================================================
        // 🚀 【新增】：在鸟瞰图区域绘制物理空间的最小包围矩形！
        // ==============================================================
        if (debug_target_found)
        {
            for (int i = 0; i < 4; i++)
            {
                int next_i = (i + 1) % 4; // 闭环连线

                // IPM 坐标系画在下方屏幕，Y轴需要加上 OFFSET_IPM
                int px1 = clip((int)target_ipm_x[i], 0, MT9V03X_W - 1);
                int py1 = clip((int)target_ipm_y[i] + OFFSET_IPM, OFFSET_IPM, TCP_TOTAL_H - 1);
                int px2 = clip((int)target_ipm_x[next_i], 0, MT9V03X_W - 1);
                int py2 = clip((int)target_ipm_y[next_i] + OFFSET_IPM, OFFSET_IPM, TCP_TOTAL_H - 1);

                // 使用显眼的黄色线条画出物理空间最小外接矩形的 4 条边
                draw_line_tcp(px1, py1, px2, py2, RGB565_YELLOW);

                // 给物理角点打上绿色圆点标记
                draw_big_point_tcp(px1, py1, RGB565_GREEN);
                draw_big_point_tcp(px2, py2, RGB565_GREEN);
            }
        }

        const uint16 zebra_scan_color =
            zebra_triggered_now() ? RGB565_YELLOW : RGB565_GRAY;
        for (int row = zebra_debug_scan_row_start(); row <= zebra_debug_scan_row_end(); row += zebra_debug_scan_row_step())
        {
            draw_line_tcp(20, row, MT9V03X_W - 20, row, zebra_scan_color);
        }
        const int zebra_scan_begin_y = image_line_scan_begin_y;
        const int default_scan_begin_y = image_get_default_scan_begin_y();
        const uint16 zebra_begin_color =
            (zebra_scan_begin_y < default_scan_begin_y) ? RGB565_RED : RGB565_GRAY;
        draw_line_tcp(0, zebra_scan_begin_y, MT9V03X_W - 1, zebra_scan_begin_y, zebra_begin_color);

        // === 下面是鸟瞰图和文字显示，保持不变 ===
        for (int i = 0; i < rpts0s_num; i++)
        {
            int x = (int)rpts0s[i][0], y = (int)rpts0s[i][1];
            if (x >= 0 && x < MT9V03X_W && y >= 0)
                draw_pixel_tcp(x, y + OFFSET_IPM, RGB565_GREEN);
        }
        for (int i = 0; i < rpts1s_num; i++)
        {
            int x = (int)rpts1s[i][0], y = (int)rpts1s[i][1];
            if (x >= 0 && x < MT9V03X_W && y >= 0)
                draw_pixel_tcp(x, y + OFFSET_IPM, RGB565_RED);
        }
        for (int i = 0; i < rptsn_num; i++)
        {
            int x = (int)rptsn[i][0], y = (int)rptsn[i][1];
            if (x >= 0 && x < MT9V03X_W && y >= 0)
                draw_pixel_tcp(x, y + OFFSET_IPM, RGB565_CYAN);
        }

        if (cx > 0 && cy > 0)
            draw_big_point_tcp((int)cx, (int)cy + OFFSET_IPM, RGB565_WHITE);

        if (rptsn_num > 3 && debug_dn > 1.0f)
        {
            int car_x = (int)cx, car_y = (int)cy + OFFSET_IPM;
            int aim_x = debug_aim_x, aim_y = debug_aim_y + OFFSET_IPM;
            draw_line_tcp(car_x, car_y, aim_x, car_y, RGB565_GRAY);
            draw_line_tcp(aim_x, car_y, aim_x, aim_y, RGB565_GRAY);
            draw_line_tcp(car_x, car_y, aim_x, aim_y, RGB565_GRAY);
        }

        if (rptsn_num > 3)
        {
            int aim1 = clip(roundf(aim_distance / sample_dist), 0, rptsn_num - 1);
            int ax1 = (int)rptsn[aim1][0], ay1 = (int)rptsn[aim1][1];
            if (ax1 >= 0 && ax1 < MT9V03X_W && ay1 >= 0)
                draw_big_point_tcp(ax1, ay1 + OFFSET_IPM, RGB565_BLUE);
        }

        char buf[128];
        int line_h = 11;
        int cur_y = 2;

        // ================== [中列文字面板区] ==================
        draw_string_tcp(TEXT_START_X, cur_y, "=== TARGET DEBUG ===", RGB565_CYAN);
        cur_y += line_h;

        sprintf(buf, "LAB| A_val:%3d  B_val:%3d", target_debug_real_a, target_debug_real_b);
        uint16 lab_color = (target_debug_real_a > target_debug_thres_a && target_debug_real_b > target_debug_thres_b) ? RGB565_GREEN : RGB565_WHITE;
        if (target_debug_area == 0)
            lab_color = RGB565_GRAY;
        draw_string_tcp(TEXT_START_X, cur_y, buf, lab_color);
        cur_y += line_h;

        sprintf(buf, "Thr|  >%3d     >%3d", target_debug_thres_a, target_debug_thres_b);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_YELLOW);
        cur_y += line_h;

        sprintf(buf, "Val| Ar:%.0f  W:%d  RR:%.1f", target_debug_area, target_debug_width, target_debug_ratio);
        uint16 val_color = (target_debug_area >= TARGET_MIN_AREA &&
                            target_debug_width > 0 &&
                            target_debug_ratio >= TARGET_MIN_ROTATED_RATIO)
                               ? RGB565_GREEN
                               : RGB565_GRAY;
        draw_string_tcp(TEXT_START_X, cur_y, buf, val_color);
        cur_y += line_h;

        sprintf(buf, "Thr|  >%.0f   >0  >%.1f",
                TARGET_MIN_AREA,
                TARGET_MIN_ROTATED_RATIO);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_YELLOW);
        cur_y += line_h;

        sprintf(buf, "Res| CV_Found: %s", debug_target_found ? "YES" : "NO");
        draw_string_tcp(TEXT_START_X, cur_y, buf, debug_target_found ? RGB565_GREEN : RGB565_WHITE);
        cur_y += line_h;

        sprintf(buf, "Act| Shift_Cmd: %d", target_override_track_type);
        draw_string_tcp(TEXT_START_X, cur_y, buf, (target_override_track_type != -1) ? RGB565_MAGENTA : RGB565_GRAY);
        cur_y += line_h;

        sprintf(buf, "Enc| Diff: %d", target_debug_enc_diff);
        draw_string_tcp(TEXT_START_X, cur_y, buf, (target_debug_enc_diff > 0) ? RGB565_YELLOW : RGB565_GRAY);
        cur_y += line_h;

        const bool target_visible_now =
            target_scan_lock_active &&
            (target_red_w > 0) &&
            (target_red_h > 0);
        sprintf(buf, "State| %s Vis:%d", target_state_name_local(target_state), target_visible_now ? 1 : 0);
        draw_string_tcp(
            TEXT_START_X,
            cur_y,
            buf,
            (target_state == TARGET_NONE) ? RGB565_GRAY : RGB565_MAGENTA);
        cur_y += line_h;

        sprintf(buf, "Exit| Lost:%d Enc:%d", bypass_exit_red_lost ? 1 : 0, bypass_exit_encoder_ready ? 1 : 0);
        draw_string_tcp(
            TEXT_START_X,
            cur_y,
            buf,
            (bypass_exit_red_lost && bypass_exit_encoder_ready) ? RGB565_GREEN : RGB565_WHITE);
        cur_y += line_h;

        sprintf(buf, "Cnt | Miss:%d Both:%d", g_target_lost_frames, bypass_exit_require_both ? 1 : 0);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_WHITE);
        cur_y += line_h;

        draw_string_tcp(TEXT_START_X, cur_y, "-------------------", RGB565_CYAN);
        cur_y += line_h;

        sprintf(buf, "ipts  L:%d R:%d", ipts0_num, ipts1_num);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_WHITE);
        cur_y += line_h;

        sprintf(buf, "rpts  L:%d R:%d", rpts0s_num, rpts1s_num);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_WHITE);
        cur_y += line_h;

        int safe_Lpt0_id = Lpt0_found ? Lpt0_rpts0s_id : 0;
        int safe_Lpt1_id = Lpt1_found ? Lpt1_rpts1s_id : 0;
        sprintf(buf, "Lpt_id L:%d R:%d", safe_Lpt0_id, safe_Lpt1_id);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_WHITE);
        cur_y += line_h;

        sprintf(buf, "FarL  L:%d R:%d", far_Lpt0_found, far_Lpt1_found);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_WHITE);
        cur_y += line_h;

        draw_string_tcp(TEXT_START_X, cur_y, "--- Road State ---", RGB565_CYAN);
        cur_y += line_h;

        char safe_cross_info[24];
        strncpy(safe_cross_info, cross_state_info, 18);
        safe_cross_info[18] = '\0';
        sprintf(buf, "CRS: %s", safe_cross_info);
        draw_string_tcp(TEXT_START_X, cur_y, buf, (cross_type == CROSS_NONE) ? RGB565_GRAY : RGB565_YELLOW);
        cur_y += line_h;

        const char *circ_str = "NONE";
        switch (circle_type)
        {
        case CIRCLE_LEFT_BEGIN:
            circ_str = "L_BEGIN";
            break;
        case CIRCLE_RIGHT_BEGIN:
            circ_str = "R_BEGIN";
            break;
        case CIRCLE_LEFT_IN:
            circ_str = "L_IN";
            break;
        case CIRCLE_RIGHT_IN:
            circ_str = "R_IN";
            break;
        case CIRCLE_LEFT_RUNNING:
            circ_str = "L_RUNNING";
            break;
        case CIRCLE_RIGHT_RUNNING:
            circ_str = "R_RUNNING";
            break;
        case CIRCLE_LEFT_OUT:
            circ_str = "L_OUT";
            break;
        case CIRCLE_RIGHT_OUT:
            circ_str = "R_OUT";
            break;
        case CIRCLE_LEFT_END:
            circ_str = "L_END";
            break;
        case CIRCLE_RIGHT_END:
            circ_str = "R_END";
            break;
        default:
            circ_str = "NONE";
            break;
        }
        sprintf(buf, "CIR: %s", circ_str);
        draw_string_tcp(TEXT_START_X, cur_y, buf, (circle_type == CIRCLE_NONE) ? RGB565_GRAY : RGB565_YELLOW);
        cur_y += line_h;

        const char *trk_str = "MIX/DEF (0)";
        if (track_type == 1)
            trk_str = "FORCE_L (1)";
        else if (track_type == 2)
            trk_str = "FORCE_R (2)";
        sprintf(buf, "TRK: %s", trk_str);
        draw_string_tcp(TEXT_START_X, cur_y, buf, (track_type == 0) ? RGB565_GRAY : RGB565_MAGENTA);
        cur_y += line_h;

        sprintf(buf, "ZebraNow: %s", image_zebra_triggered ? "YES" : "NO");
        draw_string_tcp(TEXT_START_X, cur_y, buf, image_zebra_triggered ? RGB565_YELLOW : RGB565_GRAY);
        cur_y += line_h;

        sprintf(buf, "ZebraScanRow: %d", zebra_debug_scan_row_start());
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_CYAN);
        cur_y += line_h;

        sprintf(buf, "ZebraTrans: %d", zebra_transition_count_max);
        draw_string_tcp(TEXT_START_X, cur_y, buf,
                        (zebra_transition_count_max >= 6) ? RGB565_GREEN : RGB565_WHITE);
        cur_y += line_h;

        sprintf(buf, "ZebraRuns: %d", zebra_debug_valid_run_count());
        draw_string_tcp(TEXT_START_X, cur_y, buf,
                        (zebra_debug_valid_run_count() >= 7) ? RGB565_GREEN : RGB565_WHITE);
        cur_y += line_h;

        sprintf(buf, "ZebraSpan: %d", zebra_debug_span_width());
        draw_string_tcp(TEXT_START_X, cur_y, buf,
                        (zebra_debug_span_width() >= 84) ? RGB565_GREEN : RGB565_WHITE);
        cur_y += line_h;

        sprintf(buf, "LineScanY: %d", image_line_scan_begin_y);
        draw_string_tcp(TEXT_START_X, cur_y, buf,
                        (image_line_scan_begin_y < default_scan_begin_y) ? RGB565_RED : RGB565_GRAY);
        cur_y += line_h;

        draw_string_tcp(TEXT_START_X, cur_y, "--- PurePursuit ---", RGB565_CYAN);
        cur_y += line_h;

        sprintf(buf, "Ang/Guide: %4.1f", Guide);
        draw_string_tcp(TEXT_START_X, cur_y, buf, RGB565_GREEN);
        cur_y += line_h;

        // ================== [新增：右侧十字/圆环专用监控面板] ==================
        int right_pane_x = 510;
        int pane_y = 2;

        for (int y = 0; y < TCP_TOTAL_H; y++)
        {
            draw_pixel_tcp(500, y, RGB565_WHITE);
        }

        draw_string_tcp(right_pane_x, pane_y, "=== CROSS DEBUG ===", RGB565_CYAN);
        pane_y += line_h;

        sprintf(buf, "FarLpt L:%d  R:%d", far_Lpt0_found, far_Lpt1_found);
        draw_string_tcp(right_pane_x, pane_y, buf, (far_Lpt0_found || far_Lpt1_found) ? RGB565_GREEN : RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: Must == 1", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "dn(Dist): %.1f", dn);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: 8.2 ~ 30.2", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "LptId L:%d R:%d", safe_Lpt0_id, safe_Lpt1_id);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Blind_Thres: < 15", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "ExitPts ipts0:%d rpts1s:%d", ipts0_num, rpts1s_num);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: L>70 / R>60", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "EncCount: %d", cross_enc_count);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: > 16 (0.3m)", RGB565_YELLOW);
        pane_y += line_h;

        pane_y = 125;
        draw_string_tcp(right_pane_x, pane_y, "=== CIRCLE DEBUG ===", RGB565_CYAN);
        pane_y += line_h;

        sprintf(buf, "LptId L:%d R:%d", safe_Lpt0_id, safe_Lpt1_id);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => In_Thres: < 25", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "Straight L:%d R:%d", is_straight0, is_straight1);
        draw_string_tcp(right_pane_x, pane_y, buf, (is_straight0 || is_straight1) ? RGB565_GREEN : RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: Must == 1", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "rpts L:%d R:%d", rpts0s_num, rpts1s_num);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: <2/<5/>25/>30", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "NoneLine L:%d R:%d", none_left_line, none_right_line);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: > 1", RGB565_YELLOW);
        pane_y += line_h;

        sprintf(buf, "HaveLine L:%d R:%d", have_left_line, have_right_line);
        draw_string_tcp(right_pane_x, pane_y, buf, RGB565_WHITE);
        pane_y += line_h;
        draw_string_tcp(right_pane_x, pane_y, "  => Thres: > 2", RGB565_YELLOW);
        pane_y += line_h;

        seekfree_assistant_camera_send();
    }
}

// ====================== 自动整定与可视化函数 ======================
void calibrate_cbh_thresholds(void)
{
    int frames_to_run = 60; // 采样60帧 (约1~2秒)

    int global_max_near = 0;
    int global_max_far = 0;

    const int default_scan_begin_y = image_get_default_scan_begin_y();
    for (int f = 0; f < frames_to_run; f++)
    {
        // 1. 获取最新一帧图像

        if (uvc_dev.wait_image_refresh() == 0)
        {
            img_raw.data = uvc_dev.get_gray_image_ptr();
        }

        if (img_raw.data == NULL)
        {
            f--;
            continue;
        } // 等待有效图像

        // 2. 清空TCP缓冲区为全黑
        for (int y = 0; y < TCP_TOTAL_H; y++)
            for (int x = 0; x < TCP_TOTAL_W; x++)
                image_copy[y][x] = 0;

        // 3. 将原图绘制在左上角
        for (int y = 0; y < MT9V03X_H; y++)
        {
            for (int x = 0; x < MT9V03X_W; x++)
            {
                uint8 gray = AT(&img_raw, x, y);
                image_copy[y][x] = swap_bytes(((gray >> 3) << 11) | ((gray >> 2) << 5) | (gray >> 3));
            }
        }

        // --- 4. 扫描近线对比度 (横向扫描 Y=BEGIN_Y) ---
        int frame_max_near = 0;
        for (int x = 15; x < MT9V03X_W - 15; x++)
        {
            int dir = (x < MT9V03X_W / 2) ? 0 : 1;
            int c = calc_contrast(&img_raw, x, default_scan_begin_y, dir);
            if (c > frame_max_near)
                frame_max_near = c;

            // 可视化：在 BEGIN_Y 处画出向上的红色柱状图代表对比度大小
            int bar_h = c / 150; // 缩放比例
            if (bar_h > 40)
                bar_h = 40; // 限高
            draw_pixel_tcp(x, default_scan_begin_y - bar_h, RGB565_RED);
        }
        if (frame_max_near > global_max_near)
            global_max_near = frame_max_near;

        // --- 5. 扫描远线对比度 (纵向扫描 X=30 和 X=130) ---
        int frame_max_far = 0;
        for (int y = default_scan_begin_y; y > 30; y--)
        {
            int cL = calc_contrast_cross(&img_raw, 30, y);
            int cR = calc_contrast_cross(&img_raw, MT9V03X_W - 30, y);
            if (cL > frame_max_far)
                frame_max_far = cL;
            if (cR > frame_max_far)
                frame_max_far = cR;

            // 可视化：在两侧画出向内延伸的黄色柱状图
            int bar_w_L = cL / 150;
            if (bar_w_L > 25)
                bar_w_L = 25;
            int bar_w_R = cR / 150;
            if (bar_w_R > 25)
                bar_w_R = 25;
            draw_pixel_tcp(30 + bar_w_L, y, RGB565_YELLOW);
            draw_pixel_tcp((MT9V03X_W - 30) - bar_w_R, y, RGB565_YELLOW);
        }
        if (frame_max_far > global_max_far)
            global_max_far = frame_max_far;

        // --- 6. 右侧文本信息可视化 ---
        char buf[64];
        int text_x = 165;
        draw_string_tcp(text_x, 10, "=== CALIBRATING ===", RGB565_CYAN);

        // 进度条
        sprintf(buf, "Progress: %d%%", (f * 100) / frames_to_run);
        draw_string_tcp(text_x, 30, buf, RGB565_WHITE);

        // 实时峰值
        sprintf(buf, "Peak Near: %d", frame_max_near);
        draw_string_tcp(text_x, 60, buf, RGB565_RED);
        sprintf(buf, "Peak Far : %d", frame_max_far);
        draw_string_tcp(text_x, 80, buf, RGB565_YELLOW);

        // 预估计算出的最佳阈值 (取峰值的 50% 作为安全触发点)
        int target_near = global_max_near * 0.5f;
        int target_far = global_max_far * 0.4f; // 远端通常较模糊，阈值比例给低点(40%)

        draw_string_tcp(text_x, 120, "Target Settings:", RGB565_GREEN);
        sprintf(buf, "CBH_THRES: %d", target_near);
        draw_string_tcp(text_x, 140, buf, RGB565_GREEN);
        sprintf(buf, "CBH_FAR  : %d", target_far);
        draw_string_tcp(text_x, 160, buf, RGB565_GREEN);

        // 发送给上位机
        seekfree_assistant_camera_send();
    }

    // --- 7. 最终赋值，并做上下限保护 ---
    int final_near = global_max_near * 0.5f;
    int final_far = global_max_far * 0.4f;

    CBH_THRESHOLD = (final_near < 1000) ? 1000 : ((final_near > 6000) ? 6000 : final_near);
    CBH_THRESHOLD_FAR = (final_far < 800) ? 800 : ((final_far > 5000) ? 5000 : final_far);

    printf("Auto Calibrate Done! Near: %d, Far: %d\n", CBH_THRESHOLD, CBH_THRESHOLD_FAR);
}

// ==================================================================
// [测试工具] 右边线闪烁抓虫专用函数
// ==================================================================
void debug_right_line_flicker(int scan_mode, int start_x, int start_y, int contrast, int pts_num)
{
    // 1. 串口高频打印，用于查看跳变瞬间的数据
    // scan_mode: 0=彻底丢失, 1=底边水平扫到, 2=右侧垂直扫到
    POLL_PRINTF("[R-Line Debug] Mode: %d | Start:(%3d, %3d) | Contrast: %5d (Thres:%5d) | Pts: %3d\n",
                scan_mode, start_x, start_y, contrast, CBH_THRESHOLD, pts_num);

    // 2. TCP 上位机可视化，直观查看起点是否乱跳
    if (DISPLAY_MODE == 0)
    {
        char buf[64];
        int text_x = 5;
        int text_y = 10; // 显示在左上角原图区域的上方

        // 显示当前捕获模式
        if (scan_mode == 1)
        {
            sprintf(buf, "R_Mode: HORIZ (Bottom)");
            draw_string_tcp(text_x, text_y, buf, RGB565_GREEN);
        }
        else if (scan_mode == 2)
        {
            sprintf(buf, "R_Mode: VERT (Side)");
            draw_string_tcp(text_x, text_y, buf, RGB565_YELLOW);
        }
        else
        {
            sprintf(buf, "R_Mode: LOST!!!");
            draw_string_tcp(text_x, text_y, buf, RGB565_RED);
        }

        // 显示爬线点数（非常关键：如果点数 < 10，说明起步即夭折）
        sprintf(buf, "R_Pts : %d", pts_num);
        draw_string_tcp(text_x, text_y + 10, buf, pts_num < 10 ? RGB565_RED : RGB565_GREEN);

        // 显示触发对比度
        sprintf(buf, "R_Cont: %d", contrast);
        draw_string_tcp(text_x, text_y + 20, buf, RGB565_CYAN);

        // 用显眼的紫色十字星标记真实的爬线起点
        if (scan_mode != 0)
        {
            for (int i = -3; i <= 3; i++)
            {
                // 确保不越界
                if (start_x + i >= 0 && start_x + i < MT9V03X_W)
                    draw_pixel_tcp(start_x + i, start_y, RGB565_MAGENTA);
                if (start_y + i >= 0 && start_y + i < MT9V03X_H)
                    draw_pixel_tcp(start_x, start_y + i, RGB565_MAGENTA);
            }
        }
    }
}

namespace
{
    constexpr int TC264_SEED_REFERENCE_ROWS = 10;
    constexpr int TC264_SEED_SAMPLE_STEP = 10;
    constexpr int TC264_SEED_CONTRAST_OFFSET = 3;
    constexpr int TC264_SEED_STOP_MARGIN = 3;
    constexpr int TC264_SEED_BLACK_POINT = 100;
    constexpr int TC264_SEED_WHITE_MAX_SCALE10 = 15;
    constexpr int TC264_SEED_WHITE_MIN_SCALE10 = 3;
    constexpr int TC264_SEED_REFERENCE_X_MARGIN = 30;
    constexpr int TC264_LONGEST_WHITE_MIN_X = 50;
    constexpr int TC264_LONGEST_WHITE_MAX_X = 270;
    // White-to-black vertical transitions on the board capture are typically > 4000,
    // while floor texture / lighting variation stays well below that range.
    constexpr int TC264_LONGEST_WHITE_CONTRAST_THRESHOLD = 1000;
    constexpr int TC264_WHITE_PEAK_MIN_HEIGHT = 12;
    constexpr int TC264_WHITE_PEAK_MIN_SEPARATION_X = 40;
    constexpr int TC264_WHITE_PEAK_VALLEY_DROP = 12;
    constexpr int TC264_WHITE_COLUMN_SAMPLE_CAPACITY =
        ((TC264_LONGEST_WHITE_MAX_X - TC264_LONGEST_WHITE_MIN_X) / TC264_SEED_SAMPLE_STEP) + 2;

    enum tc264_white_peak_preference_t
    {
        TC264_WHITE_PEAK_GLOBAL = 0,
        TC264_WHITE_PEAK_FIRST,
        TC264_WHITE_PEAK_SECOND,
    };

    struct tc264_white_column_sample_t
    {
        int x = 0;
        int top_y = 0;
        int height = 0;
    };

    struct tc264_seed_reference_t
    {
        int reference_point = 0;
        int white_max_point = 255;
        int white_min_point = TC264_SEED_BLACK_POINT;
    };

    struct tc264_seed_hint_t
    {
        int longest_white_x = 0;
        int longest_white_top_y = 0;
        int seed_center_x = 0;
        int left_seed_x = 0;
        int right_seed_x = 0;
        bool longest_white_valid = false;
        bool left_seed_valid = false;
        bool right_seed_valid = false;
    };

    /**
     * 实现说明：
     * 1. 计算 TC264 风格的亮边对比度分数，只接受“近侧更亮”的组合。
     * 2. 返回值沿用本工程的归一化比例，便于与 `CBH_THRESHOLD` 直接比较。
     * 注意：
     * 根据上下文推断，这组 TC264 命名函数是从另一套起点搜索策略迁移而来。
     */
    int compute_tc264_style_contrast_score(int near_value, int compare_value)
    {
        const int sum = near_value + compare_value;
        if ((sum <= 0) || (near_value <= compare_value))
        {
            return 0;
        }
        return ((near_value - compare_value) * CBH_MULTIPLIER) / sum;
    }

    /**
     * 实现说明：
     * 1. 根据上下文推断，在扫描基准行附近统计路面亮度，生成白线搜索参考阈值。
     * 2. 返回的参考点、白色上下界会被左右种子搜索函数共同复用。
     */
    [[maybe_unused]] tc264_seed_reference_t compute_tc264_seed_reference(
        image_t *img,
        int scan_base_y,
        int min_scan_x,
        int max_scan_x)
    {
        tc264_seed_reference_t reference{};
        if ((nullptr == img) || (nullptr == img->data))
        {
            return reference;
        }

        const int x_begin = clip(
            TC264_SEED_REFERENCE_X_MARGIN,
            min_scan_x,
            max_scan_x);
        const int x_end = clip(
            img->width - 1 - TC264_SEED_REFERENCE_X_MARGIN,
            x_begin,
            max_scan_x);
        const int y_begin = clip(scan_base_y, 0, image_get_effective_bottom_row());
        const int y_end = std::max(0, y_begin - TC264_SEED_REFERENCE_ROWS + 1);

        int64_t sum = 0;
        int count = 0;
        for (int y = y_begin; y >= y_end; --y)
        {
            for (int x = x_begin; x <= x_end; ++x)
            {
                sum += AT_CLIP(img, x, y);
                ++count;
            }
        }

        if (count <= 0)
        {
            return reference;
        }

        reference.reference_point = static_cast<int>(sum / count);
        reference.white_max_point = clip(
            reference.reference_point * TC264_SEED_WHITE_MAX_SCALE10 / 10,
            TC264_SEED_BLACK_POINT,
            255);
        reference.white_min_point = clip(
            reference.reference_point * TC264_SEED_WHITE_MIN_SCALE10 / 10,
            TC264_SEED_BLACK_POINT,
            255);
        return reference;
    }

    /**
     * 实现说明：
     * 1. 沿指定列从近到远搜索白带终止位置，找到最长白柱的顶部。
     * 2. 一旦检测到对比度突变，就把该位置视为白带上边界附近。
     */
    int compute_tc264_longest_white_top_y(
        image_t *img,
        int x,
        int scan_base_y,
        int min_scan_y)
    {
        if ((nullptr == img) || (nullptr == img->data))
        {
            return scan_base_y;
        }

        const int compare_offset = TC264_SEED_CONTRAST_OFFSET;
        const int start_y = clip(scan_base_y, min_scan_y, image_get_effective_bottom_row());
        const int stop_y = std::max(min_scan_y, compare_offset);

        for (int y = start_y; y >= stop_y; --y)
        {
            const int temp1 = AT_CLIP(img, x, y);
            const int temp2 = AT_CLIP(img, x, y - compare_offset);
            const int contrast = compute_tc264_style_contrast_score(temp1, temp2);
            if (contrast > TC264_LONGEST_WHITE_CONTRAST_THRESHOLD)
            {
                return (y == start_y) ? y : std::max(stop_y, y - 2);
            }
        }

        return start_y;
    }

    tc264_white_peak_preference_t tc264_get_white_peak_preference()
    {
        switch (circle_tc264_white_peak_preference)
        {
        case CIRCLE_WHITE_PEAK_FIRST:
            return TC264_WHITE_PEAK_FIRST;
        case CIRCLE_WHITE_PEAK_SECOND:
            return TC264_WHITE_PEAK_SECOND;
        default:
            return TC264_WHITE_PEAK_GLOBAL;
        }
    }

    void tc264_reset_white_peak_debug(tc264_white_peak_preference_t preference)
    {
        image_tc264_white_peak_preference_used = static_cast<int>(preference);
        image_tc264_white_peak_sample_count = 0;
        image_tc264_white_peak_accepted_count = 0;
        image_tc264_white_peak_selected_rank = -1;
        image_tc264_white_peak_fallback_to_global = 0;
        image_tc264_white_peak_global_x = -1;
        image_tc264_white_peak_global_top_y = -1;
        image_tc264_white_peak_global_height = 0;
        image_tc264_white_peak_first_x = -1;
        image_tc264_white_peak_first_top_y = -1;
        image_tc264_white_peak_first_height = 0;
        image_tc264_white_peak_second_x = -1;
        image_tc264_white_peak_second_top_y = -1;
        image_tc264_white_peak_second_height = 0;
    }

    void tc264_store_white_peak_point(
        int sample_idx,
        const tc264_white_column_sample_t samples[],
        int *x_out,
        int *top_y_out,
        int *height_out)
    {
        if (sample_idx < 0)
        {
            *x_out = -1;
            *top_y_out = -1;
            *height_out = 0;
            return;
        }
        *x_out = samples[sample_idx].x;
        *top_y_out = samples[sample_idx].top_y;
        *height_out = samples[sample_idx].height;
    }

    bool tc264_white_peak_has_valley_between(
        const tc264_white_column_sample_t samples[],
        int left_idx,
        int right_idx)
    {
        if (left_idx < 0 || right_idx <= left_idx)
        {
            return false;
        }
        if ((samples[right_idx].x - samples[left_idx].x) < TC264_WHITE_PEAK_MIN_SEPARATION_X)
        {
            return false;
        }

        int valley_height = samples[left_idx].height;
        for (int i = left_idx + 1; i < right_idx; ++i)
        {
            if (samples[i].height < valley_height)
            {
                valley_height = samples[i].height;
            }
        }
        const int lower_peak_height = MIN(samples[left_idx].height, samples[right_idx].height);
        return (lower_peak_height - valley_height) >= TC264_WHITE_PEAK_VALLEY_DROP;
    }

    int tc264_select_preferred_white_peak(
        const tc264_white_column_sample_t samples[],
        int sample_count,
        int global_best_idx,
        tc264_white_peak_preference_t preference)
    {
        image_tc264_white_peak_sample_count = sample_count;
        tc264_store_white_peak_point(
            global_best_idx,
            samples,
            &image_tc264_white_peak_global_x,
            &image_tc264_white_peak_global_top_y,
            &image_tc264_white_peak_global_height);

        if (preference == TC264_WHITE_PEAK_GLOBAL || sample_count <= 0 || global_best_idx < 0)
        {
            image_tc264_white_peak_selected_rank = (global_best_idx >= 0) ? 0 : -1;
            return global_best_idx;
        }

        int peak_indices[TC264_WHITE_COLUMN_SAMPLE_CAPACITY] = {0};
        int peak_count = 0;
        for (int i = 0; i < sample_count; ++i)
        {
            const int height = samples[i].height;
            if (height < TC264_WHITE_PEAK_MIN_HEIGHT)
            {
                continue;
            }

            const int prev_height = (i > 0) ? samples[i - 1].height : -1;
            const int next_height = (i + 1 < sample_count) ? samples[i + 1].height : -1;
            if (height < prev_height || height < next_height)
            {
                continue;
            }

            if (peak_count > 0 &&
                (samples[i].x - samples[peak_indices[peak_count - 1]].x) <= TC264_SEED_SAMPLE_STEP)
            {
                const int last_idx = peak_indices[peak_count - 1];
                if (height > samples[last_idx].height)
                {
                    peak_indices[peak_count - 1] = i;
                }
                continue;
            }

            if (peak_count < TC264_WHITE_COLUMN_SAMPLE_CAPACITY)
            {
                peak_indices[peak_count++] = i;
            }
        }

        int accepted_peaks[TC264_WHITE_COLUMN_SAMPLE_CAPACITY] = {0};
        int accepted_count = 0;
        for (int i = 0; i < peak_count; ++i)
        {
            const int peak_idx = peak_indices[i];
            if (accepted_count == 0)
            {
                accepted_peaks[accepted_count++] = peak_idx;
                continue;
            }

            const int last_idx = accepted_peaks[accepted_count - 1];
            if (tc264_white_peak_has_valley_between(samples, last_idx, peak_idx))
            {
                if (accepted_count < TC264_WHITE_COLUMN_SAMPLE_CAPACITY)
                {
                    accepted_peaks[accepted_count++] = peak_idx;
                }
            }
            else if (samples[peak_idx].height > samples[last_idx].height)
            {
                accepted_peaks[accepted_count - 1] = peak_idx;
            }
        }

        if (accepted_count < 2)
        {
            image_tc264_white_peak_accepted_count = accepted_count;
            if (accepted_count > 0)
            {
                tc264_store_white_peak_point(
                    accepted_peaks[0],
                    samples,
                    &image_tc264_white_peak_first_x,
                    &image_tc264_white_peak_first_top_y,
                    &image_tc264_white_peak_first_height);
            }
            image_tc264_white_peak_selected_rank = 0;
            image_tc264_white_peak_fallback_to_global = 1;
            return global_best_idx;
        }
        image_tc264_white_peak_accepted_count = accepted_count;
        tc264_store_white_peak_point(
            accepted_peaks[0],
            samples,
            &image_tc264_white_peak_first_x,
            &image_tc264_white_peak_first_top_y,
            &image_tc264_white_peak_first_height);
        tc264_store_white_peak_point(
            accepted_peaks[1],
            samples,
            &image_tc264_white_peak_second_x,
            &image_tc264_white_peak_second_top_y,
            &image_tc264_white_peak_second_height);
        if (preference == TC264_WHITE_PEAK_FIRST)
        {
            image_tc264_white_peak_selected_rank = 1;
            return accepted_peaks[0];
        }
        if (preference == TC264_WHITE_PEAK_SECOND)
        {
            image_tc264_white_peak_selected_rank = 2;
            return accepted_peaks[1];
        }
        image_tc264_white_peak_selected_rank = 0;
        return global_best_idx;
    }

    /**
     * 实现说明：
     * 1. 在给定横向搜索带内逐列寻找“最长白柱”所在列。
     * 2. 圆环模块确认补线后才启用双峰偏好：左环补线取第一个峰，右环补线取第二个峰。
     */
    int find_tc264_longest_white_column_x(
        image_t *img,
        int scan_base_y,
        int min_scan_x,
        int max_scan_x,
        int min_scan_y,
        int *top_y_out)
    {
        const tc264_white_peak_preference_t white_peak_preference = tc264_get_white_peak_preference();
        tc264_reset_white_peak_debug(white_peak_preference);

        if ((nullptr == img) || (nullptr == img->data))
        {
            return clip((min_scan_x + max_scan_x) / 2, min_scan_x, max_scan_x);
        }

        const int sample_begin = clip(TC264_LONGEST_WHITE_MIN_X, min_scan_x, max_scan_x);
        const int sample_end = clip(TC264_LONGEST_WHITE_MAX_X, sample_begin, max_scan_x);
        const int base_y = clip(scan_base_y, min_scan_y, image_get_effective_bottom_row());
        int best_x = clip(img->width / 2, min_scan_x, max_scan_x);
        int best_top_y = base_y;
        int best_idx = -1;
        int sample_count = 0;
        tc264_white_column_sample_t samples[TC264_WHITE_COLUMN_SAMPLE_CAPACITY];

        for (int x = sample_begin; x <= sample_end; x += TC264_SEED_SAMPLE_STEP)
        {
            const int base_value = AT_CLIP(img, x, base_y);
            if (base_value <= TC264_SEED_BLACK_POINT)
            {
                continue;
            }

            const int top_y = compute_tc264_longest_white_top_y(
                img,
                x,
                scan_base_y,
                min_scan_y);
            if (sample_count < TC264_WHITE_COLUMN_SAMPLE_CAPACITY)
            {
                samples[sample_count].x = x;
                samples[sample_count].top_y = top_y;
                samples[sample_count].height = base_y - top_y;
                if (best_idx < 0 || top_y < best_top_y)
                {
                    best_idx = sample_count;
                }
                ++sample_count;
            }
            if (best_idx >= 0 && top_y < best_top_y)
            {
                best_top_y = top_y;
                best_x = x;
            }
        }

        image_tc264_white_peak_sample_count = sample_count;
        if (best_idx >= 0)
        {
            const int selected_idx = tc264_select_preferred_white_peak(
                samples,
                sample_count,
                best_idx,
                white_peak_preference);
            best_x = samples[selected_idx].x;
            best_top_y = samples[selected_idx].top_y;
        }

        if (nullptr != top_y_out)
        {
            *top_y_out = best_top_y;
        }
        return best_x;
    }

    /**
     * 实现说明：
     * 1. 根据上下文推断，从中心向左回扫，寻找满足白边特征的左起点。
     * 2. 既允许直接落入白区，也允许通过亮暗对比超过阈值来确认边缘。
     */
    [[maybe_unused]] bool find_tc264_left_seed_x(
        image_t *img,
        int row_y,
        int center_x,
        int min_scan_x,
        int max_scan_x,
        const tc264_seed_reference_t &reference,
        int *seed_x_out)
    {
        if ((nullptr == img) || (nullptr == img->data) || (nullptr == seed_x_out))
        {
            return false;
        }

        const int compare_offset = TC264_SEED_CONTRAST_OFFSET;
        const int left_limit = std::max(min_scan_x + compare_offset, TC264_SEED_STOP_MARGIN + compare_offset);
        const int start_x = clip(center_x, left_limit, max_scan_x);

        for (int x = start_x; x >= left_limit; --x)
        {
            const int temp1 = AT_CLIP(img, x, row_y);
            const int temp2 = AT_CLIP(img, x - compare_offset, row_y);

            if (temp2 > reference.white_max_point)
            {
                continue;
            }

            if (temp2 < reference.white_min_point)
            {
                *seed_x_out = clip(x - compare_offset, min_scan_x, max_scan_x);
                return true;
            }

            const int contrast = compute_tc264_style_contrast_score(temp1, temp2);
            if (contrast > CBH_THRESHOLD)
            {
                *seed_x_out = clip(x - compare_offset, min_scan_x, max_scan_x);
                return true;
            }
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 与左起点搜索对称，从中心向右寻找右边线起始位置。
     * 2. 根据上下文推断，这里兼容了白区阈值与对比度阈值两种触发条件。
     */
    [[maybe_unused]] bool find_tc264_right_seed_x(
        image_t *img,
        int row_y,
        int center_x,
        int min_scan_x,
        int max_scan_x,
        const tc264_seed_reference_t &reference,
        int *seed_x_out)
    {
        if ((nullptr == img) || (nullptr == img->data) || (nullptr == seed_x_out))
        {
            return false;
        }

        const int compare_offset = TC264_SEED_CONTRAST_OFFSET;
        const int right_limit = std::min(
            max_scan_x - compare_offset,
            img->width - 1 - TC264_SEED_STOP_MARGIN - compare_offset);
        const int start_x = clip(center_x, min_scan_x, right_limit);

        for (int x = start_x; x <= right_limit; ++x)
        {
            const int temp1 = AT_CLIP(img, x, row_y);
            const int temp2 = AT_CLIP(img, x + compare_offset, row_y);

            if (temp2 > reference.white_max_point)
            {
                continue;
            }

            if (temp2 < reference.white_min_point)
            {
                *seed_x_out = clip(x + compare_offset, min_scan_x, max_scan_x);
                return true;
            }

            const int contrast = compute_tc264_style_contrast_score(temp1, temp2);
            if (contrast > CBH_THRESHOLD)
            {
                *seed_x_out = clip(x + compare_offset, min_scan_x, max_scan_x);
                return true;
            }
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 先估计最长白柱的中心列，再根据目标偏置对种子中心做轻微修正。
     * 2. 返回结果包含是否找到白柱及其顶部位置，供后续左右边线起点搜索使用。
     */
    tc264_seed_hint_t compute_tc264_seed_hint(
        image_t *img,
        int scan_base_y,
        int min_scan_x,
        int max_scan_x,
        int min_scan_y,
        int target_center_x,
        bool target_bias_valid)
    {
        tc264_seed_hint_t hint{};
        if ((nullptr == img) || (nullptr == img->data))
        {
            return hint;
        }

        hint.longest_white_x = find_tc264_longest_white_column_x(
            img,
            scan_base_y,
            min_scan_x,
            max_scan_x,
            min_scan_y,
            &hint.longest_white_top_y);
        hint.longest_white_valid = true;

        int center_x = hint.longest_white_x;
        if (target_bias_valid)
        {
            center_x = clip((center_x * 7 + target_center_x * 3) / 10, min_scan_x, max_scan_x);
        }
        hint.seed_center_x = center_x;
        return hint;
    }

    void update_out_of_bounds_guard_from_longest_white(bool valid, int scan_y, int top_y)
    {
        const int current_height =
            (valid && scan_y >= 0 && top_y >= 0 && scan_y >= top_y) ? (scan_y - top_y) : 0;
        image_tc264_longest_white_height = current_height;

        if (image_out_of_bounds_locked)
        {
            return;
        }

        if (current_height <= 0)
        {
            if (image_out_of_bounds_zero_height_frames < kOutOfBoundsZeroHeightFramesToLock)
            {
                ++image_out_of_bounds_zero_height_frames;
            }
            if (image_out_of_bounds_zero_height_frames >= kOutOfBoundsZeroHeightFramesToLock)
            {
                image_out_of_bounds_locked = 1;
            }
        }
        else
        {
            image_out_of_bounds_zero_height_frames = 0;
        }
    }

    constexpr int LEFT_EDGE_FALLBACK_SEARCH_HEIGHT = 72;
    constexpr int LEFT_EDGE_FALLBACK_SEARCH_HALF_WIDTH = 96;
    constexpr int RIGHT_EDGE_FALLBACK_SEARCH_HEIGHT = 72;
    constexpr int RIGHT_EDGE_FALLBACK_SEARCH_HALF_WIDTH = 96;
    constexpr int LEFT_TEMPORAL_RECOVER_SEARCH_X = 18;
    constexpr int LEFT_TEMPORAL_RECOVER_SEARCH_Y = 28;
    constexpr int LEFT_TEMPORAL_HOLD_FRAMES = 2;
    constexpr int LEFT_TEMPORAL_MIN_RECOVER_POINTS = 12;
    constexpr int RIGHT_TEMPORAL_RECOVER_SEARCH_X = 18;
    constexpr int RIGHT_TEMPORAL_RECOVER_SEARCH_Y = 28;
    constexpr int RIGHT_TEMPORAL_HOLD_FRAMES = 2;
    constexpr int RIGHT_TEMPORAL_MIN_RECOVER_POINTS = 12;
    constexpr int RIGHT_EDGE_SCENE_MARGIN = 24;
    constexpr int RIGHT_EDGE_MAX_WIDTH_FROM_LEFT = 150;
    constexpr int RIGHT_EDGE_VALID_WIDTH_MIN = 44;
    constexpr int RIGHT_EDGE_VALID_WIDTH_MAX = 156;
    constexpr int RIGHT_EDGE_VALID_WIDTH_MIN_MATCHES = 4;
    constexpr int RIGHT_EDGE_VALID_WIDTH_Y_TOLERANCE = 3;
    constexpr int RIGHT_EDGE_BORDER_MAX_HITS = 2;
    constexpr int EDGE_TRACE_VALIDATION_MAX_INDEX = 48;
    constexpr int EDGE_TRACE_VALIDATION_STEP = 4;
    constexpr int EDGE_TRACE_OUTSIDE_NEAR_OFFSET = 2;
    constexpr int EDGE_TRACE_OUTSIDE_FAR_OFFSET = 4;
    constexpr int EDGE_TRACE_INSIDE_OFFSET = 2;
    constexpr int EDGE_TRACE_VALIDATION_MIN_HITS = 4;

    struct temporal_left_line_state_t
    {
        bool valid = false;
        int miss_frames = 0;
        int pts_num = 0;
        int start_x = 0;
        int start_y = 0;
        int pts[MT9V03X_HH][2] = {{0}};
    };

    struct temporal_right_line_state_t
    {
        bool valid = false;
        int miss_frames = 0;
        int pts_num = 0;
        int start_x = 0;
        int start_y = 0;
        int pts[MT9V03X_HH][2] = {{0}};
    };

    /**
     * 实现说明：
     * 1. 返回左边线的时序缓存单例。
     * 2. 该缓存用于短时丢线时的恢复与保持，不随函数退出而释放。
     */
    temporal_left_line_state_t &temporal_left_line_state()
    {
        static temporal_left_line_state_t state{};
        return state;
    }

    /**
     * 实现说明：
     * 1. 返回右边线的时序缓存单例。
     * 2. 设计与左边线完全对称，便于独立记录各自丢线历史。
     */
    temporal_right_line_state_t &temporal_right_line_state()
    {
        static temporal_right_line_state_t state{};
        return state;
    }

    /**
     * 实现说明：
     * 1. 在指定像素附近重新计算一块局部平均阈值。
     * 2. 阈值减去偏置后再做下限保护，防止暗场噪声被误当作边线。
     */
    int compute_scan_local_threshold(image_t *img, int block, int clip_val, int x, int y)
    {
        const int half = block / 2;
        int local_thres = 0;
        for (int dy = -half; dy <= half; ++dy)
        {
            for (int dx = -half; dx <= half; ++dx)
            {
                local_thres += AT_CLIP(img, x + dx, y + dy);
            }
        }
        local_thres /= (block * block);
        local_thres -= clip_val;
        if (local_thres < 45)
        {
            local_thres = 45;
        }
        return local_thres;
    }

    struct scan_threshold_row_cache_t
    {
        const image_t *img = nullptr;
        int y = -1;
        int block = 0;
        int clip_val = 0;
        int min_valid_x = 0;
        int max_valid_x = -1;
        bool valid = false;
        int threshold[MT9V03X_W] = {};
    };

    /**
     * 实现说明：
     * 1. 预计算某一行所有 X 位置的局部阈值，并缓存到行级数组。
     * 2. 若输入条件未变化则直接复用，减少起点横向搜索时的重复求和开销。
     */
    void prepare_scan_threshold_row_cache(
        image_t *img,
        int block,
        int clip_val,
        int y,
        scan_threshold_row_cache_t *cache)
    {
        if ((nullptr == img) || (nullptr == cache) || (block <= 0))
        {
            return;
        }

        const int half = block / 2;
        const int min_valid_x = half;
        const int max_valid_x = img->width - half - 1;
        if (min_valid_x > max_valid_x)
        {
            return;
        }

        if (cache->valid &&
            (cache->img == img) &&
            (cache->y == y) &&
            (cache->block == block) &&
            (cache->clip_val == clip_val) &&
            (cache->min_valid_x == min_valid_x) &&
            (cache->max_valid_x == max_valid_x))
        {
            return;
        }

        const int block_area = block * block;
        int window_sum = 0;
        for (int yy = y - half; yy <= y + half; ++yy)
        {
            for (int xx = min_valid_x - half; xx <= min_valid_x + half; ++xx)
            {
                window_sum += AT(img, xx, yy);
            }
        }

        for (int x = min_valid_x; x <= max_valid_x; ++x)
        {
            if (x > min_valid_x)
            {
                const int remove_x = x - half - 1;
                const int add_x = x + half;
                for (int yy = y - half; yy <= y + half; ++yy)
                {
                    window_sum -= AT(img, remove_x, yy);
                    window_sum += AT(img, add_x, yy);
                }
            }

            int local_thres = window_sum / block_area;
            local_thres -= clip_val;
            if (local_thres < 45)
            {
                local_thres = 45;
            }
            cache->threshold[x] = local_thres;
        }

        const int fill_left_value = cache->threshold[min_valid_x];
        for (int x = 0; x < min_valid_x; ++x)
        {
            cache->threshold[x] = fill_left_value;
        }
        const int fill_right_value = cache->threshold[max_valid_x];
        for (int x = max_valid_x + 1; x < img->width; ++x)
        {
            cache->threshold[x] = fill_right_value;
        }

        cache->img = img;
        cache->y = y;
        cache->block = block;
        cache->clip_val = clip_val;
        cache->min_valid_x = min_valid_x;
        cache->max_valid_x = max_valid_x;
        cache->valid = true;
    }

    /**
     * 实现说明：
     * 1. 检查某点是否适合作为左边线起点，要求其左侧连续若干像素位于暗区。
     * 2. 若提供了行缓存，则优先复用缓存阈值以降低计算量。
     */
    bool is_left_start_candidate(
        image_t *img,
        int block,
        int clip_val,
        int x,
        int y,
        int min_scan_x,
        const scan_threshold_row_cache_t *row_cache = nullptr)
    {
        for (int i = 1; i <= 4; ++i)
        {
            const int check_x = x - i;
            if (check_x < min_scan_x)
            {
                return false;
            }
            const int local_thres =
                (nullptr != row_cache) &&
                        row_cache->valid &&
                        (row_cache->img == img) &&
                        (row_cache->y == y) &&
                        (row_cache->block == block) &&
                        (row_cache->clip_val == clip_val)
                    ? row_cache->threshold[check_x]
                    : compute_scan_local_threshold(img, block, clip_val, check_x, y);
            if (AT_CLIP(img, check_x, y) >= local_thres)
            {
                return false;
            }
        }
        return true;
    }

    /**
     * 实现说明：
     * 1. 检查某点是否满足右边线起点条件，约束与左线版本镜像对称。
     * 2. 用于底边扫线和历史恢复阶段快速排除明显不可靠的起点。
     */
    bool is_right_start_candidate(
        image_t *img,
        int block,
        int clip_val,
        int x,
        int y,
        int max_scan_x,
        const scan_threshold_row_cache_t *row_cache = nullptr)
    {
        for (int i = 1; i <= 4; ++i)
        {
            const int check_x = x + i;
            if (check_x > max_scan_x)
            {
                return false;
            }
            const int local_thres =
                (nullptr != row_cache) &&
                        row_cache->valid &&
                        (row_cache->img == img) &&
                        (row_cache->y == y) &&
                        (row_cache->block == block) &&
                        (row_cache->clip_val == clip_val)
                    ? row_cache->threshold[check_x]
                    : compute_scan_local_threshold(img, block, clip_val, check_x, y);
            if (AT_CLIP(img, check_x, y) >= local_thres)
            {
                return false;
            }
        }
        return true;
    }

    /**
     * 实现说明：
     * 1. 对已追踪出的边线做抽样验证，检查外侧应暗、内侧应亮这一几何特征。
     * 2. 只有命中率足够高时才接受该条边线，避免噪声轨迹混入正式处理。
     */
    bool validate_traced_edge_side(
        image_t *img,
        int block,
        int clip_val,
        const int pts[][2],
        int pts_num,
        bool is_left_edge)
    {
        if ((nullptr == img) || (nullptr == img->data) || (nullptr == pts) || (pts_num < 5))
        {
            return false;
        }

        const int outside_sign = is_left_edge ? -1 : 1;
        const int inside_sign = -outside_sign;
        const int max_index = MIN(pts_num - 1, EDGE_TRACE_VALIDATION_MAX_INDEX);
        int sample_count = 0;
        int hit_count = 0;

        for (int i = 0; i <= max_index; i += EDGE_TRACE_VALIDATION_STEP)
        {
            const int x = pts[i][0];
            const int y = pts[i][1];
            const int local_thres = compute_scan_local_threshold(img, block, clip_val, x, y);
            const int outside_near = AT_CLIP(img, x + outside_sign * EDGE_TRACE_OUTSIDE_NEAR_OFFSET, y);
            const int outside_far = AT_CLIP(img, x + outside_sign * EDGE_TRACE_OUTSIDE_FAR_OFFSET, y);
            const int inside_value = AT_CLIP(img, x + inside_sign * EDGE_TRACE_INSIDE_OFFSET, y);

            const bool outside_dark =
                (outside_near < local_thres) &&
                (outside_far < local_thres);
            const bool inside_bright = inside_value >= local_thres;

            sample_count += 1;
            if (outside_dark && inside_bright)
            {
                hit_count += 1;
            }
        }

        if (sample_count <= 0)
        {
            return false;
        }

        return (hit_count >= EDGE_TRACE_VALIDATION_MIN_HITS) &&
               (hit_count * 3 >= sample_count * 2);
    }

    /**
     * 实现说明：
     * 1. 在一组边线点中寻找最接近目标 Y 的点，并返回对应 X 坐标。
     * 2. 用于左右边线宽度校验时按同高度配对比较。
     */
    bool find_line_x_near_y(
        const int pts[][2],
        int pts_num,
        int target_y,
        int tolerance,
        int *x_out)
    {
        if ((nullptr == pts) || (nullptr == x_out) || (pts_num <= 0) || (tolerance < 0))
        {
            return false;
        }

        int best_diff = tolerance + 1;
        int best_x = 0;
        bool found = false;
        for (int i = 0; i < pts_num; ++i)
        {
            const int diff = abs(pts[i][1] - target_y);
            if (diff > tolerance)
            {
                continue;
            }
            if (!found || (diff < best_diff))
            {
                best_diff = diff;
                best_x = pts[i][0];
                found = true;
            }
        }

        if (!found)
        {
            return false;
        }

        *x_out = best_x;
        return true;
    }

    /**
     * 实现说明：
     * 1. 根据图像边界和左边线参考位置，给右侧起扫范围设置上限。
     * 2. 根据上下文推断，该函数用于约束右线搜索不要跑到画面边缘或离左线过远。
     */
    [[maybe_unused]] int compute_right_scan_max_x(
        const image_t *img,
        int max_scan_x,
        bool left_line_valid,
        int left_reference_x)
    {
        int limit_x = max_scan_x;
        if (nullptr != img)
        {
            limit_x = std::min(limit_x, img->width - 1 - RIGHT_EDGE_SCENE_MARGIN);
        }
        if (left_line_valid && left_reference_x > 0)
        {
            limit_x = std::min(limit_x, left_reference_x + RIGHT_EDGE_MAX_WIDTH_FROM_LEFT);
        }
        return limit_x;
    }

    /**
     * 实现说明：
     * 1. 对追踪得到的右边线做几何复核，重点排除贴边假线和赛道宽度异常。
     * 2. 若同时给出左边线，会抽样比较两线间距是否落在合理赛道宽度内。
     */
    bool validate_right_edge_geometry(
        image_t *img,
        const int right_pts[][2],
        int right_pts_num,
        const int left_pts[][2],
        int left_pts_num)
    {
        if ((nullptr == img) || (nullptr == img->data) || (nullptr == right_pts) || (right_pts_num < 5))
        {
            return false;
        }

        const int max_index = MIN(right_pts_num - 1, EDGE_TRACE_VALIDATION_MAX_INDEX);
        int border_hits = 0;
        int width_samples = 0;
        int width_matches = 0;

        for (int i = 0; i <= max_index; i += EDGE_TRACE_VALIDATION_STEP)
        {
            const int x = right_pts[i][0];
            const int y = right_pts[i][1];
            if (x >= img->width - 1 - RIGHT_EDGE_SCENE_MARGIN)
            {
                border_hits += 1;
            }

            if ((nullptr != left_pts) && (left_pts_num > 0))
            {
                int left_x = 0;
                if (find_line_x_near_y(left_pts, left_pts_num, y, RIGHT_EDGE_VALID_WIDTH_Y_TOLERANCE, &left_x))
                {
                    const int width = x - left_x;
                    width_samples += 1;
                    if ((width >= RIGHT_EDGE_VALID_WIDTH_MIN) && (width <= RIGHT_EDGE_VALID_WIDTH_MAX))
                    {
                        width_matches += 1;
                    }
                }
            }
        }

        if (border_hits > RIGHT_EDGE_BORDER_MAX_HITS)
        {
            return false;
        }

        if ((nullptr != left_pts) && (left_pts_num >= 5))
        {
            if (width_samples < RIGHT_EDGE_VALID_WIDTH_MIN_MATCHES)
            {
                return false;
            }
            if ((width_matches < RIGHT_EDGE_VALID_WIDTH_MIN_MATCHES) ||
                (width_matches * 3 < width_samples * 2))
            {
                return false;
            }
        }

        return true;
    }

    /**
     * 实现说明：
     * 1. 用最新左边线结果刷新时序缓存；丢线时则累计 miss 计数。
     * 2. 超过保持窗口后自动判无效，避免长期复用过期轨迹。
     */
    [[maybe_unused]] void update_temporal_left_line_state(const int pts[][2], int pts_num)
    {
        temporal_left_line_state_t &state = temporal_left_line_state();
        if (pts_num <= 0)
        {
            state.miss_frames += 1;
            if (state.miss_frames > LEFT_TEMPORAL_HOLD_FRAMES + 1)
            {
                state.valid = false;
                state.pts_num = 0;
            }
            return;
        }

        state.valid = true;
        state.miss_frames = 0;
        state.pts_num = MIN(pts_num, MT9V03X_HH);
        state.start_x = pts[0][0];
        state.start_y = pts[0][1];
        memcpy(state.pts, pts, static_cast<size_t>(state.pts_num) * sizeof(state.pts[0]));
    }

    /**
     * 实现说明：
     * 1. 右边线版本的时序缓存更新函数。
     * 2. 行为与左边线一致，只是操作对象改为右侧轨迹缓存。
     */
    [[maybe_unused]] void update_temporal_right_line_state(const int pts[][2], int pts_num)
    {
        temporal_right_line_state_t &state = temporal_right_line_state();
        if (pts_num <= 0)
        {
            state.miss_frames += 1;
            if (state.miss_frames > RIGHT_TEMPORAL_HOLD_FRAMES + 1)
            {
                state.valid = false;
                state.pts_num = 0;
            }
            return;
        }

        state.valid = true;
        state.miss_frames = 0;
        state.pts_num = MIN(pts_num, MT9V03X_HH);
        state.start_x = pts[0][0];
        state.start_y = pts[0][1];
        memcpy(state.pts, pts, static_cast<size_t>(state.pts_num) * sizeof(state.pts[0]));
    }

    /**
     * 实现说明：
     * 1. 从给定左线种子点出发执行正式追踪。
     * 2. 只有当点数和边侧验证都通过时，才把结果写回输出缓存。
     */
    bool trace_left_line_from_seed(image_t *img, int block, int clip_val, int seed_x, int seed_y, int pts[][2], int *pts_num)
    {
        if ((nullptr == img) || (nullptr == pts_num))
        {
            return false;
        }

        int temp_num = sizeof(ipts0) / sizeof(ipts0[0]);
        findline_lefthand_adaptive(img, block, clip_val, seed_x, seed_y, pts, &temp_num);
        if (temp_num < 5)
        {
            return false;
        }
        if (!validate_traced_edge_side(img, block, clip_val, pts, temp_num, true))
        {
            return false;
        }

        *pts_num = temp_num;
        return true;
    }

    /**
     * 实现说明：
     * 1. 从右线种子点发起追踪，并复用边侧合法性检查。
     * 2. 该函数只保证“像一条右边线”，不额外核对与左边线的宽度关系。
     */
    bool trace_right_line_from_seed(image_t *img, int block, int clip_val, int seed_x, int seed_y, int pts[][2], int *pts_num)
    {
        if ((nullptr == img) || (nullptr == pts_num))
        {
            return false;
        }

        int temp_num = sizeof(ipts1) / sizeof(ipts1[0]);
        findline_righthand_adaptive(img, block, clip_val, seed_x, seed_y, pts, &temp_num);
        if (temp_num < 5)
        {
            return false;
        }
        if (!validate_traced_edge_side(img, block, clip_val, pts, temp_num, false))
        {
            return false;
        }

        *pts_num = temp_num;
        return true;
    }

    /**
     * 实现说明：
     * 1. 先按普通右线流程完成追踪，再结合左边线做宽度与边界语义校验。
     * 2. 用于正式右线输出路径，降低右侧贴边误检进入控制链路的概率。
     */
    bool trace_right_line_from_seed_with_context(
        image_t *img,
        int block,
        int clip_val,
        int seed_x,
        int seed_y,
        const int left_pts[][2],
        int left_pts_num,
        int pts[][2],
        int *pts_num)
    {
        if (!trace_right_line_from_seed(img, block, clip_val, seed_x, seed_y, pts, pts_num))
        {
            return false;
        }
        if (!validate_right_edge_geometry(img, pts, *pts_num, left_pts, left_pts_num))
        {
            return false;
        }
        return true;
    }

    /**
     * 实现说明：
     * 1. 在上一帧左边线起点附近小范围搜索，尝试把短时丢失的左线重新接上。
     * 2. 找到候选点后仍会走完整追踪与校验流程，避免直接把历史误差带回当前帧。
     */
    [[maybe_unused]] bool try_recover_left_line_from_history(
        image_t *img,
        int block,
        int clip_val,
        int min_scan_x,
        int max_scan_x,
        int min_scan_y,
        int max_scan_y,
        int pts[][2],
        int *pts_num,
        int *used_x,
        int *used_y)
    {
        temporal_left_line_state_t &state = temporal_left_line_state();
        if (!state.valid || state.pts_num < LEFT_TEMPORAL_MIN_RECOVER_POINTS)
        {
            return false;
        }

        const int base_x = clip(state.start_x, min_scan_x, max_scan_x);
        const int base_y = clip(state.start_y, min_scan_y, max_scan_y);
        const int y_min = std::max(min_scan_y, base_y - LEFT_TEMPORAL_RECOVER_SEARCH_Y);
        scan_threshold_row_cache_t row_cache{};
        for (int scan_y = base_y; scan_y >= y_min; scan_y -= 2)
        {
            prepare_scan_threshold_row_cache(img, block, clip_val, scan_y, &row_cache);
            for (int dx = 0; dx <= LEFT_TEMPORAL_RECOVER_SEARCH_X; dx += 2)
            {
                const int candidate_xs[2] = {
                    clip(base_x - dx, min_scan_x, max_scan_x),
                    clip(base_x + dx, min_scan_x, max_scan_x)};

                for (int idx = 0; idx < 2; ++idx)
                {
                    const int scan_x = candidate_xs[idx];
                    if (!is_left_start_candidate(img, block, clip_val, scan_x, scan_y, min_scan_x, &row_cache))
                    {
                        continue;
                    }
                    if (!trace_left_line_from_seed(img, block, clip_val, scan_x, scan_y, pts, pts_num))
                    {
                        continue;
                    }
                    if (nullptr != used_x)
                    {
                        *used_x = scan_x;
                    }
                    if (nullptr != used_y)
                    {
                        *used_y = scan_y;
                    }
                    return true;
                }
            }
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 当左线短暂丢失且还处于允许保持窗口内时，直接复用上一帧轨迹。
     * 2. 复用一次后会增加 miss 计数，避免历史结果被无限期沿用。
     */
    [[maybe_unused]] bool hold_left_line_from_history(int pts[][2], int *pts_num)
    {
        temporal_left_line_state_t &state = temporal_left_line_state();
        if (!state.valid || state.pts_num < LEFT_TEMPORAL_MIN_RECOVER_POINTS || state.miss_frames >= LEFT_TEMPORAL_HOLD_FRAMES)
        {
            return false;
        }

        memcpy(pts, state.pts, static_cast<size_t>(state.pts_num) * sizeof(state.pts[0]));
        *pts_num = state.pts_num;
        state.miss_frames += 1;
        return true;
    }

    /**
     * 实现说明：
     * 1. 在右边线历史起点附近做局部搜索恢复，并附带左线上下文校验。
     * 2. 根据上下文推断，这里额外引入 `preferred_scan_y` 与右侧上限，是为了抑制弯道右侧误检。
     */
    [[maybe_unused]] bool try_recover_right_line_from_history(
        image_t *img,
        int block,
        int clip_val,
        int min_scan_x,
        int max_scan_x,
        int min_scan_y,
        int max_scan_y,
        int preferred_scan_y,
        int right_scan_limit_x,
        const int left_pts[][2],
        int left_pts_num,
        int pts[][2],
        int *pts_num,
        int *used_x,
        int *used_y)
    {
        temporal_right_line_state_t &state = temporal_right_line_state();
        if (!state.valid || state.pts_num < RIGHT_TEMPORAL_MIN_RECOVER_POINTS)
        {
            return false;
        }

        const int base_x = clip(state.start_x, min_scan_x, std::min(max_scan_x, right_scan_limit_x));
        const int base_y = clip(std::max(state.start_y, preferred_scan_y), min_scan_y, max_scan_y);
        const int y_min = std::max(min_scan_y, base_y - RIGHT_TEMPORAL_RECOVER_SEARCH_Y);
        scan_threshold_row_cache_t row_cache{};
        for (int scan_y = base_y; scan_y >= y_min; scan_y -= 2)
        {
            prepare_scan_threshold_row_cache(img, block, clip_val, scan_y, &row_cache);
            for (int dx = 0; dx <= RIGHT_TEMPORAL_RECOVER_SEARCH_X; dx += 2)
            {
                const int candidate_xs[2] = {
                    clip(base_x - dx, min_scan_x, std::min(max_scan_x, right_scan_limit_x)),
                    clip(base_x + dx, min_scan_x, std::min(max_scan_x, right_scan_limit_x))};

                for (int idx = 0; idx < 2; ++idx)
                {
                    const int scan_x = candidate_xs[idx];
                    if (scan_x > right_scan_limit_x)
                    {
                        continue;
                    }
                    if (!is_right_start_candidate(img, block, clip_val, scan_x, scan_y, right_scan_limit_x, &row_cache))
                    {
                        continue;
                    }
                    if (!trace_right_line_from_seed_with_context(
                            img,
                            block,
                            clip_val,
                            scan_x,
                            scan_y,
                            left_pts,
                            left_pts_num,
                            pts,
                            pts_num))
                    {
                        continue;
                    }
                    if (nullptr != used_x)
                    {
                        *used_x = scan_x;
                    }
                    if (nullptr != used_y)
                    {
                        *used_y = scan_y;
                    }
                    return true;
                }
            }
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 在允许的短时窗口内直接复用上一帧右边线。
     * 2. 作用与左线保持函数对称，用于缓解瞬时遮挡导致的抖动。
     */
    [[maybe_unused]] bool hold_right_line_from_history(int pts[][2], int *pts_num)
    {
        temporal_right_line_state_t &state = temporal_right_line_state();
        if (!state.valid || state.pts_num < RIGHT_TEMPORAL_MIN_RECOVER_POINTS || state.miss_frames >= RIGHT_TEMPORAL_HOLD_FRAMES)
        {
            return false;
        }

        memcpy(pts, state.pts, static_cast<size_t>(state.pts_num) * sizeof(state.pts[0]));
        *pts_num = state.pts_num;
        state.miss_frames += 1;
        return true;
    }

    /**
     * 实现说明：
     * 1. 把左边线起点模式编号翻译成短文本。
     * 2. 仅供日志打印使用，便于快速区分底边搜线、边缘搜线、历史恢复和保持等来源。
     */
    const char *left_line_mode_name(int scan_mode)
    {
        switch (scan_mode)
        {
        case 1:
            return "bottom";
        case 2:
            return "edge";
        case 3:
            return "history";
        case 4:
            return "hold";
        default:
            return "lost";
        }
    }
}

/**
 * 实现说明：
 * 1. 在左边线调试开关开启时，按模式切换或关键数据跳变打印诊断日志。
 * 2. 通过节流逻辑避免每帧刷屏，同时保留丢线和起点突变的关键现场。
 */
void debug_left_line_flicker(int scan_mode, int start_x, int start_y, int pts_num, int miss_frames)
{
    if (!kEnableLeftLineDebugLog)
    {
        return;
    }
    static int last_mode = -1;
    static int last_pts = -1;
    static int last_start_x = -999;
    static int last_start_y = -999;
    static int seq = 0;

    seq++;
    const bool print_now =
        (scan_mode != last_mode) ||
        ((scan_mode == 0) && (pts_num != last_pts)) ||
        (abs(start_x - last_start_x) >= 8) ||
        (abs(start_y - last_start_y) >= 6) ||
        ((seq % 15) == 0);
    if (!print_now)
    {
        return;
    }

    POLL_PRINTF(
        "[L-Line Debug] Mode:%d(%s) | Start:(%3d,%3d) | Pts:%3d | Miss:%d\n",
        scan_mode,
        left_line_mode_name(scan_mode),
        start_x,
        start_y,
        pts_num,
        miss_frames);

    last_mode = scan_mode;
    last_pts = pts_num;
    last_start_x = start_x;
    last_start_y = start_y;
}

// 每帧图像主入口。
// 固定顺序：
// 1. 取灰度图并轮询异步目标检测
// 2. 更新斑马线状态与起扫行
// 3. 搜左右边线
// 4. 转鸟瞰图，做角点 / 元素分析
// 5. 生成中线并计算控制误差
// 6. 刷屏 / 发布调试数据 / 按需投递目标检测任务
void image_handle(uint32_t frame_id) // 边线数组，中线数组，鸟瞰图，元素处理（圆环，十字，图片），得到误差，上位机传图
{
    static bool zebra_ready = false;
    if (!kDisableZebraTriggerForTargetTest && !zebra_ready)
    {
        zebra_init();
        zebra_ready = true;
    }

    perf_stage_accumulator perf_acc{};
    const auto image_begin = std::chrono::steady_clock::now();
    static uint32_t target_detect_frame_index = 0;

    const uint32_t target_detect_frame_step = get_target_detect_frame_step();
    const bool run_target_detect_this_frame =
        g_enable_target_detect &&
        !target_bypass_is_active() &&
        (0U == (target_detect_frame_index++ % target_detect_frame_step));

    // 1. 提取当前帧灰度图。
    // YUYV 模式只取 Y 分量，灰度模式则直接拷贝。
    size_t raw_yuyv_size = 0U;
    uint32_t raw_yuyv_stride = 0U;
    const uint8_t *raw_yuyv_ptr = nullptr;
    const auto gray_begin = std::chrono::steady_clock::now();
    if (uvc_dev.is_yuyv_raw_stream())
    {
        raw_yuyv_ptr = uvc_dev.get_yuyv_image_ptr(&raw_yuyv_size, &raw_yuyv_stride);
        if ((nullptr != raw_yuyv_ptr) && (raw_yuyv_size > 0U))
        {
            for (uint32_t row = 0; row < MT9V03X_H; ++row)
            {
                const uint8_t *src = raw_yuyv_ptr + row * raw_yuyv_stride;
                uint8_t *dst = mt9v03x_image[row];
                for (uint32_t col = 0; col < MT9V03X_W; col += 2U)
                {
                    const uint32_t src_col = col * 2U;
                    dst[col] = src[src_col];
                    dst[col + 1U] = src[src_col + 2U];
                }
            }
            img_raw.data = &mt9v03x_image[0][0];
        }
        else
        {
            img_raw.data = nullptr;
        }
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_IMAGE_GRAY_DECODE,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gray_begin).count());
    }
    else
    {
        img_raw.data = uvc_dev.get_gray_image_ptr();
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_IMAGE_GRAY_DECODE,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gray_begin).count());

        if (img_raw.data != NULL)
        {
            const auto copy_begin = std::chrono::steady_clock::now();
            memcpy(mt9v03x_image, img_raw.data, MT9V03X_W * MT9V03X_H * sizeof(uint8));
            perf_stage_accumulator_add(
                perf_acc,
                PERF_STAGE_IMAGE_GRAY_COPY,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copy_begin).count());
            img_raw.data = &mt9v03x_image[0][0];
        }
    }
    img_raw.width = MT9V03X_W;
    img_raw.height = image_get_effective_image_height();
    img_raw.step = MT9V03X_W;

    // 2. 斑马线模块可能会上提本帧起扫行，避免近处横纹干扰边线搜索。
    if (kDisableZebraTriggerForTargetTest)
    {
        image_zebra_triggered = false;
        image_line_scan_begin_y = image_get_default_scan_begin_y();
    }
    else
    {
        zebra_process_frame();
        image_zebra_triggered = zebra_triggered_now();
        image_line_scan_begin_y = zebra_get_line_scan_begin_y();
    }

    if (kDisableCircleTriggerForTargetTest)
    {
        circle_type = CIRCLE_NONE;
    }

    // 3. 确定扫描起点，再分别向左 / 向右追踪边线。
    const auto start_point_begin = std::chrono::steady_clock::now();
    const int line_scan_begin_y = image_line_scan_begin_y;
    int start_x = img_raw.width / 2;
    int center_y = line_scan_begin_y;

    int scan_x1 = start_x;
    int scan_y1 = line_scan_begin_y;
    int scan_x2 = start_x;
    int scan_y2 = line_scan_begin_y;

    int half_block = block_size / 2;
    int min_scan_x = half_block + 2;
    int max_scan_x = img_raw.width - half_block - 2;
    int min_scan_y = half_block + 2;
    int max_scan_y = img_raw.height - half_block - 2;
    const int safe_seed_scan_y = clip(line_scan_begin_y, min_scan_y, max_scan_y);
    const bool curve_scan_widen_enabled =
        (bypass_mode == BYPASS_MODE_CURVE) &&
        ((target_state == TARGET_CURVE_BYPASS) || (target_state == TARGET_PASSING));
    bypass_curve_scan_widen_active = curve_scan_widen_enabled;

    center_y = safe_seed_scan_y;
    scan_y1 = safe_seed_scan_y;
    scan_y2 = safe_seed_scan_y;

    int target_center_x = 0;
    bool target_bias_valid = false;
    if (target_scan_lock_active &&
        target_red_w > 0 &&
        target_red_h > 0 &&
        target_state != TARGET_STRAIGHT_BYPASS &&
        target_state != TARGET_CURVE_BYPASS &&
        target_state != TARGET_PASSING &&
        target_state != TARGET_DONE)
    {
        target_center_x = clip(target_red_x + target_red_w / 2, min_scan_x, max_scan_x);
        target_bias_valid = (abs(target_center_x - start_x) <= 42);
    }

    const tc264_seed_hint_t tc264_seed_hint = compute_tc264_seed_hint(
        &img_raw,
        center_y,
        min_scan_x,
        max_scan_x,
        min_scan_y,
        target_center_x,
        target_bias_valid);

    if (tc264_seed_hint.longest_white_valid)
    {
        start_x = clip(tc264_seed_hint.seed_center_x, min_scan_x, max_scan_x);
    }

    scan_x1 = start_x;
    scan_x2 = start_x;
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_START_POINT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_point_begin).count());

    const auto left_scan_begin = std::chrono::steady_clock::now();
    ipts0_num = sizeof(ipts0) / sizeof(ipts0[0]);
    int left_found = 0;
    int left_scan_mode = 0;
    int left_start_dbg_x = 0;
    int left_start_dbg_y = 0;
    image_left_search_start_x = 0;
    image_left_search_start_y = 0;
    image_right_search_start_x = 0;
    image_right_search_start_y = 0;
    image_tc264_longest_white_x =
        tc264_seed_hint.longest_white_valid ? tc264_seed_hint.longest_white_x : -1;
    image_tc264_longest_white_top_y =
        tc264_seed_hint.longest_white_valid ? tc264_seed_hint.longest_white_top_y : -1;
    image_tc264_longest_white_scan_y =
        tc264_seed_hint.longest_white_valid ? center_y : -1;
    update_out_of_bounds_guard_from_longest_white(
        tc264_seed_hint.longest_white_valid,
        image_tc264_longest_white_scan_y,
        image_tc264_longest_white_top_y);
    for (; scan_x1 > min_scan_x; scan_x1--)
    {
        int local_thres_left_num = 0;
        int local_thres = 0;

        for (int i = 1; i <= 4; i++)
        {
            int check_x = scan_x1 - i;
            if (check_x < min_scan_x)
                break;

            local_thres = 0;
            for (int dy = -half_block; dy <= half_block; dy++)
            {
                for (int dx = -half_block; dx <= half_block; dx++)
                {
                    local_thres += AT_CLIP(&img_raw, check_x + dx, scan_y1 + dy);
                }
            }
            local_thres /= (block_size * block_size);
            local_thres -= clip_value;

            if (AT_CLIP(&img_raw, check_x, scan_y1) < local_thres)
                local_thres_left_num++;
            else
                break;
        }

        if (local_thres_left_num >= 4)
        {
            int temp_num = sizeof(ipts0) / sizeof(ipts0[0]);
            findline_lefthand_adaptive(&img_raw, block_size, clip_value, scan_x1, scan_y1, ipts0, &temp_num);

            if (temp_num >= 5)
            {
                ipts0_num = temp_num;
                left_found = 1;
                left_scan_mode = 1;
                left_start_dbg_x = scan_x1;
                left_start_dbg_y = scan_y1;
                break;
            }
        }
    }

    if (!left_found && cross_type == CROSS_NONE)
    {
        for (int scan_y_edge = scan_y1 - 2; scan_y_edge > scan_y1 - 10; scan_y_edge -= 2)
        {
            int local_thres_left_num = 0;
            int local_thres = 0;

            for (int i = 1; i <= 4; i++)
            {
                int check_x = min_scan_x + i;
                local_thres = 0;
                for (int dy = -half_block; dy <= half_block; dy++)
                {
                    for (int dx = -half_block; dx <= half_block; dx++)
                    {
                        local_thres += AT_CLIP(&img_raw, check_x + dx, scan_y_edge + dy);
                    }
                }
                local_thres /= (block_size * block_size);
                local_thres -= clip_value;

                if (AT_CLIP(&img_raw, check_x, scan_y_edge) < local_thres)
                    local_thres_left_num++;
                else
                    break;
            }

            if (local_thres_left_num >= 4)
            {
                int temp_num = sizeof(ipts0) / sizeof(ipts0[0]);
                findline_lefthand_adaptive(&img_raw, block_size, clip_value, min_scan_x, scan_y_edge, ipts0, &temp_num);

                if (temp_num >= 5)
                {
                    ipts0_num = temp_num;
                    left_found = 1;
                    left_scan_mode = 2;
                    left_start_dbg_x = min_scan_x;
                    left_start_dbg_y = scan_y_edge;
                    break;
                }
            }
        }
    }
    if (!left_found)
    {
        ipts0_num = 0;
    }
    debug_left_line_flicker(
        left_scan_mode,
        left_start_dbg_x,
        left_start_dbg_y,
        ipts0_num,
        temporal_left_line_state().miss_frames);
    image_left_search_start_x = left_start_dbg_x;
    image_left_search_start_y = left_start_dbg_y;
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_LEFT_SCAN,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - left_scan_begin).count());

    const auto right_scan_begin = std::chrono::steady_clock::now();
    ipts1_num = sizeof(ipts1) / sizeof(ipts1[0]);
    int right_found = 0;
    int right_start_dbg_x = 0;
    int right_start_dbg_y = 0;
    for (; scan_x2 < max_scan_x; scan_x2++)
    {
        int local_thres_right_num = 0;
        int local_thres = 0;

        for (int i = 1; i <= 4; i++)
        {
            int check_x = scan_x2 + i;
            if (check_x > max_scan_x)
                break;

            local_thres = 0;
            for (int dy = -half_block; dy <= half_block; dy++)
            {
                for (int dx = -half_block; dx <= half_block; dx++)
                {
                    local_thres += AT_CLIP(&img_raw, check_x + dx, scan_y2 + dy);
                }
            }
            local_thres /= (block_size * block_size);
            local_thres -= clip_value;

            if (AT_CLIP(&img_raw, check_x, scan_y2) < local_thres)
                local_thres_right_num++;
            else
                break;
        }

        if (local_thres_right_num >= 4)
        {
            int temp_num = sizeof(ipts1) / sizeof(ipts1[0]);
            findline_righthand_adaptive(&img_raw, block_size, clip_value, scan_x2, scan_y2, ipts1, &temp_num);

            if (temp_num >= 5)
            {
                ipts1_num = temp_num;
                right_found = 1;
                right_start_dbg_x = scan_x2;
                right_start_dbg_y = scan_y2;
                break;
            }
        }
    }

    // 与左线保持一致：底部扫描失败后只做近底部边缘兜底，避免 RIGHT_BEGIN 时上方搜索吸附到右圆环内环。
    if (!right_found && cross_type == CROSS_NONE)
    {
        for (int scan_y_edge = scan_y2 - 2; scan_y_edge > scan_y2 - 10; scan_y_edge -= 2)
        {
            int local_thres_right_num = 0;
            int local_thres = 0;

            for (int i = 1; i <= 4; i++)
            {
                int check_x = max_scan_x - i;
                local_thres = 0;
                for (int dy = -half_block; dy <= half_block; dy++)
                {
                    for (int dx = -half_block; dx <= half_block; dx++)
                    {
                        local_thres += AT_CLIP(&img_raw, check_x + dx, scan_y_edge + dy);
                    }
                }
                local_thres /= (block_size * block_size);
                local_thres -= clip_value;

                if (AT_CLIP(&img_raw, check_x, scan_y_edge) < local_thres)
                    local_thres_right_num++;
                else
                    break;
            }

            if (local_thres_right_num >= 4)
            {
                int temp_num = sizeof(ipts1) / sizeof(ipts1[0]);
                findline_righthand_adaptive(&img_raw, block_size, clip_value, max_scan_x, scan_y_edge, ipts1, &temp_num);

                if (temp_num >= 5)
                {
                    ipts1_num = temp_num;
                    right_found = 1;
                    right_start_dbg_x = max_scan_x;
                    right_start_dbg_y = scan_y_edge;
                    break;
                }
            }
        }
    }
    if (!right_found)
    {
        ipts1_num = 0;
    }
    image_right_search_start_x = right_start_dbg_x;
    image_right_search_start_y = right_start_dbg_y;
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_RIGHT_SCAN,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - right_scan_begin).count());

    // 4. 转到鸟瞰图坐标系，后续角点和道路几何分析都在这里进行。
    const auto rotate_begin = std::chrono::steady_clock::now();
    rot_img_process();
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_ROTATE,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rotate_begin).count());

    const auto blur_left_begin = std::chrono::steady_clock::now();
    blur_points(rpts0, rpts0_num, rpts0b, line_blur_kernel);
    rpts0b_num = rpts0_num;
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_BLUR_LEFT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - blur_left_begin).count());

    const auto blur_right_begin = std::chrono::steady_clock::now();
    blur_points(rpts1, rpts1_num, rpts1b, line_blur_kernel);
    rpts1b_num = rpts1_num;
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_BLUR_RIGHT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - blur_right_begin).count());

    rpts0s_num = sizeof(rpts0s) / sizeof(rpts0s[0]);
    float sample_pixel_dist = sample_dist * pixel_per_meter;
    const auto resample_left_begin = std::chrono::steady_clock::now();
    resample_points(rpts0b, rpts0b_num, rpts0s, &rpts0s_num, sample_pixel_dist);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_RESAMPLE_LEFT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - resample_left_begin).count());

    rpts1s_num = sizeof(rpts1s) / sizeof(rpts1s[0]);
    const auto resample_right_begin = std::chrono::steady_clock::now();
    resample_points(rpts1b, rpts1b_num, rpts1s, &rpts1s_num, sample_pixel_dist);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_RESAMPLE_RIGHT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - resample_right_begin).count());

    float rpts0a[MT9V03X_HH], rpts1a[MT9V03X_HH];
    float rpts0an[MT9V03X_HH], rpts1an[MT9V03X_HH];
    int angle_dist_points = (int)roundf(angle_dist / sample_dist);
    const auto angle_left_begin = std::chrono::steady_clock::now();
    local_angle_points(rpts0s, rpts0s_num, rpts0a, angle_dist_points);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_ANGLE_LEFT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - angle_left_begin).count());

    const auto angle_right_begin = std::chrono::steady_clock::now();
    local_angle_points(rpts1s, rpts1s_num, rpts1a, angle_dist_points);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_ANGLE_RIGHT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - angle_right_begin).count());

    const auto nms_left_begin = std::chrono::steady_clock::now();
    nms_angle(rpts0a, rpts0s_num, rpts0an, nms_kernel);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_NMS_LEFT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - nms_left_begin).count());

    const auto nms_right_begin = std::chrono::steady_clock::now();
    nms_angle(rpts1a, rpts1s_num, rpts1an, nms_kernel);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_NMS_RIGHT,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - nms_right_begin).count());

    const auto corners_begin = std::chrono::steady_clock::now();
    find_corners_strict(rpts0a, rpts0an, rpts1a, rpts1an);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_FIND_CORNERS,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - corners_begin).count());

    if (!target_is_blind_passing)
    {
        const auto check_road_begin = std::chrono::steady_clock::now();
        check_road();
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_IMAGE_CHECK_ROAD,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - check_road_begin).count());

        const auto check_circle_begin = std::chrono::steady_clock::now();
        if (!kDisableCircleTriggerForTargetTest)
        {
            check_circle();
        }
        else
        {
            circle_type = CIRCLE_NONE;
        }
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_IMAGE_CHECK_CIRCLE,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - check_circle_begin).count());

        const auto check_cross_begin = std::chrono::steady_clock::now();
        check_cross();
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_IMAGE_CHECK_CROSS,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - check_cross_begin).count());
    }

    const auto run_circle_begin = std::chrono::steady_clock::now();
    if (!kDisableCircleTriggerForTargetTest)
    {
        run_circle();
    }
    else
    {
        circle_type = CIRCLE_NONE;
    }
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_RUN_CIRCLE,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - run_circle_begin).count());

    const auto run_cross_begin = std::chrono::steady_clock::now();
    run_cross();
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_RUN_CROSS,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - run_cross_begin).count());
    debug_right_corner_status(frame_id);
    debug_right_cross_farline_flicker(frame_id);

    update_bypass_geometry_state();
    check_target_logic();

    const auto center_line_begin = std::chrono::steady_clock::now();
    generate_center_line();
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_GENERATE_CENTER_LINE,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - center_line_begin).count());

    const auto control_error_begin = std::chrono::steady_clock::now();
    calculate_control_error();
    current_steer_error = pure_angle;
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_CALC_CONTROL_ERROR,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - control_error_begin).count());

    if (run_target_detect_this_frame && !target_bypass_is_active())
    {
        if ((nullptr == raw_yuyv_ptr) || (0U == raw_yuyv_size))
        {
            const auto bgr_begin = std::chrono::steady_clock::now();
            raw_yuyv_ptr = uvc_dev.get_yuyv_image_ptr(&raw_yuyv_size, &raw_yuyv_stride);
            perf_stage_accumulator_add(
                perf_acc,
                PERF_STAGE_IMAGE_BGR_DECODE,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bgr_begin).count());
        }

        if ((nullptr != raw_yuyv_ptr) && (raw_yuyv_size > 0U))
        {
            TargetDetectorLaneSnapshot lane_snapshot;
            const auto capture_lane_begin = std::chrono::steady_clock::now();
            target_capture_lane_snapshot(&lane_snapshot);
            perf_stage_accumulator_add(
                perf_acc,
                PERF_STAGE_IMAGE_TARGET_CAPTURE_LANE_SNAPSHOT,
                image_perf_stage_elapsed_ms(capture_lane_begin));

            target_submit_async_detection(
                frame_id,
                raw_yuyv_ptr,
                raw_yuyv_size,
                raw_yuyv_stride,
                uvc_dev.get_frame_width(),
                uvc_dev.get_frame_height(),
                &lane_snapshot,
                &perf_acc);
        }
    }

    static int display_cnt = 0;
    if (DISPLAY_MODE == 0 && display_cnt++ % 5 == 0)
    {
        const auto display_begin = std::chrono::steady_clock::now();
        LCD_Display_All(rpts0an, rpts1an);
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_IMAGE_LCD_DISPLAY,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - display_begin).count());
    }

    const double image_total_ms = image_perf_stage_elapsed_ms(image_begin);
    const double image_stage_glue_ms =
        std::max(0.0, image_total_ms - image_perf_known_stage_total_ms(perf_acc));
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_STAGE_GLUE,
        image_stage_glue_ms);
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_IMAGE_TOTAL,
        image_total_ms);
    perf_profile_commit(perf_acc);
}
