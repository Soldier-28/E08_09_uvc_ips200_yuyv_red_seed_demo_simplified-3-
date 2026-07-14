/*
 * 目标检测调度模块。
 *
 * 分工边界：
 * - openCV_find_red.cpp 负责单帧红色目标检测
 * - 本文件负责异步线程、结果发布、样本采集、AI 分类与调试导出
 *
 * 重点阅读入口：
 * 1. target_capture_lane_snapshot()
 * 2. target_submit_async_detection()
 * 3. target_async_worker_loop()
 * 4. target_poll_async_detection()
 */

#include "target.hpp"
#include "image.hpp"
#include "MobileNet.hpp"
#include "openCV_find_red.hpp"
#include "perf_profile.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern int64_t g_target_bypass_start_encoder;
extern bool g_target_bypass_start_encoder_valid;
extern int g_target_done_hold_frames;
extern int g_target_fast_steer_boost_ticks;
extern int g_target_active_direction;
extern int g_target_fast_steer_boost_viewer_hold_frames;
extern float g_target_fast_steer_boost_viewer_value;
extern int g_target_lost_frames;

int32_t bypass_exit_encoder_threshold = 4000;

namespace
{
    constexpr bool kTargetDetectOnlyDebug = false;

    // 自动保存和异步检测相关的全局配置。
    constexpr char kTargetAutoSaveDir[] = "/home/root/target_images";
    constexpr char kTargetAutoSaveRawDir[] = "/home/root/target_images/raw";
    constexpr char kTargetCaptureLabelDefault[] = "unassigned";
    constexpr uint32_t kTargetAiLogEveryNFrames = 10U;

    // Target AI 分类锁定参数。
    constexpr int kTargetAiLockConfirmFramesRequired = 3; // AI 分类触发锁定前，要求连续满足高置信条件的帧数。
                                                          // 当前语义是：必须连续 3 帧都得到有效分类结果，
                                                          // 且类别 `class_id` 保持一致，才正式锁定该 id。
                                                          // 锁定后继续做红色目标检测，但不再执行 TinyClassifier 模型推理。
                                                          // 若希望更快锁定可减小该值；若希望更稳可继续增大。
    constexpr bool kTargetAiLockEnabled = true;
    constexpr size_t kTargetAsyncMaxFrameBytes =
        static_cast<size_t>(MT9V03X_W) * static_cast<size_t>(MT9V03X_H) * 2U;
    constexpr int kTargetAsyncBufferCount = 2;
    constexpr int kTargetAsyncResultBufferCount = 2;
    constexpr int kTargetAsyncPinnedCpuMinCount = 2;
#if DISPLAY_MODE == 0
    constexpr bool kTargetPublishMaskToGlobal = true;
#else
    constexpr bool kTargetPublishMaskToGlobal = false;
#endif
    // Publish the sampled RGB ROI to the viewer path. The ROI is small, so this
    // extra memcpy is cheap and avoids sending an all-zero RGB buffer.
    constexpr bool kTargetPublishRgbCropToGlobal = true;
    // 绕行决策参数：标签名 → 绕行方向映射表。
    // 多个子类别可以映射到同一绕行策略。
    struct LabelBypassMapping
    {
        const char *label;
        target_bypass_turn_dir_e turn_dir;
    };
    constexpr LabelBypassMapping kLabelBypassMap[] = {
        {"ambulance",     BYPASS_TURN_NONE},   // vehicle → 直行
        {"armoured",      BYPASS_TURN_NONE},   // vehicle → 直行
        {"explosive",     BYPASS_TURN_LEFT},   // weapons → 左绕
        {"firearms",      BYPASS_TURN_LEFT},   // weapons → 左绕
        {"first_aid_kit", BYPASS_TURN_RIGHT},  // supplies → 右绕
        {"telescope",     BYPASS_TURN_RIGHT},  // supplies → 右绕
    };
    constexpr int kTargetDetectStableFramesRequired = 2;
    constexpr int kTargetLostFramesTolerance = 3;
    constexpr bool kTargetEnableFastSteerBoost = false;
    constexpr int kTargetFastSteerBoostWindowTicks = 20;
    constexpr int kTargetFastSteerBoostViewerHoldFrames = 72;
    constexpr int kTargetDoneHoldFrames = 2;
    std::string g_target_debug_dump_prefix;
    bool g_target_debug_dump_pending = false;
    std::atomic<bool> g_target_sample_capture_enabled{false};
    std::atomic<bool> g_target_sample_capture_paused{false};
    std::atomic<uint32_t> g_target_sample_capture_every_n{1U};
    std::atomic<uint32_t> g_target_sample_capture_interval_ms{0U};
    std::atomic<uint32_t> g_target_sample_capture_max_images{0U};
    std::atomic<uint32_t> g_target_ai_interval_ms{0U};
    std::atomic<uint32_t> g_target_sample_saved_image_count{0U};
    std::atomic<uint32_t> g_target_sample_detection_counter{0U};
    std::atomic<uint64_t> g_target_sample_last_save_ms{0U};
    std::atomic<bool> g_target_sample_capture_completed{false};
    std::atomic<bool> g_target_sample_capture_compact_log{false};
    std::string g_target_sample_capture_label = kTargetCaptureLabelDefault;

    /**
     * 实现说明：
     * 1. 返回单调时钟毫秒值，用于计算线程内相对时间间隔。
     * 2. 不受系统时间校准影响，适合节流与超时判断。
     */
    uint64_t monotonic_time_ms()
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
    }

    /**
     * 实现说明：
     * 1. 返回 Unix 纪元毫秒时间戳。
     * 2. 主要用于样本文件命名，便于离线按真实时间排序。
     */
    uint64_t unix_time_ms()
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
    }

    /**
     * 实现说明：
     * 1. 返回当前有效 AI 分类 id。
     * 2. 返回 -1 表示当前还没有可用于控制决策的可靠分类。
     */
    int resolve_target_ai_model_id()
    {
        if (!target_ai_valid || (target_ai_class_id < 0))
        {
            return -1;
        }
        return target_ai_class_id;
    }

    /**
     * 实现说明：
     * 1. 根据当前模型 id 解析目标绕行方向。
     * 2. id=0 左绕，id=1 右绕，id=2 直行；无有效 AI 结果时不触发绕行。
     */
    target_bypass_turn_dir_e resolve_bypass_turn_dir()
    {
        // 检查 AI 结果是否有效。
        if (!target_ai_valid || (target_ai_label[0] == '\0'))
        {
            return BYPASS_TURN_NONE;
        }

        // 根据标签名在映射表中查找对应的绕行策略。
        for (size_t i = 0; i < (sizeof(kLabelBypassMap) / sizeof(kLabelBypassMap[0])); ++i)
        {
            if (std::strcmp(kLabelBypassMap[i].label, target_ai_label) == 0)
            {
                return kLabelBypassMap[i].turn_dir;
            }
        }
        return BYPASS_TURN_NONE;
    }

    /**
     * 实现说明：
     * 1. 将绕行方向枚举转换成历史循迹逻辑仍在使用的轨迹覆盖编码。
     * 2. 返回值会直接写入老控制链路的 `target_override_track_type`。
     */
    int legacy_override_track_code(target_bypass_turn_dir_e turn_dir)
    {
        if (turn_dir == BYPASS_TURN_LEFT)
        {
            return 1;
        }
        if (turn_dir == BYPASS_TURN_RIGHT)
        {
            return 2;
        }
        return -1;
    }

    /**
     * 实现说明：
     * 1. 把目标状态枚举转成调试日志中更短的字符串。
     * 2. 供串口输出和 viewer 面板复用。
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
            return "BYP_ST";
        case TARGET_CURVE_BYPASS:
            return "BYP_CV";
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
     * 1. 在目标状态、可见性或退出条件变化时打印一条摘要日志。
     * 2. 非变化阶段按固定周期补打一条，便于观察 Passing 与退出编码器累积过程。
     */
    void maybe_log_target_exit_status(bool target_visible)
    {
        static target_state_e last_state = TARGET_NONE;
        static int last_visible = -1;
        static int last_red_lost = -1;
        static int last_enc_ready = -1;
        static int last_lost_frames = -1;
        static int32_t last_enc_diff = -1;
        static uint64_t last_log_ms = 0;

        const int visible_value = target_visible ? 1 : 0;
        const int red_lost_value = bypass_exit_red_lost ? 1 : 0;
        const int enc_ready_value = bypass_exit_encoder_ready ? 1 : 0;
        const bool state_changed =
            (last_state != target_state) ||
            (last_visible != visible_value) ||
            (last_red_lost != red_lost_value) ||
            (last_enc_ready != enc_ready_value);
        const uint64_t now_ms = monotonic_time_ms();
        const bool periodic_log =
            (target_state != TARGET_NONE) &&
            ((now_ms - last_log_ms) >= 300U);

        if (!state_changed && !periodic_log)
        {
            return;
        }

        POLL_PRINTF(
            "[target_exit] state=%s visible=%d lost_frames=%d red_lost=%d enc_diff=%d enc_ready=%d require_both=%d mode=%d dir=%d ai_id=%d ai_class=%d ai_valid=%d rect=%d,%d,%d,%d\n",
            target_state_name_local(target_state),
            visible_value,
            g_target_lost_frames,
            red_lost_value,
            target_debug_enc_diff,
            enc_ready_value,
            bypass_exit_require_both ? 1 : 0,
            static_cast<int>(bypass_mode),
            static_cast<int>(bypass_turn_dir),
            resolve_target_ai_model_id(),
            target_ai_class_id,
            target_ai_valid ? 1 : 0,
            target_red_x,
            target_red_y,
            target_red_w,
            target_red_h);
        POLL_FFLUSH(stdout);

        last_state = target_state;
        last_visible = visible_value;
        last_red_lost = red_lost_value;
        last_enc_ready = enc_ready_value;
        last_lost_frames = g_target_lost_frames;
        last_enc_diff = target_debug_enc_diff;
        last_log_ms = now_ms;
        static_cast<void>(last_lost_frames);
        static_cast<void>(last_enc_diff);
    }

    /**
     * 实现说明：
     * 1. 前向声明快速转向增益的可视化元数据刷新函数。
     * 2. 声明与定义分离，便于前面的辅助函数提前调用。
     */
    void refresh_fast_steer_boost_metadata_state();

    /**
     * 实现说明：
     * 1. 清空运行时绕行相关的临时状态与调试变量。
     * 2. `clear_turn_state` 为真时连同绕行方向和弯侧缓存一并复位。
     * 副作用：
     * 会修改多组全局状态，是目标状态机回到安全初始态的重要入口。
     */
    void clear_runtime_bypass_state(bool clear_turn_state)
    {
        target_override_track_type = -1;
        target_shift_offset = 0.0f;
        target_is_blind_passing = false;
        target_blind_guide = 0.0f;
        bypass_mode = BYPASS_MODE_NONE;
        bypass_exit_red_lost = false;
        bypass_exit_encoder_ready = false;
        bypass_curve_scan_widen_active = false;
        bypass_fast_steer_boost_active = false;
        bypass_fast_steer_boost_applied = 0.0f;
        bypass_centerline_rule = TARGET_CENTERLINE_RULE_NORMAL;
        bypass_centerline_valid = false;
        target_debug_enc_diff = 0;
        g_target_bypass_start_encoder = 0;
        g_target_bypass_start_encoder_valid = false;
        g_target_done_hold_frames = 0;
        g_target_fast_steer_boost_ticks = 0;
        g_target_fast_steer_boost_viewer_hold_frames = 0;
        g_target_fast_steer_boost_viewer_value = 0.0f;
        if (clear_turn_state)
        {
            g_target_active_direction = 0;
            bypass_turn_dir = BYPASS_TURN_NONE;
            bypass_curve_side = CURVE_SIDE_UNKNOWN;
        }
    }

    /**
     * 实现说明：
     * 1. 根据当前绕行方向武装一次“快速转向增益”窗口。
     * 2. 若功能被禁用，则主动清空计数和 viewer 展示值，避免残留显示。
     */
    void arm_fast_steer_boost()
    {
        if (!kTargetEnableFastSteerBoost)
        {
            g_target_fast_steer_boost_ticks = 0;
            g_target_fast_steer_boost_viewer_hold_frames = 0;
            g_target_fast_steer_boost_viewer_value = 0.0f;
            refresh_fast_steer_boost_metadata_state();
            return;
        }

        g_target_fast_steer_boost_ticks = kTargetFastSteerBoostWindowTicks;
        const float signed_boost =
            (bypass_turn_dir == BYPASS_TURN_LEFT) ? -bypass_fast_steer_boost : (bypass_turn_dir == BYPASS_TURN_RIGHT) ? bypass_fast_steer_boost
                                                                                                                      : 0.0f;
        g_target_fast_steer_boost_viewer_hold_frames =
            (signed_boost != 0.0f) ? kTargetFastSteerBoostViewerHoldFrames : 0;
        g_target_fast_steer_boost_viewer_value = signed_boost;
        refresh_fast_steer_boost_metadata_state();
    }

    /**
     * 实现说明：
     * 1. 根据当前剩余展示帧数和增益值，更新 viewer 所见的快速转向状态。
     * 2. 该函数只维护显示层元数据，不直接输出控制命令。
     */
    void refresh_fast_steer_boost_metadata_state()
    {
        const bool visible =
            (g_target_fast_steer_boost_viewer_hold_frames > 0) &&
            (g_target_fast_steer_boost_viewer_value != 0.0f);
        bypass_fast_steer_boost_active = visible;
        bypass_fast_steer_boost_applied =
            visible ? g_target_fast_steer_boost_viewer_value : 0.0f;
    }
}

extern int pixel_per_meter;
extern int ipts0_num;
extern int ipts1_num;
extern int ipts0[MT9V03X_HH][2];
extern int ipts1[MT9V03X_HH][2];
extern float rot[3][3];
extern float inv_rot[3][3];
extern int64_t total_encoder;
extern enum circle_type_e circle_type;
extern enum cross_type_e cross_type;
extern bool is_straight0;
extern bool is_straight1;
extern int64_t g_target_bypass_start_encoder;
extern int g_target_done_hold_frames;
extern int g_target_fast_steer_boost_ticks;
extern int g_target_active_direction;

BlindPathNode_t right_bypass_path[1] = {};
int right_path_len = 0;
bool target_is_blind_passing = false;
float target_blind_guide = 0.0f;
bool target_scan_lock_active = false;
enum target_state_e target_state = TARGET_NONE;
int target_override_track_type = -1;
float target_shift_offset = 0.0f;
float current_steer_error = 0.0f;
float straight_curve_error_threshold = 30.0f;
float curve_bypass_centerline_shift_scale = 2.0f;
float bypass_fast_steer_boost = 22.0f;
int32_t bypass_mode = BYPASS_MODE_NONE;
int32_t bypass_turn_dir = BYPASS_TURN_NONE;
int32_t bypass_curve_side = CURVE_SIDE_UNKNOWN;
bool bypass_exit_red_lost = false;
bool bypass_exit_encoder_ready = false;
bool bypass_curve_scan_widen_active = false;
bool bypass_fast_steer_boost_active = false;
float bypass_fast_steer_boost_applied = 0.0f;
int32_t bypass_centerline_rule = TARGET_CENTERLINE_RULE_NORMAL;
bool bypass_centerline_valid = false;
bool bypass_exit_require_both = true;
int g_target_detect_stable_frames = 0;
int g_target_lost_frames = 0;
int64_t g_target_bypass_start_encoder = 0;
bool g_target_bypass_start_encoder_valid = false;
int g_target_active_direction = 0;
int g_target_done_hold_frames = 0;
int g_target_fast_steer_boost_ticks = 0;
int g_target_fast_steer_boost_viewer_hold_frames = 0;
float g_target_fast_steer_boost_viewer_value = 0.0f;

int target_red_x = 0;
int target_red_y = 0;
int target_red_w = 0;
int target_red_h = 0;
bool debug_target_found = false;
int debug_roi_x = 0;
int debug_roi_y = 0;
int debug_roi_w = 0;

double target_debug_area = 0.0;
float target_debug_ratio = 0.0f;
int target_debug_width = 0;
int target_debug_thres_a = 0;
int target_debug_thres_b = 0;
int target_debug_thres_l_max = 0;
int target_debug_real_l = 0;
int target_debug_real_a = 0;
int target_debug_real_b = 0;
float target_debug_track_delta = 0.0f;
int target_debug_track_dir = 0;
int target_debug_crop_side = 0;
int target_debug_hold_side = 0;
float target_debug_left_score = 0.0f;
float target_debug_right_score = 0.0f;
float target_debug_temporal_iou = 0.0f;
int target_debug_contour_count = 0;
int target_debug_candidate_count = 0;
int target_debug_refined_contour_count = 0;
float target_debug_refined_best_score = 0.0f;
int target_debug_fail_code = 0;
int target_debug_refine_stage = 0;
int target_debug_search_roi_x = 0;
int target_debug_search_roi_w = 0;
int target_debug_roi_pixel_count = 0;
int target_debug_raw_mask_pixels = 0;
int target_debug_mask_pixels = 0;
int target_debug_temporal_valid = 0;
int target_debug_temporal_miss_frames = 0;
float target_debug_best_candidate_score = 0.0f;
int32_t target_debug_enc_diff = 0;

bool target_bypass_is_active(void)
{
    return (target_state == TARGET_STRAIGHT_BYPASS) ||
           (target_state == TARGET_CURVE_BYPASS) ||
           (target_state == TARGET_PASSING);
}

void clear_target_detection_latch(void)
{
    target_scan_lock_active = false;
    target_red_x = 0;
    target_red_y = 0;
    target_red_w = 0;
    target_red_h = 0;
    debug_target_found = false;
    debug_roi_x = 0;
    debug_roi_y = 0;
    debug_roi_w = 0;
}

float target_trap_x[4] = {0};
float target_trap_y[4] = {0};
float target_ipm_x[4] = {0};
float target_ipm_y[4] = {0};
float target_crop_ipm_x[4] = {0};
float target_crop_ipm_y[4] = {0};
bool target_ai_valid = false;
int target_ai_class_id = -1;
float target_ai_confidence = 0.0f;
uint32_t target_ai_frame_id = 0U;
char target_ai_label[TARGET_AI_LABEL_MAX_LEN] = {0};
uint32_t target_view_frame_id = 0U;
bool target_view_roi_valid = false;
uint16_t target_view_roi_width = 0;
uint16_t target_view_roi_height = 0;
uint8_t target_view_roi_rgb[TARGET_VIEW_ROI_MAX_RGB_BYTES] = {0};
uint8_t target_view_roi_gray[TARGET_VIEW_ROI_MAX_GRAY_BYTES] = {0};

int target_lab_roi_x = 0;
int target_lab_roi_y = 0;
int target_lab_roi_w = 0;
int target_lab_roi_h = 0;
int target_lab_lane_profile_y = 0;
int target_lab_lane_profile_h = 0;
int target_lab_lane_left[TARGET_LAB_LANE_PROFILE_CAPACITY] = {0};
int target_lab_lane_right[TARGET_LAB_LANE_PROFILE_CAPACITY] = {0};

namespace
{
    // 图像线程写入、后台线程消费的异步任务缓冲。
    struct TargetAsyncJob
    {
        uint32_t frame_id = 0;
        size_t frame_yuyv_size = 0;
        uint8_t frame_yuyv[kTargetAsyncMaxFrameBytes] = {};
        uint32_t frame_stride_bytes = 0;
        uint32_t frame_width = 0;
        uint32_t frame_height = 0;
        TargetDetectorLaneSnapshot lane_snapshot{};
        bool valid = false;
    };

    struct TargetAsyncAiResult
    {
        bool attempted = false;
        bool reused_last = false;
        uint32_t source_frame_id = 0U;
        TinyClassifierResult classification{};
    };

    struct TargetAsyncResult
    {
        uint32_t frame_id = 0;
        Red_Target_t result{};
        TargetAsyncAiResult ai{};
        bool valid = false;
    };

    std::mutex g_target_async_mutex;
    std::condition_variable g_target_async_cv;
    std::thread g_target_async_worker;
    std::atomic<bool> g_target_async_worker_ready{false};
    bool g_target_async_worker_started = false;
    bool g_target_async_worker_stop = false;
    TargetAsyncJob g_target_async_job_buffers[kTargetAsyncBufferCount] = {};
    TargetAsyncJob *g_target_async_pending_job = nullptr;
    int g_target_async_processing_index = -1;
    TargetAsyncResult g_target_async_result_buffers[kTargetAsyncResultBufferCount] = {};
    int g_target_async_latest_result_index = -1;
    int g_target_async_reading_result_index = -1;
    uint32_t g_target_async_last_applied_frame_id = 0;
    TargetAsyncAiResult g_target_async_last_ai_result{};
    bool g_target_async_has_last_ai_result = false;
    uint64_t g_target_async_last_ai_infer_time_ms = 0U;
    bool g_target_ai_lock_active = false;
    TargetAsyncAiResult g_target_ai_locked_result{};
    uint32_t g_target_ai_locked_frame_id = 0U;
    int g_target_ai_lock_candidate_class_id = -1;
    int g_target_ai_lock_candidate_frames = 0;

    /**
     * 实现说明：
     * 1. 在已持锁前提下判断是否存在等待后台线程处理的异步任务。
     * 2. 仅做指针检查，不包含额外同步动作。
     */
    bool target_async_has_pending_job_locked()
    {
        return nullptr != g_target_async_pending_job;
    }

    /**
     * 实现说明：
     * 1. 把任务缓冲指针映射回其数组下标。
     * 2. 用于标记当前处理槽位和选择备用写入缓冲。
     */
    int target_async_buffer_index(const TargetAsyncJob *job)
    {
        for (int index = 0; index < kTargetAsyncBufferCount; ++index)
        {
            if (job == &g_target_async_job_buffers[index])
            {
                return index;
            }
        }
        return -1;
    }

    /**
     * 实现说明：
     * 1. 选择一个不会和当前读取端冲突的结果缓冲作为发布目标。
     * 2. 通过双缓冲交替写入，减少结果发布时的锁竞争。
     */
    int target_async_select_publish_result_index_locked()
    {
        return (0 == g_target_async_reading_result_index) ? 1 : 0;
    }

    /**
     * 实现说明：
     * 1. 选择后台线程优先绑定的 CPU 核心。
     * 2. 当前策略是尽量使用最后一个在线核心，把主图像线程与检测线程分开。
     */
    int target_async_pick_preferred_cpu()
    {
        const long cpu_count = sysconf(_SC_NPROCESSORS_ONLN);
        if (cpu_count < kTargetAsyncPinnedCpuMinCount)
        {
            return -1;
        }
        return static_cast<int>(cpu_count - 1);
    }

    /**
     * 实现说明：
     * 1. 尝试把异步检测线程绑到预选 CPU 上。
     * 2. 绑定失败时静默退回默认调度，避免影响主功能。
     */
    void maybe_bind_target_async_worker_to_cpu()
    {
        const int preferred_cpu = target_async_pick_preferred_cpu();
        if (preferred_cpu < 0)
        {
            return;
        }

        cpu_set_t cpu_set;
        CPU_ZERO(&cpu_set);
        CPU_SET(preferred_cpu, &cpu_set);
        if (0 != pthread_setaffinity_np(pthread_self(), sizeof(cpu_set), &cpu_set))
        {
            return;
        }

        if (!target_is_sample_capture_enabled())
        {
            POLL_PRINTF("[target_async] worker pinned_cpu=%d\n", preferred_cpu);
            POLL_FFLUSH(stdout);
        }
    }

    /**
     * 实现说明：
     * 1. 在已持锁情况下选择下一次写入的任务缓冲。
     * 2. 若已有待处理任务则直接复用该缓冲，否则使用当前处理缓冲之外的另一个槽位。
     */
    TargetAsyncJob *target_async_select_write_job_locked()
    {
        if (nullptr != g_target_async_pending_job)
        {
            return g_target_async_pending_job;
        }
        return &g_target_async_job_buffers[(0 == g_target_async_processing_index) ? 1 : 0];
    }

    /**
     * 实现说明：
     * 1. 按加权系数把 RGB 转换成单通道灰度值。
     * 2. 用于把目标 ROI 发布成 viewer 更轻量的灰度版本。
     */
    inline uint8_t rgb_to_gray_u8_local(uint8_t r, uint8_t g, uint8_t b)
    {
        const int gray =
            (static_cast<int>(r) * 77) +
            (static_cast<int>(g) * 150) +
            (static_cast<int>(b) * 29);
        return static_cast<uint8_t>(std::max(0, std::min(255, gray >> 8)));
    }

    /**
     * 实现说明：
     * 1. 从当前边线数组中拷贝目标检测真正需要的赛道点快照。
     * 2. 优先保留目标走廊附近的点；若筛后数量太少，则回退到完整拷贝。
     */
    int copy_lane_points_for_target_snapshot(
        int dst[][2],
        int dst_capacity,
        const int src[][2],
        int src_num)
    {
        if ((nullptr == dst) || (dst_capacity <= 0) || (nullptr == src) || (src_num <= 0))
        {
            return 0;
        }

        const int clamped_src_num = std::max(0, std::min(src_num, MT9V03X_HH));
        const int y_min = std::max(0, TARGET_CORRIDOR_Y_TOP - 16);
        const int y_max = image_get_effective_bottom_row();
        int copied = 0;

        for (int index = 0; (index < clamped_src_num) && (copied < dst_capacity); ++index)
        {
            const int y = src[index][1];
            if ((y < y_min) || (y > y_max))
            {
                continue;
            }
            dst[copied][0] = src[index][0];
            dst[copied][1] = y;
            ++copied;
        }

        if ((copied >= 4) || (copied == clamped_src_num))
        {
            return copied;
        }

        for (int index = 0; index < clamped_src_num; ++index)
        {
            dst[index][0] = src[index][0];
            dst[index][1] = src[index][1];
        }
        return clamped_src_num;
    }

    /**
     * 实现说明：
     * 1. 确保单层目录存在，不存在时尝试直接创建。
     * 2. 已存在目录则立即返回，不报错。
     */
    void ensure_directory(const char *dir_path)
    {
        struct stat st{};
        if ((stat(dir_path, &st) == 0) && S_ISDIR(st.st_mode))
        {
            return;
        }
        mkdir(dir_path, 0777);
    }

    /**
     * 实现说明：
     * 1. 按路径层级逐级创建目录。
     * 2. 用于样本保存和调试导出时保证上层目录完整可用。
     */
    void ensure_directory_recursive(const std::string &dir_path)
    {
        if (dir_path.empty())
        {
            return;
        }

        std::string current_path;
        if ('/' == dir_path.front())
        {
            current_path = "/";
        }

        size_t component_begin = ('/' == dir_path.front()) ? 1U : 0U;
        while (component_begin <= dir_path.size())
        {
            const size_t slash_pos = dir_path.find('/', component_begin);
            const std::string component = dir_path.substr(
                component_begin,
                (std::string::npos == slash_pos) ? std::string::npos : (slash_pos - component_begin));
            if (!component.empty())
            {
                if (!current_path.empty() && ('/' != current_path.back()))
                {
                    current_path += "/";
                }
                current_path += component;
                ensure_directory(current_path.c_str());
            }
            if (std::string::npos == slash_pos)
            {
                break;
            }
            component_begin = slash_pos + 1U;
        }
    }

    /**
     * 实现说明：
     * 1. 以小端格式向二进制输出流写入 16 位整数。
     * 2. 供手写 BMP 头部时复用。
     */
    void write_u16_le(std::ofstream &out, uint16_t value)
    {
        out.put(static_cast<char>(value & 0xff));
        out.put(static_cast<char>((value >> 8) & 0xff));
    }

    /**
     * 实现说明：
     * 1. 以小端格式向二进制输出流写入 32 位整数。
     * 2. 供 BMP 文件头和位图信息头字段写入使用。
     */
    void write_u32_le(std::ofstream &out, uint32_t value)
    {
        out.put(static_cast<char>(value & 0xff));
        out.put(static_cast<char>((value >> 8) & 0xff));
        out.put(static_cast<char>((value >> 16) & 0xff));
        out.put(static_cast<char>((value >> 24) & 0xff));
    }

    /**
     * 实现说明：
     * 1. 把 RGB 缓冲按 24 位 BMP 格式写入磁盘。
     * 2. 手动构建文件头、按行倒序输出，并补齐 4 字节对齐的行尾填充。
     */
    bool write_rgb_bmp(
        const std::string &path,
        int width,
        int height,
        const uint8_t *rgb_data)
    {
        if ((nullptr == rgb_data) || (width <= 0) || (height <= 0))
        {
            return false;
        }

        std::ofstream out(path, std::ios::binary);
        if (!out.is_open())
        {
            return false;
        }

        const int row_stride = width * 3;
        const int padded_stride = (row_stride + 3) & ~3;
        const uint32_t pixel_bytes = static_cast<uint32_t>(padded_stride * height);
        const uint32_t file_bytes = 54U + pixel_bytes;

        out.put('B');
        out.put('M');
        write_u32_le(out, file_bytes);
        write_u16_le(out, 0);
        write_u16_le(out, 0);
        write_u32_le(out, 54);
        write_u32_le(out, 40);
        write_u32_le(out, static_cast<uint32_t>(width));
        write_u32_le(out, static_cast<uint32_t>(height));
        write_u16_le(out, 1);
        write_u16_le(out, 24);
        write_u32_le(out, 0);
        write_u32_le(out, pixel_bytes);
        write_u32_le(out, 2835);
        write_u32_le(out, 2835);
        write_u32_le(out, 0);
        write_u32_le(out, 0);

        const uint8_t padding[3] = {0, 0, 0};
        for (int y = height - 1; y >= 0; --y)
        {
            const uint8_t *row = rgb_data + y * width * 3;
            for (int x = 0; x < width; ++x)
            {
                out.put(static_cast<char>(row[x * 3 + 2]));
                out.put(static_cast<char>(row[x * 3 + 1]));
                out.put(static_cast<char>(row[x * 3 + 0]));
            }
            out.write(reinterpret_cast<const char *>(padding), padded_stride - row_stride);
        }

        return out.good();
    }

    /**
     * 实现说明：
     * 1. 把灰度图按 8 位 BMP 格式写入磁盘，并附带 256 色灰度调色板。
     * 2. 用于保存目标掩码或灰度可视化结果。
     */
    bool write_gray_bmp(
        const std::string &path,
        int width,
        int height,
        const uint8_t *gray_data)
    {
        if ((nullptr == gray_data) || (width <= 0) || (height <= 0))
        {
            return false;
        }

        std::ofstream out(path, std::ios::binary);
        if (!out.is_open())
        {
            return false;
        }

        const int row_stride = width;
        const int padded_stride = (row_stride + 3) & ~3;
        const uint32_t palette_bytes = 256U * 4U;
        const uint32_t pixel_bytes = static_cast<uint32_t>(padded_stride * height);
        const uint32_t header_bytes = 54U + palette_bytes;
        const uint32_t file_bytes = header_bytes + pixel_bytes;

        out.put('B');
        out.put('M');
        write_u32_le(out, file_bytes);
        write_u16_le(out, 0);
        write_u16_le(out, 0);
        write_u32_le(out, header_bytes);
        write_u32_le(out, 40);
        write_u32_le(out, static_cast<uint32_t>(width));
        write_u32_le(out, static_cast<uint32_t>(height));
        write_u16_le(out, 1);
        write_u16_le(out, 8);
        write_u32_le(out, 0);
        write_u32_le(out, pixel_bytes);
        write_u32_le(out, 2835);
        write_u32_le(out, 2835);
        write_u32_le(out, 256);
        write_u32_le(out, 256);

        for (int i = 0; i < 256; ++i)
        {
            out.put(static_cast<char>(i));
            out.put(static_cast<char>(i));
            out.put(static_cast<char>(i));
            out.put(0);
        }

        const uint8_t padding[3] = {0, 0, 0};
        for (int y = height - 1; y >= 0; --y)
        {
            const uint8_t *row = gray_data + y * width;
            out.write(reinterpret_cast<const char *>(row), row_stride);
            out.write(reinterpret_cast<const char *>(padding), padded_stride - row_stride);
        }

        return out.good();
    }

    /**
     * 实现说明：
     * 1. 在 RGB 图像上画出绿色矩形边框。
     * 2. 主要用于导出整帧调试图时标记检测到的红色目标区域。
     */
    void draw_rect_rgb(uint8_t *rgb, int width, int height, int x, int y, int w, int h)
    {
        if ((nullptr == rgb) || (w <= 0) || (h <= 0))
        {
            return;
        }
        const int x0 = std::max(0, x);
        const int y0 = std::max(0, y);
        const int x1 = std::min(width - 1, x + w - 1);
        const int y1 = std::min(height - 1, y + h - 1);
        for (int px = x0; px <= x1; ++px)
        {
            const int top = (y0 * width + px) * 3;
            const int bottom = (y1 * width + px) * 3;
            rgb[top + 0] = 0;
            rgb[top + 1] = 255;
            rgb[top + 2] = 0;
            rgb[bottom + 0] = 0;
            rgb[bottom + 1] = 255;
            rgb[bottom + 2] = 0;
        }
        for (int py = y0; py <= y1; ++py)
        {
            const int left = (py * width + x0) * 3;
            const int right = (py * width + x1) * 3;
            rgb[left + 0] = 0;
            rgb[left + 1] = 255;
            rgb[left + 2] = 0;
            rgb[right + 0] = 0;
            rgb[right + 1] = 255;
            rgb[right + 2] = 0;
        }
    }

    /**
     * 实现说明：
     * 1. 安全地复制 AI 分类标签到全局缓冲。
     * 2. 空指针会被转成空字符串，避免悬空访问。
     */
    void copy_target_ai_label(const char *label_text)
    {
        std::snprintf(target_ai_label, sizeof(target_ai_label), "%s", (nullptr != label_text) ? label_text : "");
    }

    /**
     * 实现说明：
     * 1. 清空所有面向外部展示的 AI 结果全局变量。
     * 2. 在检测失败、重置或无裁剪图时统一调用。
     */
    void clear_target_ai_globals(void)
    {
        target_ai_valid = false;
        target_ai_class_id = -1;
        target_ai_confidence = 0.0f;
        target_ai_frame_id = 0U;
        target_ai_label[0] = '\0';
    }

    void reset_target_ai_lock_candidate_state_locked()
    {
        g_target_ai_lock_candidate_class_id = -1;
        g_target_ai_lock_candidate_frames = 0;
    }

    void clear_target_ai_lock_state_locked(const char *reason)
    {
        const bool was_locked = g_target_ai_lock_active;
        const bool had_candidate = (g_target_ai_lock_candidate_frames > 0);

        g_target_ai_lock_active = false;
        g_target_ai_locked_result = TargetAsyncAiResult{};
        g_target_ai_locked_frame_id = 0U;
        reset_target_ai_lock_candidate_state_locked();
        g_target_async_has_last_ai_result = false;
        g_target_async_last_ai_result = TargetAsyncAiResult{};
        g_target_async_last_ai_infer_time_ms = 0U;

        if (!g_target_sample_capture_compact_log.load(std::memory_order_relaxed) &&
            (was_locked || had_candidate))
        {
            POLL_PRINTF(
                "[target_ai] unlock reason=%s\n",
                (nullptr != reason) ? reason : "unknown");
            POLL_FFLUSH(stdout);
        }
    }

    void clear_target_ai_lock_state(const char *reason)
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        clear_target_ai_lock_state_locked(reason);
    }

    bool target_ai_result_can_lock(const TargetAsyncAiResult &ai_result)
    {
        return ai_result.attempted &&
               !ai_result.reused_last &&
               ai_result.classification.model_ready &&
               (ai_result.classification.class_id >= 0) &&
               ai_result.classification.valid;
    }

    void update_target_ai_lock_state(uint32_t frame_id, const TargetAsyncAiResult &ai_result)
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        if (g_target_ai_lock_active)
        {
            return;
        }

        if (!target_ai_result_can_lock(ai_result))
        {
            reset_target_ai_lock_candidate_state_locked();
            return;
        }

        if (g_target_ai_lock_candidate_class_id == ai_result.classification.class_id)
        {
            g_target_ai_lock_candidate_frames =
                std::min(g_target_ai_lock_candidate_frames + 1, kTargetAiLockConfirmFramesRequired);
        }
        else
        {
            g_target_ai_lock_candidate_class_id = ai_result.classification.class_id;
            g_target_ai_lock_candidate_frames = 1;
        }

        if (g_target_ai_lock_candidate_frames < kTargetAiLockConfirmFramesRequired)
        {
            return;
        }

        g_target_ai_lock_active = true;
        g_target_ai_locked_result = ai_result;
        g_target_ai_locked_result.attempted = true;
        g_target_ai_locked_result.reused_last = false;
        g_target_ai_locked_result.source_frame_id = frame_id;
        g_target_ai_locked_frame_id = frame_id;
        reset_target_ai_lock_candidate_state_locked();

        if (!g_target_sample_capture_compact_log.load(std::memory_order_relaxed))
        {
            POLL_PRINTF(
                "[target_ai] lock frame=%u class_id=%d label=%s conf=%.3f confirm_frames=%d\n",
                frame_id,
                g_target_ai_locked_result.classification.class_id,
                (nullptr != g_target_ai_locked_result.classification.label)
                    ? g_target_ai_locked_result.classification.label
                    : "",
                g_target_ai_locked_result.classification.confidence,
                kTargetAiLockConfirmFramesRequired);
            POLL_FFLUSH(stdout);
        }
    }

    bool try_use_locked_target_ai_result(TargetAsyncAiResult *ai_result)
    {
        if (nullptr == ai_result)
        {
            return false;
        }

        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        if (!g_target_ai_lock_active)
        {
            return false;
        }

        *ai_result = g_target_ai_locked_result;
        ai_result->attempted = true;
        ai_result->reused_last = true;
        ai_result->source_frame_id = g_target_ai_locked_frame_id;
        return true;
    }

    /**
     * 实现说明：
     * 1. 根据配置的最小 AI 间隔判断是否可以直接复用上一帧分类结果。
     * 2. 若仍处于复用窗口内，则把上次结果拷贝给当前帧并标记来源帧号。
     */
    bool try_reuse_target_ai_result(
        uint32_t frame_id,
        uint64_t now_ms,
        TargetAsyncAiResult *ai_result)
    {
        if (nullptr == ai_result)
        {
            return false;
        }

        const uint32_t interval_ms = g_target_ai_interval_ms.load(std::memory_order_relaxed);
        if ((0U == interval_ms) || !g_target_async_has_last_ai_result)
        {
            return false;
        }

        if ((g_target_async_last_ai_infer_time_ms + static_cast<uint64_t>(interval_ms)) > now_ms)
        {
            *ai_result = g_target_async_last_ai_result;
            ai_result->attempted = true;
            ai_result->reused_last = true;
            ai_result->source_frame_id = g_target_async_last_ai_result.source_frame_id;
            return true;
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 把后台线程给出的 AI 分类结果同步到全局可读状态。
     * 2. 若本帧未尝试分类或模型不可用，则主动清空外部展示字段。
     */
    void apply_target_ai_result(uint32_t frame_id, const TargetAsyncAiResult &ai_result)
    {
        target_ai_frame_id = frame_id;

        if (!ai_result.attempted || !ai_result.classification.model_ready)
        {
            target_ai_valid = false;
            target_ai_class_id = -1;
            target_ai_confidence = 0.0f;
            target_ai_label[0] = '\0';
            return;
        }

        target_ai_valid = ai_result.classification.valid;
        target_ai_class_id = ai_result.classification.class_id;
        target_ai_confidence = ai_result.classification.confidence;
        copy_target_ai_label(ai_result.classification.label);
    }

    /**
     * 实现说明：
     * 1. 将整帧 YUYV 数据转换成 RGB 向量。
     * 2. 主要用于调试导出整帧 BMP，而不是主检测路径。
     */
    void yuyv_frame_to_rgb(
        const uint8_t *frame_yuyv,
        uint32_t stride_bytes,
        int width,
        int height,
        std::vector<uint8_t> &rgb_out)
    {
        rgb_out.resize(static_cast<size_t>(width * height * 3));
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                const int base = y * static_cast<int>(stride_bytes) + (x & ~1) * 2;
                const int yy = frame_yuyv[base + ((x & 1) ? 2 : 0)];
                const int uu = static_cast<int>(frame_yuyv[base + 1]) - 128;
                const int vv = static_cast<int>(frame_yuyv[base + 3]) - 128;
                int r = static_cast<int>(yy + 1.402f * vv);
                int g = static_cast<int>(yy - 0.344136f * uu - 0.714136f * vv);
                int b = static_cast<int>(yy + 1.772f * uu);
                r = std::max(0, std::min(255, r));
                g = std::max(0, std::min(255, g));
                b = std::max(0, std::min(255, b));
                const int dst = (y * width + x) * 3;
                rgb_out[dst + 0] = static_cast<uint8_t>(r);
                rgb_out[dst + 1] = static_cast<uint8_t>(g);
                rgb_out[dst + 2] = static_cast<uint8_t>(b);
            }
        }
    }

    /**
     * 实现说明：
     * 1. 以较低频率打印 AI 分类摘要，或在类别/有效性变化时立即打印。
     * 2. 既支持完整推理日志，也支持“复用上一帧结果”的简化提示。
     */
    void maybe_log_target_ai_result(uint32_t frame_id, const TargetAsyncAiResult &ai_result)
    {
        if (g_target_sample_capture_compact_log.load(std::memory_order_relaxed))
        {
            return;
        }

        static uint32_t log_counter = 0U;
        static int last_class_id = -999;
        static int last_valid = -1;
        static bool last_attempted = false;

        if (!ai_result.attempted)
        {
            const bool should_log = last_attempted;
            last_attempted = false;
            last_class_id = -1;
            last_valid = 0;
            if (should_log)
            {
                POLL_PRINTF("[target_ai] frame=%u no_crop\n", frame_id);
            }
            return;
        }

        ++log_counter;
        const TinyClassifierResult &classification = ai_result.classification;
        const int valid_value = classification.valid ? 1 : 0;
        const bool should_log =
            (log_counter % kTargetAiLogEveryNFrames) == 0U ||
            (last_class_id != classification.class_id) ||
            (last_valid != valid_value) ||
            !last_attempted;

        if (should_log)
        {
            if (!classification.model_ready)
            {
                POLL_PRINTF(
                    "[target_ai] frame=%u model_unavailable error=%s\n",
                    frame_id,
                    TinyClassifier_LastError());
            }
            else if (ai_result.reused_last)
            {
                POLL_PRINTF(
                    "[target_ai] frame=%u reused_from=%u class_id=%d label=%s conf=%.3f valid=%d interval_ms=%u\n",
                    frame_id,
                    ai_result.source_frame_id,
                    classification.class_id,
                    (nullptr != classification.label) ? classification.label : "",
                    classification.confidence,
                    classification.valid ? 1 : 0,
                    g_target_ai_interval_ms.load(std::memory_order_relaxed));
            }
            else
            {
                POLL_PRINTF(
                    "[target_ai] frame=%u class_id=%d label=%s conf=%.3f valid=%d input=%dx%d preprocess_ms=%.3f infer_ms=%.3f total_ms=%.3f\n",
                    frame_id,
                    classification.class_id,
                    (nullptr != classification.label) ? classification.label : "",
                    classification.confidence,
                    classification.valid ? 1 : 0,
                    classification.input_width,
                    classification.input_height,
                    classification.preprocess_ms,
                    classification.infer_ms,
                    classification.total_ms);
            }
        }

        last_attempted = true;
        last_class_id = classification.class_id;
        last_valid = valid_value;
    }

    /**
     * 实现说明：
     * 1. 把后台线程完成的检测结果同步到整个系统共享的目标状态变量。
     * 2. 包括目标框、调试指标、透视点、ROI 图像以及可选 AI 结果。
     * 副作用：
     * 会批量更新 image.cpp 和 viewer 依赖的全局变量。
     */
    void apply_target_detection_result(
        uint32_t frame_id,
        const Red_Target_t &res,
        const TargetAsyncAiResult *ai_result)
    {
        // 把后台线程的结果同步回系统全局状态，
        // 方便 image.cpp、viewer 和日志模块统一读取。
        target_scan_lock_active = res.found;
        debug_target_found = res.found;
        target_red_x = res.red_rect.x;
        target_red_y = res.red_rect.y;
        target_red_w = res.red_rect.width;
        target_red_h = res.red_rect.height;
        debug_roi_x = res.red_rect.x;
        debug_roi_y = res.red_rect.y;
        debug_roi_w = res.red_rect.width;
        target_debug_area = res.max_area;
        target_debug_ratio = res.max_ratio;
        target_debug_width = res.max_width;
        target_debug_thres_a = res.thres_a;
        target_debug_thres_b = res.thres_b;
        target_debug_thres_l_max = res.thres_l_max;
        target_debug_real_l = res.real_l;
        target_debug_real_a = res.real_a;
        target_debug_real_b = res.real_b;
        target_debug_track_delta = res.debug_track_growth_delta;
        target_debug_track_dir = res.debug_track_growth_dir;
        target_debug_crop_side = res.debug_crop_side;
        target_debug_hold_side = res.debug_hold_previous_side;
        target_debug_left_score = res.debug_left_candidate_score;
        target_debug_right_score = res.debug_right_candidate_score;
        target_debug_temporal_iou = res.debug_temporal_iou;
        target_debug_contour_count = res.debug_contour_count;
        target_debug_candidate_count = res.debug_candidate_count;
        target_debug_refined_contour_count = res.debug_refined_contour_count;
        target_debug_refined_best_score = res.debug_refined_best_score;
        target_debug_fail_code = res.debug_fail_code;
        target_debug_refine_stage = res.debug_refine_stage;
        target_debug_search_roi_x = res.debug_search_roi_x;
        target_debug_search_roi_w = res.debug_search_roi_w;
        target_debug_roi_pixel_count = res.debug_roi_pixel_count;
        target_debug_raw_mask_pixels = res.debug_raw_mask_pixels;
        target_debug_mask_pixels = res.debug_mask_pixels;
        target_debug_temporal_valid = res.debug_temporal_valid;
        target_debug_temporal_miss_frames = res.debug_temporal_miss_frames;
        target_debug_best_candidate_score = res.debug_best_candidate_score;
        target_lab_roi_x = res.lab_roi.x;
        target_lab_roi_y = res.lab_roi.y;
        target_lab_roi_w = res.lab_roi.width;
        target_lab_roi_h = res.lab_roi.height;

        for (int i = 0; i < 4; ++i)
        {
            target_trap_x[i] = res.trap_pts[i].x;
            target_trap_y[i] = res.trap_pts[i].y;
            target_ipm_x[i] = res.ipm_corners[i].x;
            target_ipm_y[i] = res.ipm_corners[i].y;
            target_crop_ipm_x[i] = res.crop_ipm_pts[i].x;
            target_crop_ipm_y[i] = res.crop_ipm_pts[i].y;
        }

        if (nullptr != ai_result)
        {
            apply_target_ai_result(frame_id, *ai_result);
        }

        target_view_frame_id = frame_id;
        target_view_roi_valid = res.target_roi_valid;
        target_view_roi_width = res.target_roi_width;
        target_view_roi_height = res.target_roi_height;
        if (res.target_roi_valid)
        {
            const size_t roi_rgb_bytes =
                static_cast<size_t>(res.target_roi_width) * static_cast<size_t>(res.target_roi_height) * 3U;
            const size_t roi_pixel_count =
                static_cast<size_t>(res.target_roi_width) * static_cast<size_t>(res.target_roi_height);
            if ((roi_rgb_bytes <= sizeof(target_view_roi_rgb)) &&
                (roi_pixel_count <= sizeof(target_view_roi_gray)))
            {
                if (kTargetPublishRgbCropToGlobal)
                {
                    std::memcpy(target_view_roi_rgb, res.target_roi_rgb, roi_rgb_bytes);
                }
                for (size_t pixel_index = 0; pixel_index < roi_pixel_count; ++pixel_index)
                {
                    const size_t rgb_index = pixel_index * 3U;
                    target_view_roi_gray[pixel_index] = rgb_to_gray_u8_local(
                        res.target_roi_rgb[rgb_index + 0U],
                        res.target_roi_rgb[rgb_index + 1U],
                        res.target_roi_rgb[rgb_index + 2U]);
                }
            }
        }
    }

    /**
     * 实现说明：
     * 1. 当用户请求调试导出时，保存当前帧原始 YUYV、整帧 BMP、掩码图和裁剪图。
     * 2. 同时写一份文本摘要，方便离线定位检测失败原因。
     */
    void maybe_dump_target_debug_artifacts(
        const TargetAsyncJob &job,
        const Red_Target_t &result)
    {
        std::string dump_prefix;
        {
            std::lock_guard<std::mutex> lock(g_target_async_mutex);
            if (!g_target_debug_dump_pending || g_target_debug_dump_prefix.empty())
            {
                return;
            }
            dump_prefix = g_target_debug_dump_prefix;
            g_target_debug_dump_pending = false;
        }

        std::ofstream raw_out(dump_prefix + ".yuyv", std::ios::binary);
        raw_out.write(
            reinterpret_cast<const char *>(job.frame_yuyv),
            static_cast<std::streamsize>(job.frame_yuyv_size));

        std::vector<uint8_t> frame_rgb;
        yuyv_frame_to_rgb(
            job.frame_yuyv,
            job.frame_stride_bytes,
            static_cast<int>(job.frame_width),
            static_cast<int>(job.frame_height),
            frame_rgb);
        if (result.found)
        {
            draw_rect_rgb(
                frame_rgb.data(),
                static_cast<int>(job.frame_width),
                static_cast<int>(job.frame_height),
                result.red_rect.x,
                result.red_rect.y,
                result.red_rect.width,
                result.red_rect.height);
        }
        write_rgb_bmp(
            dump_prefix + "_frame.bmp",
            static_cast<int>(job.frame_width),
            static_cast<int>(job.frame_height),
            frame_rgb.data());
        write_gray_bmp(
            dump_prefix + "_mask.bmp",
            MT9V03X_W,
            MT9V03X_H,
            &final_cv_mask[0][0]);
        if (result.target_roi_valid)
        {
            write_rgb_bmp(
                dump_prefix + "_crop.bmp",
                result.target_roi_width,
                result.target_roi_height,
                result.target_roi_rgb);
        }

        std::ofstream info_out(dump_prefix + ".txt");
        info_out << "found=" << (result.found ? 1 : 0) << "\n";
        info_out << "rect_x=" << result.red_rect.x << "\n";
        info_out << "rect_y=" << result.red_rect.y << "\n";
        info_out << "rect_w=" << result.red_rect.width << "\n";
        info_out << "rect_h=" << result.red_rect.height << "\n";
        info_out << "max_area=" << result.max_area << "\n";
        info_out << "max_ratio=" << result.max_ratio << "\n";
        info_out << "fail_code=" << result.debug_fail_code << "\n";
        info_out << "candidate_count=" << result.debug_candidate_count << "\n";
        info_out << "mask_pixels=" << result.debug_mask_pixels << "\n";
        info_out << "crop_empty=" << (result.target_roi_valid ? 0 : 1) << "\n";
        if (result.target_roi_valid)
        {
            info_out << "crop_w=" << result.target_roi_width << "\n";
            info_out << "crop_h=" << result.target_roi_height << "\n";
        }
    }

    /**
     * 实现说明：
     * 1. 为已保存的目标裁剪图生成同名元数据文本。
     * 2. 内容包含检测框、ROI 尺寸、AI 分类结果和人工指定标签。
     */
    void maybe_save_target_crop_metadata(
        const std::string &path,
        const Red_Target_t &result,
        const TargetAsyncAiResult &ai_result,
        uint32_t frame_id,
        const std::string &assigned_label)
    {
        std::ofstream out(path);
        if (!out.is_open())
        {
            return;
        }

        out << "frame_id=" << frame_id << "\n";
        out << "assigned_label=" << assigned_label << "\n";
        out << "rect="
            << result.red_rect.x << ","
            << result.red_rect.y << ","
            << result.red_rect.width << ","
            << result.red_rect.height << "\n";
        out << "rect_x=" << result.red_rect.x << "\n";
        out << "rect_y=" << result.red_rect.y << "\n";
        out << "rect_w=" << result.red_rect.width << "\n";
        out << "rect_h=" << result.red_rect.height << "\n";
        out << "crop_w=" << result.target_roi_width << "\n";
        out << "crop_h=" << result.target_roi_height << "\n";
        out << "found=" << (result.found ? 1 : 0) << "\n";
        out << "target_roi_valid=" << (result.target_roi_valid ? 1 : 0) << "\n";
        out << "ai_attempted=" << (ai_result.attempted ? 1 : 0) << "\n";
        out << "ai_model_ready=" << (ai_result.classification.model_ready ? 1 : 0) << "\n";
        out << "ai_valid=" << (ai_result.classification.valid ? 1 : 0) << "\n";
        out << "ai_class_id=" << ai_result.classification.class_id << "\n";
        out << "ai_label=" << ai_result.classification.label << "\n";
        out << "ai_confidence=" << ai_result.classification.confidence << "\n";
    }

    /**
     * 实现说明：
     * 1. 在样本采集开关打开时，按步长、时间间隔和最大数量限制保存目标 ROI 图。
     * 2. 同时生成配套元数据，并根据日志模式输出紧凑或详细的保存提示。
     * 副作用：
     * 会创建目录、写入 BMP/TXT 文件并更新采集计数器。
     */
    void maybe_save_target_crop_image(
        const Red_Target_t &result,
        const TargetAsyncAiResult &ai_result,
        uint32_t frame_id)
    {
        if (!g_target_sample_capture_enabled.load(std::memory_order_relaxed) ||
            !result.found ||
            !result.target_roi_valid)
        {
            return;
        }

        // 交互式采集暂停时跳过保存，但检测计数器仍正常推进。
        if (g_target_sample_capture_paused.load(std::memory_order_relaxed))
        {
            return;
        }

        const uint32_t detection_counter =
            g_target_sample_detection_counter.fetch_add(1U, std::memory_order_relaxed) + 1U;
        const uint32_t save_step = std::max(1U, g_target_sample_capture_every_n.load(std::memory_order_relaxed));
        if ((save_step > 1U) && ((detection_counter % save_step) != 0U))
        {
            return;
        }

        const uint32_t interval_ms = g_target_sample_capture_interval_ms.load(std::memory_order_relaxed);
        if (interval_ms > 0U)
        {
            const uint64_t now_ms = monotonic_time_ms();
            const uint64_t last_save_ms = g_target_sample_last_save_ms.load(std::memory_order_relaxed);
            if ((last_save_ms > 0U) && ((now_ms - last_save_ms) < interval_ms))
            {
                return;
            }
        }

        const uint32_t max_images = g_target_sample_capture_max_images.load(std::memory_order_relaxed);
        if (max_images > 0U)
        {
            const uint32_t saved_so_far = g_target_sample_saved_image_count.load(std::memory_order_relaxed);
            if (saved_so_far >= max_images)
            {
                g_target_sample_capture_completed.store(true, std::memory_order_relaxed);
                return;
            }
        }

        ensure_directory(kTargetAutoSaveDir);
        ensure_directory_recursive(kTargetAutoSaveRawDir);
        const std::string assigned_label =
            g_target_sample_capture_label.empty() ? kTargetCaptureLabelDefault : g_target_sample_capture_label;
        const std::string label_dir = std::string(kTargetAutoSaveRawDir) + "/" + assigned_label;
        ensure_directory_recursive(label_dir);
        const uint32_t saved_image_count =
            g_target_sample_saved_image_count.fetch_add(1U, std::memory_order_relaxed);
        if ((max_images > 0U) && (saved_image_count >= max_images))
        {
            g_target_sample_saved_image_count.store(max_images, std::memory_order_relaxed);
            g_target_sample_capture_completed.store(true, std::memory_order_relaxed);
            return;
        }
        const uint32_t saved_ordinal = saved_image_count + 1U;

        const uint64_t file_timestamp_ms = unix_time_ms();

        char image_path[256];
        std::snprintf(
            image_path,
            sizeof(image_path),
            "%s/target_crop_%013llu_%06u_f%06u.bmp",
            label_dir.c_str(),
            static_cast<unsigned long long>(file_timestamp_ms),
            saved_image_count,
            frame_id);
        write_rgb_bmp(
            image_path,
            result.target_roi_width,
            result.target_roi_height,
            result.target_roi_rgb);

        char meta_path[256];
        std::snprintf(
            meta_path,
            sizeof(meta_path),
            "%s/target_crop_%013llu_%06u_f%06u.txt",
            label_dir.c_str(),
            static_cast<unsigned long long>(file_timestamp_ms),
            saved_image_count,
            frame_id);
        maybe_save_target_crop_metadata(meta_path, result, ai_result, frame_id, assigned_label);
        g_target_sample_last_save_ms.store(monotonic_time_ms(), std::memory_order_relaxed);

        if (g_target_sample_capture_compact_log.load(std::memory_order_relaxed))
        {
            if (max_images > 0U)
            {
                POLL_PRINTF(
                    "[capture] 当前已保存 %u/%u label=%s frame=%u\n",
                    saved_ordinal,
                    max_images,
                    assigned_label.c_str(),
                    frame_id);
            }
            else
            {
                POLL_PRINTF(
                    "[capture] 当前已保存 %u label=%s frame=%u\n",
                    saved_ordinal,
                    assigned_label.c_str(),
                    frame_id);
            }
            POLL_FFLUSH(stdout);
        }
        else
        {
            POLL_PRINTF(
                "[target_capture] saved=%s meta=%s frame=%u assigned=%s ai=%s conf=%.3f valid=%d\n",
                image_path,
                meta_path,
                frame_id,
                assigned_label.c_str(),
                (nullptr != ai_result.classification.label) ? ai_result.classification.label : "",
                ai_result.classification.confidence,
                ai_result.classification.valid ? 1 : 0);
            POLL_FFLUSH(stdout);
        }

        if ((max_images > 0U) && (saved_ordinal >= max_images))
        {
            g_target_sample_capture_completed.store(true, std::memory_order_relaxed);
        }
    }

    /**
     * 实现说明：
     * 1. 后台线程主循环，负责单帧红色目标检测、可选 AI 分类、样本保存与调试导出。
     * 2. 线程启动时先热身检测器和分类模型，再持续消费图像线程投递的任务。
     * 3. 每次处理完成后把结果写入结果双缓冲，供主图像线程轮询生效。
     */
    void target_async_worker_loop()
    {
        // 后台线程启动时先热身模型，把首次初始化抖动尽量前移。
        maybe_bind_target_async_worker_to_cpu();
        Warmup_Target_Board_Detector();
        if (!TinyClassifier_Init())
        {
            std::fprintf(
                stderr,
                "[target_ai] TinyClassifier unavailable at worker start: %s\n",
                TinyClassifier_LastError());
        }
        else
        {
            const int warmup_size = TinyClassifier_InputSize();
            std::vector<uint8_t> warmup_rgb(static_cast<size_t>(warmup_size * warmup_size * 3), 0U);
            static_cast<void>(TinyClassifier_ClassifyRgb(
                warmup_rgb.data(),
                warmup_size,
                warmup_size));
        }

        while (true)
        {
            TargetAsyncJob *job = nullptr;
            int job_index = -1;
            {
                std::unique_lock<std::mutex> lock(g_target_async_mutex);
                g_target_async_cv.wait(lock, []()
                                       { return g_target_async_worker_stop || target_async_has_pending_job_locked(); });
                if (g_target_async_worker_stop)
                {
                    break;
                }
                job = g_target_async_pending_job;
                g_target_async_pending_job = nullptr;
                job_index = target_async_buffer_index(job);
                if ((nullptr == job) || (job_index < 0))
                {
                    continue;
                }
                g_target_async_processing_index = job_index;
            }

            if ((nullptr == job) || (job_index < 0))
            {
                continue;
            }

            // 从这里开始，进入真正的“单帧目标检测 + AI 分类”阶段。
            if (!job->valid || (0U == job->frame_yuyv_size))
            {
                std::lock_guard<std::mutex> lock(g_target_async_mutex);
                if (g_target_async_processing_index == job_index)
                {
                    g_target_async_processing_index = -1;
                }
                job->valid = false;
                job->frame_yuyv_size = 0U;
                continue;
            }

            int publish_result_index = -1;
            {
                std::lock_guard<std::mutex> lock(g_target_async_mutex);
                publish_result_index = target_async_select_publish_result_index_locked();
                g_target_async_result_buffers[publish_result_index].valid = false;
            }

            perf_stage_accumulator target_perf{};
            const auto target_begin = std::chrono::steady_clock::now();
            TargetAsyncAiResult ai_result{};
            const auto detect_begin = std::chrono::steady_clock::now();
            Red_Target_t result = Find_Target_Board_From_YUYV(
                job->frame_yuyv,
                job->frame_yuyv_size,
                job->frame_stride_bytes,
                job->frame_width,
                job->frame_height,
                &job->lane_snapshot,
                nullptr,
                true);
            perf_stage_accumulator_add(
                target_perf,
                PERF_STAGE_TARGET_FIND_BOARD,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - detect_begin).count());

            if (kTargetAiLockEnabled && try_use_locked_target_ai_result(&ai_result))
            {
                // 分类已经锁定后，仅复用锁定结果，不再触发新的模型推理。
            }
            else if (result.found && result.target_roi_valid)
            {
                // ROI 有效时才值得做 AI 分类，否则只保留几何检测结果。
                const uint64_t now_ms = monotonic_time_ms();
                if (!try_reuse_target_ai_result(job->frame_id, now_ms, &ai_result))
                {
                    ai_result.attempted = true;
                    ai_result.reused_last = false;
                    ai_result.source_frame_id = job->frame_id;
                    ai_result.classification = TinyClassifier_ClassifyRgb(
                        result.target_roi_rgb,
                        static_cast<int>(result.target_roi_width),
                        static_cast<int>(result.target_roi_height));
                    perf_stage_accumulator_add(
                        target_perf,
                        PERF_STAGE_TARGET_AI_PREPROCESS,
                        ai_result.classification.preprocess_ms);
                    perf_stage_accumulator_add(
                        target_perf,
                        PERF_STAGE_TARGET_AI_INFER,
                        ai_result.classification.infer_ms);
                    perf_stage_accumulator_add(
                        target_perf,
                        PERF_STAGE_TARGET_AI_TOTAL,
                        ai_result.classification.total_ms);
                    g_target_async_last_ai_result = ai_result;
                    g_target_async_has_last_ai_result = true;
                    g_target_async_last_ai_infer_time_ms = now_ms;
                }
            }
            if (kTargetAiLockEnabled)
            {
                update_target_ai_lock_state(job->frame_id, ai_result);
            }

            const auto save_crop_begin = std::chrono::steady_clock::now();
            maybe_save_target_crop_image(result, ai_result, job->frame_id);
            perf_stage_accumulator_add(
                target_perf,
                PERF_STAGE_TARGET_SAVE_CROP,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - save_crop_begin).count());

            const auto dump_begin = std::chrono::steady_clock::now();
            maybe_dump_target_debug_artifacts(*job, result);
            perf_stage_accumulator_add(
                target_perf,
                PERF_STAGE_TARGET_DEBUG_DUMP,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dump_begin).count());
            perf_stage_accumulator_add(
                target_perf,
                PERF_STAGE_TARGET_TOTAL,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - target_begin).count());
            perf_profile_commit(target_perf);

            TargetAsyncResult &publish_result = g_target_async_result_buffers[publish_result_index];
            publish_result.frame_id = job->frame_id;
            publish_result.result = result;
            publish_result.ai = ai_result;
            publish_result.valid = true;

            {
                std::lock_guard<std::mutex> lock(g_target_async_mutex);
                if (g_target_async_processing_index == job_index)
                {
                    g_target_async_processing_index = -1;
                }
                job->valid = false;
                job->frame_yuyv_size = 0U;
                if (publish_result_index >= 0)
                {
                    // 最新结果始终覆盖旧结果；图像线程只取“最近一次完成”的结果。
                    g_target_async_latest_result_index = publish_result_index;
                }
            }
        }
    }

    /**
     * 实现说明：
     * 1. 确保异步目标检测线程已经启动。
     * 2. 多次调用时只会真正创建一次线程，后续直接返回。
     */
    void ensure_target_async_worker_started()
    {
        if (g_target_async_worker_ready.load(std::memory_order_acquire))
        {
            return;
        }
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        if (g_target_async_worker_started)
        {
            g_target_async_worker_ready.store(true, std::memory_order_release);
            return;
        }
        g_target_async_worker_stop = false;
        g_target_async_worker = std::thread(target_async_worker_loop);
        g_target_async_worker_started = true;
        g_target_async_worker_ready.store(true, std::memory_order_release);
    }

    /**
     * 实现说明：
     * 1. 清空目标检测、绕行和 AI 发布相关的全局运行状态。
     * 2. 用于系统复位或检测流程重启时回到一个干净起点。
     */
    void clear_target_state()
    {
        target_state = TARGET_NONE;
        target_scan_lock_active = false;
        current_steer_error = 0.0f;
        g_target_detect_stable_frames = 0;
        g_target_lost_frames = 0;
        clear_target_ai_lock_state("reset");
        clear_runtime_bypass_state(true);
        target_red_x = 0;
        target_red_y = 0;
        target_red_w = 0;
        target_red_h = 0;
        debug_target_found = false;
        debug_roi_x = 0;
        debug_roi_y = 0;
        debug_roi_w = 0;
        clear_target_ai_globals();
        g_target_async_has_last_ai_result = false;
        g_target_async_last_ai_result = TargetAsyncAiResult{};
        g_target_async_last_ai_infer_time_ms = 0U;
        target_view_frame_id = 0U;
        target_view_roi_valid = false;
        target_view_roi_width = 0;
        target_view_roi_height = 0;
        std::memset(target_view_roi_rgb, 0, sizeof(target_view_roi_rgb));
        std::memset(target_view_roi_gray, 0, sizeof(target_view_roi_gray));
        for (TargetAsyncResult &result : g_target_async_result_buffers)
        {
            result.valid = false;
        }
        g_target_async_latest_result_index = -1;
        g_target_async_reading_result_index = -1;
        if (kTargetPublishMaskToGlobal)
        {
            std::memset(final_cv_mask, 0, sizeof(final_cv_mask));
        }
    }
}

/**
 * 实现说明：
 * 1. 根据上下文推断，预留给盲绕路径初始化逻辑。
 * 2. 当前实现为空，不修改任何状态。
 */
void Init_Bypass_Path(void)
{
}

/**
 * 实现说明：
 * 1. 根据上下文推断，预留给盲绕路径记录逻辑。
 * 2. 当前版本仅保留接口，未写入任何路径点。
 */
void Record_Path_Node(float)
{
}

/**
 * 实现说明：
 * 1. 实现目标绕行状态机，负责在 FOUND、BYPASS、PASSING、DONE 等状态间切换。
 * 2. 同步维护目标可见性、稳定帧数、丢失帧数、退出编码器门槛和绕行方向等全局信息。
 * 3. 遇到圆环或十字等特殊元素时会主动退出目标逻辑，避免两个状态机互相干扰。
 * 副作用：
 * 会更新大量目标绕行相关全局变量，是本模块的核心控制入口。
 */
void check_target_logic(void)
{
    const bool special_element_active =
        (circle_type != CIRCLE_NONE) ||
        (cross_type != CROSS_NONE);
    if (special_element_active)
    {
        target_state = TARGET_NONE;
        g_target_detect_stable_frames = 0;
        g_target_lost_frames = 0;
        clear_target_ai_lock_state("special_element");
        clear_runtime_bypass_state(true);
        return;
    }

    current_steer_error = pure_angle;
    const bool target_visible =
        target_scan_lock_active &&
        (target_red_w > 0) &&
        (target_red_h > 0);

    if (target_visible)
    {
        g_target_detect_stable_frames = std::min(g_target_detect_stable_frames + 1, 1000);
        g_target_lost_frames = 0;
    }
    else
    {
        g_target_detect_stable_frames = 0;
        g_target_lost_frames = std::min(g_target_lost_frames + 1, 1000);
    }

    if (kTargetDetectOnlyDebug)
    {
        target_state = target_visible ? TARGET_FOUND : TARGET_NONE;
        target_override_track_type = -1;
        target_shift_offset = 0.0f;
        target_is_blind_passing = false;
        target_blind_guide = 0.0f;
        bypass_mode = BYPASS_MODE_NONE;
        bypass_turn_dir = BYPASS_TURN_NONE;
        bypass_curve_side = CURVE_SIDE_UNKNOWN;
        bypass_exit_red_lost = false;
        bypass_exit_encoder_ready = false;
        bypass_curve_scan_widen_active = false;
        bypass_fast_steer_boost_active = false;
        bypass_fast_steer_boost_applied = 0.0f;
        bypass_centerline_rule = TARGET_CENTERLINE_RULE_NORMAL;
        bypass_centerline_valid = false;
        g_target_bypass_start_encoder = 0;
        g_target_bypass_start_encoder_valid = false;
        target_debug_enc_diff = 0;
        g_target_done_hold_frames = 0;
        g_target_fast_steer_boost_ticks = 0;
        g_target_fast_steer_boost_viewer_hold_frames = 0;
        g_target_fast_steer_boost_viewer_value = 0.0f;
        return;
    }

    if (!target_visible && (target_state == TARGET_NONE))
    {
        clear_runtime_bypass_state(true);
        return;
    }

    if (g_target_fast_steer_boost_viewer_hold_frames > 0)
    {
        --g_target_fast_steer_boost_viewer_hold_frames;
    }
    refresh_fast_steer_boost_metadata_state();

    if ((target_state == TARGET_NONE) && target_visible)
    {
        target_state = TARGET_FOUND;
    }

    const target_bypass_mode_e requested_mode =
        (fabsf(current_steer_error) > straight_curve_error_threshold)
            ? BYPASS_MODE_CURVE
            : BYPASS_MODE_STRAIGHT;
    bypass_mode = static_cast<int32_t>(requested_mode);

    const target_bypass_turn_dir_e resolved_turn_dir = resolve_bypass_turn_dir();
    const target_bypass_turn_dir_e active_turn_dir =
        static_cast<target_bypass_turn_dir_e>(bypass_turn_dir);
    if ((bypass_turn_dir == BYPASS_TURN_NONE) && (resolved_turn_dir != BYPASS_TURN_NONE))
    {
        bypass_turn_dir = static_cast<int32_t>(resolved_turn_dir);
        g_target_active_direction = static_cast<int>(resolved_turn_dir);
    }

    if ((target_state == TARGET_CURVE_BYPASS || target_state == TARGET_PASSING) &&
        (bypass_curve_side != CURVE_SIDE_UNKNOWN))
    {
        // 保持最近一次稳定弯侧，避免弯道绕行中途因瞬时几何抖动退回 UNKNOWN。
    }
    else if (requested_mode != BYPASS_MODE_CURVE)
    {
        bypass_curve_side = CURVE_SIDE_UNKNOWN;
    }

    const bool bypass_state_active = target_bypass_is_active();
    const bool first_target_lost_frame =
        bypass_state_active &&
        !target_visible &&
        (g_target_lost_frames == 1);
    if (bypass_state_active && !g_target_bypass_start_encoder_valid)
    {
        g_target_bypass_start_encoder = total_encoder;
        g_target_bypass_start_encoder_valid = true;
    }
    else if (!bypass_state_active)
    {
        g_target_bypass_start_encoder = 0;
        g_target_bypass_start_encoder_valid = false;
    }
    if (g_target_bypass_start_encoder_valid)
    {
        target_debug_enc_diff = static_cast<int32_t>(total_encoder - g_target_bypass_start_encoder);
    }
    else
    {
        target_debug_enc_diff = 0;
    }
    bypass_exit_red_lost =
        (target_state == TARGET_PASSING) ||
        first_target_lost_frame;
    bypass_exit_encoder_ready =
        g_target_bypass_start_encoder_valid &&
        (target_debug_enc_diff >= bypass_exit_encoder_threshold);
    bypass_curve_scan_widen_active =
        (target_state == TARGET_CURVE_BYPASS) || ((target_state == TARGET_PASSING) && (bypass_mode == BYPASS_MODE_CURVE));

    switch (target_state)
    {
    case TARGET_NONE:
        clear_runtime_bypass_state(true);
        break;

    case TARGET_FOUND:
        if (!target_visible && (g_target_lost_frames > kTargetLostFramesTolerance))
        {
            target_state = TARGET_NONE;
            clear_target_ai_lock_state("target_lost");
            clear_runtime_bypass_state(true);
            break;
        }
        target_override_track_type = -1;
        target_shift_offset = 0.0f;
        target_is_blind_passing = false;
        target_blind_guide = 0.0f;
        bypass_centerline_rule = TARGET_CENTERLINE_RULE_NORMAL;
        bypass_centerline_valid = false;
        if (target_visible && (g_target_detect_stable_frames >= kTargetDetectStableFramesRequired) &&
            (resolved_turn_dir != BYPASS_TURN_NONE))
        {
            bypass_turn_dir = static_cast<int32_t>(resolved_turn_dir);
            g_target_active_direction = static_cast<int>(resolved_turn_dir);
            if (requested_mode == BYPASS_MODE_STRAIGHT)
            {
                target_state = TARGET_STRAIGHT_BYPASS;
                g_target_bypass_start_encoder = total_encoder;
                g_target_bypass_start_encoder_valid = true;
                target_debug_enc_diff = 0;
                clear_target_detection_latch();
                target_override_track_type = legacy_override_track_code(resolved_turn_dir);
                arm_fast_steer_boost();
            }
            else
            {
                target_state = TARGET_CURVE_BYPASS;
                g_target_bypass_start_encoder = total_encoder;
                g_target_bypass_start_encoder_valid = true;
                target_debug_enc_diff = 0;
                clear_target_detection_latch();
                target_override_track_type = legacy_override_track_code(resolved_turn_dir);
                arm_fast_steer_boost();
            }
        }
        break;

    case TARGET_STRAIGHT_BYPASS:
        bypass_mode = BYPASS_MODE_STRAIGHT;
        target_override_track_type = legacy_override_track_code(active_turn_dir);
        target_is_blind_passing = false;
        target_blind_guide = 0.0f;
        if (bypass_exit_encoder_ready)
        {
            target_state = TARGET_DONE;
            g_target_done_hold_frames = kTargetDoneHoldFrames;
        }
        break;

    case TARGET_CURVE_BYPASS:
        bypass_mode = BYPASS_MODE_CURVE;
        target_override_track_type = legacy_override_track_code(active_turn_dir);
        target_is_blind_passing = false;
        target_blind_guide = 0.0f;
        if (bypass_exit_encoder_ready)
        {
            target_state = TARGET_DONE;
            g_target_done_hold_frames = kTargetDoneHoldFrames;
        }
        break;

    case TARGET_PASSING:
        target_override_track_type = legacy_override_track_code(active_turn_dir);
        target_is_blind_passing = false;
        target_blind_guide = 0.0f;
        if (bypass_exit_encoder_ready)
        {
            target_state = TARGET_DONE;
            g_target_done_hold_frames = kTargetDoneHoldFrames;
        }
        break;

    case TARGET_DONE:
        target_override_track_type = -1;
        target_shift_offset = 0.0f;
        target_is_blind_passing = false;
        target_blind_guide = 0.0f;
        bypass_curve_scan_widen_active = false;
        bypass_fast_steer_boost_active = false;
        bypass_fast_steer_boost_applied = 0.0f;
        if (g_target_done_hold_frames > 0)
        {
            --g_target_done_hold_frames;
        }
        else
        {
            target_state = TARGET_NONE;
            g_target_detect_stable_frames = 0;
            g_target_lost_frames = 0;
            clear_target_ai_lock_state("bypass_complete");
            clear_runtime_bypass_state(true);
        }
        break;
    }

    maybe_log_target_exit_status(target_visible);
}

/**
 * 实现说明：
 * 1. 统一复位目标状态机与单帧检测器内部状态。
 * 2. 适合在模式切换或异常恢复时一次性调用。
 */
void target_reset(void)
{
    clear_target_state();
    Reset_Target_Board_Detector_State();
}

/**
 * 实现说明：
 * 1. 在快速转向窗口内返回一次性的附加转向命令。
 * 2. 功能关闭、窗口耗尽或方向未知时都会返回 0。
 */
float target_take_fast_steer_boost_command(void)
{
    if (!kTargetEnableFastSteerBoost)
    {
        return 0.0f;
    }

    if ((g_target_fast_steer_boost_ticks <= 0) || (bypass_turn_dir == BYPASS_TURN_NONE))
    {
        return 0.0f;
    }

    --g_target_fast_steer_boost_ticks;
    const float signed_boost =
        (bypass_turn_dir == BYPASS_TURN_LEFT) ? -bypass_fast_steer_boost : bypass_fast_steer_boost;
    return signed_boost;
}

/**
 * 实现说明：
 * 1. 拍下当前帧对应的赛道几何快照，供后台检测线程异步使用。
 * 2. 这样即使检测结果稍后才返回，也能仍然对应提交时那一帧的边线与透视矩阵。
 */
void target_capture_lane_snapshot(TargetDetectorLaneSnapshot *snapshot)
{
    if (nullptr == snapshot)
    {
        return;
    }
    // 拍下当前帧对应的赛道几何快照，供后台线程使用。
    // 这样即使目标检测稍后才完成，也能用到与该帧匹配的边线数据。
    snapshot->ipts0_num = copy_lane_points_for_target_snapshot(
        snapshot->ipts0,
        MT9V03X_HH,
        ipts0,
        ipts0_num);
    snapshot->ipts1_num = copy_lane_points_for_target_snapshot(
        snapshot->ipts1,
        MT9V03X_HH,
        ipts1,
        ipts1_num);
    snapshot->effective_image_height = image_get_effective_image_height();
    snapshot->effective_bottom_row = image_get_effective_bottom_row();
    snapshot->crop_bottom_rows = image_get_bottom_crop_rows();
    std::memcpy(snapshot->rot, rot, sizeof(snapshot->rot));
    std::memcpy(snapshot->inv_rot, inv_rot, sizeof(snapshot->inv_rot));
}

/**
 * 实现说明：
 * 1. 由图像线程提交一帧异步目标检测任务。
 * 2. 只负责复制图像与赛道快照并发布给后台线程，不在前台做真正识别。
 * 3. 若缓冲区已满则直接丢弃当前检测请求，优先保障主循迹实时性。
 */
void target_submit_async_detection(
    uint32_t frame_id,
    const uint8_t *frame_yuyv,
    size_t frame_yuyv_size,
    uint32_t frame_stride_bytes,
    uint32_t frame_width,
    uint32_t frame_height,
    const TargetDetectorLaneSnapshot *snapshot,
    perf_stage_accumulator *perf_acc)
{
    if ((nullptr == frame_yuyv) ||
        (0U == frame_yuyv_size) ||
        (frame_yuyv_size > kTargetAsyncMaxFrameBytes) ||
        (nullptr == snapshot))
    {
        return;
    }

    // 图像线程只负责投递任务，不在这里做真正检测，
    // 这样主循迹帧率不会被红色目标识别拖慢。
    const auto submit_begin = std::chrono::steady_clock::now();

    ensure_target_async_worker_started();

    TargetAsyncJob *write_job = nullptr;
    const auto prepare_begin = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        write_job = target_async_select_write_job_locked();
    }
    if (nullptr != perf_acc)
    {
        perf_stage_accumulator_add(
            *perf_acc,
            PERF_STAGE_IMAGE_TARGET_SUBMIT_PREPARE,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prepare_begin).count());
    }
    if (nullptr == write_job)
    {
        // 缓冲都占满时，宁可丢掉本帧目标检测，也不阻塞主图像线程。
        return;
    }

    write_job->frame_id = frame_id;
    write_job->frame_yuyv_size = frame_yuyv_size;
    write_job->frame_stride_bytes = frame_stride_bytes;
    write_job->frame_width = frame_width;
    write_job->frame_height = frame_height;
    write_job->valid = false;

    const auto copy_frame_begin = std::chrono::steady_clock::now();
    std::memcpy(write_job->frame_yuyv, frame_yuyv, frame_yuyv_size);
    if (nullptr != perf_acc)
    {
        perf_stage_accumulator_add(
            *perf_acc,
            PERF_STAGE_IMAGE_TARGET_SUBMIT_FRAME_COPY,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copy_frame_begin).count());
    }

    const auto copy_snapshot_begin = std::chrono::steady_clock::now();
    write_job->lane_snapshot.ipts0_num = snapshot->ipts0_num;
    write_job->lane_snapshot.ipts1_num = snapshot->ipts1_num;
    write_job->lane_snapshot.effective_image_height = snapshot->effective_image_height;
    write_job->lane_snapshot.effective_bottom_row = snapshot->effective_bottom_row;
    write_job->lane_snapshot.crop_bottom_rows = snapshot->crop_bottom_rows;
    if (snapshot->ipts0_num > 0)
    {
        std::memcpy(
            write_job->lane_snapshot.ipts0,
            snapshot->ipts0,
            static_cast<size_t>(snapshot->ipts0_num) * sizeof(write_job->lane_snapshot.ipts0[0]));
    }
    if (snapshot->ipts1_num > 0)
    {
        std::memcpy(
            write_job->lane_snapshot.ipts1,
            snapshot->ipts1,
            static_cast<size_t>(snapshot->ipts1_num) * sizeof(write_job->lane_snapshot.ipts1[0]));
    }
    std::memcpy(write_job->lane_snapshot.rot, snapshot->rot, sizeof(write_job->lane_snapshot.rot));
    std::memcpy(write_job->lane_snapshot.inv_rot, snapshot->inv_rot, sizeof(write_job->lane_snapshot.inv_rot));
    if (nullptr != perf_acc)
    {
        perf_stage_accumulator_add(
            *perf_acc,
            PERF_STAGE_IMAGE_TARGET_SUBMIT_SNAPSHOT_COPY,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copy_snapshot_begin).count());
    }

    const auto publish_begin = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        write_job->valid = true;
        g_target_async_pending_job = write_job;
    }
    if (nullptr != perf_acc)
    {
        perf_stage_accumulator_add(
            *perf_acc,
            PERF_STAGE_IMAGE_TARGET_SUBMIT_PUBLISH,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - publish_begin).count());
        perf_stage_accumulator_add(
            *perf_acc,
            PERF_STAGE_IMAGE_TARGET_SUBMIT_ASYNC_DETECTION,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit_begin).count());
    }
    g_target_async_cv.notify_one();
}

/**
 * 实现说明：
 * 1. 轮询后台线程是否产出新结果。
 * 2. 一旦拿到尚未应用的最新结果，就同步日志、目标框和 AI 状态到全局变量。
 */
void target_poll_async_detection(void)
{
    const TargetAsyncResult *async_result = nullptr;
    int reading_result_index = -1;
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        reading_result_index = g_target_async_latest_result_index;
        if (reading_result_index < 0)
        {
            return;
        }
        async_result = &g_target_async_result_buffers[reading_result_index];
        if ((nullptr == async_result) ||
            !async_result->valid ||
            (async_result->frame_id == g_target_async_last_applied_frame_id))
        {
            return;
        }
        g_target_async_reading_result_index = reading_result_index;
        g_target_async_last_applied_frame_id = async_result->frame_id;
    }
    if (target_bypass_is_active())
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        if (g_target_async_reading_result_index == reading_result_index)
        {
            g_target_async_reading_result_index = -1;
        }
        return;
    }
    // 到这里才真正让后台线程结果“生效”到系统全局状态。
    maybe_log_target_ai_result(async_result->frame_id, async_result->ai);
    apply_target_detection_result(
        async_result->frame_id,
        async_result->result,
        &async_result->ai);
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        if (g_target_async_reading_result_index == reading_result_index)
        {
            g_target_async_reading_result_index = -1;
        }
    }
}

/**
 * 实现说明：
 * 1. 停止异步检测线程并清空任务/结果缓冲。
 * 2. 会等待后台线程安全退出，确保没有悬挂工作继续访问旧缓冲。
 */
void target_stop_async_detection(void)
{
    std::thread worker_to_join;
    {
        std::lock_guard<std::mutex> lock(g_target_async_mutex);
        if (!g_target_async_worker_started)
        {
            return;
        }
        g_target_async_worker_stop = true;
        worker_to_join = std::move(g_target_async_worker);
        g_target_async_worker_started = false;
        g_target_async_worker_ready.store(false, std::memory_order_release);
        g_target_async_pending_job = nullptr;
        g_target_async_processing_index = -1;
        for (TargetAsyncJob &job : g_target_async_job_buffers)
        {
            job.valid = false;
            job.frame_yuyv_size = 0U;
        }
        for (TargetAsyncResult &result : g_target_async_result_buffers)
        {
            result.valid = false;
        }
        g_target_async_latest_result_index = -1;
        g_target_async_reading_result_index = -1;
        g_target_async_last_applied_frame_id = 0;
        g_target_async_has_last_ai_result = false;
        g_target_async_last_ai_result = TargetAsyncAiResult{};
        g_target_async_last_ai_infer_time_ms = 0U;
    }
    g_target_async_cv.notify_all();
    if (worker_to_join.joinable())
    {
        worker_to_join.join();
    }
}

/**
 * 实现说明：
 * 1. 设置下一次调试导出的文件名前缀。
 * 2. 非空前缀会同时把“待导出”标志位置为真。
 */
void target_set_debug_dump_prefix(const char *prefix)
{
    std::lock_guard<std::mutex> lock(g_target_async_mutex);
    g_target_debug_dump_prefix = (nullptr != prefix) ? prefix : "";
    g_target_debug_dump_pending = !g_target_debug_dump_prefix.empty();
}

/**
 * 实现说明：
 * 1. 开启或关闭目标样本采集。
 * 2. 每次切换都会重置采集计数、时间戳和完成标志。
 */
void target_set_sample_capture_enabled(bool enabled)
{
    g_target_sample_capture_enabled.store(enabled, std::memory_order_relaxed);
    g_target_sample_detection_counter.store(0U, std::memory_order_relaxed);
    g_target_sample_saved_image_count.store(0U, std::memory_order_relaxed);
    g_target_sample_last_save_ms.store(0U, std::memory_order_relaxed);
    g_target_sample_capture_completed.store(false, std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 设置每隔多少次检测结果保存一张样本图。
 * 2. 传入 0 时会自动夹到 1，避免除零和“永不保存”歧义。
 */
void target_set_sample_capture_step(uint32_t every_n_detections)
{
    g_target_sample_capture_every_n.store(
        std::max(1U, every_n_detections),
        std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 设置相邻两次样本保存之间的最小时间间隔。
 * 2. 为 0 时表示不做时间节流。
 */
void target_set_sample_capture_interval_ms(uint32_t interval_ms)
{
    g_target_sample_capture_interval_ms.store(interval_ms, std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 设置样本采集允许保存的最大图片数。
 * 2. 为 0 时表示不限制总量。
 */
void target_set_sample_capture_max_images(uint32_t max_images)
{
    g_target_sample_capture_max_images.store(max_images, std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 设置样本保存时使用的人工标签目录名。
 * 2. 空字符串会退回默认标签，避免生成匿名目录。
 */
void target_set_sample_capture_label(const char *label)
{
    if ((nullptr == label) || ('\0' == label[0]))
    {
        g_target_sample_capture_label = kTargetCaptureLabelDefault;
        return;
    }
    g_target_sample_capture_label = label;
}

void target_set_sample_capture_paused(bool paused)
{
    g_target_sample_capture_paused.store(paused, std::memory_order_relaxed);
}

bool target_is_sample_capture_paused(void)
{
    return g_target_sample_capture_paused.load(std::memory_order_relaxed);
}

void target_reset_sample_capture_count(void)
{
    g_target_sample_saved_image_count.store(0U, std::memory_order_relaxed);
    g_target_sample_detection_counter.store(0U, std::memory_order_relaxed);
    g_target_sample_last_save_ms.store(0U, std::memory_order_relaxed);
    g_target_sample_capture_completed.store(false, std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 控制样本采集日志输出是使用紧凑模式还是详细模式。
 * 2. 只影响日志格式，不影响文件保存行为。
 */
void target_set_sample_capture_compact_log(bool enabled)
{
    g_target_sample_capture_compact_log.store(enabled, std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 设置 AI 分类最小推理间隔。
 * 2. 大于 0 时允许在间隔窗口内复用上一帧 AI 结果。
 */
void target_set_ai_interval_ms(uint32_t interval_ms)
{
    g_target_ai_interval_ms.store(interval_ms, std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 读取当前 AI 最小推理间隔配置。
 * 2. 供调试或上位机控制接口查询。
 */
uint32_t target_get_ai_interval_ms(void)
{
    return g_target_ai_interval_ms.load(std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 返回样本采集功能当前是否启用。
 * 2. 只是读取原子开关，不附带额外同步。
 */
bool target_is_sample_capture_enabled(void)
{
    return g_target_sample_capture_enabled.load(std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 返回样本采集是否已经达到设定上限。
 * 2. 该状态由保存流程在达到条件时异步置位。
 */
bool target_is_sample_capture_complete(void)
{
    return g_target_sample_capture_completed.load(std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 返回当前配置的“每 N 次检测保存一次”步长。
 * 2. 供外部调试界面显示采样策略。
 */
uint32_t target_get_sample_capture_step(void)
{
    return g_target_sample_capture_every_n.load(std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 返回样本采集的最小保存时间间隔。
 * 2. 值为毫秒。
 */
uint32_t target_get_sample_capture_interval_ms(void)
{
    return g_target_sample_capture_interval_ms.load(std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 返回样本采集允许保存的最大数量配置。
 * 2. 0 代表不限制。
 */
uint32_t target_get_sample_capture_max_images(void)
{
    return g_target_sample_capture_max_images.load(std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 返回当前已经成功保存的样本图片数量。
 * 2. 供上位机或日志模块实时展示采集进度。
 */
uint32_t target_get_sample_capture_saved_count(void)
{
    return g_target_sample_saved_image_count.load(std::memory_order_relaxed);
}
