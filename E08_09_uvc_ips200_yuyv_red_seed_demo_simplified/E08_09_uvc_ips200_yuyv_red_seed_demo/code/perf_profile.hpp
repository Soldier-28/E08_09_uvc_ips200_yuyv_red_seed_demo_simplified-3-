#ifndef _PERF_PROFILE_HPP_
#define _PERF_PROFILE_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>

enum perf_stage_id : uint32_t
{
    PERF_STAGE_IMAGE_TOTAL = 0,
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
    PERF_STAGE_IMAGE_TARGET_SUBMIT_PREPARE,
    PERF_STAGE_IMAGE_TARGET_SUBMIT_FRAME_COPY,
    PERF_STAGE_IMAGE_TARGET_SUBMIT_SNAPSHOT_COPY,
    PERF_STAGE_IMAGE_TARGET_SUBMIT_PUBLISH,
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
    PERF_STAGE_IMAGE_STAGE_GLUE,
    PERF_STAGE_TARGET_TOTAL,
    PERF_STAGE_TARGET_FIND_BOARD,
    PERF_STAGE_TARGET_LANE_PRECOMPUTE,
    PERF_STAGE_TARGET_SEED_SEARCH,
    PERF_STAGE_TARGET_COMPONENT_BFS,
    PERF_STAGE_TARGET_PCA,
    PERF_STAGE_TARGET_GEOMETRY,
    PERF_STAGE_TARGET_CROP_SAMPLE,
    PERF_STAGE_TARGET_CROP_SHARPEN,
    PERF_STAGE_TARGET_AI_PREPROCESS,
    PERF_STAGE_TARGET_AI_INFER,
    PERF_STAGE_TARGET_AI_TOTAL,
    PERF_STAGE_TARGET_SAVE_CROP,
    PERF_STAGE_TARGET_DEBUG_DUMP,
    PERF_STAGE_MAIN_WAIT_REFRESH,
    PERF_STAGE_MAIN_GET_ENCODED_PTR,
    PERF_STAGE_MAIN_SEND_JPG,
    PERF_STAGE_MAIN_SEND_META,
    PERF_STAGE_MAIN_LOOP_TOTAL,
    PERF_STAGE_CTRL_TOTAL,
    PERF_STAGE_CTRL_ENCODER_READ,
    PERF_STAGE_CTRL_GYRO_READ,
    PERF_STAGE_CTRL_DYNAMIC_SPEED,
    PERF_STAGE_CTRL_SPEED_PID,
    PERF_STAGE_CTRL_STEER_ANGLE_PID,
    PERF_STAGE_CTRL_STEER_GYRO_PID,
    PERF_STAGE_CTRL_PUBLISH_CONTROL,
    PERF_STAGE_CTRL_MOTOR_OUTPUT,
    PERF_STAGE_COUNT
};

struct perf_stage_counter
{
    uint64_t calls = 0;
    double total_ms = 0.0;
    double max_ms = 0.0;
};

struct perf_profile_snapshot
{
    perf_stage_counter stages[PERF_STAGE_COUNT] = {};
};

struct perf_stage_accumulator
{
    uint32_t calls[PERF_STAGE_COUNT] = {};
    double total_ms[PERF_STAGE_COUNT] = {};
    double max_ms[PERF_STAGE_COUNT] = {};
};

/**
 * 实现说明：
 * 1. 将枚举形式的阶段编号映射为稳定的字符串名称。
 * 2. 名称用于日志、报表与上位机展示，保持跨模块一致。
 * 注意：若传入未知阶段，则返回 `"unknown"` 兜底。
 * 副作用：无。
 */
inline constexpr const char *perf_stage_name(perf_stage_id stage_id)
{
    switch(stage_id)
    {
        case PERF_STAGE_IMAGE_TOTAL:                return "image_total";
        case PERF_STAGE_IMAGE_BGR_DECODE:           return "bgr_decode";
        case PERF_STAGE_IMAGE_GRAY_DECODE:          return "gray_decode";
        case PERF_STAGE_IMAGE_GRAY_COPY:            return "gray_copy";
        case PERF_STAGE_IMAGE_TARGET_POLL_ASYNC_DETECTION:
                                                    return "target_poll_async_detection";
        case PERF_STAGE_IMAGE_START_POINT:          return "start_point";
        case PERF_STAGE_IMAGE_LEFT_SCAN:            return "left_scan";
        case PERF_STAGE_IMAGE_RIGHT_SCAN:           return "right_scan";
        case PERF_STAGE_IMAGE_TARGET_DETECT:        return "target_detect";
        case PERF_STAGE_IMAGE_TARGET_CAPTURE_LANE_SNAPSHOT:
                                                    return "target_capture_lane_snapshot";
        case PERF_STAGE_IMAGE_TARGET_SUBMIT_ASYNC_DETECTION:
                                                    return "target_submit_async_detection";
        case PERF_STAGE_IMAGE_TARGET_SUBMIT_PREPARE:
                                                    return "target_submit_prepare";
        case PERF_STAGE_IMAGE_TARGET_SUBMIT_FRAME_COPY:
                                                    return "target_submit_frame_copy";
        case PERF_STAGE_IMAGE_TARGET_SUBMIT_SNAPSHOT_COPY:
                                                    return "target_submit_snapshot_copy";
        case PERF_STAGE_IMAGE_TARGET_SUBMIT_PUBLISH:
                                                    return "target_submit_publish";
        case PERF_STAGE_IMAGE_ROTATE:               return "rot_img_process";
        case PERF_STAGE_IMAGE_BLUR_LEFT:            return "blur_left";
        case PERF_STAGE_IMAGE_BLUR_RIGHT:           return "blur_right";
        case PERF_STAGE_IMAGE_RESAMPLE_LEFT:        return "resample_left";
        case PERF_STAGE_IMAGE_RESAMPLE_RIGHT:       return "resample_right";
        case PERF_STAGE_IMAGE_ANGLE_LEFT:           return "angle_left";
        case PERF_STAGE_IMAGE_ANGLE_RIGHT:          return "angle_right";
        case PERF_STAGE_IMAGE_NMS_LEFT:             return "nms_left";
        case PERF_STAGE_IMAGE_NMS_RIGHT:            return "nms_right";
        case PERF_STAGE_IMAGE_FIND_CORNERS:         return "find_corners";
        case PERF_STAGE_IMAGE_CHECK_ROAD:           return "check_road";
        case PERF_STAGE_IMAGE_CHECK_CIRCLE:         return "check_circle";
        case PERF_STAGE_IMAGE_CHECK_CROSS:          return "check_cross";
        case PERF_STAGE_IMAGE_RUN_CIRCLE:           return "run_circle";
        case PERF_STAGE_IMAGE_RUN_CROSS:            return "run_cross";
        case PERF_STAGE_IMAGE_GENERATE_CENTER_LINE: return "generate_center_line";
        case PERF_STAGE_IMAGE_CALC_CONTROL_ERROR:   return "calculate_control_error";
        case PERF_STAGE_IMAGE_LCD_DISPLAY:          return "lcd_display";
        case PERF_STAGE_IMAGE_STAGE_GLUE:           return "stage_glue";
        case PERF_STAGE_TARGET_TOTAL:               return "target_total";
        case PERF_STAGE_TARGET_FIND_BOARD:          return "find_target_board";
        case PERF_STAGE_TARGET_LANE_PRECOMPUTE:    return "lane_precompute";
        case PERF_STAGE_TARGET_SEED_SEARCH:        return "seed_search";
        case PERF_STAGE_TARGET_COMPONENT_BFS:      return "component_bfs";
        case PERF_STAGE_TARGET_PCA:                return "pca";
        case PERF_STAGE_TARGET_GEOMETRY:           return "geometry";
        case PERF_STAGE_TARGET_CROP_SAMPLE:        return "crop_sample";
        case PERF_STAGE_TARGET_CROP_SHARPEN:       return "crop_sharpen";
        case PERF_STAGE_TARGET_AI_PREPROCESS:      return "ai_preprocess";
        case PERF_STAGE_TARGET_AI_INFER:           return "ai_infer";
        case PERF_STAGE_TARGET_AI_TOTAL:           return "ai_total";
        case PERF_STAGE_TARGET_SAVE_CROP:           return "save_target_crop";
        case PERF_STAGE_TARGET_DEBUG_DUMP:          return "dump_debug_artifacts";
        case PERF_STAGE_MAIN_WAIT_REFRESH:          return "wait_image_refresh";
        case PERF_STAGE_MAIN_GET_ENCODED_PTR:       return "get_encoded_ptr";
        case PERF_STAGE_MAIN_SEND_JPG:              return "send_mjpg";
        case PERF_STAGE_MAIN_SEND_META:             return "send_metadata";
        case PERF_STAGE_MAIN_LOOP_TOTAL:            return "main_loop_total";
        case PERF_STAGE_CTRL_TOTAL:                 return "control_total";
        case PERF_STAGE_CTRL_ENCODER_READ:          return "encoder_read";
        case PERF_STAGE_CTRL_GYRO_READ:             return "gyro_read";
        case PERF_STAGE_CTRL_DYNAMIC_SPEED:         return "dynamic_speed";
        case PERF_STAGE_CTRL_SPEED_PID:             return "speed_pid";
        case PERF_STAGE_CTRL_STEER_ANGLE_PID:       return "steer_angle_pid";
        case PERF_STAGE_CTRL_STEER_GYRO_PID:        return "steer_gyro_pid";
        case PERF_STAGE_CTRL_PUBLISH_CONTROL:       return "publish_control";
        case PERF_STAGE_CTRL_MOTOR_OUTPUT:          return "motor_output";
        case PERF_STAGE_COUNT:                      break;
    }
    return "unknown";
}

/**
 * 实现说明：
 * 1. 懒加载并返回全局性能统计互斥锁。
 * 2. 所有跨线程提交与快照读取都复用这一把锁。
 * 注意：返回的是单例引用，生命周期贯穿整个进程。
 * 副作用：首次调用时会构造静态互斥锁对象。
 */
inline std::mutex &perf_profile_mutex()
{
    static std::mutex mutex;
    return mutex;
}

/**
 * 实现说明：
 * 1. 提供全局性能快照存储区的单例引用。
 * 2. 图像线程、控制线程和目标检测线程都会把统计值汇总到这里。
 * 注意：访问该存储时应结合 `perf_profile_mutex()` 做同步。
 * 副作用：首次调用时会构造静态快照对象。
 */
inline perf_profile_snapshot &perf_profile_storage()
{
    static perf_profile_snapshot snapshot{};
    return snapshot;
}

/**
 * 实现说明：
 * 1. 把单次阶段耗时累加到线程本地或函数局部的暂存器中。
 * 2. 同时维护调用次数、总耗时与最大耗时，便于稍后统一提交。
 * 注意：该函数本身不加锁，因为设计上用于局部累加阶段。
 * 副作用：会修改传入的 `perf_stage_accumulator`。
 */
inline void perf_stage_accumulator_add(perf_stage_accumulator &acc, perf_stage_id stage_id, double elapsed_ms)
{
    const size_t stage_index = static_cast<size_t>(stage_id);
    acc.calls[stage_index] += 1U;
    acc.total_ms[stage_index] += elapsed_ms;
    acc.max_ms[stage_index] = std::max(acc.max_ms[stage_index], elapsed_ms);
}

/**
 * 实现说明：
 * 1. 加锁后把局部累加器中的各阶段数据合并进全局统计存储。
 * 2. 只处理本轮确实有调用的阶段，避免无效遍历污染结果。
 * 注意：该函数不清空传入累加器，调用方可自行决定其生命周期。
 * 副作用：会更新全局性能统计快照。
 */
inline void perf_profile_commit(const perf_stage_accumulator &acc)
{
    std::lock_guard<std::mutex> lock(perf_profile_mutex());
    perf_profile_snapshot &snapshot = perf_profile_storage();

    for(size_t stage_index = 0; stage_index < static_cast<size_t>(PERF_STAGE_COUNT); ++stage_index)
    {
        if(0U == acc.calls[stage_index])
        {
            continue;
        }

        perf_stage_counter &counter = snapshot.stages[stage_index];
        counter.calls += static_cast<uint64_t>(acc.calls[stage_index]);
        counter.total_ms += acc.total_ms[stage_index];
        counter.max_ms = std::max(counter.max_ms, acc.max_ms[stage_index]);
    }
}

/**
 * 实现说明：
 * 1. 在持锁状态下复制当前全局快照。
 * 2. 随后把全局存储重置为空统计，用于开始下一轮采样窗口。
 * 注意：返回的是值拷贝，因此调用后可在锁外安全读取。
 * 副作用：会清空全局性能统计存储。
 */
inline perf_profile_snapshot perf_profile_take_snapshot_and_reset()
{
    std::lock_guard<std::mutex> lock(perf_profile_mutex());
    perf_profile_snapshot snapshot = perf_profile_storage();
    perf_profile_storage() = perf_profile_snapshot{};
    return snapshot;
}

/**
 * 实现说明：
 * 1. 按阶段编号读取累计调用次数。
 * 2. 该访问是只读计算，不修改任何统计内容。
 * 注意：若调用方需要跨线程一致视图，应先获取快照再读取。
 * 副作用：无。
 */
inline uint64_t perf_stage_calls(const perf_profile_snapshot &snapshot, perf_stage_id stage_id)
{
    return snapshot.stages[static_cast<size_t>(stage_id)].calls;
}

/**
 * 实现说明：
 * 1. 返回指定阶段的累计总耗时。
 * 2. 结果单位为毫秒，便于与平均耗时和占比一起展示。
 * 注意：输入快照应来自同一个采样窗口。
 * 副作用：无。
 */
inline double perf_stage_total_ms(const perf_profile_snapshot &snapshot, perf_stage_id stage_id)
{
    return snapshot.stages[static_cast<size_t>(stage_id)].total_ms;
}

/**
 * 实现说明：
 * 1. 先读取指定阶段的计数器。
 * 2. 若调用次数大于 0，则返回总耗时除以次数得到平均值，否则返回 0。
 * 注意：该平均值基于调用次数而非帧数。
 * 副作用：无。
 */
inline double perf_stage_avg_ms(const perf_profile_snapshot &snapshot, perf_stage_id stage_id)
{
    const perf_stage_counter &counter = snapshot.stages[static_cast<size_t>(stage_id)];
    return (counter.calls > 0U) ? (counter.total_ms / static_cast<double>(counter.calls)) : 0.0;
}

/**
 * 实现说明：
 * 1. 返回指定阶段在当前快照窗口内观测到的最大耗时。
 * 2. 适合用于定位偶发尖峰开销。
 * 注意：若阶段从未被调用，则返回默认的 0。
 * 副作用：无。
 */
inline double perf_stage_max_ms(const perf_profile_snapshot &snapshot, perf_stage_id stage_id)
{
    return snapshot.stages[static_cast<size_t>(stage_id)].max_ms;
}

#endif
