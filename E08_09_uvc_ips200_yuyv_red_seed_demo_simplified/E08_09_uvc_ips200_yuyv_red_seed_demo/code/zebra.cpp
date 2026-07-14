#include "zebra.hpp"

#include "my_headfile.hpp"

#include <atomic>
#include <stdio.h>

#define printf(...) POLL_PRINTF(__VA_ARGS__)

zebra_state_e zebra_state = ZEBRA_NONE;

int zebra_transition_count_max = 0;
int zebra_transition_count_last = 0;
int zebra_stop_dark_count = 0;
int zebra_candidate_frames = 0;
int zebra_cooldown_frames_left = 0;

namespace
{
    constexpr int kZebraFirstPassScanHoldFrames = 18;
    constexpr int kZebraScanRowLegacy = 190;
    constexpr int kZebraScanXStart = 20;
    constexpr int kZebraScanXEnd = 319;
    constexpr int kZebraScanBeginYOffset = 5;
    constexpr int kZebraThresholdBlockWidth = 15;
    constexpr int kZebraThresholdBlockHeight = 5;
    constexpr int kZebraThresholdBias = 2;
    constexpr int kZebraNoiseRunMaxWidth = 2;
    constexpr int kZebraMinRunWidth = 4;
    constexpr int kZebraMaxRunWidth = 36;
    constexpr int kZebraMaxNeighborWidthRatio = 3;
    constexpr int kZebraMinRunStreak = 7;
    constexpr int kZebraMinTransitionCount = 6;
    constexpr int kZebraMinDarkRuns = 3;
    constexpr int kZebraMinBrightRuns = 3;
    constexpr int kZebraMinSpanWidth = 84;
    constexpr int kZebraMinCoverage = 64;
    constexpr int kZebraLogFrameStep = 30;
    constexpr int kZebraReleaseClearFrames = 8;
    constexpr int kZebraStopPassCount = 2;
    constexpr int kZebraMaxRuns = (kZebraScanXEnd - kZebraScanXStart + 1);

    struct zebra_run_t
    {
        bool bright = false;
        int start_x = 0;
        int end_x = 0;
        int width = 0;
    };

    bool g_zebra_initialized = false;
    bool g_zebra_triggered_now = false;
    int g_zebra_valid_run_count = 0;
    int g_zebra_bright_run_count = 0;
    int g_zebra_span_width = 0;
    int g_zebra_last_logged_trigger = -1;
    int g_zebra_log_divider = 0;
    bool g_zebra_event_armed = true;
    int g_zebra_clear_frames = kZebraReleaseClearFrames;
    int g_zebra_pass_count = 0;
    int g_zebra_first_pass_scan_hold_frames = 0;
    bool g_zebra_first_pass_scan_hold_active_this_frame = false;
    std::atomic<bool> g_zebra_stop_latched{false};

    /**
     * 实现说明：
     * 1. 把默认起扫行再向上偏移一段距离，得到斑马线触发后推荐的新起扫目标。
     * 2. 结果会自动适配当前有效底边语义。
     * 注意：该值只在斑马线命中时对外生效。
     * 副作用：无。
     */
    int zebra_scan_begin_y_target()
    {
        return image_map_legacy_bottom_relative_row(BEGIN_Y - kZebraScanBeginYOffset);
    }

    /**
     * 实现说明：
     * 1. 返回用于检测斑马线条纹的固定扫描行。
     * 2. 旧坐标系中的扫描行会先映射到当前 crop 后的有效图像。
     * 注意：检测逻辑默认只在这一行上统计亮暗 run。
     * 副作用：无。
     */
    int zebra_scan_row()
    {
        return image_map_legacy_bottom_relative_row(kZebraScanRowLegacy);
    }

    /**
     * 实现说明：
     * 1. 在给定像素周围取一个局部窗口，计算平均亮度。
     * 2. 再减去全局 `clip_value` 和斑马线偏置，得到本地阈值。
     * 注意：采样使用 `AT_CLIP`，即使靠近边界也不会越界。
     * 副作用：无。
     */
    int zebra_compute_local_threshold(const image_t *img, int x, int y)
    {
        const int half_w = kZebraThresholdBlockWidth / 2;
        const int half_h = kZebraThresholdBlockHeight / 2;
        int sum = 0;
        int count = 0;

        for (int dy = -half_h; dy <= half_h; ++dy)
        {
            for (int dx = -half_w; dx <= half_w; ++dx)
            {
                sum += AT_CLIP(img, x + dx, y + dy);
                ++count;
            }
        }

        if (count <= 0)
        {
            return 0;
        }

        return (sum / count) - (clip_value + kZebraThresholdBias);
    }

    /**
     * 实现说明：
     * 1. 用起止列和亮暗属性填充一个 run 结构。
     * 2. 同步计算 run 宽度，便于后续筛选和合并。
     * 注意：函数假设 `start_x <= end_x`。
     * 副作用：会覆盖传入 run 对象。
     */
    void zebra_fill_run(zebra_run_t &run, bool bright, int start_x, int end_x)
    {
        run.bright = bright;
        run.start_x = start_x;
        run.end_x = end_x;
        run.width = end_x - start_x + 1;
    }

    /**
     * 实现说明：
     * 1. 从 run 数组中移除指定下标元素，并把后续元素整体前移。
     * 2. 同时更新当前 run 总数。
     * 注意：调用方需保证 `remove_index` 在有效范围内。
     * 副作用：会重排 run 数组内容。
     */
    void zebra_remove_run(zebra_run_t runs[], int *run_count, int remove_index)
    {
        for (int index = remove_index; index + 1 < *run_count; ++index)
        {
            runs[index] = runs[index + 1];
        }
        if (*run_count > 0)
        {
            --(*run_count);
        }
    }

    /**
     * 实现说明：
     * 1. 反复扫描 run 列表，把过窄的噪声段并入邻居或直接桥接前后同色段。
     * 2. 这样可以减少单像素闪烁带来的伪条纹，提升斑马线条纹连贯性。
     * 注意：该过程会原地修改数组，并可能多轮迭代直到稳定。
     * 副作用：会改变 `runs` 内容与 `run_count`。
     */
    void zebra_merge_noise_runs(zebra_run_t runs[], int *run_count)
    {
        bool merged = true;
        while (merged && *run_count > 1)
        {
            merged = false;
            for (int index = 0; index < *run_count; ++index)
            {
                if (runs[index].width > kZebraNoiseRunMaxWidth)
                {
                    continue;
                }

                if (0 == index)
                {
                    runs[1].start_x = runs[0].start_x;
                    runs[1].width = runs[1].end_x - runs[1].start_x + 1;
                    zebra_remove_run(runs, run_count, 0);
                    merged = true;
                    break;
                }

                if (index == (*run_count - 1))
                {
                    runs[index - 1].end_x = runs[index].end_x;
                    runs[index - 1].width = runs[index - 1].end_x - runs[index - 1].start_x + 1;
                    zebra_remove_run(runs, run_count, index);
                    merged = true;
                    break;
                }

                if (runs[index - 1].bright == runs[index + 1].bright)
                {
                    runs[index - 1].end_x = runs[index + 1].end_x;
                    runs[index - 1].width = runs[index - 1].end_x - runs[index - 1].start_x + 1;
                    zebra_remove_run(runs, run_count, index + 1);
                    zebra_remove_run(runs, run_count, index);
                    merged = true;
                    break;
                }

                if (runs[index - 1].width >= runs[index + 1].width)
                {
                    runs[index - 1].end_x = runs[index].end_x;
                    runs[index - 1].width = runs[index - 1].end_x - runs[index - 1].start_x + 1;
                    zebra_remove_run(runs, run_count, index);
                }
                else
                {
                    runs[index + 1].start_x = runs[index].start_x;
                    runs[index + 1].width = runs[index + 1].end_x - runs[index + 1].start_x + 1;
                    zebra_remove_run(runs, run_count, index);
                }

                merged = true;
                break;
            }
        }
    }

    /**
     * 实现说明：
     * 1. 沿扫描行从左到右遍历像素，根据局部阈值把亮暗连续区间切分成多个 run。
     * 2. 每当亮暗属性发生切换时就结束当前 run 并开启下一段。
     * 注意：返回的是原始 run 数量，后续通常还要做噪声合并。
     * 副作用：会写满传入的 `runs` 数组前若干项。
     */
    int zebra_build_runs(const image_t *img, zebra_run_t runs[])
    {
        int run_count = 0;
        bool last_bright = false;
        int run_start_x = kZebraScanXStart;
        bool initialized = false;
        const int scan_row = zebra_scan_row();

        for (int x = kZebraScanXStart; x <= kZebraScanXEnd; ++x)
        {
            const int pixel_value = AT_CLIP(img, x, scan_row);
            const int local_threshold = zebra_compute_local_threshold(img, x, scan_row);
            const bool is_bright = pixel_value >= local_threshold;

            if (!initialized)
            {
                last_bright = is_bright;
                run_start_x = x;
                initialized = true;
                continue;
            }

            if (is_bright == last_bright)
            {
                continue;
            }

            zebra_fill_run(runs[run_count++], last_bright, run_start_x, x - 1);
            last_bright = is_bright;
            run_start_x = x;
        }

        if (initialized)
        {
            zebra_fill_run(runs[run_count++], last_bright, run_start_x, kZebraScanXEnd);
        }

        return run_count;
    }

    /**
     * 实现说明：
     * 1. 判断单个 run 的宽度是否落在经验阈值范围内。
     * 2. 太窄通常是噪声，太宽则不符合斑马线条纹特征。
     * 注意：这是 run 级别的基础筛选条件。
     * 副作用：无。
     */
    bool zebra_run_width_valid(const zebra_run_t &run)
    {
        return (run.width >= kZebraMinRunWidth) && (run.width <= kZebraMaxRunWidth);
    }

    /**
     * 实现说明：
     * 1. 比较相邻两个 run 的宽度比例。
     * 2. 只有相对接近的条纹宽度才被视为连续有效结构。
     * 注意：该条件用于抑制宽窄差异过大的伪条纹拼接。
     * 副作用：无。
     */
    bool zebra_neighbor_ratio_valid(const zebra_run_t &lhs, const zebra_run_t &rhs)
    {
        const int shorter = lhs.width < rhs.width ? lhs.width : rhs.width;
        const int longer = lhs.width > rhs.width ? lhs.width : rhs.width;
        return shorter > 0 && longer <= shorter * kZebraMaxNeighborWidthRatio;
    }

    /**
     * 实现说明：
     * 1. 把所有对外暴露的斑马线调试计数器清零。
     * 2. 每帧重新检测前都会先调用，保证调试值只反映当前结果。
     * 注意：该函数不会改变 `g_zebra_initialized`。
     * 副作用：会重置多项全局调试状态。
     */
    void zebra_reset_debug_values(void)
    {
        zebra_transition_count_last = 0;
        zebra_transition_count_max = 0;
        zebra_stop_dark_count = 0;
        zebra_candidate_frames = 0;
        zebra_cooldown_frames_left = 0;
        g_zebra_valid_run_count = 0;
        g_zebra_bright_run_count = 0;
        g_zebra_span_width = 0;
    }

    void zebra_publish_pass_debug_state(void)
    {
        int cooldown_left = 0;
        if (!g_zebra_event_armed)
        {
            cooldown_left = kZebraReleaseClearFrames - g_zebra_clear_frames;
            if (cooldown_left < 0)
            {
                cooldown_left = 0;
            }
        }
        zebra_cooldown_frames_left = cooldown_left;
    }

    void zebra_reset_pass_state(void)
    {
        g_zebra_event_armed = true;
        g_zebra_clear_frames = kZebraReleaseClearFrames;
        g_zebra_pass_count = 0;
        g_zebra_first_pass_scan_hold_frames = 0;
        g_zebra_first_pass_scan_hold_active_this_frame = false;
        g_zebra_stop_latched.store(false, std::memory_order_relaxed);
        zebra_publish_pass_debug_state();
    }

    void zebra_update_pass_state(void)
    {
        if (g_zebra_stop_latched.load(std::memory_order_relaxed))
        {
            g_zebra_first_pass_scan_hold_frames = 0;
            g_zebra_first_pass_scan_hold_active_this_frame = false;
            zebra_publish_pass_debug_state();
            return;
        }

        g_zebra_first_pass_scan_hold_active_this_frame = false;

        if (g_zebra_triggered_now)
        {
            g_zebra_clear_frames = 0;
            if (g_zebra_event_armed)
            {
                ++g_zebra_pass_count;
                g_zebra_event_armed = false;
                const bool should_stop = (g_zebra_pass_count >= kZebraStopPassCount);
                if (g_zebra_pass_count == 1 && !should_stop)
                {
                    g_zebra_first_pass_scan_hold_frames = kZebraFirstPassScanHoldFrames;
                }
                if (should_stop)
                {
                    g_zebra_first_pass_scan_hold_frames = 0;
                    g_zebra_stop_latched.store(true, std::memory_order_relaxed);
                }
                printf("[ZEBRA_EVENT] pass=%d stop=%d\n", g_zebra_pass_count, should_stop ? 1 : 0);
            }
            zebra_publish_pass_debug_state();
            return;
        }

        if (g_zebra_clear_frames < kZebraReleaseClearFrames)
        {
            ++g_zebra_clear_frames;
        }
        if (g_zebra_clear_frames >= kZebraReleaseClearFrames)
        {
            g_zebra_event_armed = true;
        }
        if (g_zebra_first_pass_scan_hold_frames > 0)
        {
            g_zebra_first_pass_scan_hold_active_this_frame = true;
            --g_zebra_first_pass_scan_hold_frames;
        }
        zebra_publish_pass_debug_state();
    }

    /**
     * 实现说明：
     * 1. 根据本帧是否命中斑马线候选更新对外状态枚举。
     * 2. 当前实现只有 `NONE` 和 `TRIGGERED` 两个状态。
     * 注意：状态同步依赖 `g_zebra_triggered_now` 的最新值。
     * 副作用：会更新全局 `zebra_state`。
     */
    void zebra_sync_state(void)
    {
        zebra_state = g_zebra_triggered_now ? ZEBRA_TRIGGERED : ZEBRA_NONE;
    }

    /**
     * 实现说明：
     * 1. 在 run 序列中寻找最长、最稳定的一段亮暗交替条纹链。
     * 2. 统计其转换次数、亮暗段数量、跨度和覆盖宽度，并据此判断是否命中斑马线。
     * 注意：当前触发标准完全基于经验阈值，适合本工程画面和赛道设置。
     * 副作用：会更新大量调试计数器以及 `g_zebra_triggered_now`。
     */
    void zebra_evaluate_runs(const zebra_run_t runs[], int run_count)
    {
        zebra_transition_count_last = (run_count > 0) ? (run_count - 1) : 0;

        int best_run_streak = 0;
        int best_transition_count = 0;
        int best_dark_runs = 0;
        int best_bright_runs = 0;
        int best_span_width = 0;
        int best_coverage = 0;

        int current_run_streak = 0;
        int current_transition_count = 0;
        int current_dark_runs = 0;
        int current_bright_runs = 0;
        int current_span_start = 0;
        int current_span_end = 0;
        int current_coverage = 0;

        for (int index = 0; index < run_count; ++index)
        {
            const bool width_ok = zebra_run_width_valid(runs[index]);
            const bool can_extend =
                width_ok &&
                index > 0 &&
                current_run_streak > 0 &&
                zebra_run_width_valid(runs[index - 1]) &&
                zebra_neighbor_ratio_valid(runs[index - 1], runs[index]);

            if (!width_ok)
            {
                current_run_streak = 0;
                current_transition_count = 0;
                current_dark_runs = 0;
                current_bright_runs = 0;
                current_coverage = 0;
                current_span_start = 0;
                current_span_end = 0;
                continue;
            }

            if (!can_extend)
            {
                current_run_streak = 1;
                current_transition_count = 0;
                current_dark_runs = runs[index].bright ? 0 : 1;
                current_bright_runs = runs[index].bright ? 1 : 0;
                current_coverage = runs[index].width;
                current_span_start = runs[index].start_x;
                current_span_end = runs[index].end_x;
            }
            else
            {
                ++current_run_streak;
                ++current_transition_count;
                current_dark_runs += runs[index].bright ? 0 : 1;
                current_bright_runs += runs[index].bright ? 1 : 0;
                current_coverage += runs[index].width;
                current_span_end = runs[index].end_x;
            }

            const int current_span_width = current_span_end - current_span_start + 1;
            const bool current_better =
                (current_run_streak > best_run_streak) ||
                ((current_run_streak == best_run_streak) && (current_span_width > best_span_width));

            if (current_better)
            {
                best_run_streak = current_run_streak;
                best_transition_count = current_transition_count;
                best_dark_runs = current_dark_runs;
                best_bright_runs = current_bright_runs;
                best_span_width = current_span_width;
                best_coverage = current_coverage;
            }
        }

        zebra_transition_count_max = best_transition_count;
        zebra_stop_dark_count = best_dark_runs;
        zebra_candidate_frames = best_run_streak;
        g_zebra_valid_run_count = best_run_streak;
        g_zebra_bright_run_count = best_bright_runs;
        g_zebra_span_width = best_span_width;

        g_zebra_triggered_now =
            (best_run_streak >= kZebraMinRunStreak) &&
            (best_transition_count >= kZebraMinTransitionCount) &&
            (best_dark_runs >= kZebraMinDarkRuns) &&
            (best_bright_runs >= kZebraMinBrightRuns) &&
            (best_span_width >= kZebraMinSpanWidth) &&
            (best_coverage >= kZebraMinCoverage);
    }

    /**
     * 实现说明：
     * 1. 把内部状态枚举转换为可读字符串。
     * 2. 供日志和调试界面复用。
     * 注意：未知值默认按 `NONE` 处理。
     * 副作用：无。
     */
    const char *zebra_state_name_of(zebra_state_e state)
    {
        switch (state)
        {
        case ZEBRA_TRIGGERED:
            return "TRIGGERED_NOW";
        case ZEBRA_NONE:
        default:
            return "NONE";
        }
    }

    /**
     * 实现说明：
     * 1. 在触发状态变化或达到固定帧间隔时输出一条诊断日志。
     * 2. 日志包含扫描行、run 统计和是否屏蔽圆环等核心信息。
     * 注意：该函数只负责限频打印，不参与业务判断。
     * 副作用：会向标准输出打印调试信息。
     */
    void zebra_log_frame_result(void)
    {
        const int trigger_value = g_zebra_triggered_now ? 1 : 0;
        if (g_zebra_last_logged_trigger != trigger_value || ++g_zebra_log_divider >= kZebraLogFrameStep)
        {
            g_zebra_last_logged_trigger = trigger_value;
            g_zebra_log_divider = 0;
            printf("[ZEBRA] trig=%d scan_row=%d scan_begin=%d raw_trans=%d streak=%d bright=%d dark=%d span=%d block_circle=%d pass=%d stop=%d\n",
                   trigger_value,
                   zebra_scan_row(),
                   zebra_get_line_scan_begin_y(),
                   zebra_transition_count_last,
                   g_zebra_valid_run_count,
                   g_zebra_bright_run_count,
                   zebra_stop_dark_count,
                   g_zebra_span_width,
                   zebra_should_block_new_circle() ? 1 : 0,
                   g_zebra_pass_count,
                   g_zebra_stop_latched.load(std::memory_order_relaxed) ? 1 : 0);
        }
    }
} // namespace

/**
 * 实现说明：
 * 1. 重置斑马线调试值与触发状态。
 * 2. 标记模块已经完成初始化，避免后续查询接口重复初始化。
 * 注意：上电后应至少执行一次。
 * 副作用：会改写全局斑马线状态和日志节流状态。
 */
void zebra_init(void)
{
    zebra_reset_debug_values();
    g_zebra_triggered_now = false;
    zebra_reset_pass_state();
    zebra_sync_state();
    g_zebra_last_logged_trigger = -1;
    g_zebra_log_divider = 0;
    g_zebra_initialized = true;
}

/**
 * 实现说明：
 * 1. 若模块尚未初始化则先补初始化。
 * 2. 然后基于当前灰度图构建 run、合并噪声、评估条纹链，并同步状态与日志。
 * 注意：只有 `img_raw.data` 非空时才真正执行 run 检测。
 * 副作用：会刷新斑马线状态、调试计数器和日志输出。
 */
void zebra_process_frame(void)
{
    if (!g_zebra_initialized)
    {
        zebra_init();
    }

    zebra_reset_debug_values();
    g_zebra_triggered_now = false;

    if (NULL != img_raw.data)
    {
        zebra_run_t runs[kZebraMaxRuns];
        int run_count = zebra_build_runs(&img_raw, runs);
        zebra_merge_noise_runs(runs, &run_count);
        zebra_evaluate_runs(runs, run_count);
    }

    zebra_update_pass_state();
    zebra_sync_state();
    zebra_log_frame_result();
}

/**
 * 实现说明：
 * 1. 预留给图像主链路在正式巡线前更新斑马线相关先验。
 * 2. 当前实现为空函数，表示暂未引入额外预扫描步骤。
 * 注意：保留该接口是为了与主流程调用点保持稳定。
 * 副作用：无。
 */
void zebra_prescan_update(void)
{
}

/**
 * 实现说明：
 * 1. 当前实现直接复用 `zebra_process_frame` 完成完整检测。
 * 2. 保留单独接口是为了与其他元素模块的 check/run 调用节奏一致。
 * 注意：该函数不追加额外状态机逻辑。
 * 副作用：同 `zebra_process_frame`。
 */
void check_zebra(void)
{
    zebra_process_frame();
}

/**
 * 实现说明：
 * 1. 预留给斑马线执行阶段的动作接口。
 * 2. 当前版本没有额外执行逻辑，因此保持空实现。
 * 注意：速度与扫描策略主要由查询接口直接提供。
 * 副作用：无。
 */
void run_zebra(void)
{
}

/**
 * 实现说明：
 * 1. 若模块尚未初始化则先完成初始化。
 * 2. 返回当前帧是否命中斑马线触发。
 * 注意：该值只代表最近一次检测结果。
 * 副作用：首次调用时可能触发初始化。
 */
bool zebra_triggered_now(void)
{
    if (!g_zebra_initialized)
    {
        zebra_init();
    }
    return g_zebra_triggered_now;
}

/**
 * 实现说明：
 * 1. 当前策略下只要本帧触发斑马线，就阻止新的圆环进入。
 * 2. 这样可减少近距离横纹把圆环入口误识别出来。
 * 注意：该互斥策略只覆盖“新触发”，不处理已经在圆环中的状态。
 * 副作用：无。
 */
bool zebra_should_block_new_circle(void)
{
    return zebra_triggered_now();
}

/**
 * 实现说明：
 * 1. 当前实现把“活动中”直接等同于“本帧命中斑马线”。
 * 2. 供其他模块快速判断斑马线是否正在接管策略。
 * 注意：若未来引入多帧保持状态，这里语义可能扩展。
 * 副作用：无。
 */
bool zebra_is_active(void)
{
    return zebra_triggered_now();
}

/**
 * 实现说明：
 * 1. 当前版本暂未实现斑马线减速策略。
 * 2. 因此无论检测结果如何都返回 `false`。
 * 注意：接口保留给后续速度策略扩展。
 * 副作用：无。
 */
bool zebra_should_slow_down(void)
{
    return false;
}

/**
 * 实现说明：
 * 1. 第一条斑马线只记录通过，不触发停车。
 * 2. 第二条斑马线触发后锁存停车请求，直到模块重新初始化。
 * 注意：计数由图像帧去抖状态机维护，控制层只读取结果。
 * 副作用：无。
 */
bool zebra_should_stop(void)
{
    return g_zebra_stop_latched.load(std::memory_order_relaxed);
}

/**
 * 实现说明：
 * 1. 当前版本未给斑马线定义专门的速度目标。
 * 2. 因而返回 0.0f，交由上层自行决定是否忽略该值。
 * 注意：根据上下文推断，该接口当前主要是为后续扩展预留。
 * 副作用：无。
 */
float zebra_get_speed_target(void)
{
    return 0.0f;
}

/**
 * 实现说明：
 * 1. 触发斑马线时返回上提后的专用起扫行。
 * 2. 未触发时则退回常规默认起扫行。
 * 注意：这是斑马线模块目前对图像主链路最直接的影响入口。
 * 副作用：无。
 */
int zebra_get_line_scan_begin_y(void)
{
    return (zebra_triggered_now() || g_zebra_first_pass_scan_hold_active_this_frame) ? zebra_scan_begin_y_target() : image_get_default_scan_begin_y();
}

/**
 * 实现说明：
 * 1. 对外返回当前斑马线状态名称。
 * 2. 字符串由内部辅助函数统一生成。
 * 注意：主要用于调试打印和 viewer。
 * 副作用：无。
 */
const char *zebra_state_name(void)
{
    return zebra_state_name_of(zebra_state);
}

/**
 * 实现说明：
 * 1. 当前扫描只使用单行，因此起始行就是扫描行本身。
 * 2. 该接口用于调试显示检测区域。
 * 注意：若后续扩展为多行扫描，需要同步修改返回语义。
 * 副作用：无。
 */
int zebra_debug_scan_row_start(void)
{
    return zebra_scan_row();
}

/**
 * 实现说明：
 * 1. 当前扫描只使用单行，因此结束行也等于扫描行。
 * 2. 便于 viewer 用统一接口画出扫描范围。
 * 注意：当前返回值与 `zebra_debug_scan_row_start` 相同。
 * 副作用：无。
 */
int zebra_debug_scan_row_end(void)
{
    return zebra_scan_row();
}

/**
 * 实现说明：
 * 1. 当前斑马线检测按单行逐像素扫描，因此步长固定为 1。
 * 2. 暴露该值是为了让调试界面完整展示扫描配置。
 * 注意：目前不是可调参数。
 * 副作用：无。
 */
int zebra_debug_scan_row_step(void)
{
    return 1;
}

/**
 * 实现说明：
 * 1. 当前没有单独停车行，调试上沿用扫描行作为参考。
 * 2. 便于界面在未实现停车逻辑前仍有稳定输出。
 * 注意：返回值不代表真正停车线估计结果。
 * 副作用：无。
 */
int zebra_debug_stop_row(void)
{
    return zebra_scan_row();
}

/**
 * 实现说明：
 * 1. 返回最近一次检测中最长有效条纹链的 run 数。
 * 2. 用于评估斑马线命中置信度。
 * 注意：该值在每帧开始时会被重置。
 * 副作用：无。
 */
int zebra_debug_valid_run_count(void)
{
    return g_zebra_valid_run_count;
}

/**
 * 实现说明：
 * 1. 返回最近一次检测中有效条纹链里的亮段数量。
 * 2. 可辅助判断当前候选是否接近标准斑马线亮暗交替结构。
 * 注意：与 `zebra_debug_valid_run_count` 配合解读更有意义。
 * 副作用：无。
 */
int zebra_debug_bright_run_count(void)
{
    return g_zebra_bright_run_count;
}

/**
 * 实现说明：
 * 1. 返回最近一次最佳条纹链在 x 方向上的总跨度。
 * 2. 宽度越大通常越接近真正横跨赛道的斑马线。
 * 注意：该值来自最佳 run 链而非全部 run 的总和。
 * 副作用：无。
 */
int zebra_debug_span_width(void)
{
    return g_zebra_span_width;
}

/**
 * 实现说明：
 * 1. 当前直接把“候选检测到”与“本帧触发”视为同义。
 * 2. 保留该接口是为了以后区分候选和最终触发状态。
 * 注意：目前返回值与 `zebra_triggered_now` 一致。
 * 副作用：无。
 */
bool zebra_debug_candidate_detected(void)
{
    return zebra_triggered_now();
}

/**
 * 实现说明：
 * 1. 当前尚未引入独立停车判据，因此这里直接复用触发状态。
 * 2. 这样调试界面仍能显示一个稳定布尔量。
 * 注意：其语义并不等价于“车辆必须停车”。
 * 副作用：无。
 */
bool zebra_debug_stop_detected(void)
{
    return zebra_triggered_now();
}
