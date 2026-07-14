/*
 * E08_09 示例主入口。
 *
 * 这个文件只做系统调度：
 * 1. 解析启动参数。
 * 2. 初始化相机、显示、Viewer、目标检测和控制线程。
 * 3. 主线程负责取帧、跑 image_handle()、给上位机发图。
 * 4. 控制线程负责周期执行 Car_Control_Loop()。
 */

#include "my_headfile.hpp"
#include "fast_viewer_bridge.hpp"
#include "MobileNet.hpp"
#include "perf_profile.hpp"
#include "target.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cctype>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
    // 板端最常改的上位机目标配置。
    // 命令行参数会覆盖这里的默认值。
    constexpr const char *VIEWER_IP_DEFAULT = "172.20.10.7";
    // constexpr const char *VIEWER_IP_DEFAULT = "172.20.10.3";
    constexpr uint32_t VIEWER_PORT_DEFAULT = 19091;
    constexpr uint32_t PRINT_INTERVAL_MS = 1000;
    // Keep image cadence high enough for a smoother synced viewer while staying
    // under the measured board-side CPU headroom.
    constexpr uint32_t VIEWER_FRAME_STEP_DEFAULT = 1;
    constexpr std::array<const char *, 6> kCaptureTargetLabels = {
        "ambulance", "armoured", "explosive", "firearms", "first_aid_kit", "telescope"};

    struct system_cpu_sample
    {
        uint64_t total_ticks;
        uint64_t idle_ticks;
        bool valid;
    };

    constexpr std::array<perf_stage_id, 34> kImagePerfStages = {
        PERF_STAGE_IMAGE_TOTAL,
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
    };

    constexpr std::array<perf_stage_id, 14> kTargetPerfStages = {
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
    };

    constexpr std::array<perf_stage_id, 5> kMainPerfStages = {
        PERF_STAGE_MAIN_LOOP_TOTAL,
        PERF_STAGE_MAIN_WAIT_REFRESH,
        PERF_STAGE_MAIN_GET_ENCODED_PTR,
        PERF_STAGE_MAIN_SEND_JPG,
        PERF_STAGE_MAIN_SEND_META,
    };

    constexpr std::array<perf_stage_id, 9> kControlPerfStages = {
        PERF_STAGE_CTRL_TOTAL,
        PERF_STAGE_CTRL_ENCODER_READ,
        PERF_STAGE_CTRL_GYRO_READ,
        PERF_STAGE_CTRL_DYNAMIC_SPEED,
        PERF_STAGE_CTRL_SPEED_PID,
        PERF_STAGE_CTRL_STEER_ANGLE_PID,
        PERF_STAGE_CTRL_STEER_GYRO_PID,
        PERF_STAGE_CTRL_PUBLISH_CONTROL,
        PERF_STAGE_CTRL_MOTOR_OUTPUT,
    };
    constexpr bool kEnableTerminalPerfLog = false;

    volatile sig_atomic_t g_running = 1;

    /**
     * 实现说明：
     * 1. 捕获进程收到的退出信号。
     * 2. 对 SIGINT/SIGTERM 仅设置全局运行标志，让各线程按既有清理流程有序退出。
     * 注意：信号处理函数中保持最小副作用，避免做复杂 I/O。
     * 副作用：会把 `g_running` 置为 0。
     */
    void signal_handler(int signal_value)
    {
        if ((SIGINT == signal_value) || (SIGTERM == signal_value))
        {
            g_running = 0;
        }
    }

    /**
     * 实现说明：
     * 1. 把字符串参数解析成无符号 32 位整数。
     * 2. 通过 `strtoul` 检查空串、非法字符、溢出和解析失败。
     * 注意：解析失败时不会修改输出参数。
     * 副作用：会改写全局 `errno`。
     */
    bool parse_uint32_arg(const char *text, uint32_t &value)
    {
        if ((nullptr == text) || ('\0' == text[0]))
        {
            return false;
        }

        errno = 0;
        char *end_ptr = nullptr;
        const unsigned long parsed_value = std::strtoul(text, &end_ptr, 10);
        if ((0 != errno) || (end_ptr == text) || ('\0' != *end_ptr) || (parsed_value > 0xffffffffUL))
        {
            return false;
        }

        value = static_cast<uint32_t>(parsed_value);
        return true;
    }

    /**
     * 实现说明：
     * 1. 读取当前进程的 CPU 运行时间。
     * 2. 失败时返回 `-1.0`，上层可据此跳过本轮 CPU 占用计算。
     * 注意：这里读取的是进程 CPU 时间，不是墙钟时间。
     * 副作用：无。
     */
    double read_process_cpu_seconds()
    {
        struct timespec ts;
        if (0 != clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts))
        {
            return -1.0;
        }

        return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) / 1000000000.0;
    }

    /**
     * 实现说明：
     * 1. 从 `/proc/stat` 读取系统总 CPU 与空闲 CPU tick。
     * 2. 返回值用于后续两次采样做差，估算整机 CPU 占用率。
     * 注意：读取失败时会返回 `valid=false` 的样本。
     * 副作用：会访问 `/proc/stat`。
     */
    system_cpu_sample read_system_cpu_sample()
    {
        std::ifstream stat_file("/proc/stat");
        if (!stat_file.is_open())
        {
            return {0, 0, false};
        }

        std::string cpu_label;
        uint64_t user = 0;
        uint64_t nice = 0;
        uint64_t system = 0;
        uint64_t idle = 0;
        uint64_t iowait = 0;
        uint64_t irq = 0;
        uint64_t softirq = 0;
        uint64_t steal = 0;
        uint64_t guest = 0;
        uint64_t guest_nice = 0;

        stat_file >> cpu_label >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal >> guest >> guest_nice;
        if ((!stat_file.good() && !stat_file.eof()) || ("cpu" != cpu_label))
        {
            return {0, 0, false};
        }

        const uint64_t total =
            user + nice + system + idle + iowait + irq + softirq + steal + guest + guest_nice;
        const uint64_t idle_total = idle + iowait;

        return {total, idle_total, true};
    }

    /**
     * 实现说明：
     * 1. 先打印某一性能分组的总平均耗时、最大耗时和调用次数。
     * 2. 再遍历该分组下的阶段列表，输出每个阶段的平均耗时、最大耗时和总占比。
     * 注意：只有调用次数非零的阶段才会被打印。
     * 副作用：会向标准输出写入结构化性能日志。
     */
    template <size_t N>
    void print_perf_group(
        const char *group_name,
        const perf_profile_snapshot &snapshot,
        const std::array<perf_stage_id, N> &stages)
    {
        const perf_stage_id total_stage = stages.front();
        const uint64_t total_calls = perf_stage_calls(snapshot, total_stage);
        if (0U == total_calls)
        {
            return;
        }

        const double total_avg_ms = perf_stage_avg_ms(snapshot, total_stage);
        const double total_max_ms = perf_stage_max_ms(snapshot, total_stage);
        const double total_ms = perf_stage_total_ms(snapshot, total_stage);

        std::cout << "[perf][" << group_name << "] total_avg_ms=" << total_avg_ms
                  << " total_max_ms=" << total_max_ms
                  << " calls=" << total_calls
                  << std::endl;

        for (size_t stage_index = 1; stage_index < stages.size(); ++stage_index)
        {
            const perf_stage_id stage_id = stages[stage_index];
            const uint64_t stage_calls = perf_stage_calls(snapshot, stage_id);
            if (0U == stage_calls)
            {
                continue;
            }

            const double stage_total_ms = perf_stage_total_ms(snapshot, stage_id);
            const double share = (total_ms > 0.0) ? (stage_total_ms / total_ms * 100.0) : 0.0;

            std::cout << "  " << perf_stage_name(stage_id)
                      << " avg_ms=" << perf_stage_avg_ms(snapshot, stage_id)
                      << " max_ms=" << perf_stage_max_ms(snapshot, stage_id)
                      << " calls=" << stage_calls
                      << " share=" << share
                      << "%" << std::endl;
        }
    }

    /**
     * 实现说明：
     * 1. 解析自动曝光开关的多种字符串别名，如 `auto/on/off/manual`。
     * 2. 成功时把规范化后的结果写回布尔输出参数。
     * 注意：大小写会先统一转成小写再比较。
     * 副作用：会更新输出参数 `enable_auto_exposure`。
     */
    bool parse_auto_exposure_arg(const char *text, bool &enable_auto_exposure)
    {
        if ((nullptr == text) || ('\0' == text[0]))
        {
            return false;
        }

        std::string normalized = text;
        std::transform(
            normalized.begin(),
            normalized.end(),
            normalized.begin(),
            [](unsigned char ch)
            { return static_cast<char>(std::tolower(ch)); });

        if (("1" == normalized) || ("on" == normalized) || ("auto" == normalized) ||
            ("enable" == normalized) || ("enabled" == normalized))
        {
            enable_auto_exposure = true;
            return true;
        }

        if (("0" == normalized) || ("off" == normalized) || ("manual" == normalized) ||
            ("disable" == normalized) || ("disabled" == normalized))
        {
            enable_auto_exposure = false;
            return true;
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 解析通用布尔开关字符串，如 `1/0/on/off/true/false`。
     * 2. 解析成功后写回目标布尔变量。
     * 注意：该函数适合 viewer、target-detect 等普通启停型参数。
     * 副作用：会更新输出参数 `enabled`。
     */
    bool parse_toggle_arg(const char *text, bool &enabled)
    {
        if ((nullptr == text) || ('\0' == text[0]))
        {
            return false;
        }

        std::string normalized = text;
        std::transform(
            normalized.begin(),
            normalized.end(),
            normalized.begin(),
            [](unsigned char ch)
            { return static_cast<char>(std::tolower(ch)); });

        if (("1" == normalized) || ("on" == normalized) ||
            ("enable" == normalized) || ("enabled" == normalized) || ("true" == normalized))
        {
            enabled = true;
            return true;
        }

        if (("0" == normalized) || ("off" == normalized) ||
            ("disable" == normalized) || ("disabled" == normalized) || ("false" == normalized))
        {
            enabled = false;
            return true;
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 将用户输入的目标样本标签转成小写后，与允许列表逐一匹配。
     * 2. 命中时写回规范标签，避免后续目录命名不一致。
     * 注意：只接受预定义标签集合中的值。
     * 副作用：会更新输出字符串 `label`。
     */
    bool parse_capture_target_label(const char *text, std::string &label)
    {
        if ((nullptr == text) || ('\0' == text[0]))
        {
            return false;
        }

        std::string normalized = text;
        std::transform(
            normalized.begin(),
            normalized.end(),
            normalized.begin(),
            [](unsigned char ch)
            { return static_cast<char>(std::tolower(ch)); });

        const auto matched_label = std::find_if(
            kCaptureTargetLabels.begin(),
            kCaptureTargetLabels.end(),
            [&normalized](const char *candidate)
            { return normalized == candidate; });
        if (kCaptureTargetLabels.end() == matched_label)
        {
            return false;
        }

        label = *matched_label;
        return true;
    }

    /**
     * 实现说明：
     * 1. 把自动曝光布尔状态转换为文本形式。
     * 2. 主要用于启动参数回显和日志输出。
     * 注意：返回的是静态字符串常量。
     * 副作用：无。
     */
    const char *exposure_mode_text(bool enable_auto_exposure)
    {
        return enable_auto_exposure ? "auto" : "manual";
    }

    /**
     * 实现说明：
     * 1. 在 Gray8 帧上画一个双层描边矩形。
     * 2. 控制线程启动后先等待主线程完成基础硬件启动，再单独初始化底盘控制。
     * 3. 随后以约 5ms 周期循环执行 `Car_Control_Loop`，并把总耗时写入性能统计。
     * 注意：当单次控制耗时过长时，会自动压缩休眠时间而不是补偿回放。
     * 副作用：会访问底盘控制链路、更新性能统计并驱动车辆执行。
     */
    // 交互式采集：非阻塞读取单个按键。
    // 返回读取到的字符，无输入时返回 0。
    int poll_keyboard_input()
    {
        static bool initialized = false;
        static struct termios orig_termios;

        if (!initialized)
        {
            tcgetattr(STDIN_FILENO, &orig_termios);
            struct termios raw = orig_termios;
            raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            tcsetattr(STDIN_FILENO, TCSANOW, &raw);
            initialized = true;
        }

        char ch = 0;
        const ssize_t n = read(STDIN_FILENO, &ch, 1);
        if (n <= 0)
        {
            return 0;
        }
        return static_cast<int>(ch);
    }

    void print_usage(const char *program_name)
    {
        std::cout << "Usage: " << program_name << " [options]\n"
                  << "  --viewer-ip <pc_ip>       override PC viewer IP, default: " << VIEWER_IP_DEFAULT << "\n"
                  << "  --viewer-port <port>      override PC viewer UDP port, default: " << VIEWER_PORT_DEFAULT << "\n"
                  << "  --crop-bottom-rows <n>    discard bottom n rows in zf_device_uvc, default: 65\n"
                  << "  --viewer-frame-step <n>   send viewer frame every n loops, default: " << VIEWER_FRAME_STEP_DEFAULT << "\n"
                  << "  --chunk-size <bytes>      UDP chunk bytes\n"
                  << "  --meta-step <n>           send metadata every n frames\n"
                  << "  --target-ai-interval-ms <n>  minimum interval between TinyClassifier inferences, default: 0(disabled)\n"
                  << "  --target-ai-model-prefix <name>  TinyClassifier model prefix, default: " << TinyClassifier_GetModelPrefix() << "\n"
                  << "  --target-ai-threads <n>   NCNN classifier threads, default: " << TinyClassifier_GetNumThreads() << "\n"
                  << "  --target-ai-lightmode <0|1>  NCNN extractor light mode, default: " << (TinyClassifier_GetLightMode() ? 1 : 0) << "\n"
                  << "  --target-ai-openmp-blocktime <n>  NCNN openmp blocktime in ms, default: " << TinyClassifier_GetOpenmpBlocktime() << "\n"
                  << "  --auto-exposure <0|1>     auto exposure on/off\n"
                  << "  --exposure <value>        manual exposure value\n"
                  << "  --capture-target-samples  save realtime target crops to /home/root/target_images/\n"
                  << "  --capture-step <n>        save one crop every n detections, default: 1\n"
                  << "  --capture-interval-ms <n> minimum interval between saved crops in milliseconds, default: 0(disabled)\n"
                  << "  --capture-max <n>         stop after saving n crop images, default: 0(unlimited)\n"
                  << "  --capture-target-label <label>  assign captured samples to "
                     "ambulance|armoured|explosive|firearms|first_aid_kit|telescope\n"
                  << "  --interactive-capture        keyboard interactive capture mode (1-6:label Space:start/pause s:stop q:quit)\n"
                  << "  --no-control-thread       disable car control thread for pure vision benchmark\n"
                  << "  --no-target-detect        disable red target detection for stability benchmark\n"
                  << "  --dump-target-prefix <p>  dump one raw frame/mask/crop for target debug\n"
                  << "  --no-viewer               disable UDP viewer send\n"
                  << "  --help                    show this help\n";
    }

    void control_thread_func()
    {
        std::printf("Control Thread Started...\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));

        // 控制线程单独完成初始化，避免和主线程启动阶段的硬件初始化互相干扰。
        Car_Control_Init();

        while (g_running)
        {
            // 控制循环目标周期约 5ms，超时则直接压缩休眠时间。
            const auto start_time = std::chrono::steady_clock::now();
            Car_Control_Loop();
            const auto end_time = std::chrono::steady_clock::now();
            const int elapsed_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count());

            perf_stage_accumulator control_acc{};
            perf_stage_accumulator_add(
                control_acc,
                PERF_STAGE_CTRL_TOTAL,
                std::chrono::duration<double, std::milli>(end_time - start_time).count());
            perf_profile_commit(control_acc);

            const int sleep_time = 5 - elapsed_ms;
            if (sleep_time > 0)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(sleep_time));
            }
        }
    }
}

/**
 * 实现说明：
 * 1. 解析启动参数，初始化显示、电机、相机、viewer、目标检测与控制线程配置。
 * 2. 主循环负责等待新帧、执行 `image_handle`、可选发送 viewer 图像和元数据，并周期打印性能统计。
 * 3. 退出阶段统一停止异步检测、关闭 viewer、释放资源，保证线程和设备有序收尾。
 * 注意：该函数承担整套 demo 的总调度角色，不应在本任务中改动任何控制逻辑。
 * 副作用：会初始化并驱动整个工程的所有核心模块。
 */
int main(int argc, char *argv[])
{
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    // -------------------- 1. 启动参数默认值 --------------------
    bool enable_viewer = true;
    bool enable_control_thread = true;
    bool enable_target_detect = true;
    bool enable_auto_exposure = true;
    std::string viewer_ip = VIEWER_IP_DEFAULT;
    uint32_t viewer_port = VIEWER_PORT_DEFAULT;
    uint32_t viewer_frame_step = VIEWER_FRAME_STEP_DEFAULT;
    size_t chunk_size_bytes = FAST_VIEWER_CHUNK_SIZE_DEFAULT;
    uint32_t metadata_step = FAST_VIEWER_METADATA_STEP_DEFAULT;
    uint32_t manual_exposure_value = UVC_DEFAULT_EXPOSURE;
    uint32_t crop_bottom_rows = 65U;
    uint32_t target_ai_interval_ms = 0U;
    std::string target_ai_model_prefix = TinyClassifier_GetModelPrefix();
    uint32_t target_ai_threads = static_cast<uint32_t>(TinyClassifier_GetNumThreads());
    bool target_ai_light_mode = TinyClassifier_GetLightMode();
    uint32_t target_ai_openmp_blocktime =
        static_cast<uint32_t>(std::max(0, TinyClassifier_GetOpenmpBlocktime()));
    bool enable_target_sample_capture = false;
    bool enable_interactive_capture = false;
    uint32_t target_sample_capture_step = 1U;
    uint32_t target_sample_capture_interval_ms = 0U;
    uint32_t target_sample_capture_max = 0U;
    std::string target_sample_capture_label = "first_aid_kit";
    std::string dump_target_prefix;

    // -------------------- 2. 解析命令行参数 --------------------
    for (int arg_index = 1; arg_index < argc; ++arg_index)
    {
        const std::string current_arg = argv[arg_index];

        if (("--help" == current_arg) || ("-h" == current_arg))
        {
            print_usage(argv[0]);
            return 0;
        }
        else if ("--viewer-ip" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --viewer-ip" << std::endl;
                return -1;
            }
            viewer_ip = argv[++arg_index];
        }
        else if ("--viewer-port" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --viewer-port" << std::endl;
                return -1;
            }

            uint32_t parsed_port = 0;
            if (!parse_uint32_arg(argv[++arg_index], parsed_port) || (0U == parsed_port) || (parsed_port > 65535U))
            {
                std::cerr << "invalid --viewer-port value" << std::endl;
                return -1;
            }
            viewer_port = parsed_port;
        }
        else if ("--crop-bottom-rows" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --crop-bottom-rows" << std::endl;
                return -1;
            }

            uint32_t parsed_crop_bottom_rows = 0;
            if (!parse_uint32_arg(argv[++arg_index], parsed_crop_bottom_rows) || (parsed_crop_bottom_rows >= UVC_HEIGHT))
            {
                std::cerr << "invalid --crop-bottom-rows value, require 0 <= n < " << UVC_HEIGHT << std::endl;
                return -1;
            }
            crop_bottom_rows = parsed_crop_bottom_rows;
        }
        else if ("--viewer-frame-step" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --viewer-frame-step" << std::endl;
                return -1;
            }

            uint32_t parsed_frame_step = 0;
            if (!parse_uint32_arg(argv[++arg_index], parsed_frame_step) || (0U == parsed_frame_step))
            {
                std::cerr << "invalid --viewer-frame-step value" << std::endl;
                return -1;
            }
            viewer_frame_step = parsed_frame_step;
        }
        else if ("--chunk-size" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --chunk-size" << std::endl;
                return -1;
            }

            uint32_t parsed_chunk_size = 0;
            if (!parse_uint32_arg(argv[++arg_index], parsed_chunk_size))
            {
                std::cerr << "invalid --chunk-size value" << std::endl;
                return -1;
            }

            chunk_size_bytes = std::max(
                static_cast<size_t>(FAST_VIEWER_CHUNK_SIZE_MIN),
                std::min(
                    static_cast<size_t>(parsed_chunk_size),
                    static_cast<size_t>(FAST_VIEWER_CHUNK_SIZE_MAX)));
        }
        else if ("--meta-step" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --meta-step" << std::endl;
                return -1;
            }

            uint32_t parsed_meta_step = 0;
            if (!parse_uint32_arg(argv[++arg_index], parsed_meta_step) || (0U == parsed_meta_step))
            {
                std::cerr << "invalid --meta-step value" << std::endl;
                return -1;
            }
            metadata_step = parsed_meta_step;
        }
        else if ("--target-ai-interval-ms" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --target-ai-interval-ms" << std::endl;
                return -1;
            }

            if (!parse_uint32_arg(argv[++arg_index], target_ai_interval_ms))
            {
                std::cerr << "invalid --target-ai-interval-ms value" << std::endl;
                return -1;
            }
        }
        else if ("--target-ai-model-prefix" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --target-ai-model-prefix" << std::endl;
                return -1;
            }

            target_ai_model_prefix = argv[++arg_index];
            if (target_ai_model_prefix.empty())
            {
                std::cerr << "invalid --target-ai-model-prefix value" << std::endl;
                return -1;
            }
        }
        else if ("--target-ai-threads" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --target-ai-threads" << std::endl;
                return -1;
            }

            uint32_t parsed_target_ai_threads = 0;
            if (!parse_uint32_arg(argv[++arg_index], parsed_target_ai_threads) || (0U == parsed_target_ai_threads))
            {
                std::cerr << "invalid --target-ai-threads value" << std::endl;
                return -1;
            }
            target_ai_threads = parsed_target_ai_threads;
        }
        else if ("--target-ai-lightmode" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --target-ai-lightmode" << std::endl;
                return -1;
            }

            if (!parse_toggle_arg(argv[++arg_index], target_ai_light_mode))
            {
                std::cerr << "invalid --target-ai-lightmode value, use 1/0 or on/off" << std::endl;
                return -1;
            }
        }
        else if ("--target-ai-openmp-blocktime" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --target-ai-openmp-blocktime" << std::endl;
                return -1;
            }

            if (!parse_uint32_arg(argv[++arg_index], target_ai_openmp_blocktime))
            {
                std::cerr << "invalid --target-ai-openmp-blocktime value" << std::endl;
                return -1;
            }
        }
        else if ("--auto-exposure" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --auto-exposure" << std::endl;
                return -1;
            }

            if (!parse_auto_exposure_arg(argv[++arg_index], enable_auto_exposure))
            {
                std::cerr << "invalid --auto-exposure value, use 1/0 or auto/manual" << std::endl;
                return -1;
            }
        }
        else if ("--exposure" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --exposure" << std::endl;
                return -1;
            }

            if (!parse_uint32_arg(argv[++arg_index], manual_exposure_value))
            {
                std::cerr << "invalid --exposure value" << std::endl;
                return -1;
            }
        }
        else if ("--capture-target-samples" == current_arg)
        {
            enable_target_sample_capture = true;
        }
        else if ("--capture-step" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --capture-step" << std::endl;
                return -1;
            }

            if (!parse_uint32_arg(argv[++arg_index], target_sample_capture_step) || (0U == target_sample_capture_step))
            {
                std::cerr << "invalid --capture-step value" << std::endl;
                return -1;
            }
        }
        else if ("--capture-interval-ms" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --capture-interval-ms" << std::endl;
                return -1;
            }

            if (!parse_uint32_arg(argv[++arg_index], target_sample_capture_interval_ms))
            {
                std::cerr << "invalid --capture-interval-ms value" << std::endl;
                return -1;
            }
        }
        else if ("--capture-max" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --capture-max" << std::endl;
                return -1;
            }

            if (!parse_uint32_arg(argv[++arg_index], target_sample_capture_max))
            {
                std::cerr << "invalid --capture-max value" << std::endl;
                return -1;
            }
        }
        else if ("--capture-target-label" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --capture-target-label" << std::endl;
                return -1;
            }

            if (!parse_capture_target_label(argv[++arg_index], target_sample_capture_label))
            {
                std::cerr << "invalid --capture-target-label value, use ambulance|armoured|explosive|firearms|first_aid_kit|telescope" << std::endl;
                return -1;
            }
        }
        else if ("--interactive-capture" == current_arg)
        {
            enable_interactive_capture = true;
            enable_target_sample_capture = true;
        }
        else if ("--no-control-thread" == current_arg)
        {
            enable_control_thread = false;
        }
        else if ("--no-target-detect" == current_arg)
        {
            enable_target_detect = false;
        }
        else if ("--no-viewer" == current_arg)
        {
            enable_viewer = false;
        }
        else if ("--dump-target-prefix" == current_arg)
        {
            if (arg_index + 1 >= argc)
            {
                std::cerr << "missing value for --dump-target-prefix" << std::endl;
                return -1;
            }
            dump_target_prefix = argv[++arg_index];
        }
        else
        {
            std::cerr << "unknown argument: " << current_arg << std::endl;
            return -1;
        }
    }

    const bool concise_capture_console = enable_target_sample_capture;

    // -------------------- 3. 打印启动配置 --------------------
    if (!concise_capture_console)
    {
        std::cout << "E08_09 YUYV red-seed detector start" << std::endl;
        std::cout << "viewer enable      : " << (enable_viewer ? "yes" : "no") << std::endl;
        if (enable_viewer)
        {
            std::cout << "viewer target ip   : " << viewer_ip << std::endl;
            std::cout << "viewer udp port    : " << viewer_port << std::endl;
            std::cout << "viewer frame step  : " << viewer_frame_step << std::endl;
            std::cout << "viewer arg entry   : --viewer-ip <pc_ip> --viewer-port <port>" << std::endl;
            std::cout << "udp chunk bytes    : " << chunk_size_bytes << std::endl;
            std::cout << "metadata step      : " << metadata_step << std::endl;
        }
        std::cout << "target resolution  : " << UVC_WIDTH << "x" << UVC_HEIGHT << std::endl;
        std::cout << "target fps         : " << UVC_FPS << std::endl;
        std::cout << "crop_bottom_rows : " << crop_bottom_rows << std::endl;
        std::cout << "target ai model    : " << target_ai_model_prefix << std::endl;
        std::cout << "target ai interval : " << target_ai_interval_ms << " ms" << std::endl;
        std::cout << "target ai threads  : " << target_ai_threads << std::endl;
        std::cout << "target ai lightmode: " << (target_ai_light_mode ? 1 : 0) << std::endl;
        std::cout << "target ai omp block: " << target_ai_openmp_blocktime << " ms" << std::endl;
        std::cout << "target exp mode    : " << exposure_mode_text(enable_auto_exposure) << std::endl;
        std::cout << "control thread     : " << (enable_control_thread ? "enabled" : "disabled") << std::endl;
        std::cout << "target detect      : " << (enable_target_detect ? "enabled" : "disabled") << std::endl;
        std::cout << "sample capture     : " << (enable_target_sample_capture ? "enabled" : "disabled") << std::endl;
        if (enable_target_sample_capture)
        {
            std::cout << "capture save dir   : /home/root/target_images/raw/" << target_sample_capture_label << "/" << std::endl;
            std::cout << "capture step       : " << target_sample_capture_step << std::endl;
            std::cout << "capture interval   : " << target_sample_capture_interval_ms << " ms" << std::endl;
            std::cout << "capture max        : " << target_sample_capture_max << std::endl;
            std::cout << "capture label      : " << target_sample_capture_label << std::endl;
        }
        if (!dump_target_prefix.empty())
        {
            std::cout << "dump target prefix : " << dump_target_prefix << std::endl;
        }
        if (!enable_auto_exposure)
        {
            std::cout << "target exposure    : " << manual_exposure_value << std::endl;
        }
    }
    else
    {
        std::cout << "[capture] start label=" << target_sample_capture_label
                  << " step=" << target_sample_capture_step
                  << " interval_ms=" << target_sample_capture_interval_ms
                  << " max=" << target_sample_capture_max
                  << std::endl;
        std::cout << "[capture] viewer=" << (enable_viewer ? "enabled" : "disabled")
                  << " ip=" << viewer_ip
                  << " port=" << viewer_port
                  << " frame_step=" << viewer_frame_step
                  << " meta_step=" << metadata_step
                  << " crop_bottom_rows=" << crop_bottom_rows
                  << " target_ai_interval_ms=" << target_ai_interval_ms
                  << std::endl;
        std::cout << "[capture] save_dir=/home/root/target_images/raw/" << target_sample_capture_label << "/"
                  << std::endl;
    }

    // -------------------- 4. 初始化硬件与显示链路 --------------------
    display_init();
    motor_init();

    // --- 风扇开关：true=用风扇，false=不用 ---
    constexpr bool kUseFan = true;
    if (kUseFan) {
        struct pwm_info esc_info;
        esc_pwm.get_dev_info(&esc_info);
        printf("[main] ESC dev info: freq=%u Hz duty=%u duty_max=%u\n",
               esc_info.freq, esc_info.duty, esc_info.duty_max);

        printf("[main] ESC arming: set_duty(500), wait 2s...\n");
        esc_pwm.set_duty(500);
        system_delay_ms(2000);

        printf("[main] ESC ramping up: 0%% -> 15%% (duty 500 -> 600)\n");
        for (uint16 duty = 500; duty <= 575; duty += 5) {
            esc_pwm.set_duty(duty);
            float pct = (float)(duty - 500) / 5.0f;
            printf("  duty=%u (%.0f%%) \r\n", duty, pct);
            system_delay_ms(150);
        }
        printf("[main] ESC fan 15%% (duty=575) running\n");
    }

    if (uvc_dev.init(UVC_PATH) < 0)
    {
        std::cerr << "Camera Init Failed! Check USB connection." << std::endl;
        return -1;
    }

    if (!uvc_dev.set_bottom_crop_rows(crop_bottom_rows))
    {
        std::cerr << "invalid --crop-bottom-rows value, require 0 <= n < " << UVC_HEIGHT << std::endl;
        return -1;
    }
    std::cout << "crop_bottom_rows : " << uvc_dev.get_bottom_crop_rows() << std::endl;

    const int32_t exposure_mode_value =
        enable_auto_exposure ? UVC_AUTO_EXPOSURE_ENABLE : UVC_MANUAL_EXPOSURE_ENABLE;
    if (0 != uvc_dev.set_auto_exposure(exposure_mode_value))
    {
        std::cerr << "set auto exposure mode failed" << std::endl;
    }
    else if (!enable_auto_exposure)
    {
        if (0 != uvc_dev.set_exposure_value(static_cast<int32_t>(manual_exposure_value)))
        {
            std::cerr << "set exposure value failed" << std::endl;
        }
    }

    if (enable_viewer && (0 != fast_viewer_bridge_init(viewer_ip.c_str(), viewer_port, chunk_size_bytes)))
    {
        std::cerr << "viewer udp init failed" << std::endl;
        return -1;
    }

    const double actual_auto_exposure_mode = uvc_dev.get_auto_exposure_mode();
    const double actual_exposure_value = uvc_dev.get_current_exposure();
    const bool enable_viewer_sync_metadata = enable_viewer;

    // 打印实际生效的相机状态，避免“以为生效但其实没切过去”。
    if (!concise_capture_console)
    {
        std::cout << "actual resolution  : " << uvc_dev.get_frame_width() << "x" << uvc_dev.get_frame_height() << std::endl;
        std::cout << "actual camera fps  : " << uvc_dev.get_frame_fps() << std::endl;
        std::cout << "actual exp mode    : " << actual_auto_exposure_mode << std::endl;
        std::cout << "actual exposure    : " << actual_exposure_value << std::endl;
        if (enable_viewer)
        {
            std::cout << "stream mode        : raw GRAY8 " << UVC_WIDTH << "x" << UVC_HEIGHT
                      << " + synced E08_09 metadata over UDP" << std::endl;
        }
    }

    // -------------------- 5. 下发运行期配置 --------------------
    system_delay_ms(500);
    image_set_target_detect_enabled(enable_target_detect);
    TinyClassifier_SetModelPrefix(target_ai_model_prefix.c_str());
    TinyClassifier_SetNumThreads(static_cast<int>(target_ai_threads));
    TinyClassifier_SetLightMode(target_ai_light_mode);
    TinyClassifier_SetOpenmpBlocktime(static_cast<int>(target_ai_openmp_blocktime));
    target_set_ai_interval_ms(target_ai_interval_ms);
    target_set_debug_dump_prefix(dump_target_prefix.empty() ? nullptr : dump_target_prefix.c_str());
    target_set_sample_capture_step(target_sample_capture_step);
    target_set_sample_capture_interval_ms(target_sample_capture_interval_ms);
    target_set_sample_capture_max_images(target_sample_capture_max);
    target_set_sample_capture_label(target_sample_capture_label.c_str());
    target_set_sample_capture_compact_log(concise_capture_console);
    target_set_sample_capture_enabled(enable_target_sample_capture);

    // 主线程管图像，控制线程管底盘，两边解耦运行。
    if (enable_control_thread)
    {
        std::thread ctrl_thread(control_thread_func);
        ctrl_thread.detach();
    }

    // -------------------- 6. 主循环统计量 --------------------
    uint32_t frame_id = 0;
    uint32_t ok_frames = 0;
    uint32_t dropped_frames = 0;
    uint32_t failed_captures = 0;
    uint32_t meta_sent_frames = 0;
    uint32_t meta_failed_frames = 0;
    uint64_t sent_frame_bytes = 0;
    uint64_t jpg_packets_total = 0;
    uint64_t meta_packets_total = 0;
    double compute_ms_sum = 0.0;
    double send_ms_sum = 0.0;
    double loop_ms_sum = 0.0;

    auto last_print_time = std::chrono::steady_clock::now();
    double last_process_cpu_seconds = read_process_cpu_seconds();
    system_cpu_sample last_system_cpu = read_system_cpu_sample();

    // -------------------- 7. 主线程循环 --------------------
    while (g_running)
    {
        perf_stage_accumulator loop_perf{};
        const auto loop_begin = std::chrono::steady_clock::now();

        // 7.1 等待相机新帧。
        const auto wait_begin = std::chrono::steady_clock::now();
        const int refresh_status = uvc_dev.wait_image_refresh();
        perf_stage_accumulator_add(
            loop_perf,
            PERF_STAGE_MAIN_WAIT_REFRESH,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait_begin).count());

        if (0 != refresh_status)
        {
            perf_stage_accumulator_add(
                loop_perf,
                PERF_STAGE_MAIN_LOOP_TOTAL,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - loop_begin).count());
            perf_profile_commit(loop_perf);
            ++failed_captures;
            continue;
        }

        const auto target_poll_begin = std::chrono::steady_clock::now();
        target_poll_async_detection();
        perf_stage_accumulator_add(
            loop_perf,
            PERF_STAGE_IMAGE_TARGET_POLL_ASYNC_DETECTION,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - target_poll_begin).count());

        bool frame_send_ok = true;
        uint32_t jpg_packet_count = 0;
        uint32_t meta_packet_count = 0;
        double send_ms = 0.0;
        size_t encoded_size = 0;
        uint32_t viewer_frame_width = UVC_WIDTH;
        uint32_t viewer_frame_height = uvc_dev.get_effective_image_height();

        // 7.2 把上一帧已经完成处理的灰度图和同步元数据作为一组发送给 viewer。
        if (enable_viewer && (frame_id > 0U))
        {
            const uint32_t viewer_ready_frame_id = frame_id - 1U;
            const bool should_send_viewer_frame = (0U == (viewer_ready_frame_id % viewer_frame_step));
            if (should_send_viewer_frame)
            {
                const auto send_begin = std::chrono::steady_clock::now();
                const auto encoded_begin = send_begin;
                const uint8_t *encoded_ptr = &mt9v03x_image[0][0];
                encoded_size = static_cast<size_t>(viewer_frame_width) * static_cast<size_t>(viewer_frame_height);
                if ((nullptr == encoded_ptr) || (0U == encoded_size))
                {
                    frame_send_ok = false;
                }
                perf_stage_accumulator_add(
                    loop_perf,
                    PERF_STAGE_MAIN_GET_ENCODED_PTR,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - encoded_begin).count());

                const auto send_jpg_begin = std::chrono::steady_clock::now();
                frame_send_ok = frame_send_ok && fast_viewer_bridge_send_gray8_frame(
                                                     viewer_ready_frame_id,
                                                     viewer_frame_width,
                                                     viewer_frame_height,
                                                     encoded_ptr,
                                                     encoded_size,
                                                     jpg_packet_count);
                perf_stage_accumulator_add(
                    loop_perf,
                    PERF_STAGE_MAIN_SEND_JPG,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - send_jpg_begin).count());

                if (enable_viewer_sync_metadata && frame_send_ok)
                {
                    const auto send_meta_begin = std::chrono::steady_clock::now();
                    uint32_t sync_meta_packet_count = 0;
                    if (fast_viewer_bridge_send_sync_metadata(
                            viewer_ready_frame_id,
                            viewer_frame_width,
                            viewer_frame_height,
                            sync_meta_packet_count))
                    {
                        ++meta_sent_frames;
                        meta_packet_count += sync_meta_packet_count;
                        meta_packets_total += sync_meta_packet_count;
                    }
                    else
                    {
                        ++meta_failed_frames;
                    }
                    perf_stage_accumulator_add(
                        loop_perf,
                        PERF_STAGE_MAIN_SEND_META,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - send_meta_begin).count());
                }
                send_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - send_begin).count();
            }
        }

        // 7.3 图像主处理：当前新帧灰度提取、边线、元素、目标检测投递、控制误差。
        const auto compute_begin = std::chrono::steady_clock::now();
        image_handle(frame_id);
        const auto compute_end = std::chrono::steady_clock::now();

        const double compute_ms =
            std::chrono::duration<double, std::milli>(compute_end - compute_begin).count();
        fast_viewer_bridge_publish_compute_ms(compute_ms);

        const auto loop_end = std::chrono::steady_clock::now();
        const double loop_ms =
            std::chrono::duration<double, std::milli>(loop_end - loop_begin).count();

        perf_stage_accumulator_add(loop_perf, PERF_STAGE_MAIN_LOOP_TOTAL, loop_ms);
        perf_profile_commit(loop_perf);

        compute_ms_sum += compute_ms;
        send_ms_sum += send_ms;
        loop_ms_sum += loop_ms;

        if (!enable_viewer || frame_send_ok)
        {
            ++ok_frames;
            sent_frame_bytes += encoded_size;
            jpg_packets_total += jpg_packet_count;
        }
        else
        {
            ++dropped_frames;
        }

        ++frame_id;

        const auto now = std::chrono::steady_clock::now();
        // 交互式采集：键盘控制启停、切换标签、退出。
        if (enable_interactive_capture)
        {
            static int interactive_selected_label = -1;
            static bool interactive_capture_active = false;
            static uint32_t interactive_image_start_count = 0;  // 当前图集开始时的总计数

            const int key = poll_keyboard_input();
            if (key > 0)
            {
                if (key >= '1' && key <= '6')
                {
                    const int new_label = key - '1';
                    interactive_selected_label = new_label;
                    target_sample_capture_label = kCaptureTargetLabels[static_cast<size_t>(new_label)];
                    target_set_sample_capture_label(target_sample_capture_label.c_str());
                    target_reset_sample_capture_count();
                    target_set_sample_capture_paused(true);
                    interactive_capture_active = false;
                    interactive_image_start_count = 0;
                    std::cout << "\n[interactive] 已选择标签: " << target_sample_capture_label
                              << " (按 Space 开始采集当前图集)" << std::endl;
                }
                else if (key == ' ')
                {
                    if (interactive_selected_label < 0)
                    {
                        std::cout << "\n[interactive] 请先按 1-6 选择标签" << std::endl;
                    }
                    else
                    {
                        interactive_capture_active = !interactive_capture_active;
                        target_set_sample_capture_paused(!interactive_capture_active);
                        if (interactive_capture_active)
                        {
                            interactive_image_start_count = target_get_sample_capture_saved_count();
                            std::cout << "\n[interactive] ▶ 开始采集当前图集 " << target_sample_capture_label
                                      << " (该标签已保存 " << interactive_image_start_count
                                      << " 张，按 Space 暂停)" << std::endl;
                        }
                        else
                        {
                            const uint32_t image_count =
                                target_get_sample_capture_saved_count() - interactive_image_start_count;
                            std::cout << "\n[interactive] ⏸ 已暂停 " << target_sample_capture_label
                                      << " (当前图集 " << image_count << " 张，标签总计 "
                                      << target_get_sample_capture_saved_count()
                                      << " 张，按 Space 继续)" << std::endl;
                        }
                    }
                }
                else if (key == 's')
                {
                    const uint32_t image_count =
                        target_get_sample_capture_saved_count() - interactive_image_start_count;
                    target_set_sample_capture_paused(true);
                    interactive_capture_active = false;
                    std::cout << "\n[interactive] ⏹ 停止采集 " << target_sample_capture_label
                              << " (当前图集 " << image_count << " 张，标签总计 "
                              << target_get_sample_capture_saved_count()
                              << " 张)" << std::endl;
                }
                else if (key == 'q')
                {
                    std::cout << "\n[interactive] 用户退出" << std::endl;
                    g_running = 0;
                }
                else if (key == 'p')
                {
                    const uint32_t image_count =
                        target_get_sample_capture_saved_count() - interactive_image_start_count;
                    std::cout << "\n[interactive] 标签: "
                              << (interactive_selected_label >= 0 ? target_sample_capture_label.c_str() : "未选择")
                              << " | 状态: " << (interactive_capture_active ? "采集中" : "已暂停")
                              << " | 当前图集: " << image_count << " 张"
                              << " | 标签总计: " << target_get_sample_capture_saved_count() << " 张"
                              << " | 上限: " << target_sample_capture_max
                              << std::endl;
                }
            }

            // 检测是否达到当前标签上限。
            if (interactive_capture_active && target_is_sample_capture_complete())
            {
                const uint32_t image_count =
                    target_get_sample_capture_saved_count() - interactive_image_start_count;
                std::cout << "\n[interactive] " << target_sample_capture_label
                          << " 已达上限 (当前图集 " << image_count << " 张, 标签总计 "
                          << target_get_sample_capture_saved_count()
                          << " 张)，请选择新标签或按 q 退出" << std::endl;
                target_set_sample_capture_paused(true);
                interactive_capture_active = false;
            }
        }
        else if (enable_target_sample_capture && target_is_sample_capture_complete())
        {
            // 非交互模式：样本采够后自动退出。
            std::cout << "[capture] complete saved=" << target_get_sample_capture_saved_count()
                      << " label=" << target_sample_capture_label << std::endl;
            g_running = 0;
        }

        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_print_time).count();
        if (elapsed_ms >= PRINT_INTERVAL_MS)
        {
            if (!enable_target_sample_capture)
            {
                // 打印的是上一统计窗口的性能快照，而不是全程累计值。
                const perf_profile_snapshot perf_snapshot = perf_profile_take_snapshot_and_reset();
                std::cout << std::fixed << std::setprecision(3)
                          << "[AI] frame=" << target_ai_frame_id
                          << " valid=" << (target_ai_valid ? 1 : 0)
                          << " class_id=" << target_ai_class_id
                          << " label=" << ((target_ai_label[0] != '\0') ? target_ai_label : "-")
                          << " confidence=" << target_ai_confidence
                          << " accuracy=" << (target_ai_confidence * 100.0f) << "%"
                          << std::endl;

                const double fps = (elapsed_ms > 0)
                                       ? (static_cast<double>(ok_frames) * 1000.0 / static_cast<double>(elapsed_ms))
                                       : 0.0;
                const double avg_compute_ms = (ok_frames > 0) ? (compute_ms_sum / static_cast<double>(ok_frames)) : 0.0;
                const double avg_send_ms = (ok_frames > 0) ? (send_ms_sum / static_cast<double>(ok_frames)) : 0.0;
                const double avg_loop_ms = (ok_frames > 0) ? (loop_ms_sum / static_cast<double>(ok_frames)) : 0.0;
                const double avg_frame_kb = (ok_frames > 0)
                                                ? (static_cast<double>(sent_frame_bytes) / 1024.0 / static_cast<double>(ok_frames))
                                                : 0.0;
                const double avg_jpg_packets = (ok_frames > 0)
                                                   ? (static_cast<double>(jpg_packets_total) / static_cast<double>(ok_frames))
                                                   : 0.0;
                const double avg_meta_packets = (meta_sent_frames > 0)
                                                    ? (static_cast<double>(meta_packets_total) / static_cast<double>(meta_sent_frames))
                                                    : 0.0;
                const double print_elapsed_ms = static_cast<double>(elapsed_ms);
                const double now_process_cpu_seconds = read_process_cpu_seconds();
                const system_cpu_sample now_system_cpu = read_system_cpu_sample();
                double process_cpu_pct = -1.0;
                double system_cpu_pct = -1.0;

                if ((last_process_cpu_seconds >= 0.0) && (now_process_cpu_seconds >= 0.0) && (print_elapsed_ms > 0.0))
                {
                    process_cpu_pct =
                        (now_process_cpu_seconds - last_process_cpu_seconds) / (print_elapsed_ms / 1000.0) * 100.0;
                }

                if (last_system_cpu.valid && now_system_cpu.valid && (now_system_cpu.total_ticks > last_system_cpu.total_ticks))
                {
                    const uint64_t total_delta = now_system_cpu.total_ticks - last_system_cpu.total_ticks;
                    const uint64_t idle_delta = now_system_cpu.idle_ticks - last_system_cpu.idle_ticks;
                    system_cpu_pct =
                        (total_delta > 0U)
                            ? (static_cast<double>(total_delta - idle_delta) / static_cast<double>(total_delta) * 100.0)
                            : -1.0;
                }

                if (kEnableTerminalPerfLog)
                {
                    std::cout << std::fixed << std::setprecision(3);
                    std::cout << "ok_fps=" << fps
                              << " avg_compute_ms=" << avg_compute_ms
                              << " avg_send_ms=" << avg_send_ms
                              << " avg_loop_ms=" << avg_loop_ms
                              << " avg_frame_kb=" << avg_frame_kb
                              << " avg_jpg_packets=" << avg_jpg_packets
                              << " avg_meta_packets=" << avg_meta_packets
                              << " proc_cpu=" << process_cpu_pct
                              << " sys_cpu=" << system_cpu_pct
                              << " dropped=" << dropped_frames
                              << " meta_fail=" << meta_failed_frames
                              << " capture_fail=" << failed_captures
                              << std::endl;

                    std::cout << "target_ai frame=" << target_ai_frame_id
                              << " valid=" << (target_ai_valid ? 1 : 0)
                              << " class_id=" << target_ai_class_id
                              << " label=" << ((target_ai_label[0] != '\0') ? target_ai_label : "-")
                              << " conf=" << target_ai_confidence
                              << " samples_saved=" << target_get_sample_capture_saved_count()
                              << std::endl;

                    print_perf_group("image", perf_snapshot, kImagePerfStages);
                    print_perf_group("target", perf_snapshot, kTargetPerfStages);
                    print_perf_group("main", perf_snapshot, kMainPerfStages);
                    print_perf_group("control", perf_snapshot, kControlPerfStages);
                }

                last_process_cpu_seconds = now_process_cpu_seconds;
                last_system_cpu = now_system_cpu;
            }
            else
            {
                perf_profile_take_snapshot_and_reset();
            }

            ok_frames = 0;
            dropped_frames = 0;
            failed_captures = 0;
            meta_sent_frames = 0;
            meta_failed_frames = 0;
            sent_frame_bytes = 0;
            jpg_packets_total = 0;
            meta_packets_total = 0;
            compute_ms_sum = 0.0;
            send_ms_sum = 0.0;
            loop_ms_sum = 0.0;
            last_print_time = now;
        }
    }

    // -------------------- 8. 退出收尾 --------------------
    target_stop_async_detection();
    fast_viewer_bridge_deinit();
    if (!concise_capture_console)
    {
        std::cout << "E08_09 YUYV red-seed detector stop" << std::endl;
    }
    return 0;
}
