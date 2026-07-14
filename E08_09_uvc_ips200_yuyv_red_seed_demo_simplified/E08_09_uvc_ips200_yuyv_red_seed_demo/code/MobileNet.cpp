#include "MobileNet.hpp"
#include "target.hpp"

#include "allocator.h"
#include "cpu.h"
#include "net.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
constexpr int kModelInputSize = 64;
constexpr int kModelThreadsDefault = 1;
constexpr int kModelOpenmpBlocktimeDefault = 0;
constexpr float kMinAcceptProb = 0.55f;

constexpr char kModelPrefixDefault[] = "tiny_classifier_fp32";
constexpr char kModelParamSuffix[] = ".ncnn.param";
constexpr char kModelBinSuffix[] = ".ncnn.bin";
constexpr char kLabelFileName[] = "tiny_classifier_labels.txt";
constexpr char kInputBlobName[] = "in0";
constexpr char kOutputBlobName[] = "out0";

const float kMeanVals[3] = {123.675f, 116.280f, 103.530f};
const float kNormVals[3] = {1.0f / 58.395f, 1.0f / 57.120f, 1.0f / 57.375f};

std::once_flag g_classifier_init_once;
ncnn::Net g_classifier_net;
bool g_classifier_ready = false;
std::string g_classifier_model_dir;
std::string g_classifier_model_source;
std::string g_classifier_label_source;
std::string g_classifier_error;
std::vector<std::string> g_classifier_labels;
std::string g_classifier_model_prefix = kModelPrefixDefault;
int g_classifier_num_threads = kModelThreadsDefault;
bool g_classifier_light_mode = true;
int g_classifier_openmp_blocktime = kModelOpenmpBlocktimeDefault;

/**
 * 实现说明：
 * 1. 为每个线程提供一块可复用的模型输入浮点缓冲区。
 * 2. 使用 `thread_local` 避免多线程分类时互相覆盖输入数据。
 * 注意：缓冲区大小固定对应当前模型输入尺寸。
 * 副作用：首次调用时会在线程局部存储区中构造数组。
 */
std::array<float, kModelInputSize * kModelInputSize * 3> &tiny_classifier_input_buffer()
{
    alignas(16) static thread_local std::array<float, kModelInputSize * kModelInputSize * 3> buffer{};
    return buffer;
}

/**
 * 实现说明：
 * 1. 返回 NCNN blob 分配器的线程局部实例。
 * 2. 首次使用时关闭 size compare ratio，减少不同批次输入带来的额外比较开销。
 * 注意：每个线程都有独立实例，避免推理线程间争用。
 * 副作用：首次调用会初始化线程局部分配器。
 */
ncnn::UnlockedPoolAllocator &tiny_classifier_blob_allocator()
{
    static thread_local ncnn::UnlockedPoolAllocator allocator;
    static thread_local bool configured = false;
    if (!configured) {
        allocator.set_size_compare_ratio(0.0f);
        configured = true;
    }
    return allocator;
}

/**
 * 实现说明：
 * 1. 返回 NCNN workspace 分配器的线程局部实例。
 * 2. 配置方式与 blob 分配器保持一致，确保推理阶段的中间缓存按线程隔离。
 * 注意：该分配器主要服务于算子执行过程中的临时内存。
 * 副作用：首次调用会初始化线程局部分配器。
 */
ncnn::UnlockedPoolAllocator &tiny_classifier_workspace_allocator()
{
    static thread_local ncnn::UnlockedPoolAllocator allocator;
    static thread_local bool configured = false;
    if (!configured) {
        allocator.set_size_compare_ratio(0.0f);
        configured = true;
    }
    return allocator;
}

/**
 * 实现说明：
 * 1. 把线程局部输入缓冲包装成 NCNN `Mat`，供后续预处理直接写入。
 * 2. 张量维度固定为 `64x64x3`，元素类型为 `float`。
 * 注意：返回的 `Mat` 只是视图，不会重新分配底层缓冲。
 * 副作用：复用线程局部输入缓冲。
 */
ncnn::Mat tiny_classifier_input_tensor()
{
    std::array<float, kModelInputSize * kModelInputSize * 3> &buffer =
        tiny_classifier_input_buffer();
    return ncnn::Mat(
        kModelInputSize,
        kModelInputSize,
        3,
        buffer.data(),
        sizeof(float));
}

/**
 * 实现说明：
 * 1. 对整数做闭区间裁剪。
 * 2. 该工具主要用于双线性采样前保护 x/y 邻域索引不越界。
 * 注意：与工程其他 `clip` 不同，这里是局部静态版本，避免额外依赖。
 * 副作用：无。
 */
inline int clamp_int_local(int value, int low, int high)
{
    return (value < low) ? low : ((value > high) ? high : value);
}

/**
 * 实现说明：
 * 1. 从 RGB 交织缓冲中读取指定通道的 2x2 邻域像素。
 * 2. 按给定横向、纵向权重执行双线性插值，返回单通道浮点采样值。
 * 注意：函数假定传入坐标已经完成边界裁剪。
 * 副作用：无。
 */
inline float bilinear_sample_channel(
    const uint8_t *rgb_data,
    int width,
    int channel,
    int x0,
    int y0,
    int x1,
    int y1,
    float wx,
    float wy)
{
    const size_t row_stride = static_cast<size_t>(width) * 3U;
    const uint8_t *row0 = rgb_data + static_cast<size_t>(y0) * row_stride;
    const uint8_t *row1 = rgb_data + static_cast<size_t>(y1) * row_stride;
    const float top_left = static_cast<float>(row0[static_cast<size_t>(x0) * 3U + channel]);
    const float top_right = static_cast<float>(row0[static_cast<size_t>(x1) * 3U + channel]);
    const float bottom_left = static_cast<float>(row1[static_cast<size_t>(x0) * 3U + channel]);
    const float bottom_right = static_cast<float>(row1[static_cast<size_t>(x1) * 3U + channel]);
    const float top = top_left + (top_right - top_left) * wx;
    const float bottom = bottom_left + (bottom_right - bottom_left) * wx;
    return top + (bottom - top) * wy;
}

/**
 * 实现说明：
 * 1. 以双线性插值把任意尺寸 RGB 图像缩放到模型输入大小。
 * 2. 按通道分别减均值、乘归一化系数，并以 CHW 形式写入 NCNN 输入张量。
 * 注意：函数直接写入 `input` 视图，不会额外申请内存。
 * 副作用：会覆盖传入 `input` 对应的底层缓冲区。
 */
void preprocess_rgb_to_input_tensor(
    const uint8_t *rgb_data,
    int width,
    int height,
    ncnn::Mat &input)
{
    ncnn::Mat input_r = input.channel(0);
    ncnn::Mat input_g = input.channel(1);
    ncnn::Mat input_b = input.channel(2);
    const float scale_x = static_cast<float>(width) / static_cast<float>(kModelInputSize);
    const float scale_y = static_cast<float>(height) / static_cast<float>(kModelInputSize);

    for (int dy = 0; dy < kModelInputSize; ++dy) {
        float *dst_r = input_r.row<float>(dy);
        float *dst_g = input_g.row<float>(dy);
        float *dst_b = input_b.row<float>(dy);

        const float src_y = ((static_cast<float>(dy) + 0.5f) * scale_y) - 0.5f;
        const int y0 = clamp_int_local(static_cast<int>(std::floor(src_y)), 0, height - 1);
        const int y1 = clamp_int_local(y0 + 1, 0, height - 1);
        const float wy = std::max(0.0f, std::min(1.0f, src_y - static_cast<float>(y0)));

        for (int dx = 0; dx < kModelInputSize; ++dx) {
            const float src_x = ((static_cast<float>(dx) + 0.5f) * scale_x) - 0.5f;
            const int x0 = clamp_int_local(static_cast<int>(std::floor(src_x)), 0, width - 1);
            const int x1 = clamp_int_local(x0 + 1, 0, width - 1);
            const float wx = std::max(0.0f, std::min(1.0f, src_x - static_cast<float>(x0)));

            const float r = bilinear_sample_channel(rgb_data, width, 0, x0, y0, x1, y1, wx, wy);
            const float g = bilinear_sample_channel(rgb_data, width, 1, x0, y0, x1, y1, wx, wy);
            const float b = bilinear_sample_channel(rgb_data, width, 2, x0, y0, x1, y1, wx, wy);

            dst_r[dx] = (r - kMeanVals[0]) * kNormVals[0];
            dst_g[dx] = (g - kMeanVals[1]) * kNormVals[1];
            dst_b[dx] = (b - kMeanVals[2]) * kNormVals[2];
        }
    }
}

/**
 * 实现说明：
 * 1. 去除字符串首尾空白字符。
 * 2. 若整行均为空白，则返回空字符串，便于标签文件加载时跳过空行。
 * 注意：不会修改输入对象本身。
 * 副作用：无。
 */
std::string trim_copy(const std::string &text)
{
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (std::string::npos == first) {
        return std::string();
    }
    const size_t last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1U);
}

/**
 * 实现说明：
 * 1. 将目录和文件名拼接为路径。
 * 2. 自动处理 base 为空或已带尾部 `/` 的情况。
 * 注意：这里只做字符串拼接，不校验路径是否真实存在。
 * 副作用：无。
 */
std::string path_join(const std::string &base, const std::string &name)
{
    if (base.empty()) {
        return name;
    }
    if ('/' == base.back()) {
        return base + name;
    }
    return base + "/" + name;
}

/**
 * 实现说明：
 * 1. 通过 `/proc/self/exe` 获取当前可执行文件所在目录。
 * 2. 失败时退回 `"."`，保证后续模型搜索仍有相对路径兜底。
 * 注意：该路径用于推断默认模型目录。
 * 副作用：会访问 `/proc` 文件系统。
 */
std::string get_executable_dir()
{
    char exe_path[1024] = {0};
    const ssize_t exe_len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (exe_len <= 0) {
        return ".";
    }

    exe_path[exe_len] = '\0';
    std::string full_path(exe_path);
    const size_t slash_pos = full_path.find_last_of('/');
    if (std::string::npos == slash_pos) {
        return ".";
    }
    return full_path.substr(0, slash_pos);
}

/**
 * 实现说明：
 * 1. 使用 `access` 判断目标文件是否具有可读权限。
 * 2. 模型参数、权重和标签文件加载前都会先走这一步快速筛查。
 * 注意：该函数只检查可读性，不保证文件内容正确。
 * 副作用：无。
 */
bool file_readable(const std::string &path)
{
    return 0 == access(path.c_str(), R_OK);
}

/**
 * 实现说明：
 * 1. 逐行读取标签文件，并忽略空白行。
 * 2. 成功时刷新全局标签列表和标签来源路径，失败时写入错误原因。
 * 注意：标签文件为空也视为初始化失败。
 * 副作用：会改写 `g_classifier_labels`、`g_classifier_label_source` 和 `g_classifier_error`。
 */
bool load_labels_from_file(const std::string &label_path)
{
    std::ifstream label_file(label_path);
    if (!label_file.is_open()) {
        g_classifier_error = "open label file failed: " + label_path;
        return false;
    }

    std::vector<std::string> labels;
    std::string line;
    while (std::getline(label_file, line)) {
        std::string trimmed = trim_copy(line);
        if (!trimmed.empty()) {
            labels.push_back(trimmed);
        }
    }

    if (labels.empty()) {
        g_classifier_error = "label file empty: " + label_path;
        return false;
    }

    g_classifier_labels = std::move(labels);
    g_classifier_label_source = label_path;
    return true;
}

/**
 * 实现说明：
 * 1. 在指定目录下拼出 param/bin/label 三个文件路径并检查可读性。
 * 2. 若文件齐全，则配置 NCNN 运行参数并依次加载模型与标签。
 * 3. 任一步失败都会更新错误信息，成功时记录当前模型目录与来源描述。
 * 注意：该函数只尝试单个目录，目录搜索顺序由上层控制。
 * 副作用：会清空并重建 `g_classifier_net`，同时刷新多项全局配置状态。
 */
bool try_load_model_dir(const std::string &dir)
{
    const std::string param_path = path_join(dir, g_classifier_model_prefix + kModelParamSuffix);
    const std::string bin_path = path_join(dir, g_classifier_model_prefix + kModelBinSuffix);
    const std::string label_path = path_join(dir, kLabelFileName);
    if (!file_readable(param_path) || !file_readable(bin_path) || !file_readable(label_path)) {
        return false;
    }

    g_classifier_net.clear();
    g_classifier_net.opt.use_vulkan_compute = false;
    g_classifier_net.opt.num_threads = std::max(1, g_classifier_num_threads);
    g_classifier_net.opt.lightmode = g_classifier_light_mode;
    g_classifier_net.opt.openmp_blocktime = g_classifier_openmp_blocktime;
    ncnn::set_omp_num_threads(std::max(1, g_classifier_num_threads));
    ncnn::set_omp_dynamic(0);
    ncnn::set_kmp_blocktime(g_classifier_openmp_blocktime);

    if (0 != g_classifier_net.load_param(param_path.c_str())) {
        g_classifier_error = "load_param failed: " + param_path;
        return false;
    }

    if (0 != g_classifier_net.load_model(bin_path.c_str())) {
        g_classifier_error = "load_model failed: " + bin_path;
        return false;
    }

    if (!load_labels_from_file(label_path)) {
        return false;
    }

    g_classifier_ready = true;
    g_classifier_model_dir = dir;
    g_classifier_model_source = param_path + " | " + bin_path;
    return true;
}

/**
 * 实现说明：
 * 1. 按类别索引从全局标签表中取出对应标签字符串。
 * 2. 索引越界时返回空串，避免调用方访问非法内存。
 * 注意：返回指针依赖 `g_classifier_labels` 生命周期。
 * 副作用：无。
 */
const char *label_for_class_id(int class_id)
{
    if ((class_id >= 0) && (class_id < static_cast<int>(g_classifier_labels.size()))) {
        return g_classifier_labels[static_cast<size_t>(class_id)].c_str();
    }
    return "";
}

/**
 * 实现说明：
 * 1. 把输入 `cv::Mat` 统一转换为 RGB 三通道格式。
 * 2. 支持 BGR、BGRA 和灰度三种常见输入，其他通道格式直接判失败。
 * 注意：空图像会立即返回 `false`。
 * 副作用：会覆盖输出参数 `rgb_image`。
 */
bool convert_mat_to_rgb(const cv::Mat &image, cv::Mat &rgb_image)
{
    if (image.empty()) {
        return false;
    }

    if (3 == image.channels()) {
        cv::cvtColor(image, rgb_image, cv::COLOR_BGR2RGB);
        return true;
    }
    if (4 == image.channels()) {
        cv::cvtColor(image, rgb_image, cv::COLOR_BGRA2RGB);
        return true;
    }
    if (1 == image.channels()) {
        cv::cvtColor(image, rgb_image, cv::COLOR_GRAY2RGB);
        return true;
    }
    return false;
}

/**
 * 实现说明：
 * 1. 清空上一轮模型加载状态与错误缓存。
 * 2. 依次尝试可执行目录附近的多个候选模型目录，找到即可立即完成初始化。
 * 3. 若全部失败，则保留最后的错误信息并打印到标准错误。
 * 注意：该函数由 `std::call_once` 驱动，只应在初始化阶段执行一次。
 * 副作用：会刷新模型、标签、错误字符串和就绪标志，并可能输出日志。
 */
void init_tiny_classifier()
{
    g_classifier_ready = false;
    g_classifier_model_dir.clear();
    g_classifier_model_source.clear();
    g_classifier_label_source.clear();
    g_classifier_error.clear();
    g_classifier_labels.clear();

    const std::string exe_dir = get_executable_dir();
    const std::array<std::string, 4> candidate_dirs = {
        path_join(exe_dir, "model"),
        exe_dir,
        path_join(exe_dir, "../model"),
        "../model",
    };

    for (const std::string &dir : candidate_dirs) {
        if (try_load_model_dir(dir)) {
            if (!target_is_sample_capture_enabled()) {
                std::printf(
                    "[target_ai] TinyClassifier loaded from %s labels=%s prefix=%s threads=%d lightmode=%d openmp_blocktime=%d\n",
                    g_classifier_model_source.c_str(),
                    g_classifier_label_source.c_str(),
                    g_classifier_model_prefix.c_str(),
                    g_classifier_num_threads,
                    g_classifier_light_mode ? 1 : 0,
                    g_classifier_openmp_blocktime);
            }
            return;
        }
    }

    if (g_classifier_error.empty()) {
        g_classifier_error =
            "can not find requested tiny classifier ncnn param/bin/labels in executable directory or ../model";
    }
    std::fprintf(stderr, "[target_ai] TinyClassifier init failed: %s\n", g_classifier_error.c_str());
}
}

/**
 * 实现说明：
 * 1. 通过 `std::call_once` 触发一次性模型初始化。
 * 2. 返回当前全局就绪标志，供外部快速判断分类器是否可用。
 * 注意：初始化失败后再次调用不会重复尝试加载。
 * 副作用：首次调用时可能加载模型、标签并输出日志。
 */
bool TinyClassifier_Init(void)
{
    std::call_once(g_classifier_init_once, init_tiny_classifier);
    return g_classifier_ready;
}

/**
 * 实现说明：
 * 1. 复用 `TinyClassifier_Init` 的惰性初始化逻辑。
 * 2. 直接返回当前模型是否可用的最终结果。
 * 注意：该函数不区分“未初始化”和“初始化失败”。
 * 副作用：首次调用时可能触发模型加载。
 */
bool TinyClassifier_IsReady(void)
{
    return TinyClassifier_Init();
}

/**
 * 实现说明：
 * 1. 返回当前模型来源字符串。
 * 2. 若尚未成功加载模型，则返回空串而不是空指针。
 * 注意：字符串存储在全局变量中，调用方无需释放。
 * 副作用：无。
 */
const char *TinyClassifier_ModelSource(void)
{
    return g_classifier_model_source.empty() ? "" : g_classifier_model_source.c_str();
}

/**
 * 实现说明：
 * 1. 先确保初始化逻辑已经执行过。
 * 2. 再返回最近一次错误信息，没有错误时返回空串。
 * 注意：该接口适合在初始化失败后直接打印人类可读原因。
 * 副作用：首次调用时可能触发模型加载。
 */
const char *TinyClassifier_LastError(void)
{
    TinyClassifier_Init();
    return g_classifier_error.empty() ? "" : g_classifier_error.c_str();
}

/**
 * 实现说明：
 * 1. 返回当前模型固定输入边长。
 * 2. 该值由编译期常量定义，不依赖运行时状态。
 * 注意：宽高相同，因此只需返回一个整数。
 * 副作用：无。
 */
int TinyClassifier_InputSize(void)
{
    return kModelInputSize;
}

/**
 * 实现说明：
 * 1. 若传入空指针或空串，则回退到默认模型前缀。
 * 2. 否则直接覆盖全局前缀字符串，供初始化阶段选取模型文件名。
 * 注意：若模型已通过 `call_once` 初始化完成，后续修改不会自动重新加载。
 * 副作用：会更新 `g_classifier_model_prefix`。
 */
void TinyClassifier_SetModelPrefix(const char *model_prefix)
{
    if ((nullptr == model_prefix) || ('\0' == model_prefix[0])) {
        g_classifier_model_prefix = kModelPrefixDefault;
        return;
    }
    g_classifier_model_prefix = model_prefix;
}

/**
 * 实现说明：
 * 1. 返回当前记录的模型前缀。
 * 2. 主要用于命令行配置回显和日志打印。
 * 注意：返回值指向内部字符串缓冲。
 * 副作用：无。
 */
const char *TinyClassifier_GetModelPrefix(void)
{
    return g_classifier_model_prefix.c_str();
}

/**
 * 实现说明：
 * 1. 设置 NCNN 推理线程数。
 * 2. 对非法值做最小 1 线程裁剪。
 * 注意：应尽量在模型初始化前调用，使配置直接作用于加载后的网络。
 * 副作用：会更新全局线程数配置。
 */
void TinyClassifier_SetNumThreads(int num_threads)
{
    g_classifier_num_threads = std::max(1, num_threads);
}

/**
 * 实现说明：
 * 1. 返回当前生效的线程数配置。
 * 2. 结果同样经过最小 1 线程裁剪。
 * 注意：用于命令行展示时可直接输出该值。
 * 副作用：无。
 */
int TinyClassifier_GetNumThreads(void)
{
    return std::max(1, g_classifier_num_threads);
}

/**
 * 实现说明：
 * 1. 更新 light mode 开关。
 * 2. 该配置会在后续 extractor 创建时应用。
 * 注意：不会主动重建已经存在的 extractor。
 * 副作用：会修改全局推理配置。
 */
void TinyClassifier_SetLightMode(bool enable)
{
    g_classifier_light_mode = enable;
}

/**
 * 实现说明：
 * 1. 返回当前 light mode 配置。
 * 2. 供外部回显推理资源策略。
 * 注意：结果只反映配置值，不代表某次推理一定已实际启用。
 * 副作用：无。
 */
bool TinyClassifier_GetLightMode(void)
{
    return g_classifier_light_mode;
}

/**
 * 实现说明：
 * 1. 更新 OpenMP blocktime 配置。
 * 2. 对负值做 0 裁剪，避免传给底层库非法参数。
 * 注意：推荐在初始化前设置。
 * 副作用：会修改全局推理配置。
 */
void TinyClassifier_SetOpenmpBlocktime(int blocktime_ms)
{
    g_classifier_openmp_blocktime = std::max(0, blocktime_ms);
}

/**
 * 实现说明：
 * 1. 返回当前记录的 OpenMP blocktime。
 * 2. 结果确保不小于 0。
 * 注意：主要用于参数回显和性能调试。
 * 副作用：无。
 */
int TinyClassifier_GetOpenmpBlocktime(void)
{
    return std::max(0, g_classifier_openmp_blocktime);
}

/**
 * 实现说明：
 * 1. 先校验输入指针和尺寸，再尝试惰性初始化模型。
 * 2. 预处理阶段把 RGB 图像缩放归一化到模型输入张量。
 * 3. 推理阶段创建 extractor、执行前向传播，并对输出 logits 做 softmax 取最大类别。
 * 4. 最终同时记录预处理、推理和总耗时，并按阈值标记结果是否有效。
 * 注意：置信度低于 `kMinAcceptProb` 时即使有类别编号也不会被视为有效结果。
 * 副作用：会访问全局模型、线程局部分配器和输入缓冲。
 */
TinyClassifierResult TinyClassifier_ClassifyRgb(
    const uint8_t *rgb_data,
    int width,
    int height)
{
    using steady_clock = std::chrono::steady_clock;

    TinyClassifierResult result;
    result.attempted = (nullptr != rgb_data) && (width > 0) && (height > 0);
    result.input_width = width;
    result.input_height = height;
    const auto total_begin = steady_clock::now();

    if (!result.attempted) {
        return result;
    }

    result.model_ready = TinyClassifier_Init();
    if (!result.model_ready) {
        result.total_ms =
            std::chrono::duration<double, std::milli>(steady_clock::now() - total_begin).count();
        return result;
    }

    const auto preprocess_begin = steady_clock::now();
    ncnn::Mat input = tiny_classifier_input_tensor();
    preprocess_rgb_to_input_tensor(rgb_data, width, height, input);
    result.preprocess_ms =
        std::chrono::duration<double, std::milli>(steady_clock::now() - preprocess_begin).count();

    const auto infer_begin = steady_clock::now();
    ncnn::Extractor extractor = g_classifier_net.create_extractor();
    extractor.set_light_mode(g_classifier_light_mode);
    extractor.set_blob_allocator(&tiny_classifier_blob_allocator());
    extractor.set_workspace_allocator(&tiny_classifier_workspace_allocator());
    if (0 != extractor.input(kInputBlobName, input)) {
        result.total_ms =
            std::chrono::duration<double, std::milli>(steady_clock::now() - total_begin).count();
        result.infer_ms =
            std::chrono::duration<double, std::milli>(steady_clock::now() - infer_begin).count();
        return result;
    }

    ncnn::Mat output;
    if (0 != extractor.extract(kOutputBlobName, output)) {
        result.total_ms =
            std::chrono::duration<double, std::milli>(steady_clock::now() - total_begin).count();
        result.infer_ms =
            std::chrono::duration<double, std::milli>(steady_clock::now() - infer_begin).count();
        return result;
    }
    result.infer_ms =
        std::chrono::duration<double, std::milli>(steady_clock::now() - infer_begin).count();

    const int element_count = output.w * std::max(1, output.h) * std::max(1, output.c);
    if (element_count > 0) {
        int max_index = 0;
        float max_logit = output[0];
        for (int index = 1; index < element_count; ++index) {
            const float logit = output[index];
            if (logit > max_logit) {
                max_logit = logit;
                max_index = index;
            }
        }

        double exp_sum = 0.0;
        for (int index = 0; index < element_count; ++index) {
            exp_sum += std::exp(static_cast<double>(output[index] - max_logit));
        }

        if (exp_sum > 0.0) {
            result.confidence =
                static_cast<float>(std::exp(static_cast<double>(output[max_index] - max_logit)) / exp_sum);
            result.class_id = max_index;
            result.label = label_for_class_id(result.class_id);
            result.valid = result.confidence >= kMinAcceptProb;
        }
    }

    result.total_ms =
        std::chrono::duration<double, std::milli>(steady_clock::now() - total_begin).count();
    return result;
}

/**
 * 实现说明：
 * 1. 先检查输入 `cv::Mat` 是否为空。
 * 2. 再统一转换到 RGB 三通道，最后复用裸数据分类入口执行推理。
 * 注意：不支持的通道格式会直接返回无效结果。
 * 副作用：会创建一份临时 RGB 图像缓冲。
 */
TinyClassifierResult TinyClassifier_Classify(const cv::Mat &image)
{
    TinyClassifierResult result;
    if (image.empty()) {
        return result;
    }

    cv::Mat rgb_image;
    if (!convert_mat_to_rgb(image, rgb_image)) {
        return result;
    }

    return TinyClassifier_ClassifyRgb(rgb_image.data, rgb_image.cols, rgb_image.rows);
}

/**
 * 实现说明：
 * 1. 兼容旧接口地调用 `TinyClassifier_Classify`。
 * 2. 始终返回最高类别的置信度，并在结果无效时返回 `-1` 类别编号。
 * 注意：该接口不会暴露更丰富的耗时和标签信息。
 * 副作用：会写出参数 `out_prob`。
 */
int MobileNet_Classify(const cv::Mat &image, float &out_prob)
{
    const TinyClassifierResult result = TinyClassifier_Classify(image);
    out_prob = result.confidence;
    return result.valid ? result.class_id : -1;
}
