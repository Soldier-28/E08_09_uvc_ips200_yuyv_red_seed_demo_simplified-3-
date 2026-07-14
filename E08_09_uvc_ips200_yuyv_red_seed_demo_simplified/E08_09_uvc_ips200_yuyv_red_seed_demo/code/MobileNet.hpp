#ifndef MOBILENET_H
#define MOBILENET_H

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

struct TinyClassifierResult
{
    bool attempted = false;
    bool model_ready = false;
    bool valid = false;
    int class_id = -1;
    float confidence = 0.0f;
    int input_width = 0;
    int input_height = 0;
    double preprocess_ms = 0.0;
    double infer_ms = 0.0;
    double total_ms = 0.0;
    const char *label = "";
};

/**
 * 功能：按当前模型前缀和运行参数初始化 TinyClassifier。
 * 参数：无。
 * 返回：`true` 表示模型与标签均已成功加载，`false` 表示初始化失败。
 * 说明：函数内部带一次性初始化语义，重复调用通常只会返回已有状态。
 */
bool TinyClassifier_Init(void);
/**
 * 功能：查询分类器是否已经处于可推理状态。
 * 参数：无。
 * 返回：`true` 表示当前可直接执行推理。
 * 说明：若尚未初始化，函数会根据上下文推断触发一次惰性初始化检查。
 */
bool TinyClassifier_IsReady(void);
/**
 * 功能：返回当前实际加载模型所在的目录或来源描述。
 * 参数：无。
 * 返回：指向内部静态字符串的只读指针，失败时可能为空串。
 * 说明：主要用于启动日志和调试输出。
 */
const char *TinyClassifier_ModelSource(void);
/**
 * 功能：读取最近一次模型初始化或推理准备阶段的错误描述。
 * 参数：无。
 * 返回：指向内部错误字符串的只读指针；若无错误则返回空串。
 * 说明：适合在模型未就绪时输出到控制台。
 */
const char *TinyClassifier_LastError(void);
/**
 * 功能：获取分类器期望的正方形输入边长。
 * 参数：无。
 * 返回：模型输入宽高，单位为像素。
 * 说明：调用方可据此决定 ROI 缩放和预处理尺寸。
 */
int TinyClassifier_InputSize(void);
/**
 * 功能：设置待加载模型的文件名前缀。
 * 参数：
 * - model_prefix：模型名前缀，例如不带扩展名的 `tiny_classifier_fp32`。
 * 返回：无。
 * 说明：应在首次初始化前设置，后续是否生效取决于模型是否已被加载。
 */
void TinyClassifier_SetModelPrefix(const char *model_prefix);
/**
 * 功能：获取当前记录的模型前缀。
 * 参数：无。
 * 返回：指向内部静态字符串的只读指针。
 * 说明：常用于打印当前推理配置。
 */
const char *TinyClassifier_GetModelPrefix(void);
/**
 * 功能：设置 NCNN 推理线程数。
 * 参数：
 * - num_threads：期望线程数，小于 1 时会在实现中被修正。
 * 返回：无。
 * 说明：建议在模型初始化前配置，以便加载时直接应用。
 */
void TinyClassifier_SetNumThreads(int num_threads);
/**
 * 功能：读取当前配置的 NCNN 推理线程数。
 * 参数：无。
 * 返回：线程数，最小为 1。
 * 说明：返回的是经过裁剪后的有效配置值。
 */
int TinyClassifier_GetNumThreads(void);
/**
 * 功能：开启或关闭 NCNN extractor 的 light mode。
 * 参数：
 * - enable：`true` 表示启用轻量内存模式。
 * 返回：无。
 * 说明：该配置主要影响推理过程中的中间张量复用策略。
 */
void TinyClassifier_SetLightMode(bool enable);
/**
 * 功能：查询当前是否启用了 light mode。
 * 参数：无。
 * 返回：`true` 表示已启用轻量模式。
 * 说明：用于外部展示当前推理资源配置。
 */
bool TinyClassifier_GetLightMode(void);
/**
 * 功能：设置 OpenMP blocktime 参数。
 * 参数：
 * - blocktime_ms：线程池保持活跃的时间，单位毫秒。
 * 返回：无。
 * 说明：该参数影响多线程推理时的调度延迟与功耗表现。
 */
void TinyClassifier_SetOpenmpBlocktime(int blocktime_ms);
/**
 * 功能：读取当前 OpenMP blocktime 配置。
 * 参数：无。
 * 返回：blocktime，单位毫秒。
 * 说明：返回值已在实现中限制为非负数。
 */
int TinyClassifier_GetOpenmpBlocktime(void);
/**
 * 功能：对一帧 RGB 裸数据执行分类，并返回完整推理结果。
 * 参数：
 * - rgb_data：按 RGBRGB... 排列的输入像素数据。
 * - width：输入图像宽度。
 * - height：输入图像高度。
 * 返回：包含是否尝试、是否有效、类别号、置信度与耗时的结果结构体。
 * 说明：调用方需保证指针和尺寸有效，否则结果会标记为未成功推理。
 */
TinyClassifierResult TinyClassifier_ClassifyRgb(
    const uint8_t *rgb_data,
    int width,
    int height);
/**
 * 功能：对 `cv::Mat` 图像执行分类。
 * 参数：
 * - image：输入图像，支持由实现层自动转换为 RGB 的常见通道格式。
 * 返回：完整的分类结果结构体。
 * 说明：这是上层最常用的同步分类入口。
 */
TinyClassifierResult TinyClassifier_Classify(const cv::Mat &image);

/**
 * 功能：兼容旧接口地执行一次分类，并只返回类别编号与概率。
 * 参数：
 * - image：输入图像。
 * - out_prob：输出最高类别概率。
 * 返回：预测类别编号，失败时由实现层决定约定值。
 * 说明：该接口主要用于平滑替换旧版 `MobileNet_Classify` 调用点。
 */
int MobileNet_Classify(const cv::Mat &image, float &out_prob);

#endif
