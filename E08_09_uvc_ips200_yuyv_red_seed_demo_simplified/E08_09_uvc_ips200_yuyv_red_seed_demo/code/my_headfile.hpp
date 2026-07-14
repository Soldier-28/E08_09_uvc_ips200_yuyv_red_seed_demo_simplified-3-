#ifndef _MY_HEADFILE_H_
#define _MY_HEADFILE_H_

/*
 * 工程总引导头文件。
 *
 * 阅读顺序建议：
 * 1. 先看 user/main.cpp，理解“相机取帧 + 图像处理 + 控制线程 + 上位机发图”的总调度。
 * 2. 再看 image.cpp，理解赛道边线提取、透视变换、中线生成和控制误差计算。
 * 3. 然后看 target.cpp / openCV_find_red.cpp，理解红色目标检测与异步 AI 分类。
 * 4. 最后看 Car_control.cpp，理解视觉误差如何转成左右轮 PWM。
 *
 * 这个头文件的职责不是放算法，而是统一声明整套工程最常共享的：
 * - 图像尺寸、扫描起点、道路宽度等基础参数
 * - 图像结构体与像素访问宏
 * - 各模块共用的全局对象和关键状态量
 * - 主要模块头文件的集中包含
 */

#include "zf_common_headfile.hpp"
#include <string.h>
#include <math.h> 
#include <stdio.h>

// 轮询类 printf 统一开关。
// 默认关闭，避免逐帧 / 逐轮询日志持续刷屏；如需恢复调试，把值改成 1 即可。
#ifndef POLL_PRINTF_ENABLED
#define POLL_PRINTF_ENABLED 0
#endif

#if POLL_PRINTF_ENABLED
#define POLL_PRINTF(...) printf(__VA_ARGS__)
#define POLL_FFLUSH(stream) fflush(stream)
#else
#define POLL_PRINTF(...) ((void)0)
#define POLL_FFLUSH(stream) ((void)0)
#endif

// ====================== 1. 基础尺寸与扫描参数 ======================
#ifndef UVC_WIDTH
#define UVC_WIDTH 320
#endif
#ifndef UVC_HEIGHT
#define UVC_HEIGHT 240
#endif

#define MT9V03X_W        320  // 宽度
#define MT9V03X_H        240  // 高度
#define MT9V03X_HH       160  // 边线数组最大长度

// 参数宏
// BEGIN_Y 是默认起扫行。识别到斑马线时，系统会临时把起扫行上提，
// 让边线搜索避开近处的强干扰区域。
#define BEGIN_X          20   
#define BEGIN_Y          170  // 默认种子起扫行，斑马线仅在当前帧命中时临时抬高
#define RIGHT_ANGLE_THRES_MAX      1.00f
#define RIGHT_ANGLE_THRES_MIN      0.85f

// ====================== 2. 图像结构 ======================
typedef struct image {
    uint8 *data;     // 图像数据指针 (这里保持 uint8* 不变，因为像素的灰度值还是 0~255)
    uint16 width;    // 图像宽度 【原为 uint8 -> 修改为 uint16，以容纳 320】
    uint16 height;   // 图像高度 【原为 uint8 -> 修改为 uint16，保持统一】
    uint16 step;     // 行步长   【原为 uint8 -> 修改为 uint16，以容纳 320】
} image_t;

// ====================== 3. 跨模块共享对象 / 状态 ======================
extern zf_device_ips200 ips200;
extern zf_device_uvc uvc_dev;
extern int image_line_scan_begin_y;
extern bool image_zebra_triggered;

// 图像算法关键参数。
// 这些参数主要由 image.cpp 使用，其他模块通过 extern 共享读取。
extern int block_size;
extern int clip_value;
extern float sample_dist;
extern int pixel_per_meter;
extern float angle_dist;
extern int line_blur_kernel;
extern int nms_kernel;
extern float ROAD_WIDTH;


extern int rpts0s_num, rpts1s_num;              // 左右边线点数
extern float rpts0s[MT9V03X_HH][2];             // 左边线坐标
extern float rpts1s[MT9V03X_HH][2];             // 右边线坐标
extern int Lpt0_found, Lpt1_found;              // 左右L角点标志
extern int Lpt0_rpts0s_id, Lpt1_rpts1s_id;      // 左右L角点索引
extern bool is_straight0, is_straight1;         // 左右长直道标志
extern int cross_enc_count;                     // 十字编码器计数
extern int cross_debug_right_corner_valid_count;
extern int cross_debug_right_corner_first_id;
extern int cross_debug_right_corner_best_id;
extern int cross_debug_right_corner_pick_id;
extern int cross_debug_right_corner_pick_source;
extern float cross_debug_right_corner_first_angle_deg;
extern float cross_debug_right_corner_first_conf_deg;
extern float cross_debug_right_corner_first_thres_deg;
extern float cross_debug_right_corner_first_dx;
extern float cross_debug_right_corner_first_dy;
extern float cross_debug_right_corner_best_angle_deg;
extern float cross_debug_right_corner_best_conf_deg;
extern float cross_debug_right_corner_best_thres_deg;
extern float cross_debug_right_corner_best_dx;
extern float cross_debug_right_corner_best_dy;
extern int cross_debug_right_corner_recheck_ok;
extern float cross_debug_right_corner_recheck_angle_deg;
extern float cross_debug_right_corner_recheck_dx;
extern float cross_debug_right_corner_recheck_dy;

// ====================== 4. 工具函数 / 像素访问宏 ======================
/**
 * 功能：把整数值裁剪到给定闭区间内。
 * 参数：
 * - x：待裁剪值。
 * - low：下界。
 * - up：上界。
 * 返回：落在 `[low, up]` 区间内的结果。
 * 说明：该工具函数被图像扫描、坐标映射和显示绘制等多个模块复用。
 */
int clip(int x, int low, int up);

// 访问宏
// AT:      直接取像素，不做边界保护
// AT_CLIP: 自动裁边，适合扫描 / 阈值 / 邻域算法
#define AT(img, x, y) ((img)->data[(y)*(img)->step + (x)])
#define AT_CLIP(img, x, y) AT(img, clip(x, 0, (img)->width-1), clip(y, 0, (img)->height-1))

// ====================== 5. 透视 / 逆透视 ======================
// 原图坐标 <-> 鸟瞰图坐标 的换算接口。
// 图像链路先在原图找边线，再转到鸟瞰图做几何分析和控制量计算。
/**
 * 功能：计算原图点在鸟瞰图中的 x 坐标。
 * 参数：
 * - x：原图 x。
 * - y：原图 y。
 * 返回：投影后的鸟瞰 x。
 * 说明：与 `Cal_rot_y` 配合使用，组成完整透视变换。
 */
float Cal_rot_x(float x, float y);
/**
 * 功能：计算原图点在鸟瞰图中的 y 坐标。
 * 参数：
 * - x：原图 x。
 * - y：原图 y。
 * 返回：投影后的鸟瞰 y。
 * 说明：调用方通常将其与 `Cal_rot_x` 同时使用。
 */
float Cal_rot_y(float x, float y);
/**
 * 功能：把鸟瞰图点反投影回原图 x 坐标。
 * 参数：
 * - x：鸟瞰图 x。
 * - y：鸟瞰图 y。
 * 返回：反投影后的原图 x。
 * 说明：主要用于显示叠加与旧参数迁移。
 */
float Cal_inv_rot_x(float x, float y);
/**
 * 功能：把鸟瞰图点反投影回原图 y 坐标。
 * 参数：
 * - x：鸟瞰图 x。
 * - y：鸟瞰图 y。
 * 返回：反投影后的原图 y。
 * 说明：返回值通常还需要结合有效底边语义做进一步裁剪。
 */
float Cal_inv_rot_y(float x, float y);

// ====================== 5.1 crop 后统一坐标语义 ======================
// 说明：
// 1. zf_device_uvc 保持 320x240 输出，但会把底部 crop 掉的区域清空。
// 2. 算法层必须统一改用“有效底边”语义，避免继续把被裁掉的黑区当成真实赛道。
// 3. legacy_y 表示历史上基于 239 底边写死的原图行坐标，映射后仍处于原图坐标系，
//    但会按当前有效底边做底边相对平移与裁剪。
constexpr int IMAGE_LEGACY_BOTTOM_ROW = MT9V03X_H - 1;

/**
 * 实现说明：
 * 1. 把原图行坐标限制在历史 0 到 239 的合法范围内。
 * 2. 该函数只处理原始行号合法性，不关心当前 crop 后的有效高度。
 * 注意：这里保留 legacy 语义，供后续映射函数继续换算。
 * 副作用：无。
 */
inline int image_clamp_raw_row(int row)
{
    return (row < 0) ? 0 : ((row > IMAGE_LEGACY_BOTTOM_ROW) ? IMAGE_LEGACY_BOTTOM_ROW : row);
}

/**
 * 实现说明：
 * 1. 直接读取 UVC 设备配置的底部裁剪行数。
 * 2. 返回值用于统一解释当前帧中哪些底部区域已经失效。
 * 注意：该函数依赖全局 `uvc_dev` 已经完成初始化。
 * 副作用：无。
 */
inline int image_get_bottom_crop_rows()
{
    return static_cast<int>(uvc_dev.get_bottom_crop_rows());
}

/**
 * 实现说明：
 * 1. 读取相机当前有效图像高度。
 * 2. 若设备返回异常值，则兜底为 1，避免后续出现除零或负索引。
 * 注意：返回的是 crop 后仍可用于算法的有效高度。
 * 副作用：无。
 */
inline int image_get_effective_image_height()
{
    const int effective_height = static_cast<int>(uvc_dev.get_effective_image_height());
    return (effective_height > 0) ? effective_height : 1;
}

/**
 * 实现说明：
 * 1. 根据当前有效图像高度计算“可用底边”的行号。
 * 2. 该行号会随底部 crop 动态上移。
 * 注意：返回值与旧工程固定使用的 239 不再等价。
 * 副作用：无。
 */
inline int image_get_effective_bottom_row()
{
    return image_get_effective_image_height() - 1;
}

/**
 * 实现说明：
 * 1. 先把旧语义下的行号换算为“距离历史底边的相对偏移”。
 * 2. 再把这段偏移映射到当前有效底边，并做上下界裁剪。
 * 注意：该函数是旧参数迁移到当前 crop 语义的关键桥梁。
 * 副作用：无。
 */
inline int image_map_legacy_bottom_relative_row(int legacy_y)
{
    const int clamped_legacy_y = image_clamp_raw_row(legacy_y);
    const int offset_from_legacy_bottom = IMAGE_LEGACY_BOTTOM_ROW - clamped_legacy_y;
    int mapped_y = image_get_effective_bottom_row() - offset_from_legacy_bottom;
    if(mapped_y < 0)
    {
        mapped_y = 0;
    }
    const int effective_bottom = image_get_effective_bottom_row();
    if(mapped_y > effective_bottom)
    {
        mapped_y = effective_bottom;
    }
    return mapped_y;
}

/**
 * 实现说明：
 * 1. 以当前有效底边向上预留固定边距，得到默认起扫行。
 * 2. 当底部 crop 增加时，该值会自动跟随上移。
 * 注意：函数只提供默认值，最终起扫行仍可能被斑马线等逻辑覆盖。
 * 副作用：无。
 */
inline int image_get_default_scan_begin_y()
{
    constexpr int kScanBeginMarginFromBottom = 5;
    const int scan_begin_y = image_get_effective_bottom_row() - kScanBeginMarginFromBottom;
    return (scan_begin_y > 0) ? scan_begin_y : 0;
}

/**
 * 实现说明：
 * 1. 先把旧语义 IPM 点反投影到原图，再将 y 坐标适配到当前有效底边。
 * 2. 最后重新透视回当前语义下的 IPM x 坐标。
 * 注意：该函数只返回映射后的 x 分量，通常需要与 `image_map_legacy_ipm_y` 配套调用。
 * 副作用：无。
 */
inline float image_map_legacy_ipm_x(float legacy_ipm_x, float legacy_ipm_y)
{
    const float legacy_raw_x = Cal_inv_rot_x(legacy_ipm_x, legacy_ipm_y);
    const float legacy_raw_y = Cal_inv_rot_y(legacy_ipm_x, legacy_ipm_y);
    const int mapped_raw_y = image_map_legacy_bottom_relative_row(static_cast<int>(roundf(legacy_raw_y)));
    return Cal_rot_x(legacy_raw_x, static_cast<float>(mapped_raw_y));
}

/**
 * 实现说明：
 * 1. 使用与 `image_map_legacy_ipm_x` 相同的迁移流程，把旧语义 IPM 点适配到当前有效底边。
 * 2. 返回的是当前语义下的 IPM y 分量。
 * 注意：用于把历史写死的鸟瞰锚点迁移到 crop 后仍正确的位置。
 * 副作用：无。
 */
inline float image_map_legacy_ipm_y(float legacy_ipm_x, float legacy_ipm_y)
{
    const float legacy_raw_x = Cal_inv_rot_x(legacy_ipm_x, legacy_ipm_y);
    const float legacy_raw_y = Cal_inv_rot_y(legacy_ipm_x, legacy_ipm_y);
    const int mapped_raw_y = image_map_legacy_bottom_relative_row(static_cast<int>(roundf(legacy_raw_y)));
    return Cal_rot_y(legacy_raw_x, static_cast<float>(mapped_raw_y));
}

/**
 * 实现说明：
 * 1. 把当前语义下的 IPM 点反投影到原图 x 坐标。
 * 2. 再限制到合法列范围，避免显示叠加和采样访问越界。
 * 注意：这里只裁剪列坐标，不处理 y 方向 crop 语义。
 * 副作用：无。
 */
inline int image_project_ipm_to_raw_x(float ipm_x, float ipm_y)
{
    const int raw_x = static_cast<int>(roundf(Cal_inv_rot_x(ipm_x, ipm_y)));
    return clip(raw_x, 0, MT9V03X_W - 1);
}

/**
 * 实现说明：
 * 1. 把当前语义下的 IPM 点做一次纯逆透视，得到原图 y 坐标。
 * 2. 随后按当前有效底边裁剪，避免把已经 crop 掉的区域重新映射回来。
 * 注意：根据上下文推断，这里刻意避免再次做 legacy 底边映射，以防出现二次修正。
 * 副作用：无。
 */
inline int image_project_ipm_to_raw_y(float ipm_x, float ipm_y)
{
    // ipm_x/ipm_y 已经是“当前有效画面语义”下的鸟瞰坐标：
    // - 左右边线 rpts0s/rpts1s 与中线 rptsn 都是用当前 raw 点经 rot 直接算出来的
    // - legacy 底边修正只应发生在“旧语义坐标 -> 当前语义坐标”的迁移阶段
    // 因此这里回投原图时只能做一次纯逆透视，再按当前有效画面裁剪；
    // 若再次做 bottom-relative 映射，会把 y 二次修正，导致原图叠加线严重跑偏。
    const int raw_y = static_cast<int>(roundf(Cal_inv_rot_y(ipm_x, ipm_y)));
    return clip(raw_y, 0, image_get_effective_bottom_row());
}

// ====================== 6. 图像处理主能力 ======================
/**
 * 功能：对点集做滑动窗口平滑。
 * 参数：
 * - pts_in：输入点集。
 * - num：输入点数。
 * - pts_out：输出点集。
 * - kernel：平滑核宽度。
 * 返回：无。
 * 说明：常用于边线在鸟瞰图中的去抖处理。
 */
void blur_points(float pts_in[][2], int num, float pts_out[][2], int kernel);
/**
 * 功能：按固定弧长间距对点集重新采样。
 * 参数：
 * - pts_in：输入点集。
 * - num1：输入点数。
 * - pts_out：输出点集。
 * - num2：返回输出点数。
 * - dist：相邻采样点目标间距。
 * 返回：无。
 * 说明：重采样后可让角度计算和元素识别更加稳定。
 */
void resample_points(float pts_in[][2], int num1, float pts_out[][2], int *num2, float dist);
/**
 * 功能：估计点集各位置的局部切线角度。
 * 参数：
 * - pts_in：输入点集。
 * - num：点数。
 * - angle_out：输出角度数组。
 * - dist：用于估角的前后采样距离。
 * 返回：无。
 * 说明：结果常作为角点检测和十字/圆环判据的基础特征。
 */
void local_angle_points(float pts_in[][2], int num, float angle_out[], int dist);
/**
 * 功能：对角度序列做非极大值抑制。
 * 参数：
 * - angle_in：输入角度强度。
 * - num：数组长度。
 * - angle_out：抑制后的输出数组。
 * - kernel：邻域大小。
 * 返回：无。
 * 说明：可减少重复角点响应，提高后续元素识别的稳定性。
 */
void nms_angle(float angle_in[], int num, float angle_out[], int kernel);

/**
 * 功能：从给定种子点出发，按左手法则寻找左边线。
 * 参数：
 * - img：输入图像。
 * - block_size：局部阈值块大小。
 * - clip_value：阈值裁剪参数。
 * - x：起始列。
 * - y：起始行。
 * - pts：输出点集。
 * - num：返回点数。
 * 返回：无。
 * 说明：该接口服务于主巡线流程，具体判定策略在实现中定义。
 */
void findline_lefthand_adaptive(image_t *img, int block_size, int clip_value, int x, int y, int pts[][2], int *num);
/**
 * 功能：从给定种子点出发，按右手法则寻找右边线。
 * 参数：
 * - img：输入图像。
 * - block_size：局部阈值块大小。
 * - clip_value：阈值裁剪参数。
 * - x：起始列。
 * - y：起始行。
 * - pts：输出点集。
 * - num：返回点数。
 * 返回：无。
 * 说明：通常与左手法则版本配对使用，用于恢复完整赛道边界。
 */
void findline_righthand_adaptive(image_t *img, int block_size, int clip_value, int x, int y, int pts[][2], int *num);

/**
 * 功能：执行一帧图像主处理流程。
 * 参数：无。
 * 返回：无。
 * 说明：由主循环按帧调用，是图像链路对外暴露的总入口。
 */
void image_handle(uint32_t frame_id);

// ====================== 7. 模块汇总包含 ======================
#include "pid.hpp"
#include "cross.hpp"
#include "circle.hpp"
#include "image.hpp"
#include "Car_control.hpp"
#include "motor.hpp"
#include "encouder.hpp"
#include "target.hpp" 
#include "pid.hpp"
#include "road.hpp"
#include "zebra.hpp"

#endif
