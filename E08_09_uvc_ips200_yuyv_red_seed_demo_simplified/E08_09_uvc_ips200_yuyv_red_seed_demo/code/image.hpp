#ifndef __IMAGE_H__
#define __IMAGE_H__

/*
 * 图像主链路接口。
 *
 * image.cpp 做的事情可以概括成 4 步：
 * 1. 从相机帧里提取灰度图，并确定本帧扫描起点。
 * 2. 找左右边线，转到鸟瞰图后进行滤波、重采样、角点/元素检测。
 * 3. 生成中线，计算 pure_angle / Guide 等控制需要的视觉误差。
 * 4. 把调试图像、文字和检测结果发布给屏幕或上位机。
 */

#include "zf_common_headfile.hpp"
#include "zebra.hpp"

// ====================== 显示模式开关 ======================
// 0: 旧版逐飞助手 TCP 显示
// 1: 关闭旧版 TCP 画图链路，改走新的 UDP + Browser viewer
#define DISPLAY_MODE 1

// 高度 = 240 (上原图 + 下IPM)
// 宽度 = 320 (左160图像 + 右160文字)
#define TCP_TOTAL_W      680  
#define TCP_TOTAL_H      480
// ====================== 全局变量声明 ======================

extern zf_device_ips200 ips200;
extern zf_device_uvc uvc_dev;
extern uint8 mt9v03x_image[MT9V03X_H][MT9V03X_W];
extern image_t img_raw;
extern int image_line_scan_begin_y;   // 本帧实际起扫行，可能被斑马线逻辑动态改写
extern bool image_zebra_triggered;    // 斑马线是否在当前帧触发
extern int image_left_search_start_x; // 当前帧左边线实际爬行起点
extern int image_left_search_start_y;
extern int image_right_search_start_x; // 当前帧右边线实际爬行起点
extern int image_right_search_start_y;
extern int image_tc264_longest_white_x;      // TC264 风格最长白列参考 x
extern int image_tc264_longest_white_top_y;  // 最长白列向上延伸的终点 y
extern int image_tc264_longest_white_scan_y; // 本帧用于 longest-white 检测的扫描基准 y
extern int image_tc264_longest_white_height; // 当前帧选中最长白列高度
extern int image_tc264_white_peak_preference_used; // 本帧最长白列实际使用的峰选择偏好
extern int image_tc264_white_peak_sample_count;
extern int image_tc264_white_peak_accepted_count;
extern int image_tc264_white_peak_selected_rank; // 0=全局峰, 1=第一峰, 2=第二峰, -1=无
extern int image_tc264_white_peak_fallback_to_global;
extern int image_tc264_white_peak_global_x;
extern int image_tc264_white_peak_global_top_y;
extern int image_tc264_white_peak_global_height;
extern int image_tc264_white_peak_first_x;
extern int image_tc264_white_peak_first_top_y;
extern int image_tc264_white_peak_first_height;
extern int image_tc264_white_peak_second_x;
extern int image_tc264_white_peak_second_top_y;
extern int image_tc264_white_peak_second_height;
extern int image_out_of_bounds_zero_height_frames; // 最长白列高度连续为 0 的帧数
extern int image_out_of_bounds_locked;             // 连续 0 高度满阈值后的锁死出界状态
extern float pure_angle;
extern int have_lost_Lpt0_found;
extern int ipts0_num,ipts1_num;
extern int ipts0[MT9V03X_HH][2];
extern int ipts1[MT9V03X_HH][2];  
extern char cross_state_info[64];
//声明为 uint16 类型，用于存储 RGB565 彩色图像数据
extern uint16 image_copy[TCP_TOTAL_H][TCP_TOTAL_W];
extern int CBH_THRESHOLD;
/**
 * 功能：整定图像链路使用的 CBH 阈值。
 * 参数：无。
 * 返回：无。
 * 说明：通常在图像初始化或调试阶段调用，用于根据当前亮度条件刷新阈值。
 */
void calibrate_cbh_thresholds(void); // 声明整定函数
// 图像链路输出给控制链路的关键量。
// Guide         : 当前主预瞄偏差
// Guide_up      : 中距离预瞄偏差
// Guide_up_up   : 远距离预瞄偏差
// pure_angle    : 近端纯几何角度
extern float cx, cy;
extern float Guide;
extern float Guide_up;
extern float Guide_up_up;
extern float pure_angle_up;
extern float pure_angle_up_up;
extern float AIM_DISTANCE_UP;
extern float AIM_DISTANCE_UP_UP;
extern float control_debug_current_pure_angle;
extern int control_debug_weak_geometry;
extern float control_debug_centerline_y_span;
extern float control_debug_centerline_max_gap;
extern int control_debug_aim_idx;
// ====================== 函数声明 ======================
/**
 * 功能：执行一帧完整的图像处理主链路。
 * 参数：无。
 * 返回：无。
 * 说明：由 `main.cpp` 在每次取帧成功后调用，负责更新边线、元素状态和控制误差。
 */
void image_handle(uint32_t frame_id);

/**
 * 功能：初始化图像显示和调试链路。
 * 参数：无。
 * 返回：无。
 * 说明：包括旧版 TCP 显示缓存、屏幕相关资源及若干调试状态准备。
 */
void display_init(void); 

/**
 * 功能：设置图像主链路是否允许触发目标检测。
 * 参数：
 * - enabled：`true` 表示允许目标检测分支运行。
 * 返回：无。
 * 说明：通常在启动参数解析完成后统一配置。
 */
void image_set_target_detect_enabled(bool enabled);
/**
 * 功能：查询目标检测分支当前是否被启用。
 * 参数：无。
 * 返回：`true` 表示本帧允许进入目标检测流程。
 * 说明：图像主循环可据此跳过检测相关开销。
 */
bool image_is_target_detect_enabled(void);
/**
 * 功能：查询最长白列出界保护是否已经锁死。
 * 参数：无。
 * 返回：`true` 表示已连续多帧最长白列高度为 0，底盘控制必须保持停转。
 * 说明：锁死后视觉处理仍按帧继续运行，但控制层不得恢复电机输出。
 */
bool image_out_of_bounds_is_locked(void);
/**
 * 功能：查询当前最长白列 0 高度连续计数。
 * 参数：无。
 * 返回：连续高度为 0 的帧数，达到阈值后保持在阈值附近。
 * 说明：用于调试保护触发过程。
 */
int image_get_out_of_bounds_zero_height_frames(void);

#endif
