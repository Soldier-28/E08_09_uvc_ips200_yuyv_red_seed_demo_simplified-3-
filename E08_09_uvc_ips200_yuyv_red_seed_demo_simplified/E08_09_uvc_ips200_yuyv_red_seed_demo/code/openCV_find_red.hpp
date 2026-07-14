#ifndef _OPENCV_FIND_RED_HPP_
#define _OPENCV_FIND_RED_HPP_

/*
 * 红色种子 / 目标板底层检测接口。
 *
 * 这里定义的是“单帧检测器”的输入输出格式：
 * - 输入：YUYV 原始帧 + 当前帧对应的赛道边线快照
 * - 输出：红色框、裁剪图、IPM 坐标、调试指标
 *
 * target.cpp 负责多线程调度和结果发布，
 * openCV_find_red.cpp 负责真正的单帧几何 / 颜色 / 连通域检测。
 */

#include "my_headfile.hpp"

#include <stddef.h>
#include <stdint.h>

constexpr int TARGET_ACTIVE_ROI_TOP = 0;
constexpr int TARGET_ACTIVE_ROI_BOTTOM = 240;
constexpr int TARGET_CORRIDOR_Y_TOP = 70;
constexpr int TARGET_CORRIDOR_Y_BOTTOM = 239;
constexpr int TARGET_CROP_SIZE = 80;
constexpr double TARGET_MIN_AREA = 20.0;
constexpr float TARGET_MIN_ROTATED_RATIO = 1.1f;

typedef struct
{
    int x;
    int y;
    int width;
    int height;
} target_rect_t;

typedef struct
{
    float x;
    float y;
} target_point2f_t;

typedef struct
{
    bool found;
    target_rect_t red_rect;
    bool target_roi_valid;
    uint16_t target_roi_width;
    uint16_t target_roi_height;
    uint8_t target_roi_rgb[TARGET_CROP_SIZE * TARGET_CROP_SIZE * 3];
    target_rect_t lab_roi;
    target_point2f_t trap_pts[4];
    target_point2f_t ipm_corners[4];
    target_point2f_t crop_ipm_pts[4];
    double max_area;
    float max_ratio;
    int max_width;
    int thres_a;
    int thres_b;
    int thres_l_max;
    int real_l;
    int real_a;
    int real_b;
    float debug_track_growth_delta;
    int debug_track_growth_dir;
    int debug_crop_side;
    int debug_hold_previous_side;
    float debug_left_candidate_score;
    float debug_right_candidate_score;
    float debug_temporal_iou;
    int debug_contour_count;
    int debug_candidate_count;
    int debug_refined_contour_count;
    float debug_refined_best_score;
    int debug_fail_code;
    int debug_refine_stage;
    int debug_search_roi_x;
    int debug_search_roi_w;
    int debug_roi_pixel_count;
    int debug_raw_mask_pixels;
    int debug_mask_pixels;
    int debug_temporal_valid;
    int debug_temporal_miss_frames;
    float debug_best_candidate_score;
    int debug_edge_band_found;
    int debug_rotated_body_found;
    int debug_rotated_body_rejected;
    float debug_rotated_body_iou_coarse;
    float debug_rotated_body_iou_temporal;
    float debug_rotated_body_area_ratio;
    int debug_pending_side;
    int debug_pending_side_count;
    int debug_quality_flags;
    int debug_stability_hold;
} Red_Target_t;

extern uint8_t final_cv_mask[240][320];

// lane_snapshot 让目标检测器知道“红色区域是否仍处于赛道走廊中”，
// 用来抑制赛道外误检，并把结果统一映射到当前帧对应的 IPM 几何空间。
struct TargetDetectorLaneSnapshot
{
    int ipts0_num = 0;
    int ipts1_num = 0;
    int ipts0[MT9V03X_HH][2] = {};
    int ipts1[MT9V03X_HH][2] = {};
    int effective_image_height = MT9V03X_H;
    int effective_bottom_row = MT9V03X_H - 1;
    int crop_bottom_rows = 0;
    float rot[3][3] = {};
    float inv_rot[3][3] = {};
};

struct TargetDetectorDebugExport
{
    uint8_t final_cv_mask[240][320] = {};
    int lab_lane_profile_y = 0;
    int lab_lane_profile_h = 0;
    int lab_lane_left[MT9V03X_H] = {};
    int lab_lane_right[MT9V03X_H] = {};
};

// 调试失败码，便于串口 / 上位机快速定位失败发生在哪一阶段。
enum
{
    TARGET_DEBUG_FAIL_NONE = 0,
    TARGET_DEBUG_FAIL_NO_RED_SEED = 1,
    TARGET_DEBUG_FAIL_NO_RED_COMPONENT = 2,
    TARGET_DEBUG_FAIL_COMPONENT_TOO_SMALL = 3,
    TARGET_DEBUG_FAIL_INVALID_CROP = 4,
};

/**
 * 功能：在单帧 YUYV 图像中检测红色目标板，并输出几何与裁剪结果。
 * 参数：
 * - frame_yuyv：原始 YUYV 帧指针。
 * - frame_yuyv_size：帧缓冲区总字节数。
 * - frame_stride_bytes：每行步长，单位字节。
 * - frame_width：图像宽度。
 * - frame_height：图像高度。
 * - lane_snapshot：与该帧配套的赛道几何快照。
 * - debug_export：可选调试导出缓存，为空则跳过额外导出。
 * - generate_target_roi：是否生成后续 AI 分类需要的目标 ROI。
 * 返回：单帧检测结果结构体。
 * 说明：该函数不处理多线程发布，只关注当前帧的颜色、几何和裁剪分析。
 */
Red_Target_t Find_Target_Board_From_YUYV(
    const uint8_t *frame_yuyv,
    size_t frame_yuyv_size,
    uint32_t frame_stride_bytes,
    uint32_t frame_width,
    uint32_t frame_height,
    const TargetDetectorLaneSnapshot *lane_snapshot,
    TargetDetectorDebugExport *debug_export,
    bool generate_target_roi);

/**
 * 功能：重置检测器的时序状态与历史缓存。
 * 参数：无。
 * 返回：无。
 * 说明：用于在场景突变、任务切换或调试时强制从干净状态重新开始检测。
 */
void Reset_Target_Board_Detector_State(void);
/**
 * 功能：请求检测器在合适时机执行一次状态重置。
 * 参数：无。
 * 返回：无。
 * 说明：适合由外部线程发起，避免直接打断当前检测流程。
 */
void Request_Target_Board_Detector_Reset(void);

/**
 * 功能：预热红色目标检测器。
 * 参数：无。
 * 返回：无。
 * 说明：可提前分配中间缓存并触发首次路径，减轻第一次正式检测的耗时抖动。
 */
void Warmup_Target_Board_Detector(void);

#endif
