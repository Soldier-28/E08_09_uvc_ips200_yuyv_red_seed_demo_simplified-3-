#ifndef _TARGET_HPP_
#define _TARGET_HPP_

/*
 * 红色目标 / 目标板模块接口。
 *
 * 这个模块负责两件事：
 * 1. 在图像线程里接收当前帧、缓存赛道快照，并把检测任务异步投递出去。
 * 2. 在后台线程里完成红色目标检测、ROI 裁剪、AI 分类与样本保存，
 *    再把结果安全发布回全局状态，供 image.cpp / viewer / 控制逻辑读取。
 */

#include "my_headfile.hpp"

struct TargetDetectorLaneSnapshot;
struct perf_stage_accumulator;

enum target_state_e {
    TARGET_NONE = 0,
    TARGET_FOUND,
    TARGET_STRAIGHT_BYPASS,
    TARGET_CURVE_BYPASS,
    TARGET_PASSING,
    TARGET_DONE
};

enum target_bypass_mode_e {
    BYPASS_MODE_NONE = 0,
    BYPASS_MODE_STRAIGHT = 1,
    BYPASS_MODE_CURVE = 2
};

enum target_bypass_turn_dir_e {
    BYPASS_TURN_NONE = 0,
    BYPASS_TURN_LEFT = -1,
    BYPASS_TURN_RIGHT = 1
};

enum target_curve_side_e {
    CURVE_SIDE_UNKNOWN = 0,
    CURVE_SIDE_LEFT = -1,
    CURVE_SIDE_RIGHT = 1
};

enum target_centerline_rule_e {
    TARGET_CENTERLINE_RULE_NORMAL = 0,
    TARGET_CENTERLINE_RULE_STRAIGHT_LEFT_EDGE = 1,
    TARGET_CENTERLINE_RULE_STRAIGHT_RIGHT_EDGE = 2,
    TARGET_CENTERLINE_RULE_LEFT_CURVE_LEFT_TURN_SHIFT_RIGHT_EDGE = 3,
    TARGET_CENTERLINE_RULE_LEFT_CURVE_RIGHT_TURN_RIGHT_EDGE = 4,
    TARGET_CENTERLINE_RULE_RIGHT_CURVE_LEFT_TURN_LEFT_EDGE = 5,
    TARGET_CENTERLINE_RULE_RIGHT_CURVE_RIGHT_TURN_SHIFT_LEFT_EDGE = 6,
    TARGET_CENTERLINE_RULE_FALLBACK = 7
};

extern enum target_state_e target_state;
extern int target_override_track_type; 
extern float target_shift_offset;     
extern float current_steer_error;
extern float straight_curve_error_threshold;
extern float curve_bypass_centerline_shift_scale;
extern int32_t bypass_exit_encoder_threshold;
extern float bypass_fast_steer_boost;
extern int32_t bypass_mode;
extern int32_t bypass_turn_dir;
extern int32_t bypass_curve_side;
extern bool bypass_exit_red_lost;
extern bool bypass_exit_encoder_ready;
extern bool bypass_curve_scan_widen_active;
extern bool bypass_fast_steer_boost_active;
extern float bypass_fast_steer_boost_applied;
extern int32_t bypass_centerline_rule;
extern bool bypass_centerline_valid;
extern bool bypass_exit_require_both;


typedef struct {
    int32_t encoder_threshold; 
    float guide_output;       
} BlindPathNode_t;

// 暴露给外部的路径数组和长度
extern BlindPathNode_t right_bypass_path[];
extern int right_path_len;

// 差速车盲跑接管变量。
// 当视觉短时不可用，但绕行策略已经确定时，可直接接管控制量。
extern bool target_is_blind_passing; 
extern float target_blind_guide;     
extern bool target_scan_lock_active;

/**
 * 功能：初始化绕行盲行路径表。
 * 参数：无。
 * 返回：无。
 * 说明：通常在系统启动时调用一次，为后续记录和执行绕行路径节点做准备。
 */
void Init_Bypass_Path(void);             
/**
 * 功能：向当前盲行路径表追加一个引导节点。
 * 参数：
 * - set_guide：该节点希望控制层输出的引导量。
 * 返回：无。
 * 说明：根据上下文推断，节点的编码器阈值会在实现层按当前状态自动补齐。
 */
void Record_Path_Node(float set_guide);  

// === 暴露给 image.cpp 的红色标志物真实坐标 ===
extern int target_red_x;
extern int target_red_y;
extern int target_red_w;
extern int target_red_h;

// 暴露给 image.cpp 用于 TCP 显示的底层实时监测参数
extern double target_debug_area;
extern float target_debug_ratio;
extern int target_debug_width;
extern int target_debug_thres_a; 
extern int target_debug_thres_b;
extern int target_debug_thres_l_max;
extern int target_debug_real_l;
extern int target_debug_real_a; 
extern int target_debug_real_b; 
extern float target_debug_track_delta;
extern int target_debug_track_dir;
extern int target_debug_crop_side;
extern int target_debug_hold_side;
extern float target_debug_left_score;
extern float target_debug_right_score;
extern float target_debug_temporal_iou;
extern int target_debug_contour_count;
extern int target_debug_candidate_count;
extern int target_debug_refined_contour_count;
extern float target_debug_refined_best_score;
extern int target_debug_fail_code;
extern int target_debug_refine_stage;
extern int target_debug_search_roi_x;
extern int target_debug_search_roi_w;
extern int target_debug_roi_pixel_count;
extern int target_debug_raw_mask_pixels;
extern int target_debug_mask_pixels;
extern int target_debug_temporal_valid;
extern int target_debug_temporal_miss_frames;
extern float target_debug_best_candidate_score;
// 【必须加上这一句】暴露实时的盲跑累计编码器值
extern int32_t target_debug_enc_diff;
// 暴露给 image.cpp 画图用的透视梯形坐标
extern float target_trap_x[4];
extern float target_trap_y[4];


// 【新增】：暴露给 image.cpp 画图用的物理 IPM 矩形坐标
extern float target_ipm_x[4];
extern float target_ipm_y[4];

// Lab 转换使用的动态搜索区域
extern int target_lab_roi_x;
extern int target_lab_roi_y;
extern int target_lab_roi_w;
extern int target_lab_roi_h;
constexpr int TARGET_LAB_LANE_PROFILE_CAPACITY = MT9V03X_H;
extern int target_lab_lane_profile_y;
extern int target_lab_lane_profile_h;
extern int target_lab_lane_left[TARGET_LAB_LANE_PROFILE_CAPACITY];
extern int target_lab_lane_right[TARGET_LAB_LANE_PROFILE_CAPACITY];

// 鸟瞰图中图片截取框
extern float target_crop_ipm_x[4];
extern float target_crop_ipm_y[4];
constexpr int TARGET_AI_LABEL_MAX_LEN = 32;
extern bool target_ai_valid;
extern int target_ai_class_id;
extern float target_ai_confidence;
extern uint32_t target_ai_frame_id;
extern char target_ai_label[TARGET_AI_LABEL_MAX_LEN];
extern uint32_t target_view_frame_id;
constexpr int TARGET_VIEW_ROI_MAX_EDGE = 80;
constexpr int TARGET_VIEW_ROI_MAX_RGB_BYTES =
    TARGET_VIEW_ROI_MAX_EDGE * TARGET_VIEW_ROI_MAX_EDGE * 3;
constexpr int TARGET_VIEW_ROI_MAX_GRAY_BYTES =
    TARGET_VIEW_ROI_MAX_EDGE * TARGET_VIEW_ROI_MAX_EDGE;
extern bool target_view_roi_valid;
extern uint16_t target_view_roi_width;
extern uint16_t target_view_roi_height;
extern uint8_t target_view_roi_rgb[TARGET_VIEW_ROI_MAX_RGB_BYTES];
extern uint8_t target_view_roi_gray[TARGET_VIEW_ROI_MAX_GRAY_BYTES];

/**
 * 功能：根据当前目标检测结果更新绕行状态机。
 * 参数：无。
 * 返回：无。
 * 说明：该接口会综合目标位置、赛道几何和历史状态，决定是否进入发现、绕行或完成阶段。
 */
void check_target_logic(void); 
bool target_bypass_is_active(void);
/**
 * 功能：清空目标模块的运行态，回到初始状态。
 * 参数：无。
 * 返回：无。
 * 说明：用于元素结束或外部强制复位时恢复默认逻辑。
 */
void target_reset(void);       
/**
 * 功能：取出一次性快速转向增益命令。
 * 参数：无。
 * 返回：本次应追加到控制层的转向增益值。
 * 说明：读取后实现层通常会同步清除或衰减该增益，避免重复叠加。
 */
float target_take_fast_steer_boost_command(void);

/**
 * 功能：采集当前帧对应的赛道几何快照。
 * 参数：
 * - snapshot：输出快照对象指针。
 * 返回：无。
 * 说明：后台线程可据此在稍后处理时仍保持与原始帧一致的车道参考。
 */
void target_capture_lane_snapshot(TargetDetectorLaneSnapshot *snapshot);

/**
 * 功能：把当前帧封装成一次异步目标检测任务。
 * 参数：
 * - frame_id：帧号。
 * - frame_yuyv：原始 YUYV 数据。
 * - frame_yuyv_size：原始帧大小。
 * - frame_stride_bytes：每行步长。
 * - frame_width：帧宽。
 * - frame_height：帧高。
 * - snapshot：与该帧配套的赛道快照。
 * - perf_acc：可选性能累加器，用于记录投递过程耗时。
 * 返回：无。
 * 说明：该接口只负责准备和发布任务，不在调用线程执行真正检测。
 */
void target_submit_async_detection(
    uint32_t frame_id,
    const uint8_t *frame_yuyv,
    size_t frame_yuyv_size,
    uint32_t frame_stride_bytes,
    uint32_t frame_width,
    uint32_t frame_height,
    const TargetDetectorLaneSnapshot *snapshot,
    perf_stage_accumulator *perf_acc);

/**
 * 功能：轮询后台线程的最新目标检测结果并发布到全局状态。
 * 参数：无。
 * 返回：无。
 * 说明：通常在图像线程每帧调用一次，以便尽快消费异步结果。
 */
void target_poll_async_detection(void);

/**
 * 功能：停止后台目标检测线程并等待其安全退出。
 * 参数：无。
 * 返回：无。
 * 说明：程序结束前调用，避免工作线程仍持有共享资源。
 */
void target_stop_async_detection(void);

/**
 * 功能：设置目标调试图导出的文件名前缀。
 * 参数：
 * - prefix：导出目录或文件名前缀，可为空。
 * 返回：无。
 * 说明：启用后实现层会按该前缀保存调试图与附属文件。
 */
void target_set_debug_dump_prefix(const char *prefix);
/**
 * 功能：开启或关闭目标样本自动采集。
 * 参数：
 * - enabled：`true` 表示允许保存 ROI 样本。
 * 返回：无。
 * 说明：只影响样本保存，不直接改变检测主流程。
 */
void target_set_sample_capture_enabled(bool enabled);
/**
 * 功能：设置每隔多少次有效检测保存一张样本。
 * 参数：
 * - every_n_detections：采样步长。
 * 返回：无。
 * 说明：可用于控制样本保存密度。
 */
void target_set_sample_capture_step(uint32_t every_n_detections);
/**
 * 功能：设置两次样本保存之间的最小时间间隔。
 * 参数：
 * - interval_ms：最小间隔，单位毫秒。
 * 返回：无。
 * 说明：与步长共同限制样本保存频率。
 */
void target_set_sample_capture_interval_ms(uint32_t interval_ms);
/**
 * 功能：设置样本采集的最大保存数量。
 * 参数：
 * - max_images：允许保存的最大图片数，0 通常表示不限制。
 * 返回：无。
 * 说明：达到上限后可配合 `target_is_sample_capture_complete` 判断完成状态。
 */
void target_set_sample_capture_max_images(uint32_t max_images);
/**
 * 功能：设置样本保存时附带的标签名。
 * 参数：
 * - label：样本类别标签字符串。
 * 返回：无。
 * 说明：通常用于后续训练数据目录命名或元数据记录。
 */
void target_set_sample_capture_label(const char *label);
/**
 * 功能：暂停或恢复样本自动采集。
 * 参数：
 * - paused：`true` 表示暂停保存，`false` 表示恢复保存。
 * 返回：无。
 * 说明：暂停期间红色目标检测与 AI 分类仍正常运行，只是不写入文件。
 */
void target_set_sample_capture_paused(bool paused);
/**
 * 功能：查询样本采集当前是否处于暂停状态。
 * 参数：无。
 * 返回：`true` 表示采集已暂停。
 * 说明：供外部交互式采集循环读取状态。
 */
bool target_is_sample_capture_paused(void);
/**
 * 功能：重置当前标签的样本采集计数器。
 * 参数：无。
 * 返回：无。
 * 说明：切换标签时调用，将已保存数量和完成标志归零，以开始新一轮采集。
 */
void target_reset_sample_capture_count(void);
/**
 * 功能：设置样本采集日志是否使用紧凑模式。
 * 参数：
 * - enabled：`true` 表示减少控制台输出冗余。
 * 返回：无。
 * 说明：主要影响采样过程中的日志格式。
 */
void target_set_sample_capture_compact_log(bool enabled);
/**
 * 功能：设置 AI 分类最小触发间隔。
 * 参数：
 * - interval_ms：最小推理间隔，单位毫秒。
 * 返回：无。
 * 说明：可用于限制高频检测场景下的 AI 推理负载。
 */
void target_set_ai_interval_ms(uint32_t interval_ms);
/**
 * 功能：获取当前 AI 分类最小触发间隔。
 * 参数：无。
 * 返回：间隔值，单位毫秒。
 * 说明：用于状态展示或参数回显。
 */
uint32_t target_get_ai_interval_ms(void);
/**
 * 功能：查询样本采集是否已开启。
 * 参数：无。
 * 返回：`true` 表示样本采集当前有效。
 * 说明：可由主循环决定是否输出采样进度信息。
 */
bool target_is_sample_capture_enabled(void);
/**
 * 功能：查询样本采集任务是否已经满足完成条件。
 * 参数：无。
 * 返回：`true` 表示达到保存上限或其他完成条件。
 * 说明：上层可据此自动退出采样模式。
 */
bool target_is_sample_capture_complete(void);
/**
 * 功能：读取当前样本采集步长。
 * 参数：无。
 * 返回：每多少次检测保存一张样本。
 * 说明：用于配置回显。
 */
uint32_t target_get_sample_capture_step(void);
/**
 * 功能：读取当前样本采集最小时间间隔。
 * 参数：无。
 * 返回：间隔，单位毫秒。
 * 说明：与步长一起描述采样节流策略。
 */
uint32_t target_get_sample_capture_interval_ms(void);
/**
 * 功能：读取当前样本采集最大保存数量。
 * 参数：无。
 * 返回：最大图片数配置。
 * 说明：0 的具体语义以实现层约定为准。
 */
uint32_t target_get_sample_capture_max_images(void);
/**
 * 功能：读取当前已经保存的样本数量。
 * 参数：无。
 * 返回：累计保存张数。
 * 说明：适合在控制台或 viewer 中展示采样进度。
 */
uint32_t target_get_sample_capture_saved_count(void);


#endif
