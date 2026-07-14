#ifndef _CROSS_HPP_
#define _CROSS_HPP_

/*
 * 十字路口模块。
 *
 * 它的核心职责是：
 * 1. 在近端边线不完整时，利用远线信息补齐十字区域的路径。
 * 2. 维护十字状态机，告诉图像链路当前是否应该进入特殊补线逻辑。
 */

#include "my_headfile.hpp" 

// 定义状态枚举
enum cross_type_e {
    CROSS_NONE = 0,
    CROSS_BEGIN,
    CROSS_IN,
    CROSS_HALF,
    CROSS_HALF_LEFT,
    CROSS_HALF_RIGHT,
    CROSS_NUM
};

// 外部变量声明
extern enum cross_type_e cross_type;
extern int far_Lpt0_found, far_Lpt1_found;
extern float far_rpts0s[MT9V03X_HH][2];
extern float far_rpts1s[MT9V03X_HH][2];
extern int far_rpts0s_num, far_rpts1s_num;
extern float dn;
extern int start0_x , start0_y , start1_x , start1_y;
extern int far_Lpt0_rpts0s_id,far_Lpt1_rpts1s_id;
extern float conf;
// 盲补线激活标志位
extern bool blind_patch_active;
// 暴露远线角度数组供显示使用
extern float far_rpts0an[MT9V03X_HH];
extern float far_rpts1an[MT9V03X_HH];

//调试变量声明
extern float debug_patch_start_x, debug_patch_start_y; // 补线起点
extern float debug_patch_end_x, debug_patch_end_y;     // 补线终点
extern float debug_patch_dist;                         // 补线长度
extern int debug_far_Lpt_id;                           // 锁定的远角点ID
extern int cross_debug_right_farline_source;
extern int cross_debug_right_farline_corner_ok;
extern int cross_debug_right_farline_seed_found;
extern int cross_debug_right_farline_hit_x;
extern int cross_debug_right_farline_hit_y;
extern int cross_debug_right_farline_flat_cnt;
extern int cross_debug_right_farline_history_count;
extern float cross_debug_right_farline_nx;
extern float cross_debug_right_farline_ny;

// 暴露给屏幕显示详细状态的字符串
extern char cross_state_info[64];

extern int CBH_THRESHOLD_FAR;
/**
 * 功能：计算远线搜索区域使用的局部对比度。
 * 参数：
 * - img：输入灰度图。
 * - x：采样列。
 * - y：采样行。
 * 返回：局部对比度值。
 * 说明：主要用于十字远线和阈值整定调试。
 */
int calc_contrast_cross(image_t *img, int x, int y); // 暴露对比度计算函数供整定使用
// 核心函数声明
// check_cross: 根据当前边线特征判定是否进入十字状态
// run_cross  : 十字状态成立后，对边线 / 中线进行修补
/**
 * 功能：检查当前帧是否满足十字路口触发条件。
 * 参数：无。
 * 返回：无。
 * 说明：主要负责更新十字状态机入口，不直接执行补线。
 */
void check_cross(void);
/**
 * 功能：执行十字状态机对应的远线搜索与补线流程。
 * 参数：无。
 * 返回：无。
 * 说明：在十字成立后修补边线、中线和相关调试状态。
 */
void run_cross(void);

// 辅助函数声明
/**
 * 功能：统一驱动十字远线搜索流程。
 * 参数：无。
 * 返回：无。
 * 说明：根据上下文推断，该接口是左右远线搜索的上层封装。
 */
void cross_farline(void);
/**
 * 功能：执行左侧十字远线搜索。
 * 参数：无。
 * 返回：无。
 * 说明：结果通常写入 `far_rpts0s` 等全局缓存。
 */
void cross_farline_L(void);
/**
 * 功能：执行右侧十字远线搜索。
 * 参数：无。
 * 返回：无。
 * 说明：结果通常写入 `far_rpts1s` 等全局缓存。
 */
void cross_farline_R(void);
/**
 * 功能：在圆环补线场景下执行左侧远线搜索。
 * 参数：无。
 * 返回：无。
 * 说明：与普通十字远线搜索相比，当前接口用于服务圆环特殊补线逻辑。
 */
void cross_farline_L_circle(void);
/**
 * 功能：清空左圆环入环左近线尾点 seed 历史。
 * 参数：无。
 * 返回：无。
 * 说明：状态离开 LEFT_IN 后调用，避免下一次入环复用旧 seed。
 */
void cross_circle_left_in_reset_tail_seed_history(void);
/**
 * 功能：在圆环补线场景下执行右侧远线搜索。
 * 参数：无。
 * 返回：无。
 * 说明：用于圆环入环或出环阶段的远线补齐。
 */
void cross_farline_R_circle(void);
/**
 * 功能：把近线、远线和补线端点融合成一条连续边线。
 * 参数：
 * - target_arr：目标输出边线数组。
 * - target_num：输出点数指针。
 * - near_cut_idx：近线截断位置。
 * - far_arr：远线数组。
 * - far_num：远线点数。
 * - far_start_idx：远线起始拼接位置。
 * - s_x：补线起点 x。
 * - s_y：补线起点 y。
 * - e_x：补线终点 x。
 * - e_y：补线终点 y。
 * 返回：无。
 * 说明：该接口是十字和其他特殊元素补线时的通用拼接工具。
 */
void fuse_lines(float target_arr[][2], int *target_num, int near_cut_idx,
                float far_arr[][2], int far_num, int far_start_idx,
                float s_x, float s_y, float e_x, float e_y);
                
/**
 * 功能：输出某一侧远线射线搜索的调试信息。
 * 参数：
 * - side：侧别标记，具体取值遵循实现约定。
 * 返回：无。
 * 说明：主要用于开发阶段定位远线搜索失败原因。
 */
void debug_farline_raycast(int side);

#endif
