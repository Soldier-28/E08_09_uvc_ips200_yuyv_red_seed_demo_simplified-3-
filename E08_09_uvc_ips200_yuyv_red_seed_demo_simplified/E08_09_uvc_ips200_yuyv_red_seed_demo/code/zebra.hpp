#ifndef _ZEBRA_HPP_
#define _ZEBRA_HPP_

/*
 * 斑马线模块。
 *
 * 斑马线的主要作用不是生成路径，而是改变“扫描起点”和“速度策略”：
 * - 近处出现明显横向条纹时，上提边线起扫行，避开干扰区域
 * - 必要时通知控制链路减速甚至停车
 */

enum zebra_state_e
{
    ZEBRA_NONE = 0,
    ZEBRA_TRIGGERED
};

extern zebra_state_e zebra_state;

extern int zebra_transition_count_max;
extern int zebra_transition_count_last;
extern int zebra_stop_dark_count;
extern int zebra_candidate_frames;
extern int zebra_cooldown_frames_left;

/**
 * 功能：初始化斑马线状态机与调试计数器。
 * 参数：无。
 * 返回：无。
 * 说明：通常在图像链路启动时调用一次。
 */
void zebra_init(void);
/**
 * 功能：对当前帧执行斑马线检测主流程。
 * 参数：无。
 * 返回：无。
 * 说明：会根据横向亮暗条纹更新斑马线状态和调试指标。
 */
void zebra_process_frame(void);
/**
 * 功能：在正式巡线前更新斑马线相关的预扫描状态。
 * 参数：无。
 * 返回：无。
 * 说明：主要用于提前调整图像扫描起点和本帧策略。
 */
void zebra_prescan_update(void);
/**
 * 功能：检查当前帧是否触发斑马线状态切换。
 * 参数：无。
 * 返回：无。
 * 说明：通常与 `run_zebra` 分开调用，分别承担检测与执行语义。
 */
void check_zebra(void);
/**
 * 功能：执行斑马线状态机带来的速度和扫描策略更新。
 * 参数：无。
 * 返回：无。
 * 说明：调用后其他模块可读取斑马线模块给出的控制建议。
 */
void run_zebra(void);
/**
 * 功能：判断当前帧是否刚触发斑马线。
 * 参数：无。
 * 返回：`true` 表示本帧检测到新的触发事件。
 * 说明：常用于其他元素模块做互斥处理。
 */
bool zebra_triggered_now(void);
/**
 * 功能：判断当前是否应屏蔽新的圆环触发。
 * 参数：无。
 * 返回：`true` 表示圆环模块应暂时禁止进入新状态。
 * 说明：用于减少斑马线与圆环状态误冲突。
 */
bool zebra_should_block_new_circle(void);
/**
 * 功能：判断斑马线状态机当前是否处于活动状态。
 * 参数：无。
 * 返回：`true` 表示斑马线逻辑仍在影响主链路。
 * 说明：活动状态不一定等同于需要停车。
 */
bool zebra_is_active(void);
/**
 * 功能：判断车辆是否应因斑马线减速。
 * 参数：无。
 * 返回：`true` 表示当前建议降低速度目标。
 * 说明：速度控制层可据此调整 AimSpeed。
 */
bool zebra_should_slow_down(void);
/**
 * 功能：判断车辆是否应因斑马线停车。
 * 参数：无。
 * 返回：`true` 表示应执行停车策略。
 * 说明：比减速状态更强，通常对应停止区已经接近。
 */
bool zebra_should_stop(void);
/**
 * 功能：获取斑马线状态下建议的速度目标。
 * 参数：无。
 * 返回：速度目标值。
 * 说明：供控制层直接读取，而不必重复判断减速或停车逻辑。
 */
float zebra_get_speed_target(void);
/**
 * 功能：获取因斑马线而修正后的图像起扫行。
 * 参数：无。
 * 返回：本帧推荐的扫描起点 y。
 * 说明：图像模块可据此避开近处横纹干扰区域。
 */
int zebra_get_line_scan_begin_y(void);
/**
 * 功能：返回当前斑马线状态名称。
 * 参数：无。
 * 返回：状态名字符串。
 * 说明：主要用于串口、日志和 viewer 调试显示。
 */
const char *zebra_state_name(void);

/**
 * 功能：读取调试用扫描起始行。
 * 参数：无。
 * 返回：扫描窗口起始 y。
 * 说明：仅用于调试展示，不建议直接驱动业务逻辑。
 */
int zebra_debug_scan_row_start(void);
/**
 * 功能：读取调试用扫描结束行。
 * 参数：无。
 * 返回：扫描窗口结束 y。
 * 说明：可配合 viewer 观察斑马线检测区域。
 */
int zebra_debug_scan_row_end(void);
/**
 * 功能：读取调试用扫描步长。
 * 参数：无。
 * 返回：扫描步长。
 * 说明：用于复核斑马线按行取样密度。
 */
int zebra_debug_scan_row_step(void);
/**
 * 功能：读取调试判定中的停车参考行。
 * 参数：无。
 * 返回：停车线参考 y。
 * 说明：帮助分析是否进入停车逻辑。
 */
int zebra_debug_stop_row(void);
/**
 * 功能：读取当前帧有效亮暗条纹段数量。
 * 参数：无。
 * 返回：有效 run 数量。
 * 说明：用于观察检测置信度。
 */
int zebra_debug_valid_run_count(void);
/**
 * 功能：读取当前帧亮条纹段数量。
 * 参数：无。
 * 返回：亮段数量。
 * 说明：与有效 run 数量共同反映斑马线结构完整度。
 */
int zebra_debug_bright_run_count(void);
/**
 * 功能：读取当前候选斑马线横向跨度。
 * 参数：无。
 * 返回：跨度宽度。
 * 说明：用于判断条纹是否足够宽。
 */
int zebra_debug_span_width(void);
/**
 * 功能：查询当前帧是否命中了斑马线候选。
 * 参数：无。
 * 返回：`true` 表示本帧存在候选结构。
 * 说明：候选并不一定已经触发最终状态。
 */
bool zebra_debug_candidate_detected(void);
/**
 * 功能：查询当前帧是否命中了停车判据。
 * 参数：无。
 * 返回：`true` 表示本帧满足停车检测条件。
 * 说明：主要用于调试停车阈值是否过早或过晚。
 */
bool zebra_debug_stop_detected(void);

#endif
