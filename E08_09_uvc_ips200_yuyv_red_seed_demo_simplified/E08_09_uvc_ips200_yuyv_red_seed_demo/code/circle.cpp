#include "my_headfile.hpp"

#include <cstring>

#define printf(...) POLL_PRINTF(__VA_ARGS__)

// [新增]：引入原图的远线点数全局变量，用于在状态跳变时清空残影
extern int far_ipts0_num;
extern int far_ipts1_num;
extern int far_ipts0[MT9V03X_HH][2];
extern int far_ipts1[MT9V03X_HH][2];
extern int far_rpts0_num;
extern int far_rpts0b_num;
extern float true_Lpt0_x;
extern float true_Lpt0_y;
extern float true_Lpt1_x;
extern float true_Lpt1_y;

// ====================== 全局变量 ======================
enum circle_type_e circle_type = CIRCLE_NONE;
int track_type = 0; // 0: 混合/左优先, 1: 强制左线, 2: 强制右线
int circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_GLOBAL;
int circle_debug_patch_active = 0;
int circle_debug_patch_kind = CIRCLE_DEBUG_PATCH_NONE;
int circle_debug_patch_start_source = CIRCLE_DEBUG_PATCH_SOURCE_NONE;
int circle_debug_patch_target_idx = -1;
int circle_debug_patch_steps = 0;
float circle_debug_patch_start_x = 0.0f;
float circle_debug_patch_start_y = 0.0f;
float circle_debug_patch_end_x = 0.0f;
float circle_debug_patch_end_y = 0.0f;
float circle_debug_patch_ctrl_x = 0.0f;
float circle_debug_patch_ctrl_y = 0.0f;
float circle_debug_patch_curve_factor = 0.0f;
float circle_debug_patch_dist = 0.0f;
int circle_left_out_right_corner_history_valid = 0;
int circle_left_out_right_corner_raw_x = 0;
int circle_left_out_right_corner_raw_y = 0;
float circle_left_out_right_corner_ipm_x = 0.0f;
float circle_left_out_right_corner_ipm_y = 0.0f;
bool g_circle_right_out_left_corner_history_valid = false;
int g_circle_right_out_left_corner_raw_x = 0;
int g_circle_right_out_left_corner_raw_y = 0;
float g_circle_right_out_left_corner_ipm_x = 0.0f;
float g_circle_right_out_left_corner_ipm_y = 0.0f;

// 计数器与标志位
int none_left_line = 0, none_right_line = 0;
int have_left_line = 0, have_right_line = 0;
int64_t circle_encoder_start = 0;
extern int64_t total_encoder;

// 参数
int circle_in_distance = 1000;
int32_t circle_in_timeout_encoder_threshold = 20000;

namespace
{
    // Circle entry/exit thresholds. These are the primary on-board tuning knobs.
    constexpr int kCircleEntryCornerIndexMax = 25;                       // 圆环初始触发时，近端 L 角点允许的最大索引，越小说明角点必须越靠近车头。
    constexpr int kCircleNearLineMissingPtsMax = 2;                      // 判定“近线几乎丢失”时的最大点数，小于该值会累计无边线计数。
    constexpr int kCircleRecoveredLinePtsMin = 30;                       // 判定“边线重新恢复充足”时所需的最少点数，用于 begin/out 等状态切换。
    constexpr int kCircleStateStableCountThreshold = 3;                  // 状态切换前要求连续满足条件的计数阈值，调大更稳，调小切换更快。
    constexpr int kCircleFarLineReadyPtsMin = 3;                         // 认为远线已经“可用于补线/引导”的最少点数，太少则不参与补线。
    constexpr float kCircleLeftInPatchFarIpmyMin = 100.0f;               // 左环 left_in 开始补右线的远线目标点 y 门限；当前包 far_Lpt0 raw(136~138,84~85) 对应 IPM y 约 150。
    constexpr float kCircleRightInPatchFarIpmyMin = 100.0f;              // 右环 right_in 开始补左线的远线目标点 y 门限；capture_000015 中有效目标点约 134~161。
    constexpr int kCircleFarLineFallbackTailPts = 10;                    // 远角点丢失时，从远线尾部向前回退多少个点作为临时目标点。
    constexpr int kCircleTailKeepExtraPts = 5;                           // 选中远线目标点后，额外保留多少个后续点参与拼接，避免补线在目标点处突然断掉。
    constexpr int kCircleNearLineLostPtsMax = 5;                         // 运行态里判定“当前侧近线明显不足”时的最大点数，用于推进下一状态。
    constexpr int kCircleLeftRunningRecoveredPtsMin = 150;               // 左环入环后，右线恢复到多少点以上才允许切入 LEFT_RUNNING。
    constexpr int kCircleRightRunningRecoveredPtsMin = 150;              // 严格镜像验证版：右环入环后，左线恢复阈值与 LEFT_IN 的右线恢复阈值保持一致。
    constexpr int kCircleLeftInInnerLineClearedRawPtsMax = 5;            // LEFT_IN 中左内侧近线已经退出视野时，原图左线允许的最大点数。
    constexpr int kCircleLeftInInnerLineClearedBirdPtsMax = 1;           // LEFT_IN 中左内侧近线已经退出视野时，鸟瞰左线允许的最大点数。
    constexpr int kCircleLeftInDirectRightBirdPtsMin = 50;               // 左内侧线消失后，右鸟瞰线至少达到该点数才允许直接进入 LEFT_RUNNING。
    constexpr int kCircleLeftInDirectRecoveredStableFrames = 1;          // 最新实车包 906 帧开始已满足强几何条件，延迟会让最长白列回落到全局峰。
    constexpr int kCircleRightInDirectRecoveredStableFrames = 8;         // 保留旧调试常量，但严格镜像验证版不使用直接恢复跳转。
    constexpr int kCircleOutStateMissingStableCount = 3;                 // 出环结束判定时，连续多少次缺少目标边线才认可已经离开圆环。
    constexpr int kCircleLeftOutCornerIndexMax = 40;                     // 左环运行阶段，右角点索引小于该值时认为已经接近出环时机。
    constexpr int kCircleLeftRunningCornerTruncateIndexMax = 55;         // 左环运行阶段已看到右角点时，先截断角点后方的无效右线尾巴用于当前帧中线。
    constexpr int kCircleLeftRunningOutCornerStableFrames = 3;           // 左环运行态右近角点至少连续稳定多少帧才允许直接触发出环。
    constexpr int kCircleRightOutCornerIndexMax = 40;                    // 右环运行阶段，左角点索引小于该值时认为已经接近出环时机。
    constexpr int kCircleRightRunningCornerTruncateIndexMax = 55;        // 右环运行阶段已看到左角点时，先截断角点后方的无效左线尾巴用于当前帧中线。
    constexpr int kCircleRightRunningOutCornerStableFrames = 3;          // 右环运行态左近角点至少连续稳定多少帧才允许直接触发出环。
    constexpr int kCircleLeftRunningOutPreviewStableFrames = 12;         // 左环运行态远预瞄连续满足多少帧后，允许在近端右角点出现前提前进入出环。
    constexpr int kCircleLeftRunningOutNearPreviewStableFrames = 8;      // 当前阈值点的浅出环形态连续满足多少帧后允许进入 LEFT_OUT。
    constexpr int kCircleLeftRunningOutPreviewRawRightPtsMin = 120;      // 提前出环时原图右线至少要有多少点，保证不是丢线误触发。
    constexpr int kCircleLeftRunningOutPreviewBirdRightPtsMin = 52;      // 提前出环时鸟瞰右线至少要有多少点；本次包 5587 起稳定在 54 点以上。
    constexpr float kCircleLeftRunningOutPreviewGuideUpMin = 120.0f;     // 远预瞄明显打到右出环方向时的 Guide_up 门限。
    constexpr float kCircleLeftRunningOutPreviewAngleUpMin = 25.0f;      // 远预瞄角度持续变正且足够大，说明右侧出环形态已经到达视野上方。
    constexpr int kCircleLeftRunningOutPreviewWhiteXMin = 180;           // 最长白列上端右移到该 raw x 之后，才允许提前出环，过滤环内普通弯道。
    constexpr int kCircleLeftRunningOutNearPreviewRawRightPtsMin = 150;  // 浅出环预瞄要求右原图线完整，避免丢线时误进 LEFT_OUT。
    constexpr int kCircleLeftRunningOutNearPreviewBirdRightPtsMin = 54;  // 浅出环预瞄右鸟瞰线最少点数；当前阈值点稳定为 57。
    constexpr int kCircleLeftRunningOutNearPreviewBirdRightPtsMax = 70;  // 过滤过长/过散的普通远线形态。
    constexpr float kCircleLeftRunningOutNearPreviewGuideUpMin = 50.0f;  // 当前阈值点 guide_up 约 60。
    constexpr float kCircleLeftRunningOutNearPreviewGuideUpMax = 118.0f; // 当前阈值点可到 110，仍低于强预瞄 120，避免两段条件重叠。
    constexpr float kCircleLeftRunningOutNearPreviewAngleUpMin = 8.0f;   // 当前阈值点 pure_angle_up 约 10.6。
    constexpr float kCircleLeftRunningOutNearPreviewAngleUpMax = 18.0f;  // 防止和更强出环形态重复。
    constexpr int kCircleLeftRunningOutNearPreviewWhiteXMin = 150;       // 当前阈值点最长白列上端 x=160。
    constexpr int kCircleLeftRunningOutNearPreviewWhiteXMax = 175;
    constexpr int kCircleLeftRunningOutNearPreviewInspectPts = 35; // 只检查右鸟瞰线前段的浅 U 形回弯。
    constexpr int kCircleLeftRunningOutNearPreviewMinIdxMin = 12;  // 当前阈值点最小 x 在 idx 16~17。
    constexpr int kCircleLeftRunningOutNearPreviewMinIdxMax = 25;
    constexpr float kCircleLeftRunningOutNearPreviewStartToMinXMin = 8.0f;   // 起点到最小 x 要有足够左摆，说明不是普通直线。
    constexpr float kCircleLeftRunningOutNearPreviewTailRecoverXMin = 34.0f; // 最小 x 到远端要明显右回升，说明已看到出环前的 U 形趋势。
    constexpr int kCircleLeftRunningOutNearPreviewTailIdx = 55;              // 当前阈值点 idx55 x≈202，min x≈164，回升约 38。
    constexpr int kCircleEndStateFrames = 50;                                // 圆环 END 状态至少维持多少帧后才彻底退回普通巡线。
    constexpr int kCircleLeftEndExitLeftRawPtsMin = 80;                      // LEFT_END 退回普通巡线前，左原图线至少恢复到该长度，避免出口弯道中线突然变短。
    constexpr int kCircleLeftEndExitRightRawPtsMin = 120;                    // LEFT_END 退回普通巡线前，右原图线至少保持完整。
    constexpr int kCircleLeftEndExitLeftBirdPtsMin = 24;                     // LEFT_END 退回普通巡线前，左鸟瞰线也要恢复，防止 track_type 切回 0 后中线塌到底部。
    constexpr int kCircleLeftEndExitRightBirdPtsMin = 45;                    // LEFT_END 退回普通巡线前，右鸟瞰线维持出环后的稳定外侧线。
    constexpr int kCircleRightEndExitLeftRawPtsMin = 120;                    // RIGHT_END 退回普通巡线前，左原图线至少保持完整。
    constexpr int kCircleRightEndExitRightRawPtsMin = 80;                    // RIGHT_END 退回普通巡线前，右原图线至少恢复到该长度。
    constexpr int kCircleRightEndExitLeftBirdPtsMin = 45;                    // RIGHT_END 退回普通巡线前，左鸟瞰线维持出环后的稳定外侧线。
    constexpr int kCircleRightEndExitRightBirdPtsMin = 24;                   // RIGHT_END 退回普通巡线前，右鸟瞰线也要恢复。
    constexpr int kCircleLeftEndExitTimeoutFrames = 150;                     // 若普通线恢复判据长期不满足，最多维持 LEFT_END 的帧数，防止状态卡死。
    constexpr int kCircleLeftEndPostHoldFrames = 8;                          // LEFT_END 刚退回 CIRCLE_NONE 后，短暂继续强制右线，消除硬切造成的中线跳变。
    constexpr int kCircleRightEndExitTimeoutFrames = 150;                    // 若普通线恢复判据长期不满足，最多维持 RIGHT_END 的帧数。
    constexpr int kCircleRightEndPostHoldFrames = 8;                         // RIGHT_END 刚退回 CIRCLE_NONE 后，短暂继续强制左线，消除硬切造成的中线跳变。
    constexpr int kCircleLeftOutEndRawPtsMin = 120;                          // 左出环退到 END 前，原图右线必须连续恢复到该点数以上。
    constexpr int kCircleLeftOutEndBirdPtsMin = 45;                          // 左出环退到 END 前，鸟瞰右线也必须足够长，避免 30 点左右的短线提前结束。
    constexpr int kCircleLeftOutEndStableFrames = 5;                         // 左出环结束判定要求连续稳定帧数，过滤单帧恢复。
    constexpr int kCircleRightOutEndRawPtsMin = 120;                         // 右出环退到 END 前，原图左线必须连续恢复到该点数以上。
    constexpr int kCircleRightOutEndBirdPtsMin = 45;                         // 右出环退到 END 前，鸟瞰左线也必须足够长。
    constexpr int kCircleRightOutEndStableFrames = 5;                        // 右出环结束判定要求连续稳定帧数，过滤单帧恢复。

    // 左环 LEFT_IN 起点选择参数；数值来自
    // fix_logs/captures/2026-04-26_left_in_left_offset_start/records.json，
    // 共 150 帧强制 LEFT_IN UDP 元数据，车位为左圆环入环位置。
    constexpr int kCircleLeftInLeftRawPtsMin = 30;             // LEFT_IN 中判定左近线原始爬线 ipts0 足够可靠的最少点数；本次包 ipts0_num=104，留出遮挡余量。
    constexpr int kCircleLeftInLeftBirdPtsMin = 12;            // LEFT_IN 中判定左近线鸟瞰/重采样 rpts0s 足够可靠的最少点数；本次包 rpts0s_num=20，优先使用 rpts0s[0]。
    constexpr float kCircleLeftInLeftStartMinY = 150.0f;       // LEFT_IN 可作为补线起点来源的左线起点最小鸟瞰 y；过滤远处异常上跳点，本次稳定 y=174。
    constexpr float kCircleLeftInLeftStartMaxY = 210.0f;       // LEFT_IN 可作为补线起点来源的左线起点最大鸟瞰 y；过滤贴底/畸变点，旧兜底 y≈281 会被排除。
    constexpr float kCircleLeftInLeftStartMinX = 120.0f;       // LEFT_IN 可作为补线起点来源的左线起点最小鸟瞰 x；本次稳定 x=148，过小通常是远线或噪点。
    constexpr float kCircleLeftInLeftStartMaxX = 165.0f;       // LEFT_IN 可作为补线起点来源的左线起点最大鸟瞰 x；过滤左线误检到中部/右侧的情况。
    constexpr float kCircleLeftInStartFullWidthScale = 1.0f;   // 左线起点右移到虚拟右线起点时使用完整赛道宽倍率；ROAD_WIDTH(0.45m)*55=24.75 IPM px。
    constexpr float kCircleLeftInStartMaxJumpPx = 12.0f;       // LEFT_IN 补线起点相对上一帧有效起点允许的最大跳变；本次包虚拟起点无抖动，12px 用于挡偶发误检。
    constexpr int kCircleLeftInStartUseHistoryMaxFrames = 5;   // 左线短暂不可靠时最多连续复用上一帧有效 LEFT_IN 起点的帧数，约 55ms@90fps。
    constexpr float kCircleLeftInFallbackIpmX = 173.0f;        // LEFT_IN 左线和历史均不可用时的当前 IPM 兜底 x；2026-04-26 抓包虚拟右线起点范围 x=172.75。
    constexpr float kCircleLeftInFallbackIpmY = 174.0f;        // LEFT_IN 左线和历史均不可用时的当前 IPM 兜底 y；2026-04-26 抓包虚拟右线起点范围 y=174.0。
    constexpr int kCircleLeftInDebugPrintIntervalFrames = 15;  // LEFT_IN 补线关键日志限频帧数，避免每帧刷屏同时保留抓包定位信息。
    constexpr int kCircleRightInRightRawPtsMin = 30;           // RIGHT_IN 中判定右近线原始爬线 ipts1 足够可靠的最少点数。
    constexpr int kCircleRightInRightBirdPtsMin = 12;          // RIGHT_IN 中判定右近线鸟瞰/重采样 rpts1s 足够可靠的最少点数。
    constexpr float kCircleRightInRightStartMinY = 150.0f;     // RIGHT_IN 可作为补线起点来源的右线起点最小鸟瞰 y。
    constexpr float kCircleRightInRightStartMaxY = 210.0f;     // RIGHT_IN 可作为补线起点来源的右线起点最大鸟瞰 y。
    constexpr float kCircleRightInRightStartMinX = 155.0f;     // RIGHT_IN 可作为补线起点来源的右线起点最小鸟瞰 x。
    constexpr float kCircleRightInRightStartMaxX = 200.0f;     // 严格镜像验证版：以 IPM x=160 为中心镜像 LEFT_IN 的 120..165 窗口。
    constexpr float kCircleRightInStartFullWidthScale = 1.0f;  // 右线起点左移到虚拟左线起点时使用完整赛道宽倍率。
    constexpr float kCircleRightInStartMaxJumpPx = 12.0f;      // RIGHT_IN 补线起点相对上一帧有效起点允许的最大跳变。
    constexpr int kCircleRightInStartUseHistoryMaxFrames = 5;  // 右线短暂不可靠时最多连续复用上一帧有效 RIGHT_IN 起点。
    constexpr float kCircleRightInFallbackIpmX = 147.0f;       // RIGHT_IN 右线和历史均不可用时的当前 IPM 兜底 x，对称于 LEFT_IN。
    constexpr float kCircleRightInFallbackIpmY = 174.0f;       // RIGHT_IN 右线和历史均不可用时的当前 IPM 兜底 y。
    constexpr int kCircleRightInDebugPrintIntervalFrames = 15; // RIGHT_IN 补线关键日志限频帧数。

    // Circle fallback IPM anchors. Keep them named so board-side tuning is easy.
    constexpr float kCircleLeftOutFallbackIpmX = 164.0f;
    constexpr float kCircleLeftOutFallbackIpmY = 159.0f;
    constexpr float kCircleRightOutFallbackIpmX = 156.0f;
    constexpr float kCircleRightOutFallbackIpmY = 159.0f;
    constexpr float kCircleLegacyFallbackIpmY = 240.0f;                    // 左出环/右环仍使用的旧体系底边 y，会经 crop 映射后适配当前有效图像高度；LEFT_IN 已改用当前 IPM 兜底 y。
    constexpr int kCircleLeftOutLeftBirdPtsMin = 6;                        // LEFT_OUT 当前帧无右角点时，只要左鸟瞰线仍有这点数，就用左线起点右移一个赛道宽作为补线起点。
    constexpr int kCircleRightOutRightBirdPtsMin = 6;                      // RIGHT_OUT 当前帧无左角点时，只要右鸟瞰线仍有这点数，就用右线起点左移一个赛道宽作为补线起点。
    constexpr float kCircleLeftOutStartFullWidthScale = 1.0f;              // LEFT_OUT 左线虚拟右边线起点平移倍率，保持与 LEFT_IN 的完整赛道宽语义一致。
    constexpr float kCircleRightOutStartFullWidthScale = 1.0f;             // RIGHT_OUT 右线虚拟左边线起点平移倍率，保持与 LEFT_OUT 对称。
    constexpr int kCircleLeftOutNearLinePrefixMinPts = 10;                 // 无角点但右近线仍可用时，允许保留近线前缀参与出环拼接。
    constexpr int kCircleRightOutNearLinePrefixMinPts = 10;                // 无角点但左近线仍可用时，允许保留近线前缀参与出环拼接。
    constexpr float kCircleLeftOutStartMaxJumpPx = 22.0f;                  // 左出环补线起点相对历史允许的最大跳变。
    constexpr int kCircleLeftOutStartUseHistoryMaxFrames = 12;             // 左出环起点单帧异常时最多复用历史的帧数。
    constexpr int kCircleLeftOutTargetIdxMaxJump = 12;                     // 左出环远线目标索引单帧最大跳变。
    constexpr float kCircleLeftOutEndMaxJumpPx = 55.0f;                    // 左出环补线终点相对历史允许的最大跳变。
    constexpr int kCircleLeftOutEndUseHistoryMaxFrames = 20;               // 左出环终点异常时最多复用历史的帧数。
    constexpr float kCircleRightOutStartMaxJumpPx = 22.0f;                 // 右出环补线起点相对历史允许的最大跳变。
    constexpr int kCircleRightOutStartUseHistoryMaxFrames = 12;            // 右出环起点单帧异常时最多复用历史的帧数。
    constexpr int kCircleRightOutTargetIdxMaxJump = 12;                    // 右出环远线目标索引单帧最大跳变。
    constexpr float kCircleRightOutRawEndMaxJumpPx = 45.0f;                // 右出环 raw 远线终点相对历史允许的原图坐标跳变。
    constexpr float kCircleRightOutEndMaxJumpPx = 55.0f;                   // 右出环补线终点相对历史允许的最大跳变。
    constexpr int kCircleRightOutEndUseHistoryMaxFrames = 20;              // 右出环终点异常时最多复用历史的帧数。
    constexpr float kCircleLeftOutEndMinX = 70.0f;                         // 左出环远线终点有效 IPM x 下限，过滤投影到极端左侧的误线。
    constexpr float kCircleLeftOutEndMaxX = 285.0f;                        // 左出环远线终点有效 IPM x 上限。
    constexpr float kCircleLeftOutEndMinY = 35.0f;                         // 左出环远线终点有效 IPM y 下限，过滤过远且导致垂直饱和的点。
    constexpr float kCircleLeftOutEndMaxY = 210.0f;                        // 左出环远线终点有效 IPM y 上限，过滤 y=500+ 这类反投影异常点。
    constexpr float kCircleLeftOutPatchEndMinDeltaX = -12.0f;              // 左出环补右线时，远线终点允许比起点更靠左的最大余量；更靠左通常是扫到内侧/左侧假线。
    constexpr float kCircleLeftOutPatchEndMinForwardGapY = 18.0f;          // 左出环补右线时，远线终点至少要比起点更靠远处多少 IPM y，过滤几乎同高的横向误线。
    constexpr float kCircleLeftOutPatchEndLeftwardForwardGapY = 36.0f;     // 图二/图三所需上边界远线会明显向左且向前，要求更大的 y 间隔后放行。
    constexpr float kCircleLeftOutLeftStartMinForwardGapY = 14.0f;         // 无右角点且使用左线虚拟起点时，允许更贴近水平的图四出环补线。
    constexpr float kCircleLeftOutLeftStartLeftwardForwardGapY = 24.0f;    // 左线虚拟起点接左向远线时的前向间隔门限，低于普通右角点锚点门限。
    constexpr float kCircleRightOutPatchEndMaxDeltaX = 12.0f;              // 右出环补左线时，远线终点允许比起点更靠右的最大余量；更靠右通常是扫到内侧/右侧假线。
    constexpr float kCircleRightOutPatchEndMinForwardGapY = 18.0f;         // 右出环补左线时，远线终点至少要比起点更靠远处多少 IPM y。
    constexpr float kCircleRightOutPatchEndRightwardForwardGapY = 36.0f;   // 右出环远线明显向右且向前时，要求更大的 y 间隔后放行。
    constexpr float kCircleRightOutRightStartMinForwardGapY = 14.0f;       // 无左角点且使用右线虚拟起点时，允许更贴近水平的出环补线。
    constexpr float kCircleRightOutRightStartRightwardForwardGapY = 24.0f; // 右线虚拟起点接右向远线时的前向间隔门限。
    constexpr int kCircleLeftOutHistoryRawFarPtsMin = 1;                   // 有右角点历史时，只要 raw 远线存在，就允许用历史起点接 raw 远线末端。
    constexpr int kCircleRightOutHistoryRawFarPtsMin = 1;                  // 有左角点历史时，只要 raw 远线存在，就允许用历史起点接 raw 远线末端。

    // Circle Bezier curve shaping thresholds.
    constexpr float kCircleLeftInCurveFactor = 0.2f;    // 左环入环补右线时的贝塞尔曲率系数，正值表示圆弧向外侧鼓出。
    constexpr float kCircleLeftOutCurveFactor = 0.3f;   // 左环出环补右线时的贝塞尔曲率系数，通常比入环更大一些以更快贴回赛道。
    constexpr float kCircleRightInCurveFactor = -0.2f;  // 右环入环补左线时的贝塞尔曲率系数，负值表示朝另一侧弯曲。
    constexpr float kCircleRightOutCurveFactor = -0.1f; // 右环出环补左线时的贝塞尔曲率系数，对称于左环出环。
    constexpr float kCircleBezierStepDivisor = 2.0f;    // 用“起终点距离 / 该值”估算贝塞尔采样步数，值越小点越密。
    constexpr int kCircleBezierMinSteps = 3;            // 贝塞尔补线最少生成多少步，防止距离过短时曲线退化。
    constexpr int kCircleBezierMaxSteps = 30;           // 贝塞尔补线最多生成多少步，限制曲线点数和计算量。

    struct circle_left_in_start_selection_t
    {
        float start_x = 0.0f;
        float start_y = 0.0f;
        float left_start_x = 0.0f;
        float left_start_y = 0.0f;
        float road_width_ipm_px = 0.0f;
        const char *source = "fallback";
    };

    struct circle_right_in_start_selection_t
    {
        float start_x = 0.0f;
        float start_y = 0.0f;
        float right_start_x = 0.0f;
        float right_start_y = 0.0f;
        float road_width_ipm_px = 0.0f;
        int source = CIRCLE_DEBUG_PATCH_SOURCE_FALLBACK;
    };

    bool g_circle_left_in_start_history_valid = false;
    float g_circle_left_in_start_history_x = 0.0f;
    float g_circle_left_in_start_history_y = 0.0f;
    int g_circle_left_in_start_unreliable_frames = 0;
    int g_circle_left_in_debug_counter = 0;
    int g_circle_left_in_direct_recovered_frames = 0;
    bool g_circle_right_in_start_history_valid = false;
    float g_circle_right_in_start_history_x = 0.0f;
    float g_circle_right_in_start_history_y = 0.0f;
    int g_circle_right_in_start_unreliable_frames = 0;
    int g_circle_right_in_debug_counter = 0;
    int g_circle_right_in_direct_recovered_frames = 0;
    bool g_circle_left_out_start_history_valid = false;
    float g_circle_left_out_start_history_x = 0.0f;
    float g_circle_left_out_start_history_y = 0.0f;
    int g_circle_left_out_start_unreliable_frames = 0;
    bool g_circle_left_out_last_corner_start_valid = false;
    float g_circle_left_out_last_corner_start_x = 0.0f;
    float g_circle_left_out_last_corner_start_y = 0.0f;
    bool g_circle_left_out_end_history_valid = false;
    float g_circle_left_out_end_history_x = 0.0f;
    float g_circle_left_out_end_history_y = 0.0f;
    int g_circle_left_out_end_history_idx = -1;
    int g_circle_left_out_end_unreliable_frames = 0;
    int g_circle_left_out_end_stable_frames = 0;
    bool g_circle_left_out_patch_history_valid = false;
    float g_circle_left_out_patch_history_line[MT9V03X_HH][2];
    int g_circle_left_out_patch_history_num = 0;
    int g_circle_left_out_patch_history_target_idx = -1;
    int g_circle_left_out_patch_history_steps = 0;
    float g_circle_left_out_patch_history_start_x = 0.0f;
    float g_circle_left_out_patch_history_start_y = 0.0f;
    float g_circle_left_out_patch_history_end_x = 0.0f;
    float g_circle_left_out_patch_history_end_y = 0.0f;
    float g_circle_left_out_patch_history_ctrl_x = 0.0f;
    float g_circle_left_out_patch_history_ctrl_y = 0.0f;
    float g_circle_left_out_patch_history_curve_factor = 0.0f;
    float g_circle_left_out_patch_history_dist = 0.0f;
    bool g_circle_right_out_start_history_valid = false;
    float g_circle_right_out_start_history_x = 0.0f;
    float g_circle_right_out_start_history_y = 0.0f;
    int g_circle_right_out_start_unreliable_frames = 0;
    bool g_circle_right_out_last_corner_start_valid = false;
    float g_circle_right_out_last_corner_start_x = 0.0f;
    float g_circle_right_out_last_corner_start_y = 0.0f;
    bool g_circle_right_out_end_history_valid = false;
    float g_circle_right_out_end_history_x = 0.0f;
    float g_circle_right_out_end_history_y = 0.0f;
    int g_circle_right_out_end_history_idx = -1;
    bool g_circle_right_out_end_history_from_raw = false;
    bool g_circle_right_out_end_raw_history_valid = false;
    int g_circle_right_out_end_history_raw_x = 0;
    int g_circle_right_out_end_history_raw_y = 0;
    int g_circle_right_out_end_unreliable_frames = 0;
    int g_circle_right_out_end_stable_frames = 0;
    bool g_circle_right_out_patch_history_valid = false;
    float g_circle_right_out_patch_history_line[MT9V03X_HH][2];
    int g_circle_right_out_patch_history_num = 0;
    int g_circle_right_out_patch_history_target_idx = -1;
    int g_circle_right_out_patch_history_steps = 0;
    float g_circle_right_out_patch_history_start_x = 0.0f;
    float g_circle_right_out_patch_history_start_y = 0.0f;
    float g_circle_right_out_patch_history_end_x = 0.0f;
    float g_circle_right_out_patch_history_end_y = 0.0f;
    float g_circle_right_out_patch_history_ctrl_x = 0.0f;
    float g_circle_right_out_patch_history_ctrl_y = 0.0f;
    float g_circle_right_out_patch_history_curve_factor = 0.0f;
    float g_circle_right_out_patch_history_dist = 0.0f;
    int g_circle_left_end_count = 0;
    int g_circle_left_end_post_hold_frames = 0;
    int g_circle_right_end_count = 0;
    int g_circle_right_end_post_hold_frames = 0;
    int g_circle_left_running_out_preview_stable_frames = 0;
    int g_circle_left_running_out_corner_stable_frames = 0;
    int g_circle_left_running_out_near_preview_stable_frames = 0;
    int g_circle_right_running_out_corner_stable_frames = 0;
    enum circle_type_e g_circle_in_timeout_watch_state = CIRCLE_NONE;

    void circle_reset_runtime_state();

    void circle_in_timeout_watch_reset()
    {
        g_circle_in_timeout_watch_state = CIRCLE_NONE;
        circle_encoder_start = 0;
    }

    void circle_in_timeout_watch_enter(enum circle_type_e in_state)
    {
        g_circle_in_timeout_watch_state = in_state;
        circle_encoder_start = total_encoder;
    }

    bool circle_in_timeout_watch_expired()
    {
        if (circle_type != CIRCLE_LEFT_IN && circle_type != CIRCLE_RIGHT_IN)
        {
            circle_in_timeout_watch_reset();
            return false;
        }

        if (g_circle_in_timeout_watch_state != circle_type)
        {
            circle_in_timeout_watch_enter(circle_type);
            return false;
        }

        if (circle_in_timeout_encoder_threshold <= 0)
        {
            return false;
        }

        const int64_t encoder_diff = total_encoder - circle_encoder_start;
        if (encoder_diff < static_cast<int64_t>(circle_in_timeout_encoder_threshold))
        {
            return false;
        }

        printf(
            "[CIRCLE_IN_TIMEOUT] state=%d enc_diff=%lld threshold=%d -> clear circle\n",
            static_cast<int>(circle_type),
            static_cast<long long>(encoder_diff),
            circle_in_timeout_encoder_threshold);

        circle_type = CIRCLE_NONE;
        track_type = 0;
        circle_reset_runtime_state();
        circle_in_timeout_watch_reset();
        return true;
    }

    struct circle_left_out_start_selection_t
    {
        float start_x = 0.0f;
        float start_y = 0.0f;
        int source = CIRCLE_DEBUG_PATCH_SOURCE_NONE;
        int prefix_num = 0;
        bool use_raw_farline_end = false;
        bool use_farline_first_point = false;
    };

    struct circle_left_out_end_selection_t
    {
        float end_x = 0.0f;
        float end_y = 0.0f;
        int target_idx = -1;
        bool used_history = false;
    };

    struct circle_right_out_start_selection_t
    {
        float start_x = 0.0f;
        float start_y = 0.0f;
        int source = CIRCLE_DEBUG_PATCH_SOURCE_NONE;
        int prefix_num = 0;
        bool use_raw_farline_end = false;
        bool use_opposite_line_start = false;
        bool use_farline_first_point = false;
    };

    struct circle_right_out_end_selection_t
    {
        float end_x = 0.0f;
        float end_y = 0.0f;
        int target_idx = -1;
        bool used_history = false;
        bool rejected = false;
    };

    int circle_debug_patch_source_from_name(const char *source)
    {
        if (source == nullptr)
        {
            return CIRCLE_DEBUG_PATCH_SOURCE_NONE;
        }
        if (strcmp(source, "left_bird") == 0)
        {
            return CIRCLE_DEBUG_PATCH_SOURCE_LEFT_BIRD;
        }
        if (strcmp(source, "left_raw") == 0)
        {
            return CIRCLE_DEBUG_PATCH_SOURCE_LEFT_RAW;
        }
        if (strcmp(source, "history") == 0)
        {
            return CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
        }
        if (strcmp(source, "fallback") == 0)
        {
            return CIRCLE_DEBUG_PATCH_SOURCE_FALLBACK;
        }
        if (strcmp(source, "far_line") == 0)
        {
            return CIRCLE_DEBUG_PATCH_SOURCE_FAR_LINE;
        }
        return CIRCLE_DEBUG_PATCH_SOURCE_NONE;
    }

    void circle_debug_reset_patch()
    {
        circle_debug_patch_active = 0;
        circle_debug_patch_kind = CIRCLE_DEBUG_PATCH_NONE;
        circle_debug_patch_start_source = CIRCLE_DEBUG_PATCH_SOURCE_NONE;
        circle_debug_patch_target_idx = -1;
        circle_debug_patch_steps = 0;
        circle_debug_patch_start_x = 0.0f;
        circle_debug_patch_start_y = 0.0f;
        circle_debug_patch_end_x = 0.0f;
        circle_debug_patch_end_y = 0.0f;
        circle_debug_patch_ctrl_x = 0.0f;
        circle_debug_patch_ctrl_y = 0.0f;
        circle_debug_patch_curve_factor = 0.0f;
        circle_debug_patch_dist = 0.0f;
    }

    void circle_clear_left_farline_debug_state()
    {
        far_ipts0_num = 0;
        far_rpts0_num = 0;
        far_rpts0b_num = 0;
        far_rpts0s_num = 0;
        far_Lpt0_found = 0;
        far_Lpt0_rpts0s_id = -1;
        start0_x = 0;
        start0_y = 0;
        debug_far_Lpt_id = 0;
        cross_circle_left_in_reset_tail_seed_history();
        circle_debug_reset_patch();
    }

    void circle_debug_set_patch(
        int kind,
        int source,
        int target_idx,
        int steps,
        float start_x,
        float start_y,
        float end_x,
        float end_y,
        float ctrl_x,
        float ctrl_y,
        float curve_factor,
        float dist)
    {
        circle_debug_patch_active = 1;
        circle_debug_patch_kind = kind;
        circle_debug_patch_start_source = source;
        circle_debug_patch_target_idx = target_idx;
        circle_debug_patch_steps = steps;
        circle_debug_patch_start_x = start_x;
        circle_debug_patch_start_y = start_y;
        circle_debug_patch_end_x = end_x;
        circle_debug_patch_end_y = end_y;
        circle_debug_patch_ctrl_x = ctrl_x;
        circle_debug_patch_ctrl_y = ctrl_y;
        circle_debug_patch_curve_factor = curve_factor;
        circle_debug_patch_dist = dist;
    }

    void circle_left_out_store_patch_history();
    void circle_right_out_store_patch_history();

    bool circle_left_out_select_farline_mid_end(
        bool raw_top_edge_ready,
        float *end_x,
        float *end_y,
        int *target_idx,
        bool *use_raw_farline)
    {
        if (far_rpts1s_num > kCircleFarLineReadyPtsMin)
        {
            const int mid_idx = clip(far_rpts1s_num / 2, 0, far_rpts1s_num - 1);
            if (end_x != nullptr)
            {
                *end_x = far_rpts1s[mid_idx][0];
            }
            if (end_y != nullptr)
            {
                *end_y = far_rpts1s[mid_idx][1];
            }
            if (target_idx != nullptr)
            {
                *target_idx = mid_idx;
            }
            if (use_raw_farline != nullptr)
            {
                *use_raw_farline = false;
            }
            return true;
        }

        if ((raw_top_edge_ready ||
             far_ipts1_num >= kCircleLeftOutHistoryRawFarPtsMin) &&
            far_ipts1_num > 0)
        {
            const int mid_idx = clip(far_ipts1_num / 2, 0, far_ipts1_num - 1);
            if (end_x != nullptr)
            {
                *end_x = Cal_rot_x(far_ipts1[mid_idx][0], far_ipts1[mid_idx][1]);
            }
            if (end_y != nullptr)
            {
                *end_y = Cal_rot_y(far_ipts1[mid_idx][0], far_ipts1[mid_idx][1]);
            }
            if (target_idx != nullptr)
            {
                *target_idx = mid_idx;
            }
            if (use_raw_farline != nullptr)
            {
                *use_raw_farline = true;
            }
            return true;
        }

        return false;
    }

    bool circle_right_out_select_farline_mid_end(
        bool raw_top_edge_ready,
        float *end_x,
        float *end_y,
        int *target_idx,
        bool *use_raw_farline)
    {
        if (far_rpts0s_num > kCircleFarLineReadyPtsMin)
        {
            const int mid_idx = clip(far_rpts0s_num / 2, 0, far_rpts0s_num - 1);
            if (end_x != nullptr)
            {
                *end_x = far_rpts0s[mid_idx][0];
            }
            if (end_y != nullptr)
            {
                *end_y = far_rpts0s[mid_idx][1];
            }
            if (target_idx != nullptr)
            {
                *target_idx = mid_idx;
            }
            if (use_raw_farline != nullptr)
            {
                *use_raw_farline = false;
            }
            return true;
        }

        if ((raw_top_edge_ready ||
             far_ipts0_num >= kCircleRightOutHistoryRawFarPtsMin) &&
            far_ipts0_num > 0)
        {
            const int mid_idx = clip(far_ipts0_num / 2, 0, far_ipts0_num - 1);
            if (end_x != nullptr)
            {
                *end_x = Cal_rot_x(far_ipts0[mid_idx][0], far_ipts0[mid_idx][1]);
            }
            if (end_y != nullptr)
            {
                *end_y = Cal_rot_y(far_ipts0[mid_idx][0], far_ipts0[mid_idx][1]);
            }
            if (target_idx != nullptr)
            {
                *target_idx = mid_idx;
            }
            if (use_raw_farline != nullptr)
            {
                *use_raw_farline = true;
            }
            return true;
        }

        return false;
    }

    void circle_left_out_reset_patch_history()
    {
        g_circle_left_out_patch_history_valid = false;
        g_circle_left_out_patch_history_num = 0;
        g_circle_left_out_patch_history_target_idx = -1;
        g_circle_left_out_patch_history_steps = 0;
        g_circle_left_out_patch_history_start_x = 0.0f;
        g_circle_left_out_patch_history_start_y = 0.0f;
        g_circle_left_out_patch_history_end_x = 0.0f;
        g_circle_left_out_patch_history_end_y = 0.0f;
        g_circle_left_out_patch_history_ctrl_x = 0.0f;
        g_circle_left_out_patch_history_ctrl_y = 0.0f;
        g_circle_left_out_patch_history_curve_factor = 0.0f;
        g_circle_left_out_patch_history_dist = 0.0f;
    }

    void circle_left_out_store_patch_history()
    {
        if (rpts1s_num <= 0)
        {
            circle_left_out_reset_patch_history();
            return;
        }

        g_circle_left_out_patch_history_num = rpts1s_num;
        if (g_circle_left_out_patch_history_num > MT9V03X_HH)
        {
            g_circle_left_out_patch_history_num = MT9V03X_HH;
        }
        for (int index = 0; index < g_circle_left_out_patch_history_num; ++index)
        {
            g_circle_left_out_patch_history_line[index][0] = rpts1s[index][0];
            g_circle_left_out_patch_history_line[index][1] = rpts1s[index][1];
        }
        g_circle_left_out_patch_history_valid = true;
        g_circle_left_out_patch_history_target_idx = circle_debug_patch_target_idx;
        g_circle_left_out_patch_history_steps = circle_debug_patch_steps;
        g_circle_left_out_patch_history_start_x = circle_debug_patch_start_x;
        g_circle_left_out_patch_history_start_y = circle_debug_patch_start_y;
        g_circle_left_out_patch_history_end_x = circle_debug_patch_end_x;
        g_circle_left_out_patch_history_end_y = circle_debug_patch_end_y;
        g_circle_left_out_patch_history_ctrl_x = circle_debug_patch_ctrl_x;
        g_circle_left_out_patch_history_ctrl_y = circle_debug_patch_ctrl_y;
        g_circle_left_out_patch_history_curve_factor = circle_debug_patch_curve_factor;
        g_circle_left_out_patch_history_dist = circle_debug_patch_dist;
    }

    bool circle_left_out_try_reuse_patch_history()
    {
        if (!g_circle_left_out_patch_history_valid ||
            g_circle_left_out_patch_history_num <= 0)
        {
            return false;
        }

        rpts1s_num = g_circle_left_out_patch_history_num;
        for (int index = 0; index < rpts1s_num; ++index)
        {
            rpts1s[index][0] = g_circle_left_out_patch_history_line[index][0];
            rpts1s[index][1] = g_circle_left_out_patch_history_line[index][1];
        }
        circle_debug_set_patch(
            CIRCLE_DEBUG_PATCH_LEFT_OUT_RIGHT,
            CIRCLE_DEBUG_PATCH_SOURCE_HISTORY,
            g_circle_left_out_patch_history_target_idx,
            g_circle_left_out_patch_history_steps,
            g_circle_left_out_patch_history_start_x,
            g_circle_left_out_patch_history_start_y,
            g_circle_left_out_patch_history_end_x,
            g_circle_left_out_patch_history_end_y,
            g_circle_left_out_patch_history_ctrl_x,
            g_circle_left_out_patch_history_ctrl_y,
            g_circle_left_out_patch_history_curve_factor,
            g_circle_left_out_patch_history_dist);
        return true;
    }

    void circle_right_out_reset_patch_history()
    {
        g_circle_right_out_patch_history_valid = false;
        g_circle_right_out_patch_history_num = 0;
        g_circle_right_out_patch_history_target_idx = -1;
        g_circle_right_out_patch_history_steps = 0;
        g_circle_right_out_patch_history_start_x = 0.0f;
        g_circle_right_out_patch_history_start_y = 0.0f;
        g_circle_right_out_patch_history_end_x = 0.0f;
        g_circle_right_out_patch_history_end_y = 0.0f;
        g_circle_right_out_patch_history_ctrl_x = 0.0f;
        g_circle_right_out_patch_history_ctrl_y = 0.0f;
        g_circle_right_out_patch_history_curve_factor = 0.0f;
        g_circle_right_out_patch_history_dist = 0.0f;
    }

    void circle_right_out_store_patch_history()
    {
        if (rpts0s_num <= 0)
        {
            circle_right_out_reset_patch_history();
            return;
        }

        g_circle_right_out_patch_history_num = rpts0s_num;
        if (g_circle_right_out_patch_history_num > MT9V03X_HH)
        {
            g_circle_right_out_patch_history_num = MT9V03X_HH;
        }
        for (int index = 0; index < g_circle_right_out_patch_history_num; ++index)
        {
            g_circle_right_out_patch_history_line[index][0] = rpts0s[index][0];
            g_circle_right_out_patch_history_line[index][1] = rpts0s[index][1];
        }
        g_circle_right_out_patch_history_valid = true;
        g_circle_right_out_patch_history_target_idx = circle_debug_patch_target_idx;
        g_circle_right_out_patch_history_steps = circle_debug_patch_steps;
        g_circle_right_out_patch_history_start_x = circle_debug_patch_start_x;
        g_circle_right_out_patch_history_start_y = circle_debug_patch_start_y;
        g_circle_right_out_patch_history_end_x = circle_debug_patch_end_x;
        g_circle_right_out_patch_history_end_y = circle_debug_patch_end_y;
        g_circle_right_out_patch_history_ctrl_x = circle_debug_patch_ctrl_x;
        g_circle_right_out_patch_history_ctrl_y = circle_debug_patch_ctrl_y;
        g_circle_right_out_patch_history_curve_factor = circle_debug_patch_curve_factor;
        g_circle_right_out_patch_history_dist = circle_debug_patch_dist;
    }

    bool circle_right_out_try_reuse_patch_history()
    {
        if (!g_circle_right_out_patch_history_valid ||
            g_circle_right_out_patch_history_num <= 0)
        {
            return false;
        }

        rpts0s_num = g_circle_right_out_patch_history_num;
        for (int index = 0; index < rpts0s_num; ++index)
        {
            rpts0s[index][0] = g_circle_right_out_patch_history_line[index][0];
            rpts0s[index][1] = g_circle_right_out_patch_history_line[index][1];
        }
        circle_debug_set_patch(
            CIRCLE_DEBUG_PATCH_RIGHT_OUT_LEFT,
            CIRCLE_DEBUG_PATCH_SOURCE_HISTORY,
            g_circle_right_out_patch_history_target_idx,
            g_circle_right_out_patch_history_steps,
            g_circle_right_out_patch_history_start_x,
            g_circle_right_out_patch_history_start_y,
            g_circle_right_out_patch_history_end_x,
            g_circle_right_out_patch_history_end_y,
            g_circle_right_out_patch_history_ctrl_x,
            g_circle_right_out_patch_history_ctrl_y,
            g_circle_right_out_patch_history_curve_factor,
            g_circle_right_out_patch_history_dist);
        return true;
    }

    inline float circle_distance_px(float ax, float ay, float bx, float by)
    {
        const float dx = ax - bx;
        const float dy = ay - by;
        return sqrtf(dx * dx + dy * dy);
    }

    inline bool circle_left_in_left_start_in_range(float left_x, float left_y)
    {
        return left_x >= kCircleLeftInLeftStartMinX &&
               left_x <= kCircleLeftInLeftStartMaxX &&
               left_y >= kCircleLeftInLeftStartMinY &&
               left_y <= kCircleLeftInLeftStartMaxY;
    }

    inline bool circle_left_in_start_jump_ok(float start_x, float start_y)
    {
        if (!g_circle_left_in_start_history_valid)
        {
            return true;
        }
        return circle_distance_px(
                   start_x,
                   start_y,
                   g_circle_left_in_start_history_x,
                   g_circle_left_in_start_history_y) <= kCircleLeftInStartMaxJumpPx;
    }

    void circle_left_in_reset_start_history()
    {
        g_circle_left_in_start_history_valid = false;
        g_circle_left_in_start_history_x = 0.0f;
        g_circle_left_in_start_history_y = 0.0f;
        g_circle_left_in_start_unreliable_frames = 0;
    }

    void circle_right_in_reset_start_history()
    {
        g_circle_right_in_start_history_valid = false;
        g_circle_right_in_start_history_x = 0.0f;
        g_circle_right_in_start_history_y = 0.0f;
        g_circle_right_in_start_unreliable_frames = 0;
    }

    void circle_reset_line_state_counters()
    {
        none_left_line = 0;
        none_right_line = 0;
        have_left_line = 0;
        have_right_line = 0;
    }

    void circle_reset_runtime_state()
    {
        circle_reset_line_state_counters();
        circle_encoder_start = 0;
        far_ipts0_num = 0;
        far_ipts1_num = 0;
        far_rpts0s_num = 0;
        far_rpts1s_num = 0;
    }

    void circle_left_out_reset_history()
    {
        g_circle_left_out_start_history_valid = false;
        g_circle_left_out_start_history_x = 0.0f;
        g_circle_left_out_start_history_y = 0.0f;
        g_circle_left_out_start_unreliable_frames = 0;
        g_circle_left_out_last_corner_start_valid = false;
        g_circle_left_out_last_corner_start_x = 0.0f;
        g_circle_left_out_last_corner_start_y = 0.0f;
        g_circle_left_out_end_history_valid = false;
        g_circle_left_out_end_history_x = 0.0f;
        g_circle_left_out_end_history_y = 0.0f;
        g_circle_left_out_end_history_idx = -1;
        g_circle_left_out_end_unreliable_frames = 0;
        g_circle_left_out_end_stable_frames = 0;
        circle_left_out_reset_patch_history();
    }

    void circle_right_out_reset_history()
    {
        g_circle_right_out_start_history_valid = false;
        g_circle_right_out_start_history_x = 0.0f;
        g_circle_right_out_start_history_y = 0.0f;
        g_circle_right_out_start_unreliable_frames = 0;
        g_circle_right_out_last_corner_start_valid = false;
        g_circle_right_out_last_corner_start_x = 0.0f;
        g_circle_right_out_last_corner_start_y = 0.0f;
        g_circle_right_out_end_history_valid = false;
        g_circle_right_out_end_history_x = 0.0f;
        g_circle_right_out_end_history_y = 0.0f;
        g_circle_right_out_end_history_idx = -1;
        g_circle_right_out_end_history_from_raw = false;
        g_circle_right_out_end_raw_history_valid = false;
        g_circle_right_out_end_history_raw_x = 0;
        g_circle_right_out_end_history_raw_y = 0;
        g_circle_right_out_end_unreliable_frames = 0;
        g_circle_right_out_end_stable_frames = 0;
        circle_right_out_reset_patch_history();
    }

    void circle_left_out_reset_end_history()
    {
        g_circle_left_out_end_history_valid = false;
        g_circle_left_out_end_history_x = 0.0f;
        g_circle_left_out_end_history_y = 0.0f;
        g_circle_left_out_end_history_idx = -1;
        g_circle_left_out_end_unreliable_frames = 0;
    }

    void circle_right_out_reset_end_history()
    {
        g_circle_right_out_end_history_valid = false;
        g_circle_right_out_end_history_x = 0.0f;
        g_circle_right_out_end_history_y = 0.0f;
        g_circle_right_out_end_history_idx = -1;
        g_circle_right_out_end_history_from_raw = false;
        g_circle_right_out_end_raw_history_valid = false;
        g_circle_right_out_end_history_raw_x = 0;
        g_circle_right_out_end_history_raw_y = 0;
        g_circle_right_out_end_unreliable_frames = 0;
    }

    void circle_left_out_reset_right_corner_history()
    {
        circle_left_out_right_corner_history_valid = 0;
        circle_left_out_right_corner_raw_x = 0;
        circle_left_out_right_corner_raw_y = 0;
        circle_left_out_right_corner_ipm_x = 0.0f;
        circle_left_out_right_corner_ipm_y = 0.0f;
    }

    void circle_right_out_reset_left_corner_history()
    {
        g_circle_right_out_left_corner_history_valid = false;
        g_circle_right_out_left_corner_raw_x = 0;
        g_circle_right_out_left_corner_raw_y = 0;
        g_circle_right_out_left_corner_ipm_x = 0.0f;
        g_circle_right_out_left_corner_ipm_y = 0.0f;
    }

    bool circle_left_out_current_corner_anchor(float *ipm_x, float *ipm_y, int *raw_x_out, int *raw_y_out)
    {
        if (!Lpt1_found || Lpt1_rpts1s_id < 0 || Lpt1_rpts1s_id >= rpts1s_num)
        {
            return false;
        }

        const bool true_corner_valid =
            fabsf(true_Lpt1_x) > 0.001f || fabsf(true_Lpt1_y) > 0.001f;
        const float corner_x = true_corner_valid ? true_Lpt1_x : rpts1s[Lpt1_rpts1s_id][0];
        const float corner_y = true_corner_valid ? true_Lpt1_y : rpts1s[Lpt1_rpts1s_id][1];
        const int raw_x = image_project_ipm_to_raw_x(corner_x, corner_y);
        const int raw_y = clip(
            image_project_ipm_to_raw_y(corner_x, corner_y),
            0,
            image_get_effective_bottom_row());

        if (ipm_x != nullptr)
        {
            *ipm_x = Cal_rot_x(static_cast<float>(raw_x), static_cast<float>(raw_y));
        }
        if (ipm_y != nullptr)
        {
            *ipm_y = Cal_rot_y(static_cast<float>(raw_x), static_cast<float>(raw_y));
        }
        if (raw_x_out != nullptr)
        {
            *raw_x_out = raw_x;
        }
        if (raw_y_out != nullptr)
        {
            *raw_y_out = raw_y;
        }
        return true;
    }

    bool circle_right_out_current_corner_anchor(float *ipm_x, float *ipm_y, int *raw_x_out, int *raw_y_out)
    {
        if (!Lpt0_found || Lpt0_rpts0s_id < 0 || Lpt0_rpts0s_id >= rpts0s_num)
        {
            return false;
        }

        const bool true_corner_valid =
            fabsf(true_Lpt0_x) > 0.001f || fabsf(true_Lpt0_y) > 0.001f;
        const float corner_x = true_corner_valid ? true_Lpt0_x : rpts0s[Lpt0_rpts0s_id][0];
        const float corner_y = true_corner_valid ? true_Lpt0_y : rpts0s[Lpt0_rpts0s_id][1];
        const int raw_x = image_project_ipm_to_raw_x(corner_x, corner_y);
        const int raw_y = clip(
            image_project_ipm_to_raw_y(corner_x, corner_y),
            0,
            image_get_effective_bottom_row());

        if (ipm_x != nullptr)
        {
            *ipm_x = Cal_rot_x(static_cast<float>(raw_x), static_cast<float>(raw_y));
        }
        if (ipm_y != nullptr)
        {
            *ipm_y = Cal_rot_y(static_cast<float>(raw_x), static_cast<float>(raw_y));
        }
        if (raw_x_out != nullptr)
        {
            *raw_x_out = raw_x;
        }
        if (raw_y_out != nullptr)
        {
            *raw_y_out = raw_y;
        }
        return true;
    }

    bool circle_left_out_update_right_corner_history()
    {
        float anchor_x = 0.0f;
        float anchor_y = 0.0f;
        int anchor_raw_x = 0;
        int anchor_raw_y = 0;
        if (!circle_left_out_current_corner_anchor(&anchor_x, &anchor_y, &anchor_raw_x, &anchor_raw_y))
        {
            return false;
        }

        circle_left_out_right_corner_ipm_x = anchor_x;
        circle_left_out_right_corner_ipm_y = anchor_y;
        circle_left_out_right_corner_raw_x = anchor_raw_x;
        circle_left_out_right_corner_raw_y = anchor_raw_y;
        circle_left_out_right_corner_history_valid = 1;
        g_circle_left_out_last_corner_start_valid = true;
        g_circle_left_out_last_corner_start_x = circle_left_out_right_corner_ipm_x;
        g_circle_left_out_last_corner_start_y = circle_left_out_right_corner_ipm_y;
        return true;
    }

    bool circle_right_out_update_left_corner_history()
    {
        float anchor_x = 0.0f;
        float anchor_y = 0.0f;
        int anchor_raw_x = 0;
        int anchor_raw_y = 0;
        if (!circle_right_out_current_corner_anchor(&anchor_x, &anchor_y, &anchor_raw_x, &anchor_raw_y))
        {
            return false;
        }

        g_circle_right_out_left_corner_ipm_x = anchor_x;
        g_circle_right_out_left_corner_ipm_y = anchor_y;
        g_circle_right_out_left_corner_raw_x = anchor_raw_x;
        g_circle_right_out_left_corner_raw_y = anchor_raw_y;
        g_circle_right_out_left_corner_history_valid = true;
        g_circle_right_out_last_corner_start_valid = true;
        g_circle_right_out_last_corner_start_x = g_circle_right_out_left_corner_ipm_x;
        g_circle_right_out_last_corner_start_y = g_circle_right_out_left_corner_ipm_y;
        return true;
    }

    bool circle_left_in_try_accept_left_start(
        float left_x,
        float left_y,
        const char *source,
        circle_left_in_start_selection_t *selection)
    {
        if (!circle_left_in_left_start_in_range(left_x, left_y))
        {
            return false;
        }

        const float road_width_ipm_px = ROAD_WIDTH * pixel_per_meter * kCircleLeftInStartFullWidthScale;
        const float start_x = left_x + road_width_ipm_px;
        const float start_y = left_y;
        if (!circle_left_in_start_jump_ok(start_x, start_y))
        {
            return false;
        }

        selection->start_x = start_x;
        selection->start_y = start_y;
        selection->left_start_x = left_x;
        selection->left_start_y = left_y;
        selection->road_width_ipm_px = road_width_ipm_px;
        selection->source = source;

        g_circle_left_in_start_history_valid = true;
        g_circle_left_in_start_history_x = start_x;
        g_circle_left_in_start_history_y = start_y;
        g_circle_left_in_start_unreliable_frames = 0;
        return true;
    }

    circle_left_in_start_selection_t circle_left_in_select_patch_start()
    {
        circle_left_in_start_selection_t selection;
        selection.road_width_ipm_px = ROAD_WIDTH * pixel_per_meter * kCircleLeftInStartFullWidthScale;

        if (rpts0s_num >= kCircleLeftInLeftBirdPtsMin &&
            circle_left_in_try_accept_left_start(rpts0s[0][0], rpts0s[0][1], "left_bird", &selection))
        {
            return selection;
        }

        if (ipts0_num >= kCircleLeftInLeftRawPtsMin)
        {
            const float raw_left_x = Cal_rot_x(ipts0[0][0], ipts0[0][1]);
            const float raw_left_y = Cal_rot_y(ipts0[0][0], ipts0[0][1]);
            if (circle_left_in_try_accept_left_start(raw_left_x, raw_left_y, "left_raw", &selection))
            {
                return selection;
            }
        }

        if (g_circle_left_in_start_history_valid &&
            g_circle_left_in_start_unreliable_frames < kCircleLeftInStartUseHistoryMaxFrames)
        {
            ++g_circle_left_in_start_unreliable_frames;
            selection.start_x = g_circle_left_in_start_history_x;
            selection.start_y = g_circle_left_in_start_history_y;
            selection.left_start_x = selection.start_x - selection.road_width_ipm_px;
            selection.left_start_y = selection.start_y;
            selection.source = "history";
            return selection;
        }

        if (g_circle_left_in_start_unreliable_frames < 1000000)
        {
            ++g_circle_left_in_start_unreliable_frames;
        }
        g_circle_left_in_start_history_valid = false;
        selection.start_x = kCircleLeftInFallbackIpmX;
        selection.start_y = kCircleLeftInFallbackIpmY;
        selection.left_start_x = kCircleLeftInFallbackIpmX - selection.road_width_ipm_px;
        selection.left_start_y = kCircleLeftInFallbackIpmY;
        selection.source = "fallback";
        return selection;
    }

    inline bool circle_right_in_right_start_in_range(float right_x, float right_y)
    {
        return right_x >= kCircleRightInRightStartMinX &&
               right_x <= kCircleRightInRightStartMaxX &&
               right_y >= kCircleRightInRightStartMinY &&
               right_y <= kCircleRightInRightStartMaxY;
    }

    inline bool circle_right_in_start_jump_ok(float start_x, float start_y)
    {
        if (!g_circle_right_in_start_history_valid)
        {
            return true;
        }
        return circle_distance_px(
                   start_x,
                   start_y,
                   g_circle_right_in_start_history_x,
                   g_circle_right_in_start_history_y) <= kCircleRightInStartMaxJumpPx;
    }

    bool circle_right_in_try_accept_right_start(
        float right_x,
        float right_y,
        int source,
        circle_right_in_start_selection_t *selection)
    {
        if (!circle_right_in_right_start_in_range(right_x, right_y))
        {
            return false;
        }

        const float road_width_ipm_px = ROAD_WIDTH * pixel_per_meter * kCircleRightInStartFullWidthScale;
        const float start_x = right_x - road_width_ipm_px;
        const float start_y = right_y;
        if (!circle_right_in_start_jump_ok(start_x, start_y))
        {
            return false;
        }

        selection->start_x = start_x;
        selection->start_y = start_y;
        selection->right_start_x = right_x;
        selection->right_start_y = right_y;
        selection->road_width_ipm_px = road_width_ipm_px;
        selection->source = source;

        g_circle_right_in_start_history_valid = true;
        g_circle_right_in_start_history_x = start_x;
        g_circle_right_in_start_history_y = start_y;
        g_circle_right_in_start_unreliable_frames = 0;
        return true;
    }

    circle_right_in_start_selection_t circle_right_in_select_patch_start()
    {
        circle_right_in_start_selection_t selection;
        selection.road_width_ipm_px = ROAD_WIDTH * pixel_per_meter * kCircleRightInStartFullWidthScale;

        if (rpts1s_num >= kCircleRightInRightBirdPtsMin &&
            circle_right_in_try_accept_right_start(
                rpts1s[0][0],
                rpts1s[0][1],
                CIRCLE_DEBUG_PATCH_SOURCE_NEAR_LINE,
                &selection))
        {
            return selection;
        }

        if (ipts1_num >= kCircleRightInRightRawPtsMin)
        {
            const float raw_right_x = Cal_rot_x(ipts1[0][0], ipts1[0][1]);
            const float raw_right_y = Cal_rot_y(ipts1[0][0], ipts1[0][1]);
            if (circle_right_in_try_accept_right_start(
                    raw_right_x,
                    raw_right_y,
                    CIRCLE_DEBUG_PATCH_SOURCE_NEAR_LINE,
                    &selection))
            {
                return selection;
            }
        }

        if (g_circle_right_in_start_history_valid &&
            g_circle_right_in_start_unreliable_frames < kCircleRightInStartUseHistoryMaxFrames)
        {
            ++g_circle_right_in_start_unreliable_frames;
            selection.start_x = g_circle_right_in_start_history_x;
            selection.start_y = g_circle_right_in_start_history_y;
            selection.right_start_x = selection.start_x + selection.road_width_ipm_px;
            selection.right_start_y = selection.start_y;
            selection.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            return selection;
        }

        if (g_circle_right_in_start_unreliable_frames < 1000000)
        {
            ++g_circle_right_in_start_unreliable_frames;
        }
        g_circle_right_in_start_history_valid = false;
        selection.start_x = kCircleRightInFallbackIpmX;
        selection.start_y = kCircleRightInFallbackIpmY;
        selection.right_start_x = kCircleRightInFallbackIpmX + selection.road_width_ipm_px;
        selection.right_start_y = kCircleRightInFallbackIpmY;
        selection.source = CIRCLE_DEBUG_PATCH_SOURCE_FALLBACK;
        return selection;
    }

    bool circle_left_out_end_in_range(float end_x, float end_y)
    {
        return end_x >= kCircleLeftOutEndMinX &&
               end_x <= kCircleLeftOutEndMaxX &&
               end_y >= kCircleLeftOutEndMinY &&
               end_y <= kCircleLeftOutEndMaxY;
    }

    bool circle_left_out_patch_geometry_ok(
        float start_x,
        float start_y,
        float end_x,
        float end_y)
    {
        const float forward_gap_y = start_y - end_y;
        if (forward_gap_y < kCircleLeftOutPatchEndMinForwardGapY)
        {
            return false;
        }
        if (end_x >= start_x + kCircleLeftOutPatchEndMinDeltaX)
        {
            return true;
        }
        return forward_gap_y >= kCircleLeftOutPatchEndLeftwardForwardGapY;
    }

    bool circle_left_out_left_start_patch_geometry_ok(
        float start_x,
        float start_y,
        float end_x,
        float end_y)
    {
        const float forward_gap_y = start_y - end_y;
        if (forward_gap_y < kCircleLeftOutLeftStartMinForwardGapY)
        {
            return false;
        }
        if (end_x >= start_x + kCircleLeftOutPatchEndMinDeltaX)
        {
            return true;
        }
        return forward_gap_y >= kCircleLeftOutLeftStartLeftwardForwardGapY;
    }

    bool circle_left_out_raw_top_edge_patch_geometry_ok(
        float start_x,
        float start_y,
        float end_x,
        float end_y)
    {
        (void)start_x;
        (void)start_y;
        if (!circle_left_out_end_in_range(end_x, end_y))
        {
            return false;
        }
        return true;
    }

    bool circle_left_out_raw_top_edge_ready()
    {
        return far_ipts1_num >= kCircleLeftOutHistoryRawFarPtsMin;
    }

    void circle_left_out_project_raw_top_edge_to_rpts(int begin_idx)
    {
        for (int i = begin_idx; i < far_ipts1_num; ++i)
        {
            if (rpts1s_num >= MT9V03X_HH)
            {
                break;
            }
            rpts1s[rpts1s_num][0] = Cal_rot_x(far_ipts1[i][0], far_ipts1[i][1]);
            rpts1s[rpts1s_num][1] = Cal_rot_y(far_ipts1[i][0], far_ipts1[i][1]);
            ++rpts1s_num;
        }
    }

    inline void circle_map_legacy_bottom_ipm_point(
        float legacy_ipm_x,
        float legacy_ipm_y,
        float *mapped_ipm_x,
        float *mapped_ipm_y);

    circle_left_out_start_selection_t circle_left_out_select_patch_start()
    {
        circle_left_out_start_selection_t candidate;
        const bool current_right_corner =
            Lpt1_found && Lpt1_rpts1s_id >= 0 && Lpt1_rpts1s_id < rpts1s_num;

        if (current_right_corner)
        {
            float anchor_x = rpts1s[Lpt1_rpts1s_id][0];
            float anchor_y = rpts1s[Lpt1_rpts1s_id][1];
            circle_left_out_current_corner_anchor(&anchor_x, &anchor_y, nullptr, nullptr);
            candidate.start_x = anchor_x;
            candidate.start_y = anchor_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_CORNER;
            candidate.prefix_num = Lpt1_rpts1s_id + 1;
            g_circle_left_out_last_corner_start_valid = true;
            g_circle_left_out_last_corner_start_x = candidate.start_x;
            g_circle_left_out_last_corner_start_y = candidate.start_y;
            g_circle_left_out_start_history_valid = true;
            g_circle_left_out_start_history_x = candidate.start_x;
            g_circle_left_out_start_history_y = candidate.start_y;
            g_circle_left_out_start_unreliable_frames = 0;
            return candidate;
        }
        else if (g_circle_left_out_last_corner_start_valid)
        {
            candidate.start_x = g_circle_left_out_last_corner_start_x;
            candidate.start_y = g_circle_left_out_last_corner_start_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
            candidate.use_farline_first_point = true;
            g_circle_left_out_start_history_valid = true;
            g_circle_left_out_start_history_x = candidate.start_x;
            g_circle_left_out_start_history_y = candidate.start_y;
            if (g_circle_left_out_start_unreliable_frames < 1000000)
            {
                ++g_circle_left_out_start_unreliable_frames;
            }
            return candidate;
        }
        else if (rpts0s_num >= kCircleLeftOutLeftBirdPtsMin)
        {
            const float road_width_ipm_px =
                ROAD_WIDTH * pixel_per_meter * kCircleLeftOutStartFullWidthScale;
            candidate.start_x = rpts0s[0][0] + road_width_ipm_px;
            candidate.start_y = rpts0s[0][1];
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_LEFT_BIRD;
            candidate.prefix_num = 0;
        }
        else if (g_circle_left_out_start_history_valid)
        {
            if (g_circle_left_out_start_unreliable_frames < 1000000)
            {
                ++g_circle_left_out_start_unreliable_frames;
            }
            candidate.start_x = g_circle_left_out_start_history_x;
            candidate.start_y = g_circle_left_out_start_history_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
            return candidate;
        }
        else if (circle_left_out_right_corner_history_valid)
        {
            candidate.start_x = circle_left_out_right_corner_ipm_x;
            candidate.start_y = circle_left_out_right_corner_ipm_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
        }
        else if (rpts1s_num >= kCircleLeftOutNearLinePrefixMinPts)
        {
            candidate.start_x = rpts1s[0][0];
            candidate.start_y = rpts1s[0][1];
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_NEAR_LINE;
            candidate.prefix_num = 0;
        }
        else
        {
            candidate.start_x = kCircleLeftOutFallbackIpmX;
            candidate.start_y = kCircleLeftOutFallbackIpmY;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_FALLBACK;
            candidate.prefix_num = 0;
        }

        if (g_circle_left_out_start_history_valid &&
            circle_distance_px(
                candidate.start_x,
                candidate.start_y,
                g_circle_left_out_start_history_x,
                g_circle_left_out_start_history_y) > kCircleLeftOutStartMaxJumpPx &&
            g_circle_left_out_start_unreliable_frames < kCircleLeftOutStartUseHistoryMaxFrames)
        {
            ++g_circle_left_out_start_unreliable_frames;
            candidate.start_x = g_circle_left_out_start_history_x;
            candidate.start_y = g_circle_left_out_start_history_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
            return candidate;
        }

        g_circle_left_out_start_history_valid = true;
        g_circle_left_out_start_history_x = candidate.start_x;
        g_circle_left_out_start_history_y = candidate.start_y;
        g_circle_left_out_start_unreliable_frames = 0;
        return candidate;
    }

    int circle_left_out_find_nearest_valid_end_idx(int center_idx)
    {
        int best_idx = -1;
        int best_delta = MT9V03X_HH;
        for (int i = 0; i < far_rpts1s_num; ++i)
        {
            if (!circle_left_out_end_in_range(far_rpts1s[i][0], far_rpts1s[i][1]))
            {
                continue;
            }
            int delta = i - center_idx;
            if (delta < 0)
            {
                delta = -delta;
            }
            if (delta < best_delta)
            {
                best_delta = delta;
                best_idx = i;
            }
        }
        return best_idx;
    }

    circle_left_out_end_selection_t circle_left_out_select_patch_end(int raw_target_idx)
    {
        circle_left_out_end_selection_t selection;
        selection.target_idx = clip(raw_target_idx, 0, far_rpts1s_num - 1);

        if (g_circle_left_out_end_history_valid && g_circle_left_out_end_history_idx >= 0)
        {
            const int history_idx = clip(g_circle_left_out_end_history_idx, 0, far_rpts1s_num - 1);
            const int min_idx = (history_idx > kCircleLeftOutTargetIdxMaxJump)
                                    ? (history_idx - kCircleLeftOutTargetIdxMaxJump)
                                    : 0;
            const int max_idx = (history_idx + kCircleLeftOutTargetIdxMaxJump < far_rpts1s_num)
                                    ? (history_idx + kCircleLeftOutTargetIdxMaxJump)
                                    : (far_rpts1s_num - 1);
            selection.target_idx = clip(selection.target_idx, min_idx, max_idx);
        }

        selection.end_x = far_rpts1s[selection.target_idx][0];
        selection.end_y = far_rpts1s[selection.target_idx][1];
        if (!circle_left_out_end_in_range(selection.end_x, selection.end_y))
        {
            const int valid_idx = circle_left_out_find_nearest_valid_end_idx(selection.target_idx);
            if (valid_idx >= 0)
            {
                selection.target_idx = valid_idx;
                selection.end_x = far_rpts1s[selection.target_idx][0];
                selection.end_y = far_rpts1s[selection.target_idx][1];
            }
        }

        const bool range_ok = circle_left_out_end_in_range(selection.end_x, selection.end_y);
        const bool jump_ok =
            !g_circle_left_out_end_history_valid ||
            circle_distance_px(
                selection.end_x,
                selection.end_y,
                g_circle_left_out_end_history_x,
                g_circle_left_out_end_history_y) <= kCircleLeftOutEndMaxJumpPx;

        if ((!range_ok || !jump_ok) &&
            g_circle_left_out_end_history_valid &&
            g_circle_left_out_end_unreliable_frames < kCircleLeftOutEndUseHistoryMaxFrames)
        {
            ++g_circle_left_out_end_unreliable_frames;
            selection.end_x = g_circle_left_out_end_history_x;
            selection.end_y = g_circle_left_out_end_history_y;
            selection.target_idx = clip(g_circle_left_out_end_history_idx, 0, far_rpts1s_num - 1);
            selection.used_history = true;
            return selection;
        }

        g_circle_left_out_end_history_valid = true;
        g_circle_left_out_end_history_x = selection.end_x;
        g_circle_left_out_end_history_y = selection.end_y;
        g_circle_left_out_end_history_idx = selection.target_idx;
        g_circle_left_out_end_unreliable_frames = 0;
        return selection;
    }

    bool circle_right_out_end_in_range(float end_x, float end_y)
    {
        return end_x >= kCircleLeftOutEndMinX &&
               end_x <= kCircleLeftOutEndMaxX &&
               end_y >= kCircleLeftOutEndMinY &&
               end_y <= kCircleLeftOutEndMaxY;
    }

    bool circle_right_out_patch_geometry_ok(
        float start_x,
        float start_y,
        float end_x,
        float end_y)
    {
        const float forward_gap_y = start_y - end_y;
        if (forward_gap_y < kCircleRightOutPatchEndMinForwardGapY)
        {
            return false;
        }
        if (end_x <= start_x + kCircleRightOutPatchEndMaxDeltaX)
        {
            return true;
        }
        return forward_gap_y >= kCircleRightOutPatchEndRightwardForwardGapY;
    }

    bool circle_right_out_right_start_patch_geometry_ok(
        float start_x,
        float start_y,
        float end_x,
        float end_y)
    {
        const float forward_gap_y = start_y - end_y;
        if (forward_gap_y < kCircleRightOutRightStartMinForwardGapY)
        {
            return false;
        }
        if (end_x <= start_x + kCircleRightOutPatchEndMaxDeltaX)
        {
            return true;
        }
        return forward_gap_y >= kCircleRightOutRightStartRightwardForwardGapY;
    }

    bool circle_right_out_top_edge_last_patch_geometry_ok(
        float start_x,
        float start_y,
        float end_x,
        float end_y)
    {
        (void)start_x;
        (void)start_y;
        if (!circle_right_out_end_in_range(end_x, end_y))
        {
            return false;
        }
        return true;
    }

    bool circle_right_out_raw_top_edge_ready()
    {
        return far_ipts0_num >= kCircleRightOutHistoryRawFarPtsMin;
    }

    void circle_right_out_project_raw_top_edge_to_rpts(int begin_idx)
    {
        for (int i = begin_idx; i < far_ipts0_num; ++i)
        {
            if (rpts0s_num >= MT9V03X_HH)
            {
                break;
            }
            rpts0s[rpts0s_num][0] = Cal_rot_x(far_ipts0[i][0], far_ipts0[i][1]);
            rpts0s[rpts0s_num][1] = Cal_rot_y(far_ipts0[i][0], far_ipts0[i][1]);
            ++rpts0s_num;
        }
    }

    circle_right_out_start_selection_t circle_right_out_select_patch_start()
    {
        circle_right_out_start_selection_t candidate;
        const bool current_left_corner =
            Lpt0_found && Lpt0_rpts0s_id >= 0 && Lpt0_rpts0s_id < rpts0s_num;

        if (current_left_corner)
        {
            float anchor_x = rpts0s[Lpt0_rpts0s_id][0];
            float anchor_y = rpts0s[Lpt0_rpts0s_id][1];
            circle_right_out_current_corner_anchor(&anchor_x, &anchor_y, nullptr, nullptr);
            candidate.start_x = anchor_x;
            candidate.start_y = anchor_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_CORNER;
            candidate.prefix_num = Lpt0_rpts0s_id + 1;
            g_circle_right_out_last_corner_start_valid = true;
            g_circle_right_out_last_corner_start_x = candidate.start_x;
            g_circle_right_out_last_corner_start_y = candidate.start_y;
            g_circle_right_out_start_history_valid = true;
            g_circle_right_out_start_history_x = candidate.start_x;
            g_circle_right_out_start_history_y = candidate.start_y;
            g_circle_right_out_start_unreliable_frames = 0;
            return candidate;
        }
        else if (g_circle_right_out_last_corner_start_valid)
        {
            candidate.start_x = g_circle_right_out_last_corner_start_x;
            candidate.start_y = g_circle_right_out_last_corner_start_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
            candidate.use_farline_first_point = true;
            g_circle_right_out_start_history_valid = true;
            g_circle_right_out_start_history_x = candidate.start_x;
            g_circle_right_out_start_history_y = candidate.start_y;
            if (g_circle_right_out_start_unreliable_frames < 1000000)
            {
                ++g_circle_right_out_start_unreliable_frames;
            }
            return candidate;
        }
        else if (rpts1s_num >= kCircleRightOutRightBirdPtsMin)
        {
            const float road_width_ipm_px =
                ROAD_WIDTH * pixel_per_meter * kCircleRightOutStartFullWidthScale;
            candidate.start_x = rpts1s[0][0] - road_width_ipm_px;
            candidate.start_y = rpts1s[0][1];
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_NEAR_LINE;
            candidate.prefix_num = 0;
            candidate.use_opposite_line_start = true;
        }
        else if (g_circle_right_out_start_history_valid)
        {
            if (g_circle_right_out_start_unreliable_frames < 1000000)
            {
                ++g_circle_right_out_start_unreliable_frames;
            }
            candidate.start_x = g_circle_right_out_start_history_x;
            candidate.start_y = g_circle_right_out_start_history_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
            return candidate;
        }
        else if (g_circle_right_out_left_corner_history_valid)
        {
            candidate.start_x = g_circle_right_out_left_corner_ipm_x;
            candidate.start_y = g_circle_right_out_left_corner_ipm_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
        }
        else if (rpts0s_num >= kCircleRightOutNearLinePrefixMinPts)
        {
            candidate.start_x = rpts0s[0][0];
            candidate.start_y = rpts0s[0][1];
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_NEAR_LINE;
            candidate.prefix_num = 0;
        }
        else
        {
            candidate.start_x = kCircleRightOutFallbackIpmX;
            candidate.start_y = kCircleRightOutFallbackIpmY;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_FALLBACK;
            candidate.prefix_num = 0;
        }

        if (g_circle_right_out_start_history_valid &&
            circle_distance_px(
                candidate.start_x,
                candidate.start_y,
                g_circle_right_out_start_history_x,
                g_circle_right_out_start_history_y) > kCircleRightOutStartMaxJumpPx &&
            g_circle_right_out_start_unreliable_frames < kCircleRightOutStartUseHistoryMaxFrames)
        {
            ++g_circle_right_out_start_unreliable_frames;
            candidate.start_x = g_circle_right_out_start_history_x;
            candidate.start_y = g_circle_right_out_start_history_y;
            candidate.source = CIRCLE_DEBUG_PATCH_SOURCE_HISTORY;
            candidate.prefix_num = 0;
            candidate.use_opposite_line_start = false;
            return candidate;
        }

        g_circle_right_out_start_history_valid = true;
        g_circle_right_out_start_history_x = candidate.start_x;
        g_circle_right_out_start_history_y = candidate.start_y;
        g_circle_right_out_start_unreliable_frames = 0;
        return candidate;
    }

    int circle_right_out_find_nearest_valid_end_idx(int center_idx)
    {
        int best_idx = -1;
        int best_delta = MT9V03X_HH;
        for (int i = 0; i < far_rpts0s_num; ++i)
        {
            if (!circle_right_out_end_in_range(far_rpts0s[i][0], far_rpts0s[i][1]))
            {
                continue;
            }
            int delta = i - center_idx;
            if (delta < 0)
            {
                delta = -delta;
            }
            if (delta < best_delta)
            {
                best_delta = delta;
                best_idx = i;
            }
        }
        return best_idx;
    }

    circle_right_out_end_selection_t circle_right_out_select_patch_end(int raw_target_idx)
    {
        circle_right_out_end_selection_t selection;
        selection.target_idx = clip(raw_target_idx, 0, far_rpts0s_num - 1);

        if (g_circle_right_out_end_history_valid && g_circle_right_out_end_history_idx >= 0)
        {
            const int history_idx = clip(g_circle_right_out_end_history_idx, 0, far_rpts0s_num - 1);
            const int min_idx = (history_idx > kCircleRightOutTargetIdxMaxJump)
                                    ? (history_idx - kCircleRightOutTargetIdxMaxJump)
                                    : 0;
            const int max_idx = (history_idx + kCircleRightOutTargetIdxMaxJump < far_rpts0s_num)
                                    ? (history_idx + kCircleRightOutTargetIdxMaxJump)
                                    : (far_rpts0s_num - 1);
            selection.target_idx = clip(selection.target_idx, min_idx, max_idx);
        }

        selection.end_x = far_rpts0s[selection.target_idx][0];
        selection.end_y = far_rpts0s[selection.target_idx][1];
        if (!circle_right_out_end_in_range(selection.end_x, selection.end_y))
        {
            const int valid_idx = circle_right_out_find_nearest_valid_end_idx(selection.target_idx);
            if (valid_idx >= 0)
            {
                selection.target_idx = valid_idx;
                selection.end_x = far_rpts0s[selection.target_idx][0];
                selection.end_y = far_rpts0s[selection.target_idx][1];
            }
        }

        const bool range_ok = circle_right_out_end_in_range(selection.end_x, selection.end_y);
        const bool jump_ok =
            !g_circle_right_out_end_history_valid ||
            circle_distance_px(
                selection.end_x,
                selection.end_y,
                g_circle_right_out_end_history_x,
                g_circle_right_out_end_history_y) <= kCircleRightOutEndMaxJumpPx;

        if ((!range_ok || !jump_ok) &&
            g_circle_right_out_end_history_valid &&
            g_circle_right_out_end_unreliable_frames < kCircleRightOutEndUseHistoryMaxFrames)
        {
            ++g_circle_right_out_end_unreliable_frames;
            selection.end_x = g_circle_right_out_end_history_x;
            selection.end_y = g_circle_right_out_end_history_y;
            selection.target_idx = clip(g_circle_right_out_end_history_idx, 0, far_rpts0s_num - 1);
            selection.used_history = true;
            return selection;
        }

        g_circle_right_out_end_history_valid = true;
        g_circle_right_out_end_history_x = selection.end_x;
        g_circle_right_out_end_history_y = selection.end_y;
        g_circle_right_out_end_history_idx = selection.target_idx;
        g_circle_right_out_end_history_from_raw = false;
        g_circle_right_out_end_raw_history_valid = false;
        g_circle_right_out_end_unreliable_frames = 0;
        return selection;
    }

    /**
     * 实现说明：
     * 1. 把旧版以底边为基准的 IPM 锚点先反投影回原图，再映射到当前裁剪后的有效底边。
     * 2. 最终重新投影回现行 IPM 坐标，便于圆环补线继续复用旧参数。
     * 注意：当输出指针为空时对应坐标会被跳过，只计算需要的分量。
     * 副作用：通过指针返回映射后的 IPM 坐标。
     */
    inline void circle_map_legacy_bottom_ipm_point(
        float legacy_ipm_x,
        float legacy_ipm_y,
        float *mapped_ipm_x,
        float *mapped_ipm_y)
    {
        const float legacy_raw_x = Cal_inv_rot_x(legacy_ipm_x, legacy_ipm_y);
        const float legacy_raw_y = Cal_inv_rot_y(legacy_ipm_x, legacy_ipm_y);
        const int mapped_raw_y = image_map_legacy_bottom_relative_row(static_cast<int>(roundf(legacy_raw_y)));
        if (nullptr != mapped_ipm_x)
        {
            *mapped_ipm_x = Cal_rot_x(legacy_raw_x, static_cast<float>(mapped_raw_y));
        }
        if (nullptr != mapped_ipm_y)
        {
            *mapped_ipm_y = Cal_rot_y(legacy_raw_x, static_cast<float>(mapped_raw_y));
        }
    }
}

// ====================== 1. 圆环检测 (Check) ======================
/**
 * 实现说明：
 * 1. 先在斑马线需要屏蔽圆环触发时直接返回，避免特殊元素状态互相抢占。
 * 2. 仅在当前不处于圆环和十字状态时，根据左右 L 角点和长直道特征判断是否进入左右圆环入口。
 * 注意：这里只负责置位 `circle_type` 和清理计数器，不直接生成补线。
 * 副作用：会修改 `circle_type`、`none_left_line`、`none_right_line`、`have_left_line`、`have_right_line`。
 */
void check_circle(void)
{
    static bool zebra_block_logged = false;
    if (zebra_should_block_new_circle() && circle_type == CIRCLE_NONE)
    {
        if (!zebra_block_logged)
        {
            zebra_block_logged = true;
            printf("[ZEBRA] block new circle trigger on current frame\n");
        }
        return;
    }
    zebra_block_logged = false;

    if (target_bypass_is_active() && circle_type == CIRCLE_NONE)
    {
        return;
    }

    // 只有在非十字、非圆环状态下检测
    if (circle_type != CIRCLE_NONE || cross_type != CROSS_NONE)
        return;

    // [左圆环检测]
    // 条件：右侧长直道 && 左侧出现L角点 (且角点比较近 < 25)
    if (Lpt0_found && !Lpt1_found && is_straight1 && Lpt0_rpts0s_id < kCircleEntryCornerIndexMax)
    {
        circle_reset_runtime_state();
        circle_type = CIRCLE_LEFT_BEGIN;
        printf(">>> CIRCLE LEFT BEGIN <<<\n");
    }

    // [右圆环检测]
    // 条件：左侧长直道 && 右侧出现L角点
    if (!Lpt0_found && Lpt1_found && is_straight0 && Lpt1_rpts1s_id < kCircleEntryCornerIndexMax)
    {
        circle_reset_runtime_state();
        circle_type = CIRCLE_RIGHT_BEGIN;
        printf(">>> CIRCLE RIGHT BEGIN <<<\n");
    }
}

// ====================== 2. 圆环执行 (Run) 完美对称版 ======================
/**
 * 实现说明：
 * 1. 该函数实现左右对称的圆环状态机，覆盖入口判稳、入环补线、环内巡线、出环补线和结束回收。
 * 2. 在关键状态下会调用远线搜索，并利用贝塞尔曲线把近线和远线平滑拼接成临时引导边线。
 * 3. 同时根据当前阶段切换 `track_type`，决定控制层优先依赖哪一侧边线。
 * 注意：大量阈值来自实车经验标定；若语义存在细微差异，应以现有状态转移条件为准。
 * 副作用：会改写圆环状态、边线数组、远线缓存、计数器以及若干调试输出。
 */
void run_circle(void)
{
    circle_debug_reset_patch();
    circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_GLOBAL;

    if (circle_type != CIRCLE_LEFT_END)
    {
        g_circle_left_end_count = 0;
    }
    if (circle_type != CIRCLE_RIGHT_END)
    {
        g_circle_right_end_count = 0;
    }
    if (circle_type == CIRCLE_NONE)
    {
        if (g_circle_left_end_post_hold_frames > 0)
        {
            track_type = 2;
            --g_circle_left_end_post_hold_frames;
        }
        else if (g_circle_right_end_post_hold_frames > 0)
        {
            track_type = 1;
            --g_circle_right_end_post_hold_frames;
        }
        else if (track_type == 2)
        {
            track_type = 0;
        }
        else if (track_type == 1)
        {
            track_type = 0;
        }
    }
    else if (circle_type != CIRCLE_NONE)
    {
        g_circle_left_end_post_hold_frames = 0;
        g_circle_right_end_post_hold_frames = 0;
    }

    if (circle_type != CIRCLE_LEFT_IN)
    {
        circle_left_in_reset_start_history();
        cross_circle_left_in_reset_tail_seed_history();
        g_circle_left_in_direct_recovered_frames = 0;
    }
    if (circle_type != CIRCLE_RIGHT_IN)
    {
        circle_right_in_reset_start_history();
        g_circle_right_in_direct_recovered_frames = 0;
    }
    if (circle_type != CIRCLE_LEFT_OUT)
    {
        circle_left_out_reset_history();
    }
    if (circle_type != CIRCLE_RIGHT_OUT)
    {
        circle_right_out_reset_history();
    }
    if (circle_type != CIRCLE_LEFT_RUNNING && circle_type != CIRCLE_LEFT_OUT)
    {
        circle_left_out_reset_right_corner_history();
    }
    if (circle_type != CIRCLE_RIGHT_RUNNING && circle_type != CIRCLE_RIGHT_OUT)
    {
        circle_right_out_reset_left_corner_history();
    }
    if (circle_type != CIRCLE_LEFT_RUNNING)
    {
        g_circle_left_running_out_preview_stable_frames = 0;
        g_circle_left_running_out_corner_stable_frames = 0;
        g_circle_left_running_out_near_preview_stable_frames = 0;
    }
    if (circle_type != CIRCLE_RIGHT_RUNNING)
    {
        g_circle_right_running_out_corner_stable_frames = 0;
    }

    // ====================================================================
    // ========================== 左圆环状态机 ============================
    // ====================================================================
    if (circle_type == CIRCLE_LEFT_BEGIN)
    {
        track_type = 2; // 强制巡右线 (外直道)

        // 逻辑：先丢左线 -> 后有左线 -> 且距离满足 -> 入环
        if (rpts0s_num < kCircleNearLineMissingPtsMax && !Lpt0_found)
        {
            none_left_line++;
            have_left_line = 0;
        }
        if (rpts0s_num > kCircleRecoveredLinePtsMin && none_left_line > kCircleStateStableCountThreshold)
        {
            have_left_line++;
        }

        if (have_left_line > kCircleStateStableCountThreshold)
        {
            circle_type = CIRCLE_LEFT_IN;
            circle_in_timeout_watch_enter(circle_type);
            circle_reset_line_state_counters();
            printf(">>> CIRCLE LEFT IN <<<\n");
        }
    }
    else if (circle_type == CIRCLE_LEFT_IN)
    {
        if (circle_in_timeout_watch_expired())
        {
            return;
        }
        cross_farline_L_circle();
        if (far_rpts0s_num > kCircleFarLineReadyPtsMin)
        {
            track_type = 2;

            // printf("far_Lpt0_rpts0s_id=%d\n", far_Lpt0_rpts0s_id);
            const bool left_far_lpt0_valid =
                far_Lpt0_found && far_Lpt0_rpts0s_id >= 0 && far_Lpt0_rpts0s_id < far_rpts0s_num;
            int target_idx = left_far_lpt0_valid
                                 ? far_Lpt0_rpts0s_id
                                 : far_rpts0s_num - kCircleFarLineFallbackTailPts;
            target_idx = clip(target_idx, 0, far_rpts0s_num - 1);

            if (far_rpts0s[target_idx][1] > kCircleLeftInPatchFarIpmyMin)
            {
                circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_FIRST;

                // 2. 获取起点和终点 (直接在鸟瞰图坐标系下进行，彻底抛弃原图插值)
                // LEFT_IN 补右线起点优先由左线起点右移一个完整赛道宽得到，避免随右线爬线起点向外漂移。
                const circle_left_in_start_selection_t start_selection = circle_left_in_select_patch_start();
                float start_x = start_selection.start_x;
                float start_y = start_selection.start_y;

                // 终点：左侧远端角点
                float end_x = far_rpts0s[target_idx][0];
                float end_y = far_rpts0s[target_idx][1];

                ++g_circle_left_in_debug_counter;
                if ((g_circle_left_in_debug_counter % kCircleLeftInDebugPrintIntervalFrames) == 0)
                {
                    printf(
                        "[CIRCLE_LEFT_IN] src=%s start=(%.1f,%.1f) left=(%.1f,%.1f) width=%.2f "
                        "end=(%.1f,%.1f) cnt ipts0=%d rpts0s=%d ipts1=%d far=%d target=%d lost=%d\n",
                        start_selection.source,
                        start_x,
                        start_y,
                        start_selection.left_start_x,
                        start_selection.left_start_y,
                        start_selection.road_width_ipm_px,
                        end_x,
                        end_y,
                        ipts0_num,
                        rpts0s_num,
                        ipts1_num,
                        far_rpts0s_num,
                        target_idx,
                        g_circle_left_in_start_unreliable_frames);
                }

                rpts1s_num = 0;
                far_rpts0s_num = target_idx + kCircleTailKeepExtraPts;

                // ================= 3. 贝塞尔曲线平滑圆弧生成 =================
                // 【可调接口】：curve_factor 用于控制曲率
                // = 0.0f：纯直线
                // > 0.0f：圆弧向外侧（右侧）凸起
                // < 0.0f：圆弧向内侧（左侧）凹陷
                // 建议范围：0.2f ~ 0.8f 之间，根据实车跑环姿态微调
                float curve_factor = kCircleLeftInCurveFactor;

                // 计算起终点的中点
                float mid_x = (start_x + end_x) / 2.0f;
                float mid_y = (start_y + end_y) / 2.0f;

                // 计算两点之间的方向向量与距离
                float dx = end_x - start_x;
                float dy = end_y - start_y;
                float dist = sqrtf(dx * dx + dy * dy);

                // 计算法向量（垂直于连线的方向），用于推算控制点
                // 这里取 (-dy, dx) 方向，将其归一化
                float nx = -dy / dist;
                float ny = dx / dist;

                // 动态生成控制点 (Control Point)
                float ctrl_x = mid_x + nx * (dist * curve_factor);
                float ctrl_y = mid_y + ny * (dist * curve_factor);

                // 【修改点】：将距离除以2，使得生成的点数减少一半，让点变得稀疏一些
                int steps = (int)(dist / kCircleBezierStepDivisor);

                // 【修改点】：上下限也同步减半
                if (steps < kCircleBezierMinSteps)
                    steps = kCircleBezierMinSteps; // 最少也要保证3个点（起点、中点、终点），防止距离太短时数组越界
                if (steps > kCircleBezierMaxSteps)
                    steps = kCircleBezierMaxSteps; // 之前是60，现在减半限制在30
                circle_debug_set_patch(
                    CIRCLE_DEBUG_PATCH_LEFT_IN_RIGHT,
                    circle_debug_patch_source_from_name(start_selection.source),
                    target_idx,
                    steps,
                    start_x,
                    start_y,
                    end_x,
                    end_y,
                    ctrl_x,
                    ctrl_y,
                    curve_factor,
                    dist);

                // 利用二阶贝塞尔公式生成平滑圆弧
                for (int i = 0; i <= steps; i++)
                {
                    if (rpts1s_num >= MT9V03X_HH)
                        break; // 防越界保护

                    float t = (float)i / steps;
                    float u = 1.0f - t;

                    // 二阶贝塞尔公式: B(t) = (1-t)^2*P0 + 2t(1-t)*P1 + t^2*P2
                    rpts1s[rpts1s_num][0] = u * u * start_x + 2 * u * t * ctrl_x + t * t * end_x;
                    rpts1s[rpts1s_num][1] = u * u * start_y + 2 * u * t * ctrl_y + t * t * end_y;
                    rpts1s_num++;
                }

                for (int i = target_idx + 1; i > 0; i--)
                {
                    rpts1s[rpts1s_num][0] = far_rpts0s[i][0];
                    rpts1s[rpts1s_num][1] = far_rpts0s[i][1];
                    rpts1s_num++;
                }
            }
        }

        // track_type = 2; // 切换巡左线 (内圆内侧线)
        if (ipts1_num < kCircleNearLineLostPtsMax)
            none_right_line++;
        const bool left_in_legacy_recovered =
            ipts1_num > kCircleLeftRunningRecoveredPtsMin &&
            none_right_line > kCircleStateStableCountThreshold;
        const bool left_in_inner_line_cleared =
            !Lpt0_found &&
            ipts0_num <= kCircleLeftInInnerLineClearedRawPtsMax &&
            rpts0s_num <= kCircleLeftInInnerLineClearedBirdPtsMax;
        const bool left_in_right_line_ready =
            ipts1_num > kCircleLeftRunningRecoveredPtsMin &&
            rpts1s_num > kCircleLeftInDirectRightBirdPtsMin;
        if (left_in_inner_line_cleared && left_in_right_line_ready)
        {
            ++g_circle_left_in_direct_recovered_frames;
        }
        else
        {
            g_circle_left_in_direct_recovered_frames = 0;
        }

        if (left_in_legacy_recovered ||
            g_circle_left_in_direct_recovered_frames >= kCircleLeftInDirectRecoveredStableFrames)
        {
            circle_type = CIRCLE_LEFT_RUNNING;
            circle_in_timeout_watch_reset();
            none_right_line = 0;
            g_circle_left_in_direct_recovered_frames = 0;
            circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_FIRST;
            circle_left_in_reset_start_history();
            circle_clear_left_farline_debug_state();

            printf(">>> CIRCLE LEFT RUNNING <<<\n");
        }
    }
    else if (circle_type == CIRCLE_LEFT_RUNNING)
    {
        track_type = 2; // 环内巡右线 (外圆内侧线)
        circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_FIRST;
        circle_left_out_update_right_corner_history();
        // printf("Lpt1_rpts1s_id=%d\r\n", Lpt1_rpts1s_id);
        // 左出环只接受稳定右角点触发。没有角点时不再用浅 U 形预瞄兜底跳变，
        // 避免在角点语义未成立时提前进入 LEFT_OUT 并用错误锚点找远线。
        const bool left_out_corner_seen =
            Lpt1_found &&
            Lpt1_rpts1s_id >= 0 &&
            Lpt1_rpts1s_id < rpts1s_num;

        if (left_out_corner_seen &&
            Lpt1_rpts1s_id < kCircleLeftRunningCornerTruncateIndexMax)
        {
            rpts1s_num = Lpt1_rpts1s_id + 1;
        }

        const bool left_out_corner_ready =
            left_out_corner_seen &&
            Lpt1_rpts1s_id < kCircleLeftOutCornerIndexMax;

        if (left_out_corner_ready)
        {
            ++g_circle_left_running_out_corner_stable_frames;
        }
        else
        {
            g_circle_left_running_out_corner_stable_frames = 0;
        }

        const bool left_out_corner_stable =
            g_circle_left_running_out_corner_stable_frames >= kCircleLeftRunningOutCornerStableFrames;

        if (left_out_corner_stable)
        {
            // 近端右角点真实有效时，只保留角点前缀，避免近线尾部误导补线起点。
            rpts1s_num = Lpt1_rpts1s_id + 1;
            circle_type = CIRCLE_LEFT_OUT;
            none_right_line = 0;
            g_circle_left_running_out_preview_stable_frames = 0;
            g_circle_left_running_out_corner_stable_frames = 0;
            g_circle_left_running_out_near_preview_stable_frames = 0;
            printf(">>> CIRCLE LEFT OUT <<<\n");
        }
        else
        {
            circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_FIRST;
        }
    }
    else if (circle_type == CIRCLE_LEFT_OUT)
    {
        circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_FIRST;
        circle_left_out_update_right_corner_history();
        const bool left_out_current_right_corner =
            Lpt1_found &&
            Lpt1_rpts1s_id >= 0 &&
            Lpt1_rpts1s_id < rpts1s_num;
        if (left_out_current_right_corner)
        {
            rpts1s_num = Lpt1_rpts1s_id + 1;
        }

        // --- 1. 状态机跳转逻辑 ---
        if (rpts1s_num < kCircleNearLineLostPtsMax)
            none_right_line++;

        const bool left_out_right_line_ready =
            ipts1_num > kCircleLeftOutEndRawPtsMin &&
            rpts1s_num > kCircleLeftOutEndBirdPtsMin &&
            !Lpt1_found &&
            none_right_line > kCircleOutStateMissingStableCount;
        if (left_out_right_line_ready)
        {
            ++g_circle_left_out_end_stable_frames;
        }
        else
        {
            g_circle_left_out_end_stable_frames = 0;
        }

        if (g_circle_left_out_end_stable_frames >= kCircleLeftOutEndStableFrames)
        {
            circle_type = CIRCLE_LEFT_END;

            // [修复]：跳变到结束状态，彻底清空右远线残留
            far_ipts1_num = 0;
            far_rpts1s_num = 0;
            circle_left_out_reset_patch_history();

            printf(">>> CIRCLE LEFT END <<<\n");
        }

        if (circle_type == CIRCLE_LEFT_OUT)
        {
            // --- 2. 核心补线：截断近线 -> 搜远线 -> 寻起终点 -> 圆弧补线 ---
            cross_farline_R_circle(); // 开启右侧远线搜索

            // 【修复重点】：删除了极不稳定的 ipts0_num > 60 判断
            // 出左环时，只要搜到了右侧远线，果断截断右线近线并补线，并且坚决巡右线 (track_type = 2)！
            const bool raw_top_edge_ready = circle_left_out_raw_top_edge_ready();
            const bool raw_farline_patch_ready =
                far_ipts1_num >= kCircleLeftOutHistoryRawFarPtsMin &&
                (g_circle_left_out_last_corner_start_valid ||
                 rpts0s_num >= kCircleLeftOutLeftBirdPtsMin);
            if (far_rpts1s_num > kCircleFarLineReadyPtsMin || raw_top_edge_ready || raw_farline_patch_ready)
            {
                const circle_left_out_start_selection_t start_selection =
                    circle_left_out_select_patch_start();
                float start_x = start_selection.start_x;
                float start_y = start_selection.start_y;
                int start_source = start_selection.source;

                int target_idx = 0;
                float end_x = 0.0f;
                float end_y = 0.0f;
                bool end_used_history = false;
                bool raw_end_selected = false;
                bool patch_to_farline_first = false;
                bool first_end_uses_raw_farline = false;
                const bool use_raw_farline_end =
                    !start_selection.use_farline_first_point &&
                    (raw_top_edge_ready ||
                     start_selection.use_raw_farline_end ||
                     (far_rpts1s_num <= kCircleFarLineReadyPtsMin && raw_farline_patch_ready)) &&
                    far_ipts1_num > 0;
                if (start_selection.use_farline_first_point)
                {
                    patch_to_farline_first = circle_left_out_select_farline_mid_end(
                        raw_top_edge_ready,
                        &end_x,
                        &end_y,
                        &target_idx,
                        &first_end_uses_raw_farline);
                }
                else if (use_raw_farline_end)
                {
                    target_idx = far_ipts1_num - 1;
                    target_idx = clip(target_idx, 0, far_ipts1_num - 1);
                    end_x = Cal_rot_x(far_ipts1[target_idx][0], far_ipts1[target_idx][1]);
                    end_y = Cal_rot_y(far_ipts1[target_idx][0], far_ipts1[target_idx][1]);
                    raw_end_selected = true;
                }
                else
                {
                    const int raw_target_idx = far_rpts1s_num - 1;
                    const circle_left_out_end_selection_t end_selection =
                        circle_left_out_select_patch_end(raw_target_idx);
                    target_idx = end_selection.target_idx;
                    end_x = end_selection.end_x;
                    end_y = end_selection.end_y;
                    end_used_history = end_selection.used_history;
                }

                const bool patch_geometry_ok =
                    patch_to_farline_first
                        ? circle_left_out_raw_top_edge_patch_geometry_ok(start_x, start_y, end_x, end_y)
                    : use_raw_farline_end
                        ? (raw_end_selected &&
                           circle_left_out_raw_top_edge_patch_geometry_ok(start_x, start_y, end_x, end_y))
                        : ((start_source == CIRCLE_DEBUG_PATCH_SOURCE_LEFT_BIRD)
                               ? circle_left_out_left_start_patch_geometry_ok(start_x, start_y, end_x, end_y)
                               : circle_left_out_patch_geometry_ok(start_x, start_y, end_x, end_y));
                if (!patch_geometry_ok)
                {
                    // 远线端点投影越界或补线距离不足时拒绝本次补线，保留原右近线继续巡。
                    circle_left_out_reset_end_history();
                    circle_left_out_try_reuse_patch_history();
                    track_type = 2;
                }
                else
                {
                    if (start_source == CIRCLE_DEBUG_PATCH_SOURCE_CORNER &&
                        start_selection.prefix_num > 0 &&
                        start_selection.prefix_num <= rpts1s_num)
                    {
                        rpts1s[start_selection.prefix_num - 1][0] = start_x;
                        rpts1s[start_selection.prefix_num - 1][1] = start_y;
                    }
                    rpts1s_num = start_selection.prefix_num;
                    if (rpts1s_num == 0)
                    {
                        rpts1s[rpts1s_num][0] = start_x;
                        rpts1s[rpts1s_num][1] = start_y;
                        ++rpts1s_num;
                    }

                    // 步骤D：生成贝塞尔平滑圆弧
                    float curve_factor = kCircleLeftOutCurveFactor; // 注意方向：左环出环补右线，圆弧应向外侧(右)凸起，所以是正值

                    float dist = sqrtf((end_x - start_x) * (end_x - start_x) + (end_y - start_y) * (end_y - start_y));
                    if (dist < 1.0f)
                    {
                        dist = 1.0f;
                    }
                    float mid_x = (start_x + end_x) / 2.0f;
                    float mid_y = (start_y + end_y) / 2.0f;

                    float dx = end_x - start_x;
                    float dy = end_y - start_y;
                    float nx = -dy / dist;
                    float ny = dx / dist;

                    float ctrl_x = mid_x + nx * (dist * curve_factor);
                    float ctrl_y = mid_y + ny * (dist * curve_factor);

                    int steps = (int)(dist / kCircleBezierStepDivisor);
                    if (steps < kCircleBezierMinSteps)
                        steps = kCircleBezierMinSteps;
                    if (steps > kCircleBezierMaxSteps)
                        steps = kCircleBezierMaxSteps;
                    circle_debug_set_patch(
                        CIRCLE_DEBUG_PATCH_LEFT_OUT_RIGHT,
                        start_source,
                        target_idx,
                        steps,
                        start_x,
                        start_y,
                        end_x,
                        end_y,
                        ctrl_x,
                        ctrl_y,
                        curve_factor,
                        dist);

                    for (int i = 1; i <= steps; i++)
                    { // i从1开始，避免与起点重叠
                        if (rpts1s_num >= MT9V03X_HH)
                            break;
                        float t = (float)i / steps;
                        float u = 1.0f - t;

                        // 二阶贝塞尔公式
                        rpts1s[rpts1s_num][0] = u * u * start_x + 2 * u * t * ctrl_x + t * t * end_x;
                        rpts1s[rpts1s_num][1] = u * u * start_y + 2 * u * t * ctrl_y + t * t * end_y;
                        rpts1s_num++;
                    }

                    // 步骤E：将远端剩余的线无缝拼接
                    if (patch_to_farline_first)
                    {
                        if (first_end_uses_raw_farline)
                        {
                            circle_left_out_project_raw_top_edge_to_rpts(target_idx + 1);
                        }
                        else
                        {
                            for (int i = target_idx + 1; i < far_rpts1s_num; i++)
                            {
                                if (rpts1s_num >= MT9V03X_HH)
                                    break;
                                rpts1s[rpts1s_num][0] = far_rpts1s[i][0];
                                rpts1s[rpts1s_num][1] = far_rpts1s[i][1];
                                rpts1s_num++;
                            }
                        }
                    }
                    else if (use_raw_farline_end && !end_used_history)
                    {
                        circle_left_out_project_raw_top_edge_to_rpts(target_idx + 1);
                    }
                    else if (!end_used_history)
                    {
                        for (int i = target_idx + 1; i < far_rpts1s_num; i++)
                        {
                            if (rpts1s_num >= MT9V03X_HH)
                                break;
                            rpts1s[rpts1s_num][0] = far_rpts1s[i][0];
                            rpts1s[rpts1s_num][1] = far_rpts1s[i][1];
                            rpts1s_num++;
                        }
                    }

                    // 【核心修复】：右线圆弧修补完美，立刻切为巡右线出环，绝对不再受原图左线干扰！
                    track_type = 2;

                    debug_patch_start_x = start_x;
                    debug_patch_start_y = start_y;
                    debug_patch_end_x = end_x;
                    debug_patch_end_y = end_y;
                    circle_left_out_store_patch_history();
                }
            }
            else
            {
                // 如果极个别情况下没搜到右侧远线，依然要强制跟右线，防止状态跳变引起车头抽搐
                circle_left_out_try_reuse_patch_history();
                track_type = 2;
            }
        }
    }
    else if (circle_type == CIRCLE_LEFT_END)
    {
        track_type = 2; // 强制右线
        ++g_circle_left_end_count;
        const bool min_end_time_ok = g_circle_left_end_count > kCircleEndStateFrames;
        const bool normal_line_ready =
            ipts0_num > kCircleLeftEndExitLeftRawPtsMin &&
            ipts1_num > kCircleLeftEndExitRightRawPtsMin &&
            rpts0s_num > kCircleLeftEndExitLeftBirdPtsMin &&
            rpts1s_num > kCircleLeftEndExitRightBirdPtsMin;
        const bool exit_timeout = g_circle_left_end_count > kCircleLeftEndExitTimeoutFrames;
        if (min_end_time_ok && (normal_line_ready || exit_timeout))
        {
            circle_type = CIRCLE_NONE;
            track_type = 2;
            g_circle_left_end_post_hold_frames = kCircleLeftEndPostHoldFrames;
            g_circle_left_end_count = 0;
            circle_reset_runtime_state();
            circle_left_out_reset_right_corner_history();
            printf(">>> CIRCLE FINISHED <<<\n");
        }
    }

    // ====================================================================
    // ========================== 右圆环状态机 ============================
    // ====================================================================
    else if (circle_type == CIRCLE_RIGHT_BEGIN)
    {
        track_type = 1; // 强制巡左线 (外直道)
        if (rpts1s_num < kCircleNearLineMissingPtsMax && !Lpt1_found)
        {
            none_right_line++;
            have_right_line = 0;
        }
        if (rpts1s_num > kCircleRecoveredLinePtsMin && none_right_line > kCircleStateStableCountThreshold)
        {
            have_right_line++;
        }

        if (have_right_line > kCircleStateStableCountThreshold)
        {
            circle_type = CIRCLE_RIGHT_IN;
            circle_in_timeout_watch_enter(circle_type);
            circle_reset_line_state_counters();
            g_circle_right_in_direct_recovered_frames = 0;
            printf(">>> CIRCLE RIGHT IN <<<\n");
        }
    }
    else if (circle_type == CIRCLE_RIGHT_IN)
    {
        if (circle_in_timeout_watch_expired())
        {
            return;
        }
        // 【对称补全】：开启右侧远线搜索，用于引导右入环
        cross_farline_R_circle();

        if (far_rpts1s_num > kCircleFarLineReadyPtsMin)
        {
            track_type = 1; // 严格镜像 LEFT_IN：只要右远线可用，RIGHT_IN 就强制巡左线。

            // 1. 确定目标角点在远线数组中的索引
            const bool right_far_lpt1_valid =
                far_Lpt1_found && far_Lpt1_rpts1s_id >= 0 && far_Lpt1_rpts1s_id < far_rpts1s_num;
            int target_idx = right_far_lpt1_valid
                                 ? far_Lpt1_rpts1s_id
                                 : far_rpts1s_num - kCircleFarLineFallbackTailPts; // 如果远角点丢失，就默认使用最后一个点
            target_idx = clip(target_idx, 0, far_rpts1s_num - 1);

            if (far_rpts1s[target_idx][1] > kCircleRightInPatchFarIpmyMin)
            {
                circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_SECOND;

                // 2. 获取起点和终点 (鸟瞰图坐标系)
                // RIGHT_IN 补左线起点优先由右线起点左移一个完整赛道宽得到，避免随左线爬线起点漂移。
                const circle_right_in_start_selection_t start_selection =
                    circle_right_in_select_patch_start();
                float start_x = start_selection.start_x;
                float start_y = start_selection.start_y;
                // 终点：右侧远端角点
                float end_x = far_rpts1s[target_idx][0];
                float end_y = far_rpts1s[target_idx][1];

                ++g_circle_right_in_debug_counter;
                if ((g_circle_right_in_debug_counter % kCircleRightInDebugPrintIntervalFrames) == 0)
                {
                    printf(
                        "[CIRCLE_RIGHT_IN] src=%d start=(%.1f,%.1f) right=(%.1f,%.1f) width=%.2f "
                        "end=(%.1f,%.1f) cnt ipts0=%d ipts1=%d rpts1s=%d far=%d target=%d lost=%d\n",
                        start_selection.source,
                        start_x,
                        start_y,
                        start_selection.right_start_x,
                        start_selection.right_start_y,
                        start_selection.road_width_ipm_px,
                        end_x,
                        end_y,
                        ipts0_num,
                        ipts1_num,
                        rpts1s_num,
                        far_rpts1s_num,
                        target_idx,
                        g_circle_right_in_start_unreliable_frames);
                }

                rpts0s_num = 0;
                far_rpts1s_num = target_idx + kCircleTailKeepExtraPts;

                // ================= 3. 贝塞尔曲线平滑圆弧生成 =================
                float curve_factor = kCircleRightInCurveFactor;

                float mid_x = (start_x + end_x) / 2.0f;
                float mid_y = (start_y + end_y) / 2.0f;

                float dx = end_x - start_x;
                float dy = end_y - start_y;
                float dist = sqrtf(dx * dx + dy * dy);

                float nx = -dy / dist;
                float ny = dx / dist;

                float ctrl_x = mid_x + nx * (dist * curve_factor);
                float ctrl_y = mid_y + ny * (dist * curve_factor);

                int steps = (int)(dist / kCircleBezierStepDivisor);
                if (steps < kCircleBezierMinSteps)
                    steps = kCircleBezierMinSteps;
                if (steps > kCircleBezierMaxSteps)
                    steps = kCircleBezierMaxSteps;
                circle_debug_set_patch(
                    CIRCLE_DEBUG_PATCH_RIGHT_IN_LEFT,
                    start_selection.source,
                    target_idx,
                    steps,
                    start_x,
                    start_y,
                    end_x,
                    end_y,
                    ctrl_x,
                    ctrl_y,
                    curve_factor,
                    dist);

                for (int i = 0; i <= steps; i++)
                {
                    if (rpts0s_num >= MT9V03X_HH)
                        break;

                    float t = (float)i / steps;
                    float u = 1.0f - t;

                    rpts0s[rpts0s_num][0] = u * u * start_x + 2 * u * t * ctrl_x + t * t * end_x;
                    rpts0s[rpts0s_num][1] = u * u * start_y + 2 * u * t * ctrl_y + t * t * end_y;
                    rpts0s_num++;
                }

                // 将右侧远线无缝拼接到生成的左线后面
                for (int i = target_idx + 1; i > 0; i--)
                {
                    rpts0s[rpts0s_num][0] = far_rpts1s[i][0];
                    rpts0s[rpts0s_num][1] = far_rpts1s[i][1];
                    rpts0s_num++;
                }
            }
        }

        // 严格镜像 LEFT_IN 的状态跳转：目标侧近线必须先丢失，再恢复到同等点数阈值后进入 RUNNING。
        if (ipts0_num < kCircleNearLineLostPtsMax)
            none_left_line++;
        if (ipts0_num > kCircleRightRunningRecoveredPtsMin && none_left_line > kCircleStateStableCountThreshold)
        {
            circle_type = CIRCLE_RIGHT_RUNNING;
            circle_in_timeout_watch_reset();
            none_left_line = 0;
            g_circle_right_in_direct_recovered_frames = 0;
            circle_right_in_reset_start_history();

            // [修复]：清空右远线残留
            far_ipts1_num = 0;
            far_rpts1s_num = 0;

            printf(">>> CIRCLE RIGHT RUNNING <<<\n");
        }
    }
    else if (circle_type == CIRCLE_RIGHT_RUNNING)
    {
        track_type = 1; // 环内巡左线 (外圆内侧线)
        circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_SECOND;
        circle_right_out_update_left_corner_history();

        const bool right_out_corner_seen =
            Lpt0_found &&
            Lpt0_rpts0s_id >= 0 &&
            Lpt0_rpts0s_id < rpts0s_num;

        if (right_out_corner_seen &&
            Lpt0_rpts0s_id < kCircleRightRunningCornerTruncateIndexMax)
        {
            rpts0s_num = Lpt0_rpts0s_id + 1;
        }

        const bool right_out_corner_ready =
            right_out_corner_seen &&
            Lpt0_rpts0s_id < kCircleRightOutCornerIndexMax;

        if (right_out_corner_ready)
        {
            ++g_circle_right_running_out_corner_stable_frames;
        }
        else
        {
            g_circle_right_running_out_corner_stable_frames = 0;
        }

        const bool right_out_corner_stable =
            g_circle_right_running_out_corner_stable_frames >= kCircleRightRunningOutCornerStableFrames;

        if (right_out_corner_stable)
        {
            rpts0s_num = Lpt0_rpts0s_id + 1;
            circle_type = CIRCLE_RIGHT_OUT;
            none_left_line = 0;
            g_circle_right_running_out_corner_stable_frames = 0;
            printf(">>> CIRCLE RIGHT OUT <<<\n");
        }
        else
        {
            circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_SECOND;
        }
    }
    else if (circle_type == CIRCLE_RIGHT_OUT)
    {
        circle_tc264_white_peak_preference = CIRCLE_WHITE_PEAK_SECOND;
        circle_right_out_update_left_corner_history();
        const bool right_out_current_left_corner =
            Lpt0_found &&
            Lpt0_rpts0s_id >= 0 &&
            Lpt0_rpts0s_id < rpts0s_num;
        if (right_out_current_left_corner)
        {
            rpts0s_num = Lpt0_rpts0s_id + 1;
        }

        // --- 1. 状态机跳转逻辑 ---
        if (rpts0s_num < kCircleNearLineLostPtsMax)
            none_left_line++;

        const bool right_out_left_line_ready =
            ipts0_num > kCircleRightOutEndRawPtsMin &&
            rpts0s_num > kCircleRightOutEndBirdPtsMin &&
            !Lpt0_found &&
            none_left_line > kCircleOutStateMissingStableCount;
        if (right_out_left_line_ready)
        {
            ++g_circle_right_out_end_stable_frames;
        }
        else
        {
            g_circle_right_out_end_stable_frames = 0;
        }

        if (g_circle_right_out_end_stable_frames >= kCircleRightOutEndStableFrames)
        {
            circle_type = CIRCLE_RIGHT_END;
            far_ipts0_num = 0;
            far_rpts0s_num = 0;
            circle_right_out_reset_patch_history();
            printf(">>> CIRCLE RIGHT END <<<\n");
        }

        if (circle_type == CIRCLE_RIGHT_OUT)
        {
            // --- 2. 核心补线：截断近线 -> 搜远线 -> 寻起终点 -> 圆弧补线 ---
            cross_farline_L_circle(); // 开启左侧远线搜索

            const bool raw_top_edge_ready = circle_right_out_raw_top_edge_ready();
            const bool raw_farline_patch_ready =
                far_ipts0_num >= kCircleRightOutHistoryRawFarPtsMin &&
                (g_circle_right_out_last_corner_start_valid ||
                 rpts1s_num >= kCircleRightOutRightBirdPtsMin);
            if (far_rpts0s_num > kCircleFarLineReadyPtsMin || raw_top_edge_ready || raw_farline_patch_ready)
            {
                const circle_right_out_start_selection_t start_selection =
                    circle_right_out_select_patch_start();
                float start_x = start_selection.start_x;
                float start_y = start_selection.start_y;
                int start_source = start_selection.source;

                int target_idx = 0;
                float end_x = 0.0f;
                float end_y = 0.0f;
                bool end_used_history = false;
                bool patch_to_farline_first = false;
                bool mid_end_uses_raw_farline = false;
                const bool use_raw_farline_end =
                    !start_selection.use_farline_first_point &&
                    (raw_top_edge_ready ||
                     start_selection.use_raw_farline_end ||
                     (far_rpts0s_num <= kCircleFarLineReadyPtsMin && raw_farline_patch_ready)) &&
                    far_ipts0_num > 0;
                if (start_selection.use_farline_first_point)
                {
                    patch_to_farline_first = circle_right_out_select_farline_mid_end(
                        raw_top_edge_ready,
                        &end_x,
                        &end_y,
                        &target_idx,
                        &mid_end_uses_raw_farline);
                }
                else if (use_raw_farline_end)
                {
                    // RIGHT_OUT 左远线已由 seed 连续确认后交给左手爬线，补线终点直接接 raw 远线末端。
                    target_idx = far_ipts0_num - 1;
                    target_idx = clip(target_idx, 0, far_ipts0_num - 1);
                    end_x = Cal_rot_x(far_ipts0[target_idx][0], far_ipts0[target_idx][1]);
                    end_y = Cal_rot_y(far_ipts0[target_idx][0], far_ipts0[target_idx][1]);
                }
                else
                {
                    const int raw_target_idx = far_rpts0s_num - 1;
                    const circle_right_out_end_selection_t end_selection =
                        circle_right_out_select_patch_end(raw_target_idx);
                    target_idx = end_selection.target_idx;
                    end_x = end_selection.end_x;
                    end_y = end_selection.end_y;
                    end_used_history = end_selection.used_history;
                }

                const bool patch_geometry_ok =
                    patch_to_farline_first
                        ? circle_right_out_top_edge_last_patch_geometry_ok(start_x, start_y, end_x, end_y)
                    : use_raw_farline_end
                        ? circle_right_out_top_edge_last_patch_geometry_ok(start_x, start_y, end_x, end_y)
                        : (start_selection.use_opposite_line_start
                               ? circle_right_out_right_start_patch_geometry_ok(start_x, start_y, end_x, end_y)
                               : circle_right_out_patch_geometry_ok(start_x, start_y, end_x, end_y));
                if (!patch_geometry_ok)
                {
                    circle_right_out_reset_end_history();
                    circle_right_out_try_reuse_patch_history();
                    track_type = 1;
                }
                else
                {
                    if (start_source == CIRCLE_DEBUG_PATCH_SOURCE_CORNER &&
                        start_selection.prefix_num > 0 &&
                        start_selection.prefix_num <= rpts0s_num)
                    {
                        rpts0s[start_selection.prefix_num - 1][0] = start_x;
                        rpts0s[start_selection.prefix_num - 1][1] = start_y;
                    }
                    rpts0s_num = start_selection.prefix_num;
                    if (rpts0s_num == 0)
                    {
                        rpts0s[rpts0s_num][0] = start_x;
                        rpts0s[rpts0s_num][1] = start_y;
                        ++rpts0s_num;
                    }

                    float curve_factor = kCircleRightOutCurveFactor;
                    float dist = sqrtf((end_x - start_x) * (end_x - start_x) + (end_y - start_y) * (end_y - start_y));
                    if (dist < 1.0f)
                    {
                        dist = 1.0f;
                    }
                    float mid_x = (start_x + end_x) / 2.0f;
                    float mid_y = (start_y + end_y) / 2.0f;
                    float dx = end_x - start_x;
                    float dy = end_y - start_y;
                    float nx = -dy / dist;
                    float ny = dx / dist;

                    float ctrl_x = mid_x + nx * (dist * curve_factor);
                    float ctrl_y = mid_y + ny * (dist * curve_factor);

                    int steps = (int)(dist / kCircleBezierStepDivisor);
                    if (steps < kCircleBezierMinSteps)
                        steps = kCircleBezierMinSteps;
                    if (steps > kCircleBezierMaxSteps)
                        steps = kCircleBezierMaxSteps;
                    circle_debug_set_patch(
                        CIRCLE_DEBUG_PATCH_RIGHT_OUT_LEFT,
                        start_source,
                        target_idx,
                        steps,
                        start_x,
                        start_y,
                        end_x,
                        end_y,
                        ctrl_x,
                        ctrl_y,
                        curve_factor,
                        dist);

                    for (int i = 1; i <= steps; i++)
                    {
                        if (rpts0s_num >= MT9V03X_HH)
                            break;
                        float t = (float)i / steps;
                        float u = 1.0f - t;
                        rpts0s[rpts0s_num][0] = u * u * start_x + 2 * u * t * ctrl_x + t * t * end_x;
                        rpts0s[rpts0s_num][1] = u * u * start_y + 2 * u * t * ctrl_y + t * t * end_y;
                        rpts0s_num++;
                    }

                    // 步骤E：将远端剩余的线无缝拼接
                    if (patch_to_farline_first)
                    {
                        if (mid_end_uses_raw_farline)
                        {
                            circle_right_out_project_raw_top_edge_to_rpts(target_idx + 1);
                        }
                        else
                        {
                            for (int i = target_idx + 1; i < far_rpts0s_num; i++)
                            {
                                if (rpts0s_num >= MT9V03X_HH)
                                    break;
                                rpts0s[rpts0s_num][0] = far_rpts0s[i][0];
                                rpts0s[rpts0s_num][1] = far_rpts0s[i][1];
                                rpts0s_num++;
                            }
                        }
                    }
                    else if (use_raw_farline_end && !end_used_history)
                    {
                        circle_right_out_project_raw_top_edge_to_rpts(target_idx + 1);
                    }
                    else if (!end_used_history)
                    {
                        for (int i = target_idx + 1; i < far_rpts0s_num; i++)
                        {
                            if (rpts0s_num >= MT9V03X_HH)
                                break;
                            rpts0s[rpts0s_num][0] = far_rpts0s[i][0];
                            rpts0s[rpts0s_num][1] = far_rpts0s[i][1];
                            rpts0s_num++;
                        }
                    }

                    // 【修复重点】：左线圆弧修补完美，坚决锁死巡左线出环！不再受右线干扰。
                    track_type = 1;

                    debug_patch_start_x = start_x;
                    debug_patch_start_y = start_y;
                    debug_patch_end_x = end_x;
                    debug_patch_end_y = end_y;
                    circle_right_out_store_patch_history();
                }
            }
            else
            {
                // 如果极个别情况下没搜到远线，依然要强制跟左线，防止切到右线导致外推畸变
                circle_right_out_try_reuse_patch_history();
                track_type = 1;
            }
        }
    }
    else if (circle_type == CIRCLE_RIGHT_END)
    {
        track_type = 1; // 强制左线
        ++g_circle_right_end_count;
        const bool min_end_time_ok = g_circle_right_end_count > kCircleEndStateFrames;
        const bool normal_line_ready =
            ipts0_num > kCircleRightEndExitLeftRawPtsMin &&
            ipts1_num > kCircleRightEndExitRightRawPtsMin &&
            rpts0s_num > kCircleRightEndExitLeftBirdPtsMin &&
            rpts1s_num > kCircleRightEndExitRightBirdPtsMin;
        const bool exit_timeout = g_circle_right_end_count > kCircleRightEndExitTimeoutFrames;
        if (min_end_time_ok && (normal_line_ready || exit_timeout))
        {
            circle_type = CIRCLE_NONE;
            track_type = 1;
            g_circle_right_end_post_hold_frames = kCircleRightEndPostHoldFrames;
            g_circle_right_end_count = 0;
            circle_reset_runtime_state();
            circle_right_out_reset_left_corner_history();
            printf(">>> CIRCLE FINISHED <<<\n");
        }
    }
}
