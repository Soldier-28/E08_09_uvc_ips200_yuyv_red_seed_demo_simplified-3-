#include "my_headfile.hpp"
#include "circle.hpp" 
#include <math.h>

#define printf(...) POLL_PRINTF(__VA_ARGS__)

// ====================== 0. 外部引用与宏定义 ======================
char cross_state_info[64] = "CROSS_NONE";
extern image_t img_raw; 

/**
 * 功能：声明图像模块中的对比度计算函数，供十字远线辅助判断复用。
 * 参数：
 * - img：输入图像。
 * - x：列坐标。
 * - y：行坐标。
 * - direction：方向参数，具体语义由被调函数定义。
 * 返回：局部对比度值。
 * 说明：这里只做外部接口声明，不在本文件实现。
 */
extern int calc_contrast(image_t *img, int x, int y, int direction);

int CBH_THRESHOLD_FAR = 5000; // 默认值，保留定义防止其他文件报错
#define PI 3.1415926535f

// ====================== 1. 全局变量定义 ======================
enum cross_type_e cross_type = CROSS_NONE;
int cross_enc_count = 0;
bool blind_patch_active = false;// 盲补线激活标志位
// 远线相关变量
int far_Lpt0_found = 0, far_Lpt1_found = 0;
int far_Lpt0_rpts0s_id = 0, far_Lpt1_rpts1s_id = 0;

// 远线过程数组
int far_ipts0[MT9V03X_HH][2], far_ipts1[MT9V03X_HH][2];
int far_ipts0_num = 0, far_ipts1_num = 0;

float far_rpts0[MT9V03X_HH][2], far_rpts1[MT9V03X_HH][2];
int far_rpts0_num = 0, far_rpts1_num = 0;

float far_rpts0b[MT9V03X_HH][2], far_rpts1b[MT9V03X_HH][2];
int far_rpts0b_num = 0, far_rpts1b_num = 0;

float far_rpts0s[MT9V03X_HH][2], far_rpts1s[MT9V03X_HH][2];
int far_rpts0s_num = 0, far_rpts1s_num = 0;

float far_rpts0a[MT9V03X_HH], far_rpts1a[MT9V03X_HH];
float far_rpts0an[MT9V03X_HH], far_rpts1an[MT9V03X_HH];

// 逻辑控制标志
uint8 if_lost_left_line = 0, if_lost_right_line = 0;

// 调试变量定义
float debug_patch_start_x = 0, debug_patch_start_y = 0;
float debug_patch_end_x = 0, debug_patch_end_y = 0;
float debug_patch_dist = 0;
int debug_far_Lpt_id = 0;
int cross_debug_right_farline_source = 0;
int cross_debug_right_farline_corner_ok = 0;
int cross_debug_right_farline_seed_found = 0;
int cross_debug_right_farline_hit_x = -1;
int cross_debug_right_farline_hit_y = -1;
int cross_debug_right_farline_flat_cnt = 0;
int cross_debug_right_farline_history_count = 0;
float cross_debug_right_farline_nx = 0.0f;
float cross_debug_right_farline_ny = 0.0f;

// -------------------------------------------------------------
// 【新增】：用于十字/圆环远线射线的局部阈值检测辅助函数
// -------------------------------------------------------------
#ifndef AT_CLIP
#define CLIP(x, low, up) ((x) > (up) ? (up) : ((x) < (low) ? (low) : (x)))
#define AT_CLIP(img, x, y) ((img)->data[CLIP(y, 0, (img)->height-1)*(img)->step + CLIP(x, 0, (img)->width-1)])
#endif

namespace
{
/**
 * 实现说明：
 * 1. 把角度制转换为弧度制。
 * 2. 主要用于把经验阈值常量统一转成内部几何计算单位。
 * 注意：该函数为 `constexpr`，适合在编译期常量表达式中使用。
 * 副作用：无。
 */
constexpr float cross_deg_to_rad(float deg)
{
    // 本文件里角度阈值多以“度”为经验参数保存，而 `local_angle_points` / `nms_angle`
    // 这条链路产出的角度是弧度，因此这里统一做一次单位转换，避免后面每个判断分支都重复写换算。
    return deg * PI / 180.0f;
}

// Cross helper bounds shared by far-line start-point clipping.
constexpr int kCrossRawEdgeMarginMin = 5;   // 原图横向/纵向可用区域的最小安全边界，防止起扫点贴到图像边缘导致访问越界或阈值窗口不完整。
constexpr int kCrossRawEdgeMarginMax = 6;   // 原图右侧保留的最大安全边界，和上面的最小边界配合使用，避免右侧起点或射线触边。

// Cross line-fuse interpolation density.
constexpr int kCrossFusePatchMinSteps = 5;  // 十字/补线时直线插值的最少采样步数，调大可让短距离补线更平滑，调小会更稀疏。
constexpr int kCrossFusePatchMaxSteps = 30; // 十字/补线时直线插值的最多采样步数，调大可让长距离补线更密，调小可减少补线点数与计算量。

// Cross far-corner debug thresholds. These only affect diagnostic printing.
constexpr int kCrossDebugCornerAngleSampleDistPts = 20;    // 调试角点时计算局部转角所取的前后采样点距离，只影响 debug 观测，不影响正式逻辑。
constexpr int kCrossDebugCornerInspectLimit = 70;          // 调试打印时最多检查前多少个重采样点，避免日志过长刷屏。
constexpr float kCrossDebugCornerConfMinDeg = 20.0f;       // 调试模式下认为“可能是远角点”的最小角度显著性阈值，过小会打印过多候选点。
constexpr float kCrossDebugCornerConfMaxDeg = 140.0f;      // 调试模式下认为“可能是远角点”的最大角度显著性阈值，过大可能把异常尖角也打印出来。
constexpr int kCrossDebugCornerCandidateIndexMax = 40;     // 调试模式下仅把较靠近起点的前若干个点当作有效角点候选，防止太远处噪点干扰观察。
constexpr float kCrossDebugCornerPrintRawDegAbs = 10.0f;   // 调试打印原始角度的最小绝对值门限，低于此值的微小弯折默认不打印。

// Cross far-line chain corner extraction thresholds.
constexpr int kCrossFarChainAngleSampleDistPts = 5;    // 远线角点正式检测时的局部角度采样距离，越大越平滑，越小越敏感。
constexpr int kCrossFarChainInspectLimit = 70;         // 远线角点正式检测时最多检查的重采样点数量，限制搜索范围到近中距离区域。
constexpr float kCrossFarChainConfMinDeg = 40.0f;      // 远线角点正式判定的最小角度显著性阈值，调大后更保守，调小后更容易误检。
constexpr float kCrossFarChainConfMaxDeg = 140.0f;     // 远线角点正式判定的最大角度显著性阈值，用于滤掉过尖锐、通常不符合赛道几何的异常拐点。
constexpr int kCrossFarChainMinAcceptedIndex = 2;      // 远线角点正式判定时允许的最小点序号，避免把刚起始的边线抖动误当角点。

// Cross far-line start-point and direction estimation thresholds.
constexpr int kCrossLostCornerHistoryThreshold = 5;        // 连续丢失近端角点多少帧后，允许启用“历史丢角点兜底起扫”逻辑，调大可减少误触发，调小可更快兜底。
constexpr int kCrossNearLinePointMinForFlatSearch = 10;    // 近线点数至少达到多少，才认为有足够信息去估算平坦段和法向方向。
constexpr int kCrossFlatSegmentStep = 3;                   // 在近线尾部回看平坦段时的采样步长，越大越粗略，越小越细致。
constexpr int kCrossFlatYDiffMax = 3;                     // 判定“平坦段”时相邻采样点允许的最大 y 差值，调大更宽松，调小更严格。
constexpr int kCrossFlatSegmentMinStableCount = 2;        // 至少累积多少组平坦采样，才认可这段区域足够稳定可用作起扫参考。
constexpr int kCrossFlatStartYBias = 16;                  // 从检测到的平坦段平均 y 再向上提多少行作为起扫 y，避免起点落在线本体或噪声团里。
constexpr int kCrossFallbackStartYBias = 20;              // 没有稳定平坦段时，从近线尾点再向上提多少行作为保底起扫 y。
constexpr int kCrossLeftFallbackStartX = 80;              // 左远线普通兜底起扫点的默认 raw x，主要用于左侧远线完全失参时的起扫横向位置。
constexpr int kCrossRightFallbackStartX = 240;            // 右远线普通兜底起扫点的默认 raw x，和左侧常量对称。
constexpr int kCrossLeftFallbackRawX = 280;               // 右远线默认兜底模式下的 raw x 锚点，用于完全没有右角点时的固定起扫位置。
constexpr int kCrossCircleLeftFallbackRawX = 50;          // 左圆环入环阶段，左侧远线极端兜底时的 raw x 起点。
constexpr int kCrossCircleRightOutFallbackRawX = 173;     // 左环出环无角点/无历史时的固定 raw x；贴近有右角点包的起扫列，避免远线从过右侧截断。
constexpr int kCrossCircleLeftOutFallbackRawX = MT9V03X_W - kCrossCircleRightOutFallbackRawX; // 右出环左远线兜底点，关于图像中轴严格镜像左出环右远线。
constexpr int kCrossCircleOutNoLineFixedRawX = 160;       // 出环状态没有对侧 raw 近线时，找远线 seed 起点固定在图像中线。
constexpr int kCrossCircleOutNoLineFixedLegacyRawY = 220; // 固定 seed 的旧 240 行 raw y 语义，会映射到当前 crop 后有效底边。
constexpr int kCrossCircleRightInFallbackRawX = 270;      // 严格镜像 LEFT_IN 左远线兜底 raw x=50，关于图像中轴 x=160 对称。
constexpr int kCrossCircleLeftInNearTailPtsMin = 10;      // 左圆环入环时，近线尾点数量至少达到多少，才直接用尾点附近作为远线起扫起点。
constexpr int kCrossCircleLeftInTailSeedHistoryFrames = 5; // 左入环近线不足时，最多复用最近几帧有效近线尾点 seed 的帧数；不做额外位置限幅。
constexpr int kCrossCircleRightOutNearLinePtsMin = 20;    // 左环出环找右远线时，右近线点数至少达到多少，才相信近线角点位置足够稳定。
constexpr int kCrossCircleRightOutNearStartTargetYOffsetFromBottom = 50; // 无近角点时，从右近线中寻找接近“有效底边上方 50px”的点作为起扫锚点。
constexpr int kCrossCircleRightOutNearStartUpperYOffsetFromBottom = 80;  // 左出环右远线起扫点允许的最高位置，避免固定点跑到赛道外过远处。
constexpr int kCrossCircleRightOutNearStartLowerYOffsetFromBottom = 40;  // 左出环右远线起扫点允许的最低位置，避免压在近线底部黑块上。
constexpr int kCrossCircleRightOutNearStartRawXBias = 0;    // 左环出环浅阈值点不再从右近线直接起爬；这里仅保留近线锚点原始位置。
constexpr int kCrossCircleRightOutNearStartRawYBias = 0;    // 近线锚点用于向上找上边界，不再人为上提后追右近线本体。
constexpr int kCrossCircleRightOutStartMinX = 190;          // 左出环右远线起扫点 raw x 下限；本次包有效角点起扫约 195~242。
constexpr int kCrossCircleRightOutStartMaxX = 245;          // 左出环右远线起扫点 raw x 上限，防止靠右尾点把起扫点带到赛道外。
constexpr int kCrossCircleLeftOutStartMinX = MT9V03X_W - kCrossCircleRightOutStartMaxX; // 右出环左远线起扫点 raw x 下限，严格镜像左出环右远线窗口。
constexpr int kCrossCircleLeftOutStartMaxX = MT9V03X_W - kCrossCircleRightOutStartMinX; // 右出环左远线起扫点 raw x 上限，关于图像中轴 x=160 对称。
constexpr int kCrossCircleRightOutTopEdgeSearchUpMax = 70;  // 出环远线 seed 从角点/历史起点向上搜索的最大距离。
constexpr int kCrossCircleRightOutCornerSearchYBias = 5;     // 左出环从右角点 raw y 上提多少行作为向上找黑白跳变的起点。
constexpr int kCrossCircleRightInNearLinePtsMin = 10;     // 严格镜像验证版：与 LEFT_IN 近线尾点阈值保持一致。
constexpr int kCrossLeftInwardXBias = 20;                 // 左线估算起扫点后，再向赛道内侧偏移多少像素，帮助射线更容易打到目标远线区域。
constexpr int kCrossRightNearCornerXBias = 20;            // 右线从近角点出发时的横向偏移量，用于把起点推向更利于搜远线的位置。
constexpr int kCrossCircleRightInwardXBias = 10;          // 严格镜像验证版：与 LEFT_IN 的尾点 x/y 偏移幅度保持一致。
constexpr int kCrossCircleNearTailStartBias = 10;         // 圆环场景直接使用近线尾点起扫时，x/y 同步偏移的基准量，控制起扫点离尾点的距离。
constexpr int kCrossNearCornerStartYBias = 10;            // 从近端角点反投影回 raw 图后，起扫 y 统一上提的像素量。
constexpr int kCrossRightNearCornerStartYBias = 5;        // 右侧近角点起扫时单独使用的较小 y 上提量，避免起点过高导致错过右远线。
constexpr int kCrossFallbackStartMarginFromBottom = 10;   // 兜底起扫点距离当前有效底边至少保留多少行，防止 crop 后起点贴到底部。
constexpr int kCrossNearCornerStartMarginFromBottom = 6;  // 近角点起扫模式下距离当前有效底边至少保留多少行，保证阈值窗口仍完整。
constexpr int kCrossDirectionIdxNearOffset = 2;           // 估算法向方向时，参考点相对最近点的近端索引偏移。
constexpr int kCrossDirectionIdxFarOffset = 15;           // 估算法向方向时，参考点相对最近点的远端索引偏移，拉大后方向更稳定但更迟钝。
constexpr int kCrossDirectionMinIndexGap = 3;             // 两个方向估计参考点之间至少需要相隔多少个采样点，避免向量过短不稳定。
constexpr float kCrossDirectionMinVectorLength = 0.1f;    // 方向估计向量允许的最小长度，低于此值认为方向不可靠，退回默认向上搜索。

// Cross far-line threshold sampling and raycast thresholds.
constexpr int kCrossLocalThresholdBlockSize = 13;         // 局部自适应阈值检测使用的方窗边长，调大更平滑，调小更敏感。
constexpr int kCrossLocalThresholdClip = 8;               // 十字/普通远线搜索时，从局部均值中再减去的 clip 值，调大更容易判成黑线，调小更保守。
constexpr int kCrossRightCircleLocalThresholdClip = 7;    // 左环出环找右远线时专用的 clip 值，单独保留是为了后面可只调这一支而不影响其他分支。
constexpr int kCrossRaycastSearchLimitY = kCrossLocalThresholdBlockSize / 2; // 射线搜索允许到达的最小 y，上限由阈值窗口大小决定，防止窗口越界。
constexpr int kCrossRaycastMaxSteps = 120;                // 普通十字远线射线最多向前试探多少步，调大能搜更远，调小可减少误打和耗时。
constexpr int kCrossCircleVerticalSearchMaxSteps = 80;    // 圆环分支中纯竖直向上找远线时的最大搜索深度，单独保留方便环元素单独微调。
constexpr int kCrossCircleRightOutRayConfirmCount = 3;    // 左环出环右远线右上斜向射线的连续命中确认点数，介于普通右射线和竖直严判之间。
constexpr int kCrossLeftRayConfirmCount = 4;              // 左侧射线命中黑线前要求连续满足阈值的点数，调大更稳，调小更容易命中。
constexpr int kCrossRightRayConfirmCount = 2;             // 右侧射线命中黑线前要求连续满足阈值的点数，当前比左侧更宽松。
constexpr int kCrossFarPointsCapInCrossState = 100;       // 进入十字状态后，远线爬线最多保留多少个点，限制过长远线把状态机拖乱。
constexpr int kCrossDebugMinFarlinePoints = 5;            // 调试中认为“远线爬线至少成功”的最小点数，低于此值会视为命中后仍然暴毙。
constexpr int kCrossRightFarlineSourceNone = 0;
constexpr int kCrossRightFarlineSourceCorner = 1;
constexpr int kCrossRightFarlineSourceHistory = 2;
constexpr int kCrossRightFarlineSourceFixedFallback = 3;
constexpr int kCrossRightFarlineSourceNearLine = 4;

bool g_cross_circle_right_out_start_history_valid = false;
int g_cross_circle_right_out_start_history_x = 0;
int g_cross_circle_right_out_start_history_y = 0;
int g_cross_circle_right_out_start_unreliable_frames = 0;
bool g_cross_circle_left_out_start_history_valid = false;
int g_cross_circle_left_out_start_history_x = 0;
int g_cross_circle_left_out_start_history_y = 0;
int g_cross_circle_left_out_start_unreliable_frames = 0;
bool g_cross_circle_left_in_tail_seed_history_valid = false;
int g_cross_circle_left_in_tail_seed_history_x = 0;
int g_cross_circle_left_in_tail_seed_history_y = 0;
int g_cross_circle_left_in_tail_seed_missing_frames = 0;

// Cross state-machine thresholds for entry, blind patching, and exit.
constexpr int kCrossEntryLegacyYOffsetNearBottom = 40;    // 十字退出判定里使用的旧坐标底部参考偏移量，会通过 crop 映射到当前有效 raw y。
constexpr float kCrossEntryMinCornerIpmy = 105.0f;        // 角点在鸟瞰图中的最小 y 门限，只有角点足够靠近车头才允许参与十字进入判定。
constexpr int kCrossEntryMaxCornerIndex = 15;             // 十字进入判定时，角点在重采样边线中的最大索引，限制只接受“近处角点”。
constexpr float kCrossLeftExpectedRoadWidthMeters = 0.35f; // 左入十字时，近角点到远角点的目标宽度基准，单位米。
constexpr float kCrossRightExpectedRoadWidthMeters = 0.45f; // 右入十字时，近角点到远角点的目标宽度基准，单位米。
constexpr float kCrossRoadWidthToleranceMeters = 0.20f;   // 十字宽度匹配的允许误差范围，调大更容易进入十字，调小更严格。
constexpr float kCrossBlindPatchTriggerIpmy = 220.0f;     // 十字运行中触发盲补线的鸟瞰 y 门限，角点太靠近底部或丢失时会进入盲补。
constexpr int kCrossExitEncoderCount = 8000;              // 十字运行后允许退出前，编码器累计至少要达到的距离门限，防止刚入十字就提前退出。
constexpr int kCrossExitMinNearLinePts = 60;              // 十字退出时近线点数至少达到多少，说明重新回到正常巡线形态。
constexpr int kCrossExitMissingSeedConsecutiveFrames = 5; // 十字运行态下，连续多少帧都没能为当前侧远线射线找到可交给 `findline_*` 的爬线起始点时，允许直接退出半十字。
                                                           // 这里统计的是“真正的爬线种子丢失”，不是近角点丢失；这样能覆盖角点还在但远线已明显不可恢复的场景。
                                                           // 单独抽成常量并放在退出阈值区统一管理，便于后续和编码器门限、近线点数门限一起联调整定。

// Cross blind-patch interpolation thresholds.
constexpr int kCrossBlindPatchActivateMinFarPts = 3;          // 盲补线前，远线至少要有多少个点才值得拿来补，太少说明远线本身不可信。
constexpr int kCrossBlindPatchInterpolationMinSteps = 2;      // 盲补线时近端到远端插值的最少步数，保证即使距离很短也能形成基本连线。
constexpr int kCrossBlindPatchInterpolationMaxSteps = 60;     // 盲补线时近端到远端插值的最多步数，调大补线更密，调小更粗略。

// Legacy raw-row anchors used by circle/cross far-line fallbacks.
constexpr int kCrossLegacyBeginYOffsetNear = 5;   // 旧 240 行体系下“接近底边”的参考偏移量，会通过统一映射转换到 crop 后有效 y。
constexpr int kCrossLegacyBeginYOffsetMid = 10;   // 旧体系下“中等上提”的参考偏移量，用于部分圆环分支的兜底起扫。
constexpr int kCrossLegacyBeginYOffsetFar = 30;   // 旧体系下“明显上提”的参考偏移量，用于远线兜底起扫和出环分支。

/**
 * 实现说明：
 * 1. 把旧坐标体系中的 raw 行号映射到当前有效底边语义。
 * 2. 供十字和圆环远线搜索的各种保底起扫点统一复用。
 * 注意：这是兼容 crop 后图像语义的关键辅助函数。
 * 副作用：无。
 */
inline int cross_map_legacy_row(int legacy_y)
{
    // 十字与圆环里仍有不少基于旧 240 行满幅图像经验值写下的 raw y，
    // 这里把“离历史底边多远”这一语义迁移到当前有效底边，保证 crop 后保底起扫点仍落在原来的相对高度。
    return image_map_legacy_bottom_relative_row(legacy_y);
}

/**
 * 实现说明：
 * 1. 对远线起扫点的 x 坐标做边界裁剪。
 * 2. 预留左右安全边界，避免局部阈值窗口和爬线算法贴边越界。
 * 注意：右侧边界与左侧边界使用不同保留量。
 * 副作用：无。
 */
inline int cross_clip_start_x(int raw_x)
{
    // 远线搜索起点后面会立刻做局部窗口阈值和爬线，
    // 所以 x 不能贴边；这里统一留出安全边距，避免所有调用点各自判断边界。
    return clip(raw_x, kCrossRawEdgeMarginMin, MT9V03X_W - kCrossRawEdgeMarginMax);
}

/**
 * 实现说明：
 * 1. 计算给定底边留白下，起扫 y 允许达到的最大值。
 * 2. 这样可避免起扫点压在当前有效底边附近，导致局部阈值窗口不完整。
 * 注意：最小值也会被限制在安全边界以上。
 * 副作用：无。
 */
inline int cross_effective_bottom_limit(int margin_from_bottom)
{
    // 当前帧底部可能已经被 crop 掉，这里先基于“有效底边”减去额外留白，
    // 算出起扫 y 可以达到的最下界，防止射线从黑边或无效区起步。
    const int limit = image_get_effective_bottom_row() - margin_from_bottom;
    // 即使 crop 很多，也至少要保留最基本的安全边界，避免 clip 上界反而掉到非法范围。
    return (limit > kCrossRawEdgeMarginMin) ? limit : kCrossRawEdgeMarginMin;
}

/**
 * 实现说明：
 * 1. 对起扫 y 坐标做上下界裁剪。
 * 2. 上界由当前有效底边和保留边距共同决定。
 * 注意：用于十字和圆环所有 raw 起扫点的统一保护。
 * 副作用：无。
 */
inline int cross_clip_start_y(int raw_y, int margin_from_bottom)
{
    // y 方向既要防止越过顶部，也要防止贴近当前有效底边，
    // 这样无论起点来自角点反投影还是固定兜底点，后面的阈值窗口都能完整展开。
    return clip(raw_y, kCrossRawEdgeMarginMin, cross_effective_bottom_limit(margin_from_bottom));
}

/**
 * 实现说明：
 * 1. 先把鸟瞰图坐标反投影到原图，再叠加指定 raw 偏移。
 * 2. 最终把结果裁剪到合法起扫范围，并通过指针写回。
 * 注意：输出指针允许为空，便于只更新其中一个坐标。
 * 副作用：会写回起扫点坐标。
 */
inline void cross_set_start_from_ipm_point(
    float ipm_x,
    float ipm_y,
    int raw_x_bias,
    int raw_y_bias,
    int margin_from_bottom,
    int *start_x,
    int *start_y)
{
    if (nullptr != start_x) {
        // 先把 IPM 角点反投影回 raw 图，再叠加少量经验偏移，
        // 让起扫点不要正压在角点本身，而是落在更适合往远处打射线的位置。
        *start_x = cross_clip_start_x(image_project_ipm_to_raw_x(ipm_x, ipm_y) + raw_x_bias);
    }
    if (nullptr != start_y) {
        // y 偏移通常用于把起点向上提，避开近端角点附近的粗黑块和局部抖动；
        // 最后仍要按当前有效底边重新裁剪，避免 crop 场景下起点落到无效区域。
        *start_y = cross_clip_start_y(image_project_ipm_to_raw_y(ipm_x, ipm_y) + raw_y_bias, margin_from_bottom);
    }
}

/**
 * 实现说明：
 * 1. 直接使用原图坐标作为起扫候选。
 * 2. 同样会统一走安全边界裁剪，保证后续射线搜索不越界。
 * 注意：适合完全丢失几何锚点时的兜底起扫。
 * 副作用：会写回起扫点坐标。
 */
inline void cross_set_start_from_raw_point(
    int raw_x,
    int raw_y,
    int margin_from_bottom,
    int *start_x,
    int *start_y)
{
    if (nullptr != start_x) {
        // 完全失去几何锚点时只能使用经验 raw 坐标，这里仍统一走边界裁剪，
        // 保证所有兜底分支都满足同一套安全窗口要求。
        *start_x = cross_clip_start_x(raw_x);
    }
    if (nullptr != start_y) {
        // raw y 同样不能直接相信调用方给出的值，
        // 必须按当前有效底边重新收口，否则不同 crop 配置下行为会漂移。
        *start_y = cross_clip_start_y(raw_y, margin_from_bottom);
    }
}

void cross_circle_left_in_reset_tail_seed_history_internal()
{
    g_cross_circle_left_in_tail_seed_history_valid = false;
    g_cross_circle_left_in_tail_seed_history_x = 0;
    g_cross_circle_left_in_tail_seed_history_y = 0;
    g_cross_circle_left_in_tail_seed_missing_frames = 0;
}

void cross_circle_left_in_store_tail_seed_history(int seed_x, int seed_y)
{
    g_cross_circle_left_in_tail_seed_history_valid = true;
    g_cross_circle_left_in_tail_seed_history_x = seed_x;
    g_cross_circle_left_in_tail_seed_history_y = seed_y;
    g_cross_circle_left_in_tail_seed_missing_frames = 0;
}

bool cross_circle_left_in_use_tail_seed_history(int *start_x, int *start_y)
{
    if (!g_cross_circle_left_in_tail_seed_history_valid ||
        g_cross_circle_left_in_tail_seed_missing_frames >= kCrossCircleLeftInTailSeedHistoryFrames) {
        cross_circle_left_in_reset_tail_seed_history_internal();
        return false;
    }

    ++g_cross_circle_left_in_tail_seed_missing_frames;
    cross_set_start_from_raw_point(
        g_cross_circle_left_in_tail_seed_history_x,
        g_cross_circle_left_in_tail_seed_history_y,
        kCrossFallbackStartMarginFromBottom,
        start_x,
        start_y);
    return true;
}

void cross_circle_out_select_no_line_fixed_start(int *start_x, int *start_y)
{
    cross_set_start_from_raw_point(
        kCrossCircleOutNoLineFixedRawX,
        cross_map_legacy_row(kCrossCircleOutNoLineFixedLegacyRawY),
        kCrossFallbackStartMarginFromBottom,
        start_x,
        start_y);
}

inline int cross_circle_right_out_start_min_y()
{
    const int y = image_get_effective_bottom_row() - kCrossCircleRightOutNearStartUpperYOffsetFromBottom;
    return (y > kCrossRawEdgeMarginMin) ? y : kCrossRawEdgeMarginMin;
}

inline int cross_circle_right_out_start_max_y()
{
    const int y = image_get_effective_bottom_row() - kCrossCircleRightOutNearStartLowerYOffsetFromBottom;
    return (y > kCrossRawEdgeMarginMin) ? y : kCrossRawEdgeMarginMin;
}

inline int cross_circle_right_out_start_target_y()
{
    return clip(
        image_get_effective_bottom_row() - kCrossCircleRightOutNearStartTargetYOffsetFromBottom,
        cross_circle_right_out_start_min_y(),
        cross_circle_right_out_start_max_y());
}

inline void cross_circle_right_out_limit_start(int *start_x, int *start_y)
{
    if (nullptr != start_x) {
        *start_x = clip(*start_x, kCrossCircleRightOutStartMinX, kCrossCircleRightOutStartMaxX);
    }
    if (nullptr != start_y) {
        *start_y = clip(
            *start_y,
            cross_circle_right_out_start_min_y(),
            cross_circle_right_out_start_max_y());
    }
}

void cross_circle_right_out_reset_start_history()
{
    g_cross_circle_right_out_start_history_valid = false;
    g_cross_circle_right_out_start_history_x = 0;
    g_cross_circle_right_out_start_history_y = 0;
    g_cross_circle_right_out_start_unreliable_frames = 0;
}

void cross_circle_left_out_reset_start_history()
{
    g_cross_circle_left_out_start_history_valid = false;
    g_cross_circle_left_out_start_history_x = 0;
    g_cross_circle_left_out_start_history_y = 0;
    g_cross_circle_left_out_start_unreliable_frames = 0;
}

void cross_circle_right_out_store_start_history(int start_x, int start_y)
{
    g_cross_circle_right_out_start_history_valid = true;
    g_cross_circle_right_out_start_history_x = start_x;
    g_cross_circle_right_out_start_history_y = start_y;
    g_cross_circle_right_out_start_unreliable_frames = 0;
}

bool cross_circle_right_out_use_start_history(int *start_x, int *start_y)
{
    if (!g_cross_circle_right_out_start_history_valid) {
        return false;
    }
    if (nullptr != start_x) {
        *start_x = g_cross_circle_right_out_start_history_x;
    }
    if (nullptr != start_y) {
        *start_y = g_cross_circle_right_out_start_history_y;
    }
    if (g_cross_circle_right_out_start_unreliable_frames < 1000000) {
        ++g_cross_circle_right_out_start_unreliable_frames;
    }
    return true;
}

inline void cross_circle_left_out_limit_start(int *start_x, int *start_y)
{
    if (nullptr != start_x) {
        *start_x = clip(*start_x, kCrossCircleLeftOutStartMinX, kCrossCircleLeftOutStartMaxX);
    }
    if (nullptr != start_y) {
        *start_y = clip(
            *start_y,
            cross_circle_right_out_start_min_y(),
            cross_circle_right_out_start_max_y());
    }
}

void cross_circle_left_out_store_start_history(int start_x, int start_y)
{
    g_cross_circle_left_out_start_history_valid = true;
    g_cross_circle_left_out_start_history_x = start_x;
    g_cross_circle_left_out_start_history_y = start_y;
    g_cross_circle_left_out_start_unreliable_frames = 0;
}

bool cross_circle_left_out_use_start_history(int *start_x, int *start_y)
{
    if (!g_cross_circle_left_out_start_history_valid) {
        return false;
    }
    if (nullptr != start_x) {
        *start_x = g_cross_circle_left_out_start_history_x;
    }
    if (nullptr != start_y) {
        *start_y = g_cross_circle_left_out_start_history_y;
    }
    if (g_cross_circle_left_out_start_unreliable_frames < 1000000) {
        ++g_cross_circle_left_out_start_unreliable_frames;
    }
    return true;
}

bool cross_circle_right_out_select_nearline_start(int *start_x, int *start_y)
{
    if (ipts1_num <= kCrossCircleRightOutNearLinePtsMin) {
        return false;
    }

    const int target_y = cross_circle_right_out_start_target_y();
    const int min_y = cross_circle_right_out_start_min_y();
    const int max_y = cross_circle_right_out_start_max_y();
    int best_idx = -1;
    int best_score = MT9V03X_H;
    for (int i = 0; i < ipts1_num; ++i) {
        const int y = ipts1[i][1];
        if (y < min_y || y > max_y + kCrossCircleRightOutNearStartRawYBias) {
            continue;
        }
        int score = y - target_y;
        if (score < 0) {
            score = -score;
        }
        if (score < best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    if (best_idx < 0) {
        return false;
    }

    cross_set_start_from_raw_point(
        ipts1[best_idx][0] + kCrossCircleRightOutNearStartRawXBias,
        ipts1[best_idx][1] - kCrossCircleRightOutNearStartRawYBias,
        kCrossFallbackStartMarginFromBottom,
        start_x,
        start_y);
    cross_circle_right_out_limit_start(start_x, start_y);
    return true;
}

bool cross_circle_left_out_select_nearline_start(int *start_x, int *start_y)
{
    if (ipts0_num <= kCrossCircleRightOutNearLinePtsMin) {
        return false;
    }

    const int target_y = cross_circle_right_out_start_target_y();
    const int min_y = cross_circle_right_out_start_min_y();
    const int max_y = cross_circle_right_out_start_max_y();
    int best_idx = -1;
    int best_score = MT9V03X_H;
    for (int i = 0; i < ipts0_num; ++i) {
        const int y = ipts0[i][1];
        if (y < min_y || y > max_y + kCrossCircleRightOutNearStartRawYBias) {
            continue;
        }
        int score = y - target_y;
        if (score < 0) {
            score = -score;
        }
        if (score < best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    if (best_idx < 0) {
        return false;
    }

    cross_set_start_from_raw_point(
        ipts0[best_idx][0] - kCrossCircleRightOutNearStartRawXBias,
        ipts0[best_idx][1] - kCrossCircleRightOutNearStartRawYBias,
        kCrossFallbackStartMarginFromBottom,
        start_x,
        start_y);
    cross_circle_left_out_limit_start(start_x, start_y);
    return true;
}

bool cross_circle_right_out_select_corner_search_start(int *search_x, int *search_y, bool *using_current_corner)
{
    int raw_x = 0;
    int raw_y = 0;
    bool current_corner = false;

    if (Lpt1_found && Lpt1_rpts1s_id >= 0 && Lpt1_rpts1s_id < rpts1s_num) {
        raw_x = image_project_ipm_to_raw_x(rpts1s[Lpt1_rpts1s_id][0], rpts1s[Lpt1_rpts1s_id][1]);
        raw_y = image_project_ipm_to_raw_y(rpts1s[Lpt1_rpts1s_id][0], rpts1s[Lpt1_rpts1s_id][1]);
        current_corner = true;
    } else if (circle_left_out_right_corner_history_valid) {
        raw_x = circle_left_out_right_corner_raw_x;
        raw_y = circle_left_out_right_corner_raw_y;
    } else {
        return false;
    }

    cross_set_start_from_raw_point(
        raw_x,
        raw_y - kCrossCircleRightOutCornerSearchYBias,
        kCrossNearCornerStartMarginFromBottom,
        search_x,
        search_y);
    if (nullptr != using_current_corner) {
        *using_current_corner = current_corner;
    }
    return true;
}

void cross_circle_right_out_select_fixed_fallback_start(int *start_x, int *start_y)
{
    cross_set_start_from_raw_point(
        kCrossCircleRightOutFallbackRawX,
        image_get_default_scan_begin_y() - kCrossLegacyBeginYOffsetFar,
        kCrossFallbackStartMarginFromBottom,
        start_x,
        start_y);
}

bool cross_circle_left_out_select_corner_search_start(int *search_x, int *search_y, bool *using_current_corner)
{
    int raw_x = 0;
    int raw_y = 0;
    bool current_corner = false;

    if (Lpt0_found && Lpt0_rpts0s_id >= 0 && Lpt0_rpts0s_id < rpts0s_num) {
        raw_x = image_project_ipm_to_raw_x(rpts0s[Lpt0_rpts0s_id][0], rpts0s[Lpt0_rpts0s_id][1]);
        raw_y = image_project_ipm_to_raw_y(rpts0s[Lpt0_rpts0s_id][0], rpts0s[Lpt0_rpts0s_id][1]);
        current_corner = true;
    } else if (g_circle_right_out_left_corner_history_valid) {
        raw_x = g_circle_right_out_left_corner_raw_x;
        raw_y = g_circle_right_out_left_corner_raw_y;
    } else {
        return false;
    }

    cross_set_start_from_raw_point(
        raw_x,
        raw_y - kCrossCircleRightOutCornerSearchYBias,
        kCrossNearCornerStartMarginFromBottom,
        search_x,
        search_y);
    if (nullptr != using_current_corner) {
        *using_current_corner = current_corner;
    }
    return true;
}

void cross_circle_left_out_select_fixed_fallback_start(int *start_x, int *start_y)
{
    cross_set_start_from_raw_point(
        kCrossCircleLeftOutFallbackRawX,
        image_get_default_scan_begin_y() - kCrossLegacyBeginYOffsetFar,
        kCrossFallbackStartMarginFromBottom,
        start_x,
        start_y);
}

bool cross_circle_left_out_trace_seed_confirm_from_start(int candidate_x, int candidate_y)
{
    const int active_block_size = block_size;
    const int active_clip_value = clip_value;
    const int half_block = active_block_size / 2;
    const int min_valid_x = half_block + 2;
    const int max_valid_x = img_raw.width - half_block - 2;
    const int min_valid_y = half_block + 2;
    const int max_valid_y = img_raw.height - half_block - 2;

    start0_x = clip(candidate_x, min_valid_x, max_valid_x);
    start0_y = clip(candidate_y, min_valid_y, max_valid_y);

    if (cross_type != CROSS_NONE) {
        far_ipts0_num = 0;
        return false;
    }

    for (int scan_y_edge = start0_y - 2;
     scan_y_edge > start0_y - kCrossCircleRightOutTopEdgeSearchUpMax &&
     scan_y_edge > min_valid_y;
     --scan_y_edge)
     {
        int local_thres_left_num = 0;

        for (int i = 1; i <= 5; i++) {
            const int check_y = scan_y_edge - i;
            if (check_y < min_valid_y) {
                break;
            }

            int local_thres = 0;
            for (int dy = -half_block; dy <= half_block; dy++) {
                for (int dx = -half_block; dx <= half_block; dx++) {
                    local_thres += AT_CLIP(&img_raw, start0_x + dx, check_y + dy);
                }
            }
            local_thres /= (active_block_size * active_block_size);
            local_thres -= active_clip_value;

            if (AT_CLIP(&img_raw, start0_x, check_y) < local_thres) {
                local_thres_left_num++;
            } else {
                break;
            }
        }

        if (local_thres_left_num >= 5) {
            int temp_num = sizeof(far_ipts0) / sizeof(far_ipts0[0]);
            findline_lefthand_adaptive(
                &img_raw,
                active_block_size,
                active_clip_value,
                start0_x,
                scan_y_edge,
                far_ipts0,
                &temp_num);

            if (temp_num >= 5) {
                far_ipts0_num = temp_num;
                return true;
            }
        }
    }

    far_ipts0_num = 0;
    return false;
}

bool cross_circle_right_out_trace_seed_confirm_from_start(int candidate_x, int candidate_y, int source)
{
    const int active_block_size = block_size;
    const int active_clip_value = clip_value;
    const int half_block = active_block_size / 2;
    const int min_valid_x = half_block + 2;
    const int max_valid_x = img_raw.width - half_block - 2;
    const int min_valid_y = half_block + 2;
    const int max_valid_y = img_raw.height - half_block - 2;

    start1_x = clip(candidate_x, min_valid_x, max_valid_x);
    start1_y = clip(candidate_y, min_valid_y, max_valid_y);
    cross_debug_right_farline_source = source;

    if (cross_type != CROSS_NONE) {
        far_ipts1_num = 0;
        return false;
    }

    for (int scan_y_edge = start1_y - 2;
         scan_y_edge > start1_y - kCrossCircleRightOutTopEdgeSearchUpMax &&
         scan_y_edge > min_valid_y;
         --scan_y_edge) {
        int local_thres_right_num = 0;

        for (int i = 1; i <= 5; i++) {
            const int check_y = scan_y_edge - i;
            if (check_y < min_valid_y) {
                break;
            }

            int local_thres = 0;
            for (int dy = -half_block; dy <= half_block; dy++) {
                for (int dx = -half_block; dx <= half_block; dx++) {
                    local_thres += AT_CLIP(&img_raw, start1_x + dx, check_y + dy);
                }
            }
            local_thres /= (active_block_size * active_block_size);
            local_thres -= active_clip_value;

            if (AT_CLIP(&img_raw, start1_x, check_y) < local_thres) {
                local_thres_right_num++;
            } else {
                break;
            }
        }

        if (local_thres_right_num >= 5) {
            int temp_num = sizeof(far_ipts1) / sizeof(far_ipts1[0]);
            findline_righthand_adaptive(
                &img_raw,
                active_block_size,
                active_clip_value,
                start1_x,
                scan_y_edge,
                far_ipts1,
                &temp_num);

            if (temp_num >= 5) {
                far_ipts1_num = temp_num;
                cross_debug_right_farline_seed_found = 1;
                cross_debug_right_farline_hit_x = start1_x;
                cross_debug_right_farline_hit_y = scan_y_edge;
                cross_debug_right_farline_nx = 0.0f;
                cross_debug_right_farline_ny = -1.0f;
                return true;
            }
        }
    }

    far_ipts1_num = 0;
    return false;
}

/**
 * 实现说明：
 * 1. 复核当前右近角点是否符合“右侧外凸 L 角”的局部几何语义。
 * 2. 用于保护右十字入口、右远线起扫和右侧补线，不再盲信单纯角度峰值。
 * 注意：这里不重新做角度检测，只复核当前 `Lpt1` 附近的方向关系。
 * 副作用：无。
 */
inline bool cross_right_near_corner_geometry_ok()
{
    cross_debug_right_corner_recheck_ok = 0;
    cross_debug_right_corner_recheck_angle_deg = 0.0f;
    cross_debug_right_corner_recheck_dx = 0.0f;
    cross_debug_right_corner_recheck_dy = 0.0f;
    if (!Lpt1_found || rpts1s_num < 3 || Lpt1_rpts1s_id < 0 || Lpt1_rpts1s_id >= rpts1s_num) {
        return false;
    }

    int k_step = (int)roundf(angle_dist / sample_dist);
    if (k_step < 1) {
        k_step = 1;
    }
    const int im1 = clip(Lpt1_rpts1s_id - k_step, 0, rpts1s_num - 1);
    const int ip1 = clip(Lpt1_rpts1s_id + k_step, 0, rpts1s_num - 1);
    if (im1 == ip1) {
        return false;
    }

    const float x_close = rpts1s[im1][0];
    const float x_far = rpts1s[ip1][0];
    const float y_close = rpts1s[im1][1];
    const float y_far = rpts1s[ip1][1];
    const float x_diff = x_far - x_close;
    const float y_diff = y_close - y_far;
    cross_debug_right_corner_recheck_dx = x_diff;
    cross_debug_right_corner_recheck_dy = y_diff;
    if (Lpt1_rpts1s_id == cross_debug_right_corner_best_id) {
        cross_debug_right_corner_recheck_angle_deg = cross_debug_right_corner_best_angle_deg;
    } else if (Lpt1_rpts1s_id == cross_debug_right_corner_first_id) {
        cross_debug_right_corner_recheck_angle_deg = cross_debug_right_corner_first_angle_deg;
    }

    // 右侧真近角点的局部形态应该是：
    // 1. 顺着边线往远处看，y 持续减小；
    // 2. far 点在 x 上要比 close 点更靠右，体现“右侧外凸角”而不是赛道内部内凹折点。
    const bool ok = (y_diff > 0.0f) && (x_diff > 2.0f);
    cross_debug_right_corner_recheck_ok = ok ? 1 : 0;
    return ok;
}
}

void cross_circle_left_in_reset_tail_seed_history()
{
    cross_circle_left_in_reset_tail_seed_history_internal();
}

/**
 * 实现说明：
 * 1. 在目标点周围取局部方窗，计算均值并减去 clip 得到局部阈值。
 * 2. 用于判断当前像素是否足够“黑”，从而作为射线命中的确认条件。
 * 注意：靠近边界且方窗无法完整展开时直接返回 `false`。
 * 副作用：无。
 */
inline bool check_local_threshold_cross(image_t *img, int x, int y, int block_sz, int clip_val) {
    // 局部窗口如果无法完整展开，就说明当前点太靠边；
    // 这里直接判失败，比在边界处做不完整统计更稳，能减少假黑线命中。
    if (x < block_sz/2 || x >= img->width - block_sz/2 || y < block_sz/2 || y >= img->height - block_sz/2) return false;
    int half = block_sz / 2;
    int local_thres = 0;

    // 这个双层循环在以 (x,y) 为中心的方窗里累计灰度总和，
    // 目的是获得该位置附近的亮度基线，而不是直接使用全局阈值。
    for (int dy = -half; dy <= half; dy++) {
        for (int dx = -half; dx <= half; dx++) {
            local_thres += AT_CLIP(img, x + dx, y + dy);
        }
    }
    // 先取均值，再减去经验 clip，让“明显比周围更黑”的像素通过；
    // 这里过滤的就是远线搜索里最常见的局部亮度变化和阴影干扰。
    local_thres /= (block_sz * block_sz);
    local_thres -= clip_val;
    // 最终只比较中心点，因为射线真正关心的是“这一步是否踩到了黑线带”。
    return AT_CLIP(img, x, y) < local_thres;
}

// ====================== 2. 核心：非破坏性融合函数 ======================

/**
 * 实现说明：
 * 1. 先保留近线截断点之前的已有边线。
 * 2. 再在近线终点和远线起点之间插入一段线性补线。
 * 3. 最后把远线剩余点接到后面，形成一条连续输出边线。
 * 注意：实现采用临时数组中转，避免原地拼接时覆盖尚未读取的数据。
 * 副作用：会改写 `target_arr` 与 `target_num`。
 */
void fuse_lines(float target_arr[][2], int *target_num, int near_cut_idx,
                float far_arr[][2], int far_num, int far_start_idx,
                float s_x, float s_y, float e_x, float e_y) 
{
    float temp_line[MT9V03X_HH][2];
    int temp_idx = 0;

    if (near_cut_idx >= 0 && near_cut_idx < *target_num) {
        // 先把近线保留到截断点为止。
        // 这一步相当于承认“近端识别仍然可信”，只把角点之后容易失真的部分交给远线和补线接管。
        for (int i = 0; i <= near_cut_idx; i++) {
            if (temp_idx >= MT9V03X_HH) break;
            temp_line[temp_idx][0] = target_arr[i][0];
            temp_line[temp_idx][1] = target_arr[i][1];
            temp_idx++;
        }
    }

    // 补线步数直接按端点距离估计，再夹到固定区间，
    // 这样近距离不会因为步数太少出现断层，远距离也不会因为插值过密把数组填满。
    float dist = sqrtf((e_x - s_x)*(e_x - s_x) + (e_y - s_y)*(e_y - s_y));
    int patch_steps = (int)(dist); 
    if (patch_steps < kCrossFusePatchMinSteps) patch_steps = kCrossFusePatchMinSteps;
    if (patch_steps > kCrossFusePatchMaxSteps) patch_steps = kCrossFusePatchMaxSteps;

    // 这里把补线拆成固定步长的线性插值，作用是把近线末端和远线首端“桥接”起来，
    // 让后续中线生成看到的是一条连续边界而不是两个离散片段。
    float dx = (e_x - s_x) / (float)patch_steps;
    float dy = (e_y - s_y) / (float)patch_steps;

    for (int i = 1; i <= patch_steps; i++) { 
        if (temp_idx >= MT9V03X_HH) break;
        temp_line[temp_idx][0] = s_x + dx * i;
        temp_line[temp_idx][1] = s_y + dy * i;
        temp_idx++;
    }

    if (far_arr != NULL && far_num > 0) {
        // 远线并不是从 0 开始无脑拼上去，而是允许调用方指定 far_start_idx，
        // 这样当 far_Lpt 已经锁定时，可以从远角点处接管，避免把远线近端的噪声再次带回主边线。
        for (int i = far_start_idx; i < far_num; i++) {
            if (temp_idx >= MT9V03X_HH) break;
            temp_line[temp_idx][0] = far_arr[i][0];
            temp_line[temp_idx][1] = far_arr[i][1];
            temp_idx++;
        }
    }

    // 最后统一回写目标数组和点数，保证调用者要么拿到旧数据，要么拿到完整新链，
    // 避免原地边读边写时出现半更新状态。
    *target_num = temp_idx;
    for(int i=0; i<temp_idx; i++) {
        target_arr[i][0] = temp_line[i][0];
        target_arr[i][1] = temp_line[i][1];
    }
}

// 保留此函数以兼容头文件声明，实际逻辑已由 check_local_threshold_cross 替代
/**
 * 实现说明：
 * 1. 使用上下两个采样点的灰度差估算简单对比度。
 * 2. 该函数主要为兼容旧接口和调试工具保留，正式远线判定已改用局部阈值法。
 * 注意：若采样位置过于靠边则直接返回 0。
 * 副作用：无。
 */
int calc_contrast_cross(image_t *img, int x, int y) {
    // 这个兼容接口只拿上下两个采样点做一个极简对比度估计；
    // 边界处直接返回 0，是为了避免 y-1 或周边访问落到不可靠区域。
    if (x < 2 || x > img->width - 3) return 0;
    int sum_forward = 0, sum_behind = 0;

    // 这里的“forward / behind”本质是在比较同一列相邻两行的灰度跳变，
    // 可粗略反映是否穿过了黑白边界，但稳定性不如局部阈值法。
    sum_forward = AT_CLIP(img, x , y - 1);
    sum_behind = AT_CLIP(img, x, y);
    int sum = sum_forward + sum_behind;
    int diff = 0;
    diff = abs(sum_behind - sum_forward);
    // 乘以 10000 只是把结果放大到更直观的整数范围，便于旧调试链路继续观察。
    return (diff * 10000) / sum;
}

// ==================================================================
// [测试工具] 远端角点检测数据透视仪
// ==================================================================
/**
 * 实现说明：
 * 1. 把远线角点检测链路中的原始角度、NMS 角度和显著性逐点打印出来。
 * 2. 便于开发阶段观察为什么某个远角点被接受、压制或错过。
 * 注意：该函数只用于调试输出，不参与十字正式逻辑。
 * 副作用：会向标准输出打印较长诊断日志。
 */
void debug_far_corner(int side) {
    // 先按 side 绑定一整套远线缓存，方便用同一套调试逻辑观察左右两条 far 链。
    int rpts_s_num    = (side == 0) ? far_rpts0s_num : far_rpts1s_num;
    float (*rpts_s)[2]= (side == 0) ? far_rpts0s : far_rpts1s;
    float *angle_raw  = (side == 0) ? far_rpts0a : far_rpts1a;
    float *angle_nms  = (side == 0) ? far_rpts0an : far_rpts1an;
    int far_found     = (side == 0) ? far_Lpt0_found : far_Lpt1_found;
    int far_id        = (side == 0) ? far_Lpt0_rpts0s_id : far_Lpt1_rpts1s_id;
    
    const int dist_pts = kCrossDebugCornerAngleSampleDistPts;

    printf("\n>>> FAR CORNER DEBUG [%s SIDE] <<<\n", side == 0 ? "LEFT" : "RIGHT");
    printf("Total Points: %d | Found Status: %d | Found ID: %d\n", rpts_s_num, far_found, far_id);
    printf("------------------------------------------------------------------------\n");
    printf("Idx |  X(IPM)  |  Y(IPM)  | RawAng(°) | NMSAng(°) | Conf(°) |  Result\n");
    printf("------------------------------------------------------------------------\n");

    const int limit = rpts_s_num > kCrossDebugCornerInspectLimit ? kCrossDebugCornerInspectLimit : rpts_s_num;
    for (int i = 0; i < limit; i++) {
        // 最前面的 1~2 个点常常还处在起扫和重采样过渡区，
        // 调试时跳过它们，可以更聚焦于真正可能形成远角点的区域。
        if (i <= 1) continue;

        float raw_deg = angle_raw[i] * 180.0f / PI;
        float nms_deg = angle_nms[i] * 180.0f / PI;

        // conf_val 的语义是“当前点比前后邻域多拐了多少”，
        // 只有局部显著性足够强，才值得继续怀疑它是远角点而不是普通弯折。
        int im1 = clip(i - dist_pts, 0, rpts_s_num - 1);
        int ip1 = clip(i + dist_pts, 0, rpts_s_num - 1);
        float conf_val = fabs(angle_raw[i]) - (fabs(angle_raw[im1]) + fabs(angle_raw[ip1])) / 2.0f;
        float conf_deg = conf_val * 180.0f / PI; 

        char status[16] = "   ---";
        if (angle_nms[i] != 0) {
            // 先把正式链路已经锁定的 far_id 特殊标出，便于和其他候选点对照。
            if (i == far_id && far_found) {
                sprintf(status, "-> [L-CORNER]");
            } else if (conf_val > cross_deg_to_rad(kCrossDebugCornerConfMinDeg) &&
                       conf_val < cross_deg_to_rad(kCrossDebugCornerConfMaxDeg) &&
                       i < kCrossDebugCornerCandidateIndexMax) {
                sprintf(status, "   [Valid?]"); 
            } else {
                sprintf(status, "   [Suppressed]"); 
            }
        }

        // 只打印“有讨论价值”的点，避免海量近似 0 度的小抖动把日志淹没。
        if (fabs(raw_deg) > kCrossDebugCornerPrintRawDegAbs || angle_nms[i] != 0 || i == far_id) {
            printf("%3d | %8.1f | %8.1f | %9.1f | %9.1f | %7.1f | %s\n", 
                   i, rpts_s[i][0], rpts_s[i][1], raw_deg, nms_deg, conf_deg, status);
        }
    }
    printf("------------------------------------------------------------------------\n\n");
}

// ====================== 3. 远线通用处理链 ======================
float conf=0;
/**
 * 实现说明：
 * 1. 把远线 raw 点透视到鸟瞰图，再执行平滑、重采样、局部角度计算和 NMS。
 * 2. 随后根据角度显著性阈值在前若干个重采样点中挑选一个远角点。
 * 3. 结果统一写回左右两套远线缓存和角点标志。
 * 注意：左右两侧通过 `side` 共享同一套处理链，具体数组由指针切换。
 * 副作用：会改写远线透视点、角度数组、远角点标志和索引。
 */
void process_far_chain(int side) {
    // 这一组指针把“左远线缓存”和“右远线缓存”抽象成同一套处理接口，
    // 后面所有写入都会同步刷新对应侧的 far_ipts / far_rpts / far_Lpt 状态。
    int *ipts_num_ptr = (side==0) ? &far_ipts0_num : &far_ipts1_num;
    int (*ipts)[2]    = (side==0) ? far_ipts0 : far_ipts1;
    float (*rpts)[2]  = (side==0) ? far_rpts0 : far_rpts1;
    int *rpts_num_ptr = (side==0) ? &far_rpts0_num : &far_rpts1_num;
    float (*rpts_b)[2]= (side==0) ? far_rpts0b : far_rpts1b;
    float (*rpts_s)[2]= (side==0) ? far_rpts0s : far_rpts1s;
    int *rpts_s_num   = (side==0) ? &far_rpts0s_num : &far_rpts1s_num;
    float *angle_raw  = (side==0) ? far_rpts0a : far_rpts1a;
    float *angle_nms  = (side==0) ? far_rpts0an : far_rpts1an;
    int *far_found    = (side==0) ? &far_Lpt0_found : &far_Lpt1_found;
    int *far_id       = (side==0) ? &far_Lpt0_rpts0s_id : &far_Lpt1_rpts1s_id;

    // 先把 raw 图上的 far_ipts 全量投到 IPM。
    // far_ipts 是爬线阶段的原图点链，rpts 则是后续几何判断真正消费的鸟瞰点链。
    *rpts_num_ptr = *ipts_num_ptr;
    for(int i=0; i<*ipts_num_ptr; i++) {
        rpts[i][0] = Cal_rot_x(ipts[i][0], ipts[i][1]); 
        rpts[i][1] = Cal_rot_y(ipts[i][0], ipts[i][1]);
    }

    // blur_points 先把锯齿和局部噪声压下去，resample_points 再按固定物理间距重采样；
    // 这样角度计算看到的是“等距采样的平滑边线”，而不是受原始步进影响的稀疏点链。
    int temp_num = *rpts_num_ptr;
    blur_points(rpts, temp_num, rpts_b, line_blur_kernel);
    *rpts_s_num = MT9V03X_HH;
    resample_points(rpts_b, temp_num, rpts_s, rpts_s_num, sample_dist * pixel_per_meter);

    // angle_raw 记录局部转角，angle_nms 则把同一角区内的多处峰值压成一个峰，
    // 目的是让远角点在后面只被挑中一次，不会因边线抖动重复命中。
    const int dist_pts = kCrossFarChainAngleSampleDistPts;
    local_angle_points(rpts_s, *rpts_s_num, angle_raw, dist_pts);
    nms_angle(angle_raw, *rpts_s_num, angle_nms, nms_kernel);

    // 每次重算前都先清零 found 标记，确保当前帧没有合格远角点时不会沿用上一帧的结论。
    *far_found = 0;
    
    for (int i = 0; i < MIN(*rpts_s_num, kCrossFarChainInspectLimit); i++) {
        // NMS 为 0 说明这个点不是局部极值，直接跳过，减少后续阈值判断噪声。
        if (angle_nms[i] == 0) continue;
        
        int im1 = clip(i - dist_pts, 0, *rpts_s_num - 1);
        int ip1 = clip(i + dist_pts, 0, *rpts_s_num - 1);
        
        // conf 是正式逻辑复用的“角点显著性”全局量，
        // 这里写回它，是为了调试界面能直接看到当前被检查候选点的强度。
        conf = fabs(angle_raw[i]) - (fabs(angle_raw[im1]) + fabs(angle_raw[ip1])) / 2;

        const float angle_min = cross_deg_to_rad(kCrossFarChainConfMinDeg);
        const float angle_max = cross_deg_to_rad(kCrossFarChainConfMaxDeg);

        // 三重过滤分别在挡住：
        // 1. conf 太小：只是平缓弯折，不足以当远角点；
        // 2. conf 太大：多半是尖锐噪点或异常折线；
        // 3. i 太小：起扫附近的起伏，不代表真正的十字远角。
        if (conf > angle_min && conf < angle_max  && i >= kCrossFarChainMinAcceptedIndex) {
            *far_id = i;
            *far_found = 1;
            // 只锁定第一个合格点，语义上就是“离当前车头最近、最先接管的远角点”。
            break; 
        }
    }
}

// ====================== 4.搜左远线 ======================
int start0_x = 0, start0_y = 0;
int start1_x = 0, start1_y = 0;   
int have_lost_Lpt0_found=0;
int cross_left_missing_seed_frames = 0;  // 左半十字运行期间，连续多少帧没有找到左侧远线爬线起始点。
                                         // “起始点”特指射线命中后准备交给 `findline_lefthand_adaptive` 的 raw 种子点；若这一计数持续累加，说明左侧十字补线链已经失去继续维持的依据。
                                         // 该计数只在 `CROSS_HALF_LEFT` 期间累计，其余状态会清零，避免普通巡线或入口预判阶段的临时失败污染退出判定。

// ====================== 4.搜左远线 ======================
/**
 * 实现说明：
 * 1. 优先从左近角点或历史平坦段估计左远线的起扫点与法向方向。
 * 2. 再沿估计方向做局部阈值射线搜索，找到黑线命中点后启动左手爬线。
 * 3. 最后统一走 `process_far_chain(0)` 提取远线角点和重采样结果。
 * 注意：当近角点长期丢失时会启用保底起扫逻辑，语义依赖上下文推断。
 * 副作用：会更新左侧远线原图点、鸟瞰点、角点状态与起扫调试点。
 */
void cross_farline_L() {
    // valid_start 表示“这一帧是否已经拿到可用于射线搜索的 raw 起点”，
    // 只有起点可靠，后面的法向估计、黑线确认和 far_ipts0 刷新才有意义。
        bool valid_start = false;
    bool farline_seed_found = false;

    if (Lpt0_found) { 
        // 左近端角点存在时，优先把它作为几何锚点。
        // rpts0s 是近线在 IPM 下的重采样链，这里取角点位置再反投影回 raw 图，
        // 相当于从“近线可信的终点”往十字深处继续搜左远线。
        float rx = rpts0s[clip(Lpt0_rpts0s_id, 0, rpts0s_num-1)][0];
        float ry = rpts0s[clip(Lpt0_rpts0s_id, 0, rpts0s_num-1)][1];
        cross_set_start_from_ipm_point(rx, ry, 0, -kCrossNearCornerStartYBias, kCrossNearCornerStartMarginFromBottom, &start0_x, &start0_y);

        valid_start = true;
        // 这里只要曾经稳定看到过左近角点，就累计历史计数；
        // 后面近角点丢失时，就允许根据这段历史启用更激进的 farline 兜底搜索。
        have_lost_Lpt0_found ++;
    } 
   // ... 前面的 if (Lpt0_found) 保持不变 ...
    
    else if (have_lost_Lpt0_found > kCrossLostCornerHistoryThreshold) {
        // 走到这里说明：当前帧左近角点没了，但历史上最近确实看过左角点。
        // 于是允许把“近线尾部的平坦段”当成十字入口附近的残余证据，继续试探左远线。
        if_lost_left_line = 1;
        
        int flat_y_sum = 0;
        int flat_x_sum = 0; // 【新增】记录平坦段的X坐标总和
        int flat_cnt = 0;
        int best_y = image_get_default_scan_begin_y(); 
        int best_x = kCrossLeftFallbackStartX;    // 【新增】动态最佳X起点
        
        if (ipts0_num > kCrossNearLinePointMinForFlatSearch) {
            // 从左近线原图点链 ipts0 的尾部往回扫，找一段 y 变化很小的平坦区。
            // 这类点往往对应十字口前的横向延展边界，适合作为“往远处找新黑线”的起扫参考。
            for (int i = ipts0_num - 1; i > kCrossRawEdgeMarginMin; i -= kCrossFlatSegmentStep) {
                int y_diff = abs(ipts0[i][1] - ipts0[i-kCrossFlatSegmentStep][1]);
                if (y_diff <= kCrossFlatYDiffMax) {
                    // 连续满足小 y 差，说明当前这段在 raw 图里近似水平；
                    // 累加 x/y 是为了后面取中心位置，减少单点噪声带来的起扫点跳变。
                    flat_y_sum += ipts0[i][1];
                    flat_x_sum += ipts0[i][0]; // 累加X
                    flat_cnt++;
                } else {
                    // 一旦平坦性被打断，如果前面已累积到足够长的稳定段就立刻采用；
                    // 否则清空累计，继续寻找下一段真正稳定的平坦区。
                    if (flat_cnt >= kCrossFlatSegmentMinStableCount) break;
                    flat_cnt = 0;
                    flat_y_sum = 0;
                    flat_x_sum = 0;
                }
            }
        }
       
        if (flat_cnt >= kCrossFlatSegmentMinStableCount) {
            // 找到了平坦段，就以该段平均位置为锚，再把 y 向上提、x 向赛道内侧偏，
            // 目的是让射线起点离开近线本体，转而朝十字内部的左远线黑带发射。
            best_y = (flat_y_sum / flat_cnt) - kCrossFlatStartYBias;
            best_x = (flat_x_sum / flat_cnt) + kCrossLeftInwardXBias; // 【改进】X起点基于平坦段往赛道内侧(右侧)偏移20像素
        } else {
            if (ipts0_num > 0) {
                // 没找到稳定平坦段时，只能退回“近线最后一个 raw 点”继续上提，
                // 这至少保留了当前帧最近一次看到左边界的大致方位。
                best_y = ipts0[ipts0_num - 1][1] - kCrossFallbackStartYBias;
                best_x = ipts0[ipts0_num - 1][0] + kCrossLeftInwardXBias; // 同样往内侧偏移
            } else {
                // 左近线整条都没有时，再退化到固定经验点。
                best_y = image_get_default_scan_begin_y(); 
                best_x = kCrossLeftFallbackStartX; // 兜底方案
            }
        }

        // 不论起点来自平坦段还是经验值，都统一裁剪到合法 raw 范围后写回全局 start0_x/start0_y，
        // 供调试显示和后续射线搜索共同使用。
        cross_set_start_from_raw_point(best_x, best_y, kCrossFallbackStartMarginFromBottom, &start0_x, &start0_y);
        valid_start = true;
    }

    if (valid_start) {
        // 默认法向是“向上”，这样即使方向估计失败，至少仍会在图像上方继续试探。
        float nx = 0.0f, ny = -1.0f; // 默认向上扫描
        
        if (ipts0_num > kCrossNearLinePointMinForFlatSearch) {
            int idx_corner = 0;
            float min_dist = 99999.0f;
            // 先在左近线 raw 点链里找离起扫点最近的点，作为法向估计的参考基准。
            // 这样方向是跟着当前帧实际边线走向变的，而不是死用固定方向。
            for (int i = 0; i < ipts0_num; i++) {
                float dist = (ipts0[i][0] - start0_x)*(ipts0[i][0] - start0_x) + 
                             (ipts0[i][1] - start0_y)*(ipts0[i][1] - start0_y);
                if (dist < min_dist) { min_dist = dist; idx_corner = i; }
            }
            
            // idx1 / idx2 在近线点链里拉开一定间距，构造局部切向量；
            // 再把切向量旋转 90 度得到法向，用来朝潜在左远线方向打射线。
            int idx1 = clip(idx_corner + kCrossDirectionIdxNearOffset, 0, ipts0_num - 1);
            int idx2 = clip(idx_corner + kCrossDirectionIdxFarOffset, 0, ipts0_num - 1);
            
            if (idx2 - idx1 >= kCrossDirectionMinIndexGap) {
                float dx = ipts0[idx2][0] - ipts0[idx1][0];
                float dy = ipts0[idx2][1] - ipts0[idx1][1];
                float len = sqrtf(dx*dx + dy*dy);
                if (len > kCrossDirectionMinVectorLength) {
                    nx = -dy / len;
                    ny = dx / len;
                    // 统一把法向翻到“朝上”的半平面，避免局部切向量方向颠倒时射线朝下打回近处。
                    if (ny > 0) { nx = -nx; ny = -ny; }
                }
            }
        }

        int found_x = -1;
        int found_y = -1;
        // search_limit_y 不是业务阈值，而是局部窗口安全线；
        // 低于它时再往上/下继续检查就无法保证方窗完整。
        const int search_limit_y = kCrossRaycastSearchLimitY;
        
        for (int k = 1; k <= kCrossRaycastMaxSteps; k++) { // k 为延伸步长
            int confirm_count = 0;
            
            // 连续往前看4个点进行防噪确认
            for (int i = 0; i < 4; i++) {
                int check_x = start0_x + (int)((k + i) * nx);
                int check_y = start0_y + (int)((k + i) * ny);
                
                // 越界保护
                if (check_y < search_limit_y || check_x < kCrossRawEdgeMarginMin || check_x > MT9V03X_W - kCrossRawEdgeMarginMax) break;

                // 区域二值化判断，只要有一个点不满足就打断
                if (check_local_threshold_cross(&img_raw, check_x, check_y, kCrossLocalThresholdBlockSize, kCrossLocalThresholdClip)) {
                    // 这里累计的是“连续命中黑带的点数”，不是总命中数；
                    // 一旦中间断掉，就认为这一段不足以证明已经真正碰到远线。
                    confirm_count++;
                } else {
                    break;
                }
            }

            // 如果连续 4 个点都满足条件
            if (confirm_count >= kCrossLeftRayConfirmCount) {
                // 命中后把第一个步长位置作为爬线种子，而不是把整段确认窗口都写进去，
                // 因为底层左手爬线会自己沿边界展开，只需要一个可靠落点即可。
                found_x = start0_x + (int)(k * nx);
                found_y = start0_y + (int)(k * ny);
                farline_seed_found = true;
                break;
            }
        }

        if (found_y != -1) {
            int far_block = kCrossLocalThresholdBlockSize;
            int far_clip  = 0;
            if (cross_type == CROSS_HALF_LEFT || cross_type == CROSS_HALF_RIGHT || cross_type == CROSS_IN) {
                // 十字状态内只保留受控长度的远线，避免 far_ipts0 过长把后续补线链路拖到太远处。
                far_ipts0_num = kCrossFarPointsCapInCrossState;
            } else {
                far_ipts0_num = MT9V03X_HH; // 默认 160
            }
            // far_ipts0 / far_ipts0_num 在这里被整体刷新，含义是“左侧远线在 raw 图中的新一帧爬线结果”。
            findline_lefthand_adaptive(&img_raw, far_block, far_clip, found_x , found_y, far_ipts0, &far_ipts0_num);
        } else {
            // 本帧没打到左远线，就明确清空 far_ipts0_num，阻止后面 process_far_chain 沿用旧点数。
            far_ipts0_num = 0;
        }
    } else {
        // 起扫点都没有时，同样要把左 far 链置空，语义上表示“这一帧左远线不可用”。
        far_ipts0_num = 0;
    }
    if (cross_type == CROSS_HALF_LEFT) {
        // 左半十字真正关心的是“这一帧能否继续给左 farline 提供新种子”。
        // 一旦种子恢复，就把连续丢失计数清零；只有持续失败才允许后面的退出状态机把它当成脱困条件。
        if (ipts0_num>0) {
            cross_left_missing_seed_frames = 0;
        } else {
            cross_left_missing_seed_frames++;
        }
    }
    // 无论成功与否，都统一更新 far_rpts0s / far_Lpt0_found，
    // 让后面的十字状态机只消费当前帧远线链的最新结论。
    process_far_chain(0);

    if (cross_type == CROSS_HALF_RIGHT || have_lost_Lpt0_found > 0) {
        // debug_farline_raycast(1); // 注入诊断
    }
}

/**
 * 实现说明：
 * 1. 根据不同圆环状态为左侧远线搜索选择不同的保底起扫策略。
 * 2. 当前主要服务于左环入环和右环出环这两种需要左远线补线的场景。
 * 3. 找到命中点后同样复用左手爬线与远线后处理链。
 * 注意：该函数只在圆环逻辑中使用，不等同于普通十字远线搜索。
 * 副作用：会更新左侧远线缓存和相应调试状态。
 */
void cross_farline_L_circle() {
    // 圆环分支复用了 far_ipts0 / far_rpts0s 这套左远线缓存，
    // 但起扫策略和阈值窗口来自 circle_type，而不是 cross_type。
    bool valid_start = false;
    if (circle_type != CIRCLE_RIGHT_OUT) {
        cross_circle_left_out_reset_start_history();
    }

    if(circle_type==CIRCLE_LEFT_IN)
    {
        if(ipts0_num > kCrossCircleLeftInNearTailPtsMin)
        {
            // 左环入环时，如果左近线还比较完整，就直接从近线尾部向“右上方”错开一点起扫，
            // 这样更容易在入环口上方重新抓到需要接管的左远线。
            cross_set_start_from_raw_point(ipts0[ipts0_num-1][0] + kCrossCircleNearTailStartBias, ipts0[ipts0_num-1][1] - kCrossCircleNearTailStartBias, kCrossFallbackStartMarginFromBottom, &start0_x, &start0_y);
            cross_circle_left_in_store_tail_seed_history(start0_x, start0_y);
            valid_start = true;
        }
        else if (cross_circle_left_in_use_tail_seed_history(&start0_x, &start0_y)) {
            // 左近线短暂不足时，沿用最近几帧由近线尾点得到的 seed，避免直接跳到固定 raw 兜底点。
            valid_start = true;
        }
        else {
            // 左近线不足时退回旧参数映射后的固定锚点，保证入环阶段仍有一个大致可靠的左侧起扫列。
            cross_set_start_from_raw_point(kCrossCircleLeftFallbackRawX, cross_map_legacy_row(BEGIN_Y - kCrossLegacyBeginYOffsetNear), kCrossFallbackStartMarginFromBottom, &start0_x, &start0_y);
            valid_start = true;
        }
               
        if (valid_start) {
            int found_y = -1;
            const int search_limit_y = kCrossRaycastSearchLimitY;
            int current_y = start0_y;
            
            // 左环入环这里不估算法向，而是固定在同一列上向上扫，
            // 因为当前目标更像是在竖直方向上重新撞到左远线黑带。
            for (; current_y > start0_y - kCrossRaycastMaxSteps && current_y > search_limit_y; current_y--) {
                int confirm_count = 0;
                
                for (int i = 0; i < kCrossLeftRayConfirmCount; i++) {
                    int check_y = current_y - i;
                    if (check_y <= search_limit_y) break;
                    
                    if (check_local_threshold_cross(&img_raw, start0_x, check_y, kCrossLocalThresholdBlockSize, kCrossLocalThresholdClip)) {
                        // 连续命中同一列上的黑带，说明当前位置大概率已经重新压到左远线附近。
                        confirm_count++;
                    } else {
                        break;
                    }
                }
                
                if (confirm_count >= kCrossLeftRayConfirmCount) {
                    found_y = current_y;
                    break;
                }
            }

            if (found_y != -1) {
                int far_block = kCrossLocalThresholdBlockSize;
                int far_clip  = 0;
                // 这里把 far_ipts0_num 先恢复成数组容量，表示“允许爬满整条左远线”，
                // 与普通十字状态内受限长度的策略不同。
                far_ipts0_num = sizeof(far_ipts0)/sizeof(far_ipts0[0]);
                findline_lefthand_adaptive(&img_raw, far_block, far_clip, start0_x , found_y, far_ipts0, &far_ipts0_num);
            } else {
                far_ipts0_num = 0;
            }
        } else {
            far_ipts0_num = 0;
        }
        process_far_chain(0);
    }

    if(circle_type == CIRCLE_RIGHT_OUT)
    {
        bool seed_attempted = false;
        if (ipts0_num <= 0) {
            // RIGHT_OUT：当前帧没有左 raw 近线时，找左远线 seed 不再读取历史起点，直接使用固定 raw 锚点。
            cross_circle_out_select_no_line_fixed_start(&start0_x, &start0_y);
            valid_start = true;
            seed_attempted = true;
            cross_circle_left_out_trace_seed_confirm_from_start(start0_x, start0_y);
        } else {
            bool using_current_corner = false;
            const bool corner_search_start_ok =
                cross_circle_left_out_select_corner_search_start(&start0_x, &start0_y, &using_current_corner);
            if (corner_search_start_ok && using_current_corner) {
                // RIGHT_OUT：从左角点上方找黑白跳变 seed，并在同列连续确认后交给左手爬线。
                valid_start = true;
                seed_attempted = true;
                cross_circle_left_out_trace_seed_confirm_from_start(start0_x, start0_y);
            } else {
                if (cross_circle_left_out_use_start_history(&start0_x, &start0_y)) {
                    valid_start = true;
                    seed_attempted = true;
                    cross_circle_left_out_trace_seed_confirm_from_start(start0_x, start0_y);
                } else if (corner_search_start_ok) {
                    valid_start = true;
                    seed_attempted = true;
                    cross_circle_left_out_trace_seed_confirm_from_start(start0_x, start0_y);
                } else {
                    int fallback_start_x = 0;
                    int fallback_start_y = 0;
                    if (cross_circle_left_out_select_nearline_start(&fallback_start_x, &fallback_start_y)) {
                        valid_start = true;
                        seed_attempted = true;
                        if (!cross_circle_left_out_trace_seed_confirm_from_start(fallback_start_x, fallback_start_y)) {
                            cross_circle_left_out_select_fixed_fallback_start(&fallback_start_x, &fallback_start_y);
                            cross_circle_left_out_trace_seed_confirm_from_start(fallback_start_x, fallback_start_y);
                        }
                    } else {
                        valid_start = true;
                        cross_circle_left_out_select_fixed_fallback_start(&fallback_start_x, &fallback_start_y);
                        seed_attempted = true;
                        cross_circle_left_out_trace_seed_confirm_from_start(fallback_start_x, fallback_start_y);
                    }
                }
            }
        }
        if (seed_attempted) {
            cross_circle_left_out_store_start_history(start0_x, start0_y);
        }
        (void)valid_start;
        process_far_chain(0); 
    }
}

int have_lost_Lpt1_found=0;
int cross_right_missing_seed_frames = 0; // 右半十字运行期间，连续多少帧没有找到右侧远线爬线起始点。
                                         // 统计口径与左侧完全对称：只有当射线没能给 `findline_righthand_adaptive` 提供新种子时才累加。
                                         // 该量用于右十字退出兜底，帮助状态机在右侧远线长期不可恢复时及时退回普通巡线，而不是一直卡在半十字补线态。
/**
 * 实现说明：
 * 1. 优先从右近角点或右近线历史平坦段估计右远线起扫点。
 * 2. 再沿估计方向做局部阈值射线搜索，命中后启动右手爬线。
 * 3. 最后统一走 `process_far_chain(1)`，抽取远角点与重采样结果。
 * 注意：右侧确认点数和部分兜底策略与左侧并不完全对称。
 * 副作用：会更新右侧远线缓存、起扫点和远角点状态。
 */
void cross_farline_R() {
    // 右侧和左侧主链一致：先确定起扫点，再确定法向，再打射线，最后刷新 far_ipts1 / far_rpts1s。
    bool valid_start = false;
    bool farline_seed_found = false;
    const bool right_corner_ok = cross_right_near_corner_geometry_ok();
    cross_debug_right_farline_source = kCrossRightFarlineSourceNone;
    cross_debug_right_farline_corner_ok = right_corner_ok ? 1 : 0;
    cross_debug_right_farline_seed_found = 0;
    cross_debug_right_farline_hit_x = -1;
    cross_debug_right_farline_hit_y = -1;
    cross_debug_right_farline_flat_cnt = 0;
    cross_debug_right_farline_history_count = have_lost_Lpt1_found;
    cross_debug_right_farline_nx = 0.0f;
    cross_debug_right_farline_ny = -1.0f;

  if (right_corner_ok && Lpt1_rpts1s_id > kCrossFarChainMinAcceptedIndex && ipts1_num > kCrossExitMinNearLinePts) {
        // 右近角点要同时满足“角点不是太靠起点”和“右近线长度足够”，
        // 才说明它值得作为右远线的主锚点，避免在边线很短时贸然从噪声点起扫。
        float rx = rpts1s[clip(Lpt1_rpts1s_id, 0, rpts1s_num-1)][0];
        float ry = rpts1s[clip(Lpt1_rpts1s_id, 0, rpts1s_num-1)][1];
        cross_set_start_from_ipm_point(rx, ry, kCrossRightNearCornerXBias, -kCrossRightNearCornerStartYBias, kCrossFallbackStartMarginFromBottom, &start1_x, &start1_y);
        valid_start = true;
        cross_debug_right_farline_source = kCrossRightFarlineSourceCorner;
        
        have_lost_Lpt1_found++; // 【新增】记录曾经找到过右下角点
    }
    // 【修改】加入历史角点防抖与平坦段动态搜索
    else if (have_lost_Lpt1_found > kCrossLostCornerHistoryThreshold || ipts1_num > kCrossExitMinNearLinePts) {
        // 当前右近角点虽然丢了，但右近线还有长度，或历史上持续看过右角点，
        // 因此允许从右近线尾部反推起扫点，尽量把右远线续上。
        if_lost_right_line = 1;
        
        int flat_y_sum = 0;
        int flat_x_sum = 0; 
        int flat_cnt = 0;
        int best_y = image_get_default_scan_begin_y(); 
        int best_x = kCrossRightFallbackStartX; // 假设MT9V03X_W为320，右侧兜底点在240左右
        
        if (ipts1_num > kCrossNearLinePointMinForFlatSearch) {
            // 和左侧一样，这个循环在右近线 raw 点链里寻找“相对平”的尾段，
            // 以估计十字入口附近右边界还延续到哪里。
            for (int i = ipts1_num - 1; i > kCrossRawEdgeMarginMin; i -= kCrossFlatSegmentStep) {
                int y_diff = abs(ipts1[i][1] - ipts1[i-kCrossFlatSegmentStep][1]);
                if (y_diff <= kCrossFlatYDiffMax) {
                    flat_y_sum += ipts1[i][1];
                    flat_x_sum += ipts1[i][0];
                    flat_cnt++;
                } else {
                    // 不满足平坦条件就丢弃当前短段，防止把局部折角误当成右远线起扫参考。
                    if (flat_cnt >= kCrossFlatSegmentMinStableCount) break;
                    flat_cnt = 0;
                    flat_y_sum = 0;
                    flat_x_sum = 0;
                }
            }
        }
       
        if (flat_cnt >= kCrossFlatSegmentMinStableCount) {
            // 右侧这里仍把 x 锚点收回固定经验列，说明当前实现更相信“纵向高度”而不是平坦段横向均值；
            // 根据上下文，这么做是在降低右侧起扫点横向漂移带来的误打风险。
            best_y = (flat_y_sum / flat_cnt) - kCrossFlatStartYBias;
            best_x = kCrossRightFallbackStartX; // 【注意】右线往赛道内侧(左侧)偏移，所以是减20
        } else {
            if (ipts1_num > 0) {
                // 连平坦段都没有时，就用右近线尾点的 y 来估计“该往上多少开始找”，
                // 但 x 仍坚持固定锚点，保持右侧搜索横向行为稳定。
                best_y = ipts1[ipts1_num - 1][1] - kCrossFallbackStartYBias;
                best_x = kCrossRightFallbackStartX;
            } else {
                best_y = image_get_default_scan_begin_y(); 
                best_x = kCrossRightFallbackStartX;
            }
        }
        cross_debug_right_farline_flat_cnt = flat_cnt;

        cross_set_start_from_raw_point(best_x, best_y, kCrossFallbackStartMarginFromBottom, &start1_x, &start1_y);
        valid_start = true;
        cross_debug_right_farline_source = kCrossRightFarlineSourceHistory;
    }
    else {
        // 最后一层兜底：近角点、历史角点、足够长的近线都没有时，
        // 直接从固定右侧 raw 锚点往上试探，尽量保住“还能尝试找右远线”这一能力。
        cross_set_start_from_raw_point(kCrossLeftFallbackRawX, cross_map_legacy_row(BEGIN_Y - kCrossLegacyBeginYOffsetFar), kCrossFallbackStartMarginFromBottom, &start1_x, &start1_y);
        valid_start = true;
        cross_debug_right_farline_source = kCrossRightFarlineSourceFixedFallback;
    }
    if (valid_start) {
        float nx = 0.0f, ny = -1.0f; 

        if (ipts1_num > kCrossNearLinePointMinForFlatSearch) {
            int idx_corner = 0;
            float min_dist = 99999.0f;
            // 这里同样在右近线 raw 点链里找离起扫点最近的点，
            // 用它附近的线段方向来估计往哪一侧打射线更容易撞到右远线。
            for (int i = 0; i < ipts1_num; i++) {
                float dist = (ipts1[i][0] - start1_x)*(ipts1[i][0] - start1_x) + 
                             (ipts1[i][1] - start1_y)*(ipts1[i][1] - start1_y);
                if (dist < min_dist) { min_dist = dist; idx_corner = i; }
            }
            
            int idx1 = clip(idx_corner + kCrossDirectionIdxNearOffset, 0, ipts1_num - 1);
            int idx2 = clip(idx_corner + kCrossDirectionIdxFarOffset, 0, ipts1_num - 1);
            
            if (idx2 - idx1 >= kCrossDirectionMinIndexGap) {
                float dx = ipts1[idx2][0] - ipts1[idx1][0];
                float dy = ipts1[idx2][1] - ipts1[idx1][1];
                float len = sqrtf(dx*dx + dy*dy);
                if (len > kCrossDirectionMinVectorLength) {
                    nx = -dy / len;
                    ny = dx / len;
                    // 与左侧保持相同约束：法向必须指向图像上方，否则说明切向量取向反了。
                    if (ny > 0) { nx = -nx; ny = -ny; } 
                }
            }
        }
        cross_debug_right_farline_nx = nx;
        cross_debug_right_farline_ny = ny;

        int found_x = -1;
        int found_y = -1;
        const int search_limit_y = kCrossRaycastSearchLimitY;

        for (int k = 1; k <= kCrossRaycastMaxSteps; k++) {
            int confirm_count = 0;
            
            for (int i = 0; i < 4; i++) {
                int check_x = start1_x + (int)((k + i) * nx);
                int check_y = start1_y + (int)((k + i) * ny);

                if (check_y < search_limit_y || check_x < kCrossRawEdgeMarginMin || check_x > MT9V03X_W - kCrossRawEdgeMarginMax) break;

                if (check_local_threshold_cross(&img_raw, check_x, check_y, kCrossLocalThresholdBlockSize, kCrossLocalThresholdClip)) {
                    // 右侧实现比左侧更宽松，后面只要求较少连续命中点即可确认，
                    // 这里的累计值正是为这个更宽松的 confirm 阈值服务的。
                    confirm_count++;
                } else {
                    break;
                }
            }
            
            if (confirm_count >= kCrossRightRayConfirmCount) {
                // 命中后把当前位置交给右手爬线，由底层沿右边界把 far_ipts1 真正展开成点链。
                found_x = start1_x + (int)(k * nx);
                found_y = start1_y + (int)(k * ny);
                farline_seed_found = true;
                cross_debug_right_farline_seed_found = 1;
                cross_debug_right_farline_hit_x = found_x;
                cross_debug_right_farline_hit_y = found_y;
                break;
            }
        }

        if (found_y != -1) {
            int far_block = kCrossLocalThresholdBlockSize;
            int far_clip  = 0;
            if (cross_type == CROSS_HALF_LEFT || cross_type == CROSS_HALF_RIGHT || cross_type == CROSS_IN) {
                far_ipts1_num = kCrossFarPointsCapInCrossState;
            } else {
                far_ipts1_num = MT9V03X_HH; // 默认 160
            }
            // far_ipts1/far_ipts1_num 的写入含义与左侧完全对称：刷新当前帧右远线 raw 点链。
            findline_righthand_adaptive(&img_raw, far_block, far_clip, found_x , found_y, far_ipts1, &far_ipts1_num);
        } else {
            far_ipts1_num = 0;
        }
    } 
    if (cross_type == CROSS_HALF_RIGHT) {
        // 右半十字只在自己运行时累计右 farline 的连续失效帧数，
        // 防止入口预判和其他元素里的右 farline 试探结果误触发退出逻辑。
        if (ipts1_num>0) {
            cross_right_missing_seed_frames = 0;
        } else {
            cross_right_missing_seed_frames++;
        }
    }
    // 统一把 raw 远线链转换成右侧 far_rpts1s / far_Lpt1_found 等状态，供十字状态机消费。
    process_far_chain(1);
    if (cross_type == CROSS_HALF_RIGHT || have_lost_Lpt1_found > 0) {
        // debug_farline_raycast(1); // 注入诊断
    }
}

/**
 * 实现说明：
 * 1. 为左环出环和右环入环阶段提供右侧远线搜索能力。
 * 2. 起扫点可以来自近角点，也可以退化到固定 raw 锚点，并按圆环分支使用不同阈值。
 * 3. 搜到命中点后复用右手爬线和统一后处理链。
 * 注意：部分分支使用更宽松或专用的 clip 值，以适应圆环边界形态。
 * 副作用：会更新右侧远线缓存与相关调试状态。
 */
void cross_farline_R_circle() {
    // 右侧圆环远线搜索负责刷新 far_ipts1 / far_rpts1s，
    // 但具体起扫分支要看当前是在左环出环还是右环入环。
    bool valid_start = false;
    if (circle_type != CIRCLE_LEFT_OUT) {
        cross_circle_right_out_reset_start_history();
    }

    if(circle_type==CIRCLE_LEFT_OUT)
    {
        cross_debug_right_farline_source = kCrossRightFarlineSourceNone;
        cross_debug_right_farline_corner_ok = 0;
        cross_debug_right_farline_seed_found = 0;
        cross_debug_right_farline_hit_x = -1;
        cross_debug_right_farline_hit_y = -1;
        cross_debug_right_farline_flat_cnt = 0;
        cross_debug_right_farline_history_count = g_cross_circle_right_out_start_unreliable_frames;
        cross_debug_right_farline_nx = 0.0f;
        cross_debug_right_farline_ny = -1.0f;

        bool seed_attempted = false;
        if (ipts1_num <= 0) {
            // LEFT_OUT：当前帧没有右 raw 近线时，找右远线 seed 不再读取历史起点，直接使用固定 raw 锚点。
            cross_circle_out_select_no_line_fixed_start(&start1_x, &start1_y);
            valid_start = true;
            seed_attempted = true;
            cross_circle_right_out_trace_seed_confirm_from_start(
                start1_x,
                start1_y,
                kCrossRightFarlineSourceFixedFallback);
        } else {
            bool using_current_corner = false;
            const bool corner_search_start_ok =
                cross_circle_right_out_select_corner_search_start(&start1_x, &start1_y, &using_current_corner);
            if (corner_search_start_ok && using_current_corner) {
                // LEFT_OUT 与 RIGHT_OUT 保持同一类 seed 逻辑：从角点上方沿同列向上找连续黑点确认，
                // 命中后交给右手爬线刷新右侧 raw 远线。
                valid_start = true;
                seed_attempted = true;
                cross_circle_right_out_trace_seed_confirm_from_start(
                    start1_x,
                    start1_y,
                    kCrossRightFarlineSourceCorner);
            } else {
                if (cross_circle_right_out_use_start_history(&start1_x, &start1_y)) {
                    valid_start = true;
                    seed_attempted = true;
                    cross_circle_right_out_trace_seed_confirm_from_start(
                        start1_x,
                        start1_y,
                        kCrossRightFarlineSourceHistory);
                } else if (corner_search_start_ok) {
                    valid_start = true;
                    seed_attempted = true;
                    cross_circle_right_out_trace_seed_confirm_from_start(
                        start1_x,
                        start1_y,
                        kCrossRightFarlineSourceHistory);
                } else {
                    // 直接强制 LEFT_OUT 时可能没有上一帧右角点历史。
                    // 参考 E08_03：先用当前右近线给出起扫锚点，仍失败再退到固定 raw 兜底点。
                    int fallback_start_x = 0;
                    int fallback_start_y = 0;
                    if (cross_circle_right_out_select_nearline_start(&fallback_start_x, &fallback_start_y)) {
                        valid_start = true;
                        seed_attempted = true;
                        if (!cross_circle_right_out_trace_seed_confirm_from_start(
                                fallback_start_x,
                                fallback_start_y,
                                kCrossRightFarlineSourceNearLine)) {
                            cross_circle_right_out_select_fixed_fallback_start(&fallback_start_x, &fallback_start_y);
                            cross_circle_right_out_trace_seed_confirm_from_start(
                                fallback_start_x,
                                fallback_start_y,
                                kCrossRightFarlineSourceFixedFallback);
                        }
                    } else {
                        valid_start = true;
                        cross_circle_right_out_select_fixed_fallback_start(&fallback_start_x, &fallback_start_y);
                        seed_attempted = true;
                        cross_circle_right_out_trace_seed_confirm_from_start(
                            fallback_start_x,
                            fallback_start_y,
                            kCrossRightFarlineSourceFixedFallback);
                    }
                }
            }
        }
        if (seed_attempted) {
            cross_circle_right_out_store_start_history(start1_x, start1_y);
        }
        cross_debug_right_farline_history_count = g_cross_circle_right_out_start_unreliable_frames;

        (void)valid_start;
        process_far_chain(1);
    }

   if(circle_type==CIRCLE_RIGHT_IN)
   {
        if(ipts1_num > kCrossCircleRightInNearLinePtsMin)
        {
            // 右环入环时，只要右近线尾部还在，就从尾部稍微往赛道内侧偏后上提起扫，
            // 目的是绕开近线边缘的粗黑区域，去抓更靠前的右远线。
            cross_set_start_from_raw_point(ipts1[ipts1_num-1][0] - kCrossCircleRightInwardXBias, ipts1[ipts1_num-1][1] - kCrossNearCornerStartYBias, kCrossFallbackStartMarginFromBottom, &start1_x, &start1_y);
            valid_start = true;
        }
        else
        {
            // 右近线尾部也不够时，退到右环入环专用的固定 raw 锚点。
            cross_set_start_from_raw_point(kCrossCircleRightInFallbackRawX, cross_map_legacy_row(BEGIN_Y - kCrossLegacyBeginYOffsetNear), kCrossFallbackStartMarginFromBottom, &start1_x, &start1_y);
            valid_start = true;
        }
         
    if (valid_start) {
        int found_y = -1;
        const int search_limit_y = kCrossRaycastSearchLimitY;
        int current_y = start1_y;

        // 右环入环同样采用固定列向上搜索，重点是尽快恢复右远线，而不是精确估计法向。
        for (; current_y > start1_y - kCrossRaycastMaxSteps && current_y > search_limit_y; current_y--) {
            int confirm_count = 0;
            
            for (int i = 0; i < kCrossLeftRayConfirmCount; i++) {
                int check_y = current_y - i;
                if (check_y <= search_limit_y) break;
                
                if (check_local_threshold_cross(&img_raw, start1_x, check_y, kCrossLocalThresholdBlockSize, kCrossLocalThresholdClip)) {
                    confirm_count++;
                } else {
                    break;
                }
            }
            
            if (confirm_count >= kCrossLeftRayConfirmCount) {
                found_y = current_y;
                break;
            }
        }

        if (found_y != -1) {
            int far_block = kCrossLocalThresholdBlockSize;
            int far_clip  = 0;
            // 抓到右远线后刷新 far_ipts1，后面 process_far_chain 会继续把 far_Lpt1 等几何状态同步出来。
            far_ipts1_num = sizeof(far_ipts1)/sizeof(far_ipts1[0]);
            findline_righthand_adaptive(&img_raw, far_block, far_clip, start1_x , found_y, far_ipts1, &far_ipts1_num);
        } else {
            far_ipts1_num = 0;
        }
    } 
    process_far_chain(1);
   }
}

// ====================== 6. 状态机检查 ======================
float dn=0;

/**
 * 实现说明：
 * 1. 在普通巡线阶段根据近角点、远角点与道路宽度关系判断是否进入左十字或右十字。
 * 2. 进入十字后再依据盲补线触发、编码器距离、近线恢复情况等条件决定是否退出。
 * 3. 同时维护状态描述字符串，供调试界面和日志查看。
 * 注意：十字入口和出口阈值高度依赖当前赛道标定，不应随意改动。
 * 副作用：会修改 `cross_type`、`cross_enc_count`、`blind_patch_active` 及多项远线状态。
 */
void check_cross(void) {
    // last_type 目前只用于保留上一状态，便于后续扩展状态切换调试；
    // 这里即使暂未输出日志，也先跟着当前状态同步。
    static enum cross_type_e last_type = CROSS_NONE;
    if (cross_type != last_type) last_type = cross_type;
   
    switch(cross_type) {
        case CROSS_NONE:
        {
            // 处在普通巡线阶段时，先默认关闭盲补线；
            // 只有真正进入半十字运行态后，才允许 run_cross 用 far 链去接管近线。
            blind_patch_active = false; 
             if (Lpt0_found && circle_type == CIRCLE_NONE && is_straight1==0 && is_straight0==0 && rpts0s[Lpt0_rpts0s_id][1] > kCrossEntryMinCornerIpmy)
            {
                // 左近角点足够靠近车头时，先把左近线裁到角点为止，
                // 这样后面的十字入口判断只看“角点之前的可信近线”，避免角点后的拖尾干扰宽度估计。
                rpts0s_num=Lpt0_rpts0s_id+1;

            }
            const bool right_corner_ok = cross_right_near_corner_geometry_ok();
            if (right_corner_ok && circle_type == CIRCLE_NONE && is_straight1==0 && is_straight0==0 && rpts1s[Lpt1_rpts1s_id][1] > kCrossEntryMinCornerIpmy)
            {
                 // 右侧对称处理：一旦认定右近角点已进入候选区，就把右近线也截到角点处。
                 rpts1s_num=Lpt1_rpts1s_id+1;
            }

            // [左侧入十字逻辑]
            if (Lpt0_found && right_corner_ok && circle_type == CIRCLE_NONE && is_straight1==0 && is_straight0==0 && rpts0s[Lpt0_rpts0s_id][1] > kCrossEntryMinCornerIpmy && Lpt0_rpts0s_id < kCrossEntryMaxCornerIndex)
            {
                // 左入十字的前提是：左右近角点都在、当前不在圆环、不是直道，并且左角点足够“近且早”。
                // 满足这些条件后，先去抓左远线，看看十字另一条边是否真的存在。
                cross_farline_L(); 
                 
                if (far_Lpt0_found) {
                    // dn 是左近角点到左远角点的 IPM 距离，本质上在量“十字横向道路宽度”。
                    // 只有这个距离接近期望车道宽，才说明看到的是十字而不是普通弯道或噪点拐角。
                    float dx = far_rpts0s[far_Lpt0_rpts0s_id][0] - rpts0s[Lpt0_rpts0s_id][0];
                    float dy = far_rpts0s[far_Lpt0_rpts0s_id][1] - rpts0s[Lpt0_rpts0s_id][1];
                    float dn = sqrtf(dx*dx + dy*dy);
                    if (fabs(dn - kCrossLeftExpectedRoadWidthMeters * pixel_per_meter) < kCrossRoadWidthToleranceMeters * pixel_per_meter) {
                        // 进入半左十字后，后续 run_cross 会开始强制巡左侧并允许左侧盲补线接管。
                        cross_type = CROSS_HALF_LEFT;
                        cross_enc_count = 0; 
                        cross_left_missing_seed_frames = 0;
                        cross_right_missing_seed_frames = 0;
                        strcpy(cross_state_info, "HALF_LEFT: Confirm In"); 
                        printf(">>> HALF LEFT CONFIRMED <<<\n");
                        return;
                    } else {
                        // 远角点虽然找到了，但宽度不像十字，就保留在普通巡线态并写明失败原因。
                        strcpy(cross_state_info, "NONE: Lpt0 found but dn mismatch"); 
                    }
                } else {
                    // 找不到左远角点，说明十字入口证据还不完整，不能贸然切状态。
                    strcpy(cross_state_info, "NONE: Lpt0 found but far_Lpt0 lost"); 
                }
  
            } 
            // [右侧入十字逻辑 - 补齐对称]
            else if (Lpt0_found && right_corner_ok && circle_type == CIRCLE_NONE && is_straight1==0 && is_straight0==0 && rpts1s[Lpt1_rpts1s_id][1] > kCrossEntryMinCornerIpmy && Lpt1_rpts1s_id < kCrossEntryMaxCornerIndex)
            {
                 // 右入十字与左侧同理，只是改由右近角点和右远角点的宽度匹配来确认。
                 cross_farline_R(); 
                 if (far_Lpt1_found) {
                     float dx = far_rpts1s[far_Lpt1_rpts1s_id][0] - rpts1s[Lpt1_rpts1s_id][0];
                     float dy = far_rpts1s[far_Lpt1_rpts1s_id][1] - rpts1s[Lpt1_rpts1s_id][1];
                     float dn = sqrtf(dx*dx + dy*dy);
                    //  printf("dn=%f\r\n",fabs(dn - 0.45f * pixel_per_meter));
                     if (fabs(dn - kCrossRightExpectedRoadWidthMeters * pixel_per_meter) < kCrossRoadWidthToleranceMeters * pixel_per_meter) {
                         // 右半十字成立后，run_cross 会切到右侧补线链。
                         cross_type = CROSS_HALF_RIGHT;
                         cross_enc_count = 0; 
                         cross_left_missing_seed_frames = 0;
                         cross_right_missing_seed_frames = 0;
                         strcpy(cross_state_info, "HALF_RIGHT: Confirm In"); 
                         printf(">>> HALF RIGHT CONFIRMED <<<\n");
                         return;
                     } else {
                         strcpy(cross_state_info, "NONE: Lpt1 found but dn mismatch"); 
                     }
                 } else {
                     strcpy(cross_state_info, "NONE: Lpt1 found but far_Lpt1 lost");
                 }
            }
            else {
                // 没有任何一组入口证据满足时，保持普通巡线态。
                strcpy(cross_state_info, "CROSS_NONE: Normal Track"); 
            }
          
                
            
            break;
        }

       case CROSS_HALF_LEFT:

       
            if (cross_right_near_corner_geometry_ok())
            {
                 // 右侧对称处理：一旦认定右近角点已进入候选区，就把右近线也截到角点处。
                 rpts1s_num=Lpt1_rpts1s_id+1;
            }


    //    printf("rpts0s==%f\r\n",rpts0s[Lpt0_rpts0s_id][1]);
            if (!Lpt0_found || (Lpt0_found && rpts0s[Lpt0_rpts0s_id][1] > kCrossBlindPatchTriggerIpmy)) {
                // 左近角点已经消失，或者角点位置已经压到图像很下方，
                // 都说明近线很快不再可靠，需要允许 run_cross 用左 far 链盲补。
                blind_patch_active = true;
            }
             
            // 2. [核心修复]：三维联合防伪退出逻辑
            {
                // dist_ok：车已经在十字里走过足够距离，避免刚入十字就误退出。
                // pts_ok：左近线点数重新变长，说明视野里又出现了稳定可巡的正常边线。
                // start_y_ok：近线起点重新回到一个合理高度，过滤掉底部残影或短噪线。
                bool dist_ok = cross_enc_count > kCrossExitEncoderCount;
                bool pts_ok  = ipts0_num > kCrossExitMinNearLinePts;
                bool start_y_ok = (ipts0_num > 0) && (ipts0[0][1] > cross_map_legacy_row(BEGIN_Y - kCrossEntryLegacyYOffsetNearBottom));
                bool seed_lost_too_long = cross_left_missing_seed_frames >= kCrossExitMissingSeedConsecutiveFrames;

                if (pts_ok && start_y_ok && dist_ok  && seed_lost_too_long ) {
                    // 三个恢复条件同时满足时，说明十字已经穿过且近线恢复正常。
                    // 另外补上一条兜底出口：左 farline 连续多帧连爬线种子都拿不到时，也说明继续维持半左十字已经没有收益。
                    cross_type = CROSS_NONE; // 触发退出
                    track_type = 0;
                    // [修复：直接置零计数器，不清除数组内容，防黄点残影]
                    // 这里只把 far 相关计数器清空，语义上是“本帧以后别再把旧 far 链当成有效补线依据”。
                    far_ipts0_num = 0; far_rpts0s_num = 0;
                    far_ipts1_num = 0; far_rpts1s_num = 0;
                    
                    if_lost_left_line = 0; 
                    blind_patch_active = false; 

                    // 左半十字退出时，把历史丢角点计数一起清掉，
                    // 避免下一次普通巡线阶段继续沿用上一个十字残留的“曾经找到过角点”状态。
                    have_lost_Lpt0_found = 0; 
                    have_lost_Lpt1_found = 0;
                    cross_left_missing_seed_frames = 0;
                    cross_right_missing_seed_frames = 0;

                    strcpy(cross_state_info, "CROSS_NONE: Exit HALF_LEFT"); 
                } 
                else {
                    // 状态字符串在这里区分“正常半左十字运行”和“已进入盲补线”，
                    // 方便屏幕或日志直接看出当前是靠近线还是靠远线接管。
                    if (blind_patch_active) strcpy(cross_state_info, "HALF_LEFT: BLIND PATCHING"); 
                    else strcpy(cross_state_info, "HALF_LEFT: Running"); 
                }
            }
            break;

        default:
            // 兜底保护：任何未知状态都退回普通巡线，避免状态机卡在未定义分支。
            cross_type = CROSS_NONE;
            cross_left_missing_seed_frames = 0;
            cross_right_missing_seed_frames = 0;
            break;


        // ==========================================
        // 补上缺失的右十字状态维护分支！
        // ==========================================
        case CROSS_HALF_RIGHT:
            {
            const bool right_corner_ok = cross_right_near_corner_geometry_ok();

            if (Lpt0_found )
            {

                rpts0s_num=Lpt0_rpts0s_id+1;

            }
            
            // 1. 盲区补线触发判定 (注意这里换成了 Lpt1 和 rpts1s)
            if (!right_corner_ok || (right_corner_ok && rpts1s[Lpt1_rpts1s_id][1] > kCrossBlindPatchTriggerIpmy)) {
                // 右半十字的盲补线触发条件与左侧对称，改为观察右近角点是否已经不可继续信任。
                blind_patch_active = true;
            }
             
            // 2. 三维联合防伪退出逻辑
            {
                // 退出右半十字同样要求：走够距离、右近线恢复、右近线起点位置恢复正常。
                bool dist_ok = cross_enc_count > kCrossExitEncoderCount;
                bool pts_ok  = ipts1_num > kCrossExitMinNearLinePts; // 换成右线
                bool start_y_ok = (ipts1_num > 0) && (ipts1[0][1] > cross_map_legacy_row(BEGIN_Y - kCrossEntryLegacyYOffsetNearBottom));
                bool seed_lost_too_long = cross_right_missing_seed_frames >= kCrossExitMissingSeedConsecutiveFrames;

                if (pts_ok && start_y_ok && dist_ok && seed_lost_too_long) {
                    cross_type = CROSS_NONE; // 触发退出
                    track_type = 0;
                    // 清理战场
                    // far 计数器清零意味着“右十字补线上下文结束”，下帧重新按普通巡线判定。
                    far_ipts0_num = 0; far_rpts0s_num = 0;
                    far_ipts1_num = 0; far_rpts1s_num = 0;
                    
                    if_lost_right_line = 0; // 换成右线标志
                    blind_patch_active = false; 
                    have_lost_Lpt0_found = 0;
                    have_lost_Lpt1_found = 0;
                    cross_left_missing_seed_frames = 0;
                    cross_right_missing_seed_frames = 0;
                    strcpy(cross_state_info, "CROSS_NONE: Exit HALF_RIGHT"); 
                } 
                else {
                    if (blind_patch_active) strcpy(cross_state_info, "HALF_RIGHT: BLIND PATCHING"); 
                    else strcpy(cross_state_info, "HALF_RIGHT: Running"); 
                }
            }
            break;
            }
    } 


}

// ====================== 7. 状态机执行 (有角补线，无角直跟) ======================
/**
 * 实现说明：
 * 1. 根据当前十字状态决定强制巡哪一侧边线，并实时刷新对应侧远线。
 * 2. 当进入盲补线阶段时，会把近线截断后用远线和线性插值直接拼出一条临时边线。
 * 3. 左十字和右十字分别维护各自的补线数组与调试起止点。
 * 注意：`check_cross` 决定状态，`run_cross` 负责实际改写边线数据。
 * 副作用：会改写 `rpts0s/rpts1s`、`track_type` 和补线调试坐标。
 */
void run_cross(void) {
    if (cross_type == CROSS_NONE) {
        // 不在十字态时把补线调试可视化全部清零，
        // 这样上位机看到的补线起止点一定对应当前正在运行的十字逻辑，而不是上一帧残留。
        debug_patch_dist = 0;
        debug_patch_start_x = 0; debug_patch_start_y = 0;
        debug_patch_end_x = 0;   debug_patch_end_y = 0;
    }

    // ==================== 左十字处理 ====================
    if (cross_type == CROSS_HALF_LEFT) {
        track_type = 1; // 强制巡左线
        // 每帧先刷新一次左 far 链，确保补线使用的是当前画面最新找到的左远线，而不是旧缓存。
        cross_farline_L(); 
        
        // 清理右侧残留
        // 左半十字期间明确丢弃右侧 far 状态，避免右侧历史远线误参与后续中线或补线判断。
        far_ipts1_num = 0; far_rpts1_num = 0;
        far_rpts1s_num = 0; far_Lpt1_found = 0;

        // --- 1. 安全截断近线 ---
        if (Lpt0_found && Lpt0_rpts0s_id < rpts0s_num) {
            // 左近角点还在时，近线只保留到角点为止；
            // 角点之后那段在十字内部通常已经不再代表真正要跟踪的左边界。
            rpts0s_num = Lpt0_rpts0s_id + 1; // 正常截断，保留角点及之前的线
        } else if (blind_patch_active) {
            // 盲补线启动且近角点消失时，直接清空左近线，让后面的 far 链完全接管这侧边界。
            rpts0s_num = 0; // 丢角点，彻底清空近线
        }

        // --- 2. 补线与远线跟踪逻辑 ---
        if (blind_patch_active && far_rpts0s_num > kCrossBlindPatchActivateMinFarPts) {
            // far_start_idx 决定从 far_rpts0s 的哪个位置开始接；
            // 如果远角点已找到，就从远角点处开始更符合“十字另一侧边界”的语义。
            int far_start_idx = (far_Lpt0_found && far_Lpt0_rpts0s_id < far_rpts0s_num) ? far_Lpt0_rpts0s_id : 0;

            // 方案 A：有近端角点，执行线性插值连线
            if (Lpt0_found && rpts0s_num > 0) {
                // start_* 是当前仍可信的左近线末端，end_* 是左远线准备接管的位置；
                // 中间插值段的职责是把“近线终点”和“远线起点”接成一条连续边界。
                float start_x = rpts0s[rpts0s_num - 1][0];
                float start_y = rpts0s[rpts0s_num - 1][1];
                float end_x = far_rpts0s[far_start_idx][0];
                float end_y = far_rpts0s[far_start_idx][1];

                // 步数和两端距离成正比，但仍夹在固定范围内，
                // 防止过短时只插 1 个点出现断层，或过长时把整条数组都耗在盲补线上。
                float dist = sqrtf((end_x - start_x)*(end_x - start_x) + (end_y - start_y)*(end_y - start_y));
                int steps = (int)(dist / 2.0f);
                if (steps < kCrossBlindPatchInterpolationMinSteps) steps = kCrossBlindPatchInterpolationMinSteps;
                if (steps > kCrossBlindPatchInterpolationMaxSteps) steps = kCrossBlindPatchInterpolationMaxSteps;

                for (int i = 1; i <= steps; i++) {
                    if (rpts0s_num >= MT9V03X_HH) break;
                    // 这些写入是在原近线数组 rpts0s 尾部直接生成一段“临时补线”，
                    // 让后续控制和中线生成继续看到一条完整左边界。
                    rpts0s[rpts0s_num][0] = start_x + (end_x - start_x) * i / steps;
                    rpts0s[rpts0s_num][1] = start_y + (end_y - start_y) * i / steps;
                    rpts0s_num++;
                }
            } 
            // 方案 B：无角点，不执行任何插值，rpts0s_num 目前为 0，直接在下一步接入远线

            // 公共步骤：将远线实打实地装入数组
            for (int i = far_start_idx; i < far_rpts0s_num; i++) {
                if (rpts0s_num >= MT9V03X_HH) break;
                // 这一段是真正把左 far 链并入主边线数组；
                // 只要写入完成，后面所有仍读取 rpts0s 的模块就会自然转而跟踪“补好的左线”。
                rpts0s[rpts0s_num][0] = far_rpts0s[i][0];
                rpts0s[rpts0s_num][1] = far_rpts0s[i][1];
                rpts0s_num++;
            }

            if (rpts0s_num > 0) {
                // 下面四个调试量只影响显示，不参与正式控制；
                // 它们用于在上位机上直观看出当前补出来的左边线覆盖了哪一段。
                debug_patch_start_x = rpts0s[0][0]; debug_patch_start_y = rpts0s[0][1];
                debug_patch_end_x = rpts0s[rpts0s_num-1][0]; debug_patch_end_y = rpts0s[rpts0s_num-1][1];
            }
        }
    }
    
    // ==================== 右十字处理 ====================
    else if (cross_type == CROSS_HALF_RIGHT) {
        track_type = 2; // 强制巡右线
        // 右半十字运行时同样每帧重抓右 far 链，保证补线跟当前场景同步。
        cross_farline_R(); 
        const bool right_corner_ok = cross_right_near_corner_geometry_ok();
        
        // 清理左侧残留
        // 进入右半十字后，左侧远线状态不应再影响当前补线决策，因此统一清空。
        far_ipts0_num = 0; far_rpts0_num = 0;
        far_rpts0s_num = 0; far_Lpt0_found = 0;

        // --- 1. 安全截断近线 ---
        if (right_corner_ok && Lpt1_rpts1s_id < rpts1s_num) {
            // 右近角点仍可用时，保留右近线到角点为止，把角点后的不确定区域交给 far 链接管。
            rpts1s_num = Lpt1_rpts1s_id + 1;
        } else if (blind_patch_active) {
            // 右近角点已经不可用且允许盲补时，整条右近线清零，避免旧近线和新 far 链冲突。
            rpts1s_num = 0; 
        }

        // --- 2. 补线与远线跟踪逻辑 ---
        if (blind_patch_active && far_rpts1s_num > kCrossBlindPatchActivateMinFarPts) {
            int far_start_idx = (far_Lpt1_found && far_Lpt1_rpts1s_id < far_rpts1s_num) ? far_Lpt1_rpts1s_id : 0;

            // 方案 A：有近端角点，执行线性插值连线
            if (right_corner_ok && rpts1s_num > 0) {
                // start_* / end_* 的角色和左侧完全对称：把右近线末端平滑接到右远线接管点上。
                float start_x = rpts1s[rpts1s_num - 1][0];
                float start_y = rpts1s[rpts1s_num - 1][1];
                float end_x = far_rpts1s[far_start_idx][0];
                float end_y = far_rpts1s[far_start_idx][1];

                float dist = sqrtf((end_x - start_x)*(end_x - start_x) + (end_y - start_y)*(end_y - start_y));
                int steps = (int)(dist / 2.0f);
                if (steps < kCrossBlindPatchInterpolationMinSteps) steps = kCrossBlindPatchInterpolationMinSteps;
                if (steps > kCrossBlindPatchInterpolationMaxSteps) steps = kCrossBlindPatchInterpolationMaxSteps;

                for (int i = 1; i <= steps; i++) {
                    if (rpts1s_num >= MT9V03X_HH) break;
                    // 插值点直接写回 rpts1s，使右侧主边线在十字内部也保持连续可用。
                    rpts1s[rpts1s_num][0] = start_x + (end_x - start_x) * i / steps;
                    rpts1s[rpts1s_num][1] = start_y + (end_y - start_y) * i / steps;
                    rpts1s_num++;
                }
            }
            // 方案 B：无角点，跳过插值

            // 公共步骤：将远线实打实地装入数组
            for (int i = far_start_idx; i < far_rpts1s_num; i++) {
                if (rpts1s_num >= MT9V03X_HH) break;
                // 这一步刷新的是右主边线数组本体，而不是单独的 far 缓存；
                // 因此对控制模块来说，后续读取到的就是已经补好的右边界。
                rpts1s[rpts1s_num][0] = far_rpts1s[i][0];
                rpts1s[rpts1s_num][1] = far_rpts1s[i][1];
                rpts1s_num++;
            }

            if (rpts1s_num > 0) {
                // 只影响调试显示，用于把当前右侧补线范围可视化出来。
                debug_patch_start_x = rpts1s[0][0]; debug_patch_start_y = rpts1s[0][1];
                debug_patch_end_x = rpts1s[rpts1s_num-1][0]; debug_patch_end_y = rpts1s[rpts1s_num-1][1];
            }
        }
    }
}


// ==================================================================
// [测试工具] 远线射弹探测诊断仪 (Farline Raycast Debugger)
// ==================================================================
// 记录射线可视化坐标，供 image.cpp 调用以在上位机画出射线
int dbg_ray_start_x[2] = {0}, dbg_ray_start_y[2] = {0};
int dbg_ray_end_x[2] = {0}, dbg_ray_end_y[2] = {0};
int dbg_ray_hit_x[2] = {0}, dbg_ray_hit_y[2] = {0};

/**
 * 实现说明：
 * 1. 复现远线射线搜索的起点、方向、边界退出和命中过程，并把关键坐标记录下来。
 * 2. 命中后还会额外试跑一次爬线，判断是射线没有打中还是爬线起点不稳。
 * 注意：该函数主要面向开发调试，日志量较大，不参与正式业务决策。
 * 副作用：会更新全局调试射线坐标并输出诊断日志。
 */
void debug_farline_raycast(int side) {
    // 这里复用正式逻辑里已经求出的 start0/start1，
    // 因而能对“这一帧真正准备使用的射线起点”做完整诊断。
    int start_x = (side == 0) ? start0_x : start1_x;
    int start_y = (side == 0) ? start0_y : start1_y;
    int ipts_num = (side == 0) ? ipts0_num : ipts1_num;
    int (*ipts)[2] = (side == 0) ? ipts0 : ipts1;
    const char* side_str = (side == 0) ? "LEFT" : "RIGHT";

    // 每次调用前清除上一次的命中记录
    dbg_ray_hit_x[side] = 0; dbg_ray_hit_y[side] = 0;

    printf("\n>>> FARLINE RAYCAST DEBUG [%s SIDE] <<<\n", side_str);

    if (start_x <= 0 || start_y <= 0) {
        // 起点本身无效时，说明问题出在“起扫点选择阶段”，
        // 此时继续复现射线搜索没有意义，因此直接返回。
        // printf("[FAIL 1] 错误: 起点无效 (%d, %d)。valid_start 判定失败。\n", start_x, start_y);
        return;
    }

    // 这两组坐标只用于调试可视化，方便 image.cpp 在图上画出射线的实际起点。
    dbg_ray_start_x[side] = start_x;
    dbg_ray_start_y[side] = start_y;

    float nx = 0.0f, ny = -1.0f;
    if (ipts_num > kCrossNearLinePointMinForFlatSearch) {
        int idx_corner = 0;
        float min_dist = 99999.0f;
        // 调试版的法向估计与正式 farline 搜索保持一致，
        // 这样一旦射线偏了，就能确认问题不是“debug 逻辑和正式逻辑不一致”。
        for (int i = 0; i < ipts_num; i++) {
            float dist = (ipts[i][0] - start_x)*(ipts[i][0] - start_x) + (ipts[i][1] - start_y)*(ipts[i][1] - start_y);
            if (dist < min_dist) { min_dist = dist; idx_corner = i; }
        }
        int idx1 = clip(idx_corner + kCrossDirectionIdxNearOffset, 0, ipts_num - 1);
        int idx2 = clip(idx_corner + kCrossDirectionIdxFarOffset, 0, ipts_num - 1);
        if (idx2 - idx1 >= kCrossDirectionMinIndexGap) {
            float dx = ipts[idx2][0] - ipts[idx1][0];
            float dy = ipts[idx2][1] - ipts[idx1][1];
            float len = sqrtf(dx*dx + dy*dy);
            if (len > kCrossDirectionMinVectorLength) {
                nx = -dy / len; ny = dx / len;
                if (ny > 0) { nx = -nx; ny = -ny; } 
            }
        }
        // printf("[INFO] 矢量解算: nx=%.2f, ny=%.2f (从边线点[%d]到[%d]推算)\n", nx, ny, idx1, idx2);
    } else {
        // printf("[INFO] 矢量解算: nx=0.00, ny=-1.00 (边线点不足，使用默认向上矢量)\n");
    }

    int search_limit_y = kCrossRaycastSearchLimitY;
    int hit_k = -1;
    int break_reason = 0; // 0=到达120步上限, 1=撞到图像边界, 2=命中黑线
    int last_x = start_x, last_y = start_y;

    for (int k = 1; k <= kCrossRaycastMaxSteps; k++) {
        int confirm_count = 0;
        for (int i = 0; i < 4; i++) {
            int check_x = start_x + (int)((k + i) * nx);
            int check_y = start_y + (int)((k + i) * ny);
            // last_x/last_y 持续刷新成“最近一次真正检查到的位置”，
            // 这样无论最终是越界、饿死还是命中，日志都能给出问题停在了哪里。
            last_x = check_x; last_y = check_y;

            if (check_y < search_limit_y || check_x < kCrossRawEdgeMarginMin || check_x > MT9V03X_W - kCrossRawEdgeMarginMax) {
                break_reason = 1; break; // 越界
            }
            if (check_local_threshold_cross(&img_raw, check_x, check_y, kCrossLocalThresholdBlockSize, kCrossLocalThresholdClip)) {
                // 继续累计连续命中数，用来复现正式逻辑里“必须连续踩到黑带”的确认机制。
                confirm_count++;
            } else {
                break;
            }
        }
        if (break_reason == 1) break;

        // 左线需要连续4个黑点，右线你的代码里写的是2个
        int confirm_target = (side == 0) ? kCrossLeftRayConfirmCount : kCrossRightRayConfirmCount;
        if (confirm_count >= confirm_target) {
            hit_k = k;
            break_reason = 2;
            break;
        }
    }

    dbg_ray_end_x[side] = last_x;
    dbg_ray_end_y[side] = last_y;

    if (break_reason == 1) {
        // 只影响调试：说明射线方向更可能有问题，而不是阈值太严。
        printf("[FAIL 2] 射线越界: 停在 (%d, %d)。未触发黑线阈值，可能是法向矢量偏离赛道。\n", last_x, last_y);
    } else if (break_reason == 0) {
        // 只影响调试：说明射线始终没遇到足够连续的黑带，常见于十字过宽或阈值整定偏严。
        printf("[FAIL 3] 射线饿死: 跑满120步到达 (%d, %d) 仍未找到黑线。十字路口太宽或阈值(clip_val=8)过严。\n", last_x, last_y);
    } else if (break_reason == 2) {
        int hit_x = start_x + (int)(hit_k * nx);
        int hit_y = start_y + (int)(hit_k * ny);
        // 命中点既保存到调试全局数组，也打印出来，便于上位机和串口日志交叉对照。
        dbg_ray_hit_x[side] = hit_x; dbg_ray_hit_y[side] = hit_y;
        printf("[INFO] 射线命中: 坐标 (%d, %d)！移交底层爬线...\n", hit_x, hit_y);

        // 模拟调用爬线，看是不是因为落点不佳导致爬线暴毙
        int temp_ipts[MT9V03X_HH][2];
        int temp_num = MT9V03X_HH;
        // 这里只是额外做一次只影响调试的试跑，不会把结果写回正式 far_ipts 数组；
        // 作用是把“没打中黑线”和“打中了但爬不起来”这两类问题区分开。
        if (side == 0) findline_lefthand_adaptive(&img_raw, kCrossLocalThresholdBlockSize, 0, hit_x, hit_y, temp_ipts, &temp_num);
        else           findline_righthand_adaptive(&img_raw, kCrossLocalThresholdBlockSize, 0, hit_x, hit_y, temp_ipts, &temp_num);

        if (temp_num < kCrossDebugMinFarlinePoints) {
            printf("[FAIL 4] 爬线暴毙: 起点(%d, %d)仅爬出 %d 个点。原因：射线可能打在了黑线中间而不是边缘，或者打到了噪点块！\n", hit_x, hit_y, temp_num);
        } else {
            printf("[SUCCESS] 远线抓取成功！获取到 %d 个点。\n", temp_num);
        }
    }
    printf("-------------------------------------------\n\n");
}
