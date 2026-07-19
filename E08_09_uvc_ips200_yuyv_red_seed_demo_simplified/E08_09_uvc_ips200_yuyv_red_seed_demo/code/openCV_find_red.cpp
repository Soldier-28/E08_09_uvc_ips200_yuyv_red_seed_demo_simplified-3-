/*
 * 红色目标单帧检测器。
 *
 * 这一文件主要解决“怎么从一帧 YUYV 图里找出可靠的红色目标”：
 * 1. 先做颜色域筛选，得到候选红色像素。
 * 2. 再做连通域、生长、几何约束，排除零碎噪声。
 * 3. 利用赛道边线快照限制搜索范围，尽量只保留赛道内目标。
 * 4. 最终输出红框、IPM 几何、裁剪图和调试信息。
 */

#include "openCV_find_red.hpp"
#include "perf_profile.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace
{
    // 单帧检测过程中使用的固定容量工作区，避免频繁动态分配。
    constexpr int kFrameWidth = MT9V03X_W;
    constexpr int kFrameHeight = MT9V03X_H;

    // 红色目标调参区：HSV 使用 OpenCV 尺度，H=0..179，S/V=0..255。
    constexpr int kRedHueLowMax = 10;
    constexpr int kRedHueHighMin = 170;
    constexpr int kRedSatMin = 80;
    constexpr int kRedValMin = 50;
    constexpr int kTargetAreaMin = 20;
    constexpr int kTargetAreaMax = kFrameWidth * kFrameHeight;
    constexpr float kTargetAspectRatioMin = 1.1f;
    constexpr float kTargetAspectRatioMax = 1000.0f;

    constexpr int kLaneMargin = 10;
    constexpr int kTemporalSearchMarginXMax = 72;
    constexpr int kTemporalSearchMarginYMax = 56;
    constexpr int kQueueCapacity = kFrameWidth * kFrameHeight;
    constexpr float kCropImageWidthExpandRatio = 0.18f;
    constexpr float kCropImageGapRatio = 0.10f;
    constexpr float kCropImageHeightByMarkerHeight = 1.75f;
    constexpr float kCropImageHeightByMarkerWidth = 0.92f;
    constexpr float kCropImageLateralPadMinIpm = 0.22f;
    constexpr float kCropImageGapMinIpm = 0.10f;

    uint16_t g_visit_mask_generation[kFrameHeight][kFrameWidth] = {};
    uint16_t g_visit_generation = 0;
    int g_queue[kQueueCapacity];
    float g_component_ipm_x[kQueueCapacity];
    float g_component_ipm_y[kQueueCapacity];
    const float kFallbackRot[3][3] = {
        {-4.514752f, 0.000000f, 311.440217f},
        {-2.808133f, -0.410035f, 219.285229f},
        {-0.017566f, -0.000000f, 1.000000f},
    };
    const float kFallbackInvRot[3][3] = {
        {-0.221496f, -0.000000f, 68.982803f},
        {-0.563865f, 0.516423f, 62.366294f},
        {-0.003891f, -0.000000f, 1.000000f},
    };

    struct PerfCommitOnExit
    {
        perf_stage_accumulator *acc = nullptr;

        /**
         * 实现说明：
         * 1. 在作用域退出时自动提交当前累计的目标检测性能数据。
         * 2. 使用 RAII 保证提前返回时也不会漏记耗时。
         */
        ~PerfCommitOnExit()
        {
            if (nullptr != acc)
            {
                perf_profile_commit(*acc);
            }
        }
    };

    struct TargetTemporalSeedState
    {
        bool valid = false;
        target_rect_t rect{};
        int miss_frames = 0;
    };

    struct TargetLaneBoundsCache
    {
        bool ready = false;
        std::array<int, kFrameHeight> left_x{};
        std::array<int, kFrameHeight> right_x{};
        std::array<uint8_t, kFrameHeight> left_valid{};
        std::array<uint8_t, kFrameHeight> right_valid{};
        std::array<int, kFrameHeight> left_bound{};
        std::array<int, kFrameHeight> right_bound{};
    };

    TargetTemporalSeedState g_target_temporal_seed_state{};

    /**
     * 实现说明：
     * 1. 将整数限制在指定闭区间。
     * 2. 供像素坐标、宽高和边界值统一复用。
     */
    inline int clamp_int_local(int value, int low, int high)
    {
        return (value < low) ? low : ((value > high) ? high : value);
    }

    /**
     * 实现说明：
     * 1. 将浮点值裁剪到合法范围。
     * 2. 主要用于双线性采样时的坐标保护。
     */
    inline float clamp_float_local(float value, float low, float high)
    {
        return (value < low) ? low : ((value > high) ? high : value);
    }

    /**
     * 实现说明：
     * 1. 返回当前帧目标检测允许扫描到的最底部行。
     * 2. 优先采用赛道快照中的有效底边，否则退回默认目标走廊下界。
     */
    inline int effective_bottom_row_for_target(const TargetDetectorLaneSnapshot *lane_snapshot)
    {
        if (nullptr == lane_snapshot)
        {
            return TARGET_CORRIDOR_Y_BOTTOM;
        }

        return clamp_int_local(
            lane_snapshot->effective_bottom_row,
            TARGET_CORRIDOR_Y_TOP,
            kFrameHeight - 1);
    }

    /**
     * 实现说明：
     * 1. 计算二维向量点积。
     * 2. 用于主轴投影、方向一致性和长度估计。
     */
    inline float point_dot(const target_point2f_t &a, const target_point2f_t &b)
    {
        return a.x * b.x + a.y * b.y;
    }

    /**
     * 实现说明：
     * 1. 逐分量相加两个二维点。
     * 2. 用于组合 IPM 中心和方向偏移。
     */
    inline target_point2f_t point_add(const target_point2f_t &a, const target_point2f_t &b)
    {
        return {a.x + b.x, a.y + b.y};
    }

    /**
     * 实现说明：
     * 1. 求两个二维点的差值。
     * 2. 便于从绝对坐标得到相对向量。
     */
    inline target_point2f_t point_sub(const target_point2f_t &a, const target_point2f_t &b)
    {
        return {a.x - b.x, a.y - b.y};
    }

    /**
     * 实现说明：
     * 1. 将二维向量按标量缩放。
     * 2. 常用于构造矩形边和方向偏移。
     */
    inline target_point2f_t point_scale(const target_point2f_t &a, float scale)
    {
        return {a.x * scale, a.y * scale};
    }

    /**
     * 实现说明：
     * 1. 计算二维向量模长。
     * 2. 后续用于矩形宽高和方向归一化。
     */
    inline float point_norm(const target_point2f_t &a)
    {
        return std::sqrt(point_dot(a, a));
    }

    /**
     * 实现说明：
     * 1. 计算四边形四个点的平均 Y 坐标。
     * 2. 根据上下文推断，主要服务于目标框中心统计或调试信息生成。
     */
    inline float point_average_y(const target_point2f_t pts[4])
    {
        return (pts[0].y + pts[1].y + pts[2].y + pts[3].y) * 0.25f;
    }

    /**
     * 实现说明：
     * 1. 计算四边形四个点的平均 X 坐标。
     * 2. 便于快速得到矩形中心横坐标。
     */
    inline float point_average_x(const target_point2f_t pts[4])
    {
        return (pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25f;
    }

    /**
     * 实现说明：
     * 1. 将向量归一化；若长度过小则退回调用者提供的备用方向。
     * 2. 保证后续几何构造始终有可用单位向量。
     */
    target_point2f_t point_normalize(const target_point2f_t &a, const target_point2f_t &fallback)
    {
        const float norm = point_norm(a);
        if (norm < 1e-4f)
        {
            return fallback;
        }
        return {a.x / norm, a.y / norm};
    }

    /**
     * 实现说明：
     * 1. 计算 YUYV 图像中目标像素对的起始字节偏移。
     * 2. 奇偶像素共享同一对 U/V，因此需要先对齐到偶数列。
     */
    inline int yuyv_pixel_offset(uint32_t stride_bytes, int x, int y)
    {
        return y * static_cast<int>(stride_bytes) + (x & ~1) * 2;
    }

    /**
     * 实现说明：
     * 1. 读取指定像素的亮度 Y 分量。
     * 2. 奇偶像素分别落在像素对中的不同位置。
     */
    inline uint8_t yuyv_pixel_y(const uint8_t *frame_yuyv, uint32_t stride_bytes, int x, int y)
    {
        const int base = yuyv_pixel_offset(stride_bytes, x, y);
        return frame_yuyv[base + ((x & 1) ? 2 : 0)];
    }

    /**
     * 实现说明：
     * 1. 读取指定像素所在像素对的 U 分量。
     * 2. 该值会被相邻两个像素共同使用。
     */
    inline uint8_t yuyv_pixel_u(const uint8_t *frame_yuyv, uint32_t stride_bytes, int x, int y)
    {
        return frame_yuyv[yuyv_pixel_offset(stride_bytes, x, y) + 1];
    }

    /**
     * 实现说明：
     * 1. 读取指定像素所在像素对的 V 分量。
     * 2. 红色判定主要依赖该分量与 U/Y 的差值关系。
     */
    inline uint8_t yuyv_pixel_v(const uint8_t *frame_yuyv, uint32_t stride_bytes, int x, int y)
    {
        return frame_yuyv[yuyv_pixel_offset(stride_bytes, x, y) + 3];
    }

    /**
     * 实现说明：
     * 1. 将整数裁剪为 8 位无符号范围。
     * 2. 用于 YUV 转 RGB 后的颜色分量封顶。
     */
    inline uint8_t clamp_u8_local(int value)
    {
        return static_cast<uint8_t>(clamp_int_local(value, 0, 255));
    }

    /**
     * 实现说明：
     * 1. 将一个 YUV 像素转换成 RGB，再按 OpenCV HSV 尺度判断红色区间。
     * 2. HSV 阈值集中在文件顶部，便于现场根据光照快速调整。
     */
    inline bool is_red_hsv_from_yuv(int yy, int uu_raw, int vv_raw)
    {
        const int uu = uu_raw - 128;
        const int vv = vv_raw - 128;
        const int rr = clamp_int_local(yy + ((359 * vv + 128) >> 8), 0, 255);
        const int gg = clamp_int_local(yy - ((88 * uu + 183 * vv + 128) >> 8), 0, 255);
        const int bb = clamp_int_local(yy + ((454 * uu + 128) >> 8), 0, 255);

        const int max_rgb = std::max(rr, std::max(gg, bb));
        const int min_rgb = std::min(rr, std::min(gg, bb));
        const int delta = max_rgb - min_rgb;
        if (0 == delta)
        {
            return false;
        }

        const int sat = (delta * 255 + max_rgb / 2) / std::max(1, max_rgb);
        const int val = max_rgb;
        if ((sat < kRedSatMin) || (val < kRedValMin))
        {
            return false;
        }

        int hue_deg = 0;
        if (max_rgb == rr)
        {
            hue_deg = (60 * (gg - bb)) / delta;
            if (hue_deg < 0)
            {
                hue_deg += 360;
            }
        }
        else if (max_rgb == gg)
        {
            hue_deg = 120 + (60 * (bb - rr)) / delta;
        }
        else
        {
            hue_deg = 240 + (60 * (rr - gg)) / delta;
        }

        const int hue = clamp_int_local(hue_deg / 2, 0, 179);
        return (hue <= kRedHueLowMax) || (hue >= kRedHueHighMin);
    }

    /**
     * 实现说明：
     * 1. 用 8 位定点权重对四个采样值做双线性混合。
     * 2. 避免在像素级插值时频繁使用浮点运算。
     */
    inline int bilinear_mix_256(int v00, int v10, int v01, int v11, int wx, int wy)
    {
        const int inv_wx = 256 - wx;
        const int inv_wy = 256 - wy;
        const int top = v00 * inv_wx + v10 * wx;
        const int bottom = v01 * inv_wx + v11 * wx;
        return ((top * inv_wy) + (bottom * wy) + 32768) >> 16;
    }

    /**
     * 实现说明：
     * 1. 从 YUYV 帧中取出一个像素的 YUV 值。
     * 2. 转换到 HSV 后使用双红区间判断是否为红色目标像素。
     */
    inline bool is_red_pixel(const uint8_t *frame_yuyv, uint32_t stride_bytes, int x, int y)
    {
        const int yy = yuyv_pixel_y(frame_yuyv, stride_bytes, x, y);
        const int uu = yuyv_pixel_u(frame_yuyv, stride_bytes, x, y);
        const int vv = yuyv_pixel_v(frame_yuyv, stride_bytes, x, y);
        return is_red_hsv_from_yuv(yy, uu, vv);
    }

    /**
     * 实现说明：
     * 1. 在已拿到行指针的情况下快速读取 YUV 并执行 HSV 红色判定。
     * 2. 供逐行种子搜索复用，减少偏移换算开销。
     */
    inline bool is_red_pixel_in_row(const uint8_t *row_ptr, int x)
    {
        const int pair_offset = (x & ~1) * 2;
        const int yy = static_cast<int>(row_ptr[pair_offset + ((x & 1) ? 2 : 0)]);
        const int uu = static_cast<int>(row_ptr[pair_offset + 1]);
        const int vv = static_cast<int>(row_ptr[pair_offset + 3]);
        return is_red_hsv_from_yuv(yy, uu, vv);
    }

    /**
     * 实现说明：
     * 1. 使用透视矩阵把原图坐标映射到鸟瞰图坐标。
     * 2. 分母过小时做保护，避免远点投影数值爆炸。
     */
    target_point2f_t raw_to_ipm(float x, float y, const float rot[3][3])
    {
        float d = rot[2][0] * y + rot[2][1] * x + rot[2][2];
        if (std::fabs(d) < 1e-4f)
        {
            d = (d >= 0.0f) ? 1e-4f : -1e-4f;
        }
        const float ipm_x = (rot[1][0] * y + rot[1][1] * x + rot[1][2]) / d;
        const float ipm_y = (rot[0][0] * y + rot[0][1] * x + rot[0][2]) / d;
        return {ipm_x, ipm_y};
    }

    /**
     * 实现说明：
     * 1. 使用逆透视矩阵把鸟瞰图点反投影回原图。
     * 2. 主要用于把 IPM 中构造出的裁剪框重新落回原始画面。
     */
    target_point2f_t ipm_to_raw(float x, float y, const float inv_rot[3][3])
    {
        float d = inv_rot[2][0] * y + inv_rot[2][1] * x + 1.0f;
        if (std::fabs(d) < 1e-4f)
        {
            d = (d >= 0.0f) ? 1e-4f : -1e-4f;
        }
        const float raw_x = (inv_rot[1][0] * y + inv_rot[1][1] * x + inv_rot[1][2]) / d;
        const float raw_y = (inv_rot[0][0] * y + inv_rot[0][1] * x + inv_rot[0][2]) / d;
        return {raw_x, raw_y};
    }

    /**
     * 实现说明：
     * 1. 在离散赛道边线中寻找最接近指定行的横坐标。
     * 2. 是未使用缓存时的基础按行采样方法。
     */
    bool sample_lane_x(const int pts[][2], int pts_num, int y, int *out_x)
    {
        if ((nullptr == out_x) || (pts_num <= 0))
        {
            return false;
        }

        int best_index = -1;
        int best_abs_dy = 1000000;
        for (int index = 0; index < pts_num; ++index)
        {
            const int dy = std::abs(pts[index][1] - y);
            if (dy < best_abs_dy)
            {
                best_abs_dy = dy;
                best_index = index;
            }
        }

        if (best_index < 0)
        {
            return false;
        }

        *out_x = pts[best_index][0];
        return true;
    }

    /**
     * 实现说明：
     * 1. 为单侧赛道边线建立整帧按行缓存。
     * 2. 后续可快速查询任意行的左右参考位置。
     */
    void build_lane_side_cache(
        const int pts[][2],
        int pts_num,
        std::array<int, kFrameHeight> *x_cache,
        std::array<uint8_t, kFrameHeight> *valid_cache)
    {
        if ((nullptr == x_cache) || (nullptr == valid_cache))
        {
            return;
        }

        x_cache->fill(0);
        valid_cache->fill(0);
        if (pts_num <= 0)
        {
            return;
        }

        for (int y = 0; y < kFrameHeight; ++y)
        {
            int best_index = -1;
            int best_abs_dy = 1000000;
            for (int index = 0; index < pts_num; ++index)
            {
                const int dy = std::abs(pts[index][1] - y);
                if (dy < best_abs_dy)
                {
                    best_abs_dy = dy;
                    best_index = index;
                }
            }

            if (best_index >= 0)
            {
                (*x_cache)[static_cast<size_t>(y)] = pts[best_index][0];
                (*valid_cache)[static_cast<size_t>(y)] = 1U;
            }
        }
    }

    /**
     * 实现说明：
     * 1. 基于赛道快照生成每一行的左右搜索边界。
     * 2. 当两侧边线交叉时会先交换顺序，再扩展安全边距。
     */
    void build_lane_bounds_cache(
        const TargetDetectorLaneSnapshot *lane_snapshot,
        TargetLaneBoundsCache *cache)
    {
        if (nullptr == cache)
        {
            return;
        }

        cache->ready = false;
        cache->left_x.fill(0);
        cache->right_x.fill(kFrameWidth - 1);
        cache->left_valid.fill(0);
        cache->right_valid.fill(0);
        cache->left_bound.fill(0);
        cache->right_bound.fill(kFrameWidth - 1);

        if (nullptr == lane_snapshot)
        {
            cache->ready = true;
            return;
        }

        build_lane_side_cache(
            lane_snapshot->ipts0,
            lane_snapshot->ipts0_num,
            &cache->left_x,
            &cache->left_valid);
        build_lane_side_cache(
            lane_snapshot->ipts1,
            lane_snapshot->ipts1_num,
            &cache->right_x,
            &cache->right_valid);

        for (int y = 0; y < kFrameHeight; ++y)
        {
            int left = cache->left_valid[static_cast<size_t>(y)] ? cache->left_x[static_cast<size_t>(y)] : 0;
            int right =
                cache->right_valid[static_cast<size_t>(y)] ? cache->right_x[static_cast<size_t>(y)] : (kFrameWidth - 1);
            if (cache->left_valid[static_cast<size_t>(y)] &&
                cache->right_valid[static_cast<size_t>(y)] &&
                (left > right))
            {
                const int temp = left;
                left = right;
                right = temp;
            }

            cache->left_bound[static_cast<size_t>(y)] = clamp_int_local(left - kLaneMargin, 0, kFrameWidth - 1);
            cache->right_bound[static_cast<size_t>(y)] = clamp_int_local(right + kLaneMargin, 0, kFrameWidth - 1);
        }

        cache->ready = true;
    }

    /**
     * 实现说明：
     * 1. 从按行缓存中读取指定行的边线横坐标。
     * 2. 若当前行无有效缓存则返回失败。
     */
    bool sample_lane_x_cached(
        const std::array<int, kFrameHeight> &x_cache,
        const std::array<uint8_t, kFrameHeight> &valid_cache,
        int y,
        int *out_x)
    {
        if (nullptr == out_x)
        {
            return false;
        }

        const int clamped_y = clamp_int_local(y, 0, kFrameHeight - 1);
        if (0U == valid_cache[static_cast<size_t>(clamped_y)])
        {
            return false;
        }

        *out_x = x_cache[static_cast<size_t>(clamped_y)];
        return true;
    }

    /**
     * 实现说明：
     * 1. 估计指定扫描行允许搜索红色目标的左右边界。
     * 2. 可优先使用缓存；若缓存不可用，则回退到即时采样赛道边线。
     */
    void estimate_lane_bounds(
        const TargetDetectorLaneSnapshot *lane_snapshot,
        const TargetLaneBoundsCache *lane_bounds_cache,
        int y,
        int *left_bound,
        int *right_bound)
    {
        if ((nullptr != lane_bounds_cache) && lane_bounds_cache->ready)
        {
            const int clamped_y = clamp_int_local(y, 0, kFrameHeight - 1);
            *left_bound = lane_bounds_cache->left_bound[static_cast<size_t>(clamped_y)];
            *right_bound = lane_bounds_cache->right_bound[static_cast<size_t>(clamped_y)];
            return;
        }

        int left = 0;
        int right = kFrameWidth - 1;
        bool left_valid = false;
        bool right_valid = false;

        if (nullptr != lane_snapshot)
        {
            left_valid = sample_lane_x(lane_snapshot->ipts0, lane_snapshot->ipts0_num, y, &left);
            right_valid = sample_lane_x(lane_snapshot->ipts1, lane_snapshot->ipts1_num, y, &right);
        }

        if (!left_valid)
        {
            left = 0;
        }
        if (!right_valid)
        {
            right = kFrameWidth - 1;
        }

        if (left_valid && right_valid && (left > right))
        {
            const int temp = left;
            left = right;
            right = temp;
        }

        *left_bound = clamp_int_local(left - kLaneMargin, 0, kFrameWidth - 1);
        *right_bound = clamp_int_local(right + kLaneMargin, 0, kFrameWidth - 1);
    }

    /**
     * 实现说明：
     * 1. 根据赛道近端和远端中心线位置估计车辆在 IPM 中的前进方向。
     * 2. 该方向会参与目标主轴对齐，使裁剪框与赛道走势保持一致。
     */
    target_point2f_t estimate_forward_dir_ipm(
        const TargetDetectorLaneSnapshot *lane_snapshot,
        const TargetLaneBoundsCache *lane_bounds_cache,
        int marker_center_x,
        int marker_center_y)
    {
        if (nullptr == lane_snapshot)
        {
            return {0.0f, -1.0f};
        }

        const int corridor_bottom = effective_bottom_row_for_target(lane_snapshot);
        const int y_near = clamp_int_local(marker_center_y + 10, TARGET_CORRIDOR_Y_TOP, corridor_bottom);
        const int y_far = clamp_int_local(marker_center_y - 10, TARGET_CORRIDOR_Y_TOP, corridor_bottom);
        int x_near = marker_center_x;
        int x_far = marker_center_x;

        int left_near = 0;
        int right_near = 0;
        int left_far = 0;
        int right_far = 0;
        const bool near_left_valid =
            ((nullptr != lane_bounds_cache) && lane_bounds_cache->ready) ? sample_lane_x_cached(lane_bounds_cache->left_x, lane_bounds_cache->left_valid, y_near, &left_near) : sample_lane_x(lane_snapshot->ipts0, lane_snapshot->ipts0_num, y_near, &left_near);
        const bool near_right_valid =
            ((nullptr != lane_bounds_cache) && lane_bounds_cache->ready) ? sample_lane_x_cached(lane_bounds_cache->right_x, lane_bounds_cache->right_valid, y_near, &right_near) : sample_lane_x(lane_snapshot->ipts1, lane_snapshot->ipts1_num, y_near, &right_near);
        const bool far_left_valid =
            ((nullptr != lane_bounds_cache) && lane_bounds_cache->ready) ? sample_lane_x_cached(lane_bounds_cache->left_x, lane_bounds_cache->left_valid, y_far, &left_far) : sample_lane_x(lane_snapshot->ipts0, lane_snapshot->ipts0_num, y_far, &left_far);
        const bool far_right_valid =
            ((nullptr != lane_bounds_cache) && lane_bounds_cache->ready) ? sample_lane_x_cached(lane_bounds_cache->right_x, lane_bounds_cache->right_valid, y_far, &right_far) : sample_lane_x(lane_snapshot->ipts1, lane_snapshot->ipts1_num, y_far, &right_far);

        if (near_left_valid && near_right_valid)
        {
            x_near = (left_near + right_near) / 2;
        }
        if (far_left_valid && far_right_valid)
        {
            x_far = (left_far + right_far) / 2;
        }

        target_point2f_t near_ipm = raw_to_ipm(static_cast<float>(x_near), static_cast<float>(y_near), lane_snapshot->rot);
        target_point2f_t far_ipm = raw_to_ipm(static_cast<float>(x_far), static_cast<float>(y_far), lane_snapshot->rot);
        return point_normalize(point_sub(far_ipm, near_ipm), {0.0f, -1.0f});
    }

    /**
     * 实现说明：
     * 1. 清空调试导出结构中的 LAB 赛道剖面信息。
     * 2. 保证本帧检测不会混入上一帧残留的边界采样数据。
     */
    void reset_debug_export(TargetDetectorDebugExport *debug_export)
    {
        if (nullptr == debug_export)
        {
            return;
        }
        debug_export->lab_lane_profile_y = 0;
        debug_export->lab_lane_profile_h = 0;
        std::memset(debug_export->lab_lane_left, 0, sizeof(debug_export->lab_lane_left));
        std::memset(debug_export->lab_lane_right, 0, sizeof(debug_export->lab_lane_right));
    }

    /**
     * 实现说明：
     * 1. 清空全局红色掩码缓冲。
     * 2. 当前版本不额外写回 `debug_export`，只维护共享显示状态。
     */
    void clear_mask_export(TargetDetectorDebugExport *debug_export)
    {
        std::memset(final_cv_mask, 0, sizeof(final_cv_mask));
        static_cast<void>(debug_export);
    }

    /**
     * 实现说明：
     * 1. 根据上下文推断，这里原本计划把掩码复制到调试导出结构。
     * 2. 现在保留为空实现，仅维持接口稳定。
     */
    void copy_mask_export(TargetDetectorDebugExport *debug_export)
    {
        static_cast<void>(debug_export);
    }

    /**
     * 实现说明：
     * 1. 为本帧 BFS 访问标记生成新的代号。
     * 2. 通过代号轮换避免每次检测都整图清零访问数组。
     */
    uint16_t begin_visit_generation()
    {
        ++g_visit_generation;
        if (0U == g_visit_generation)
        {
            std::memset(g_visit_mask_generation, 0, sizeof(g_visit_mask_generation));
            g_visit_generation = 1U;
        }
        return g_visit_generation;
    }

    /**
     * 实现说明：
     * 1. 在给定窗口内自底向上寻找第一个红色像素，作为目标区域生长种子。
     * 2. 搜索过程会叠加赛道走廊边界，尽量把候选限制在车道内部。
     */
    bool find_seed_pixel_in_window(
        const uint8_t *frame_yuyv,
        uint32_t frame_stride_bytes,
        const TargetDetectorLaneSnapshot *lane_snapshot,
        const TargetLaneBoundsCache *lane_bounds_cache,
        int search_left,
        int search_right,
        int search_top,
        int search_bottom,
        int *seed_y,
        int *seed_x)
    {
        if ((nullptr == seed_y) || (nullptr == seed_x))
        {
            return false;
        }

        const int corridor_bottom = effective_bottom_row_for_target(lane_snapshot);
        const int clamped_left = clamp_int_local(search_left, 0, kFrameWidth - 1);
        const int clamped_right = clamp_int_local(search_right, 0, kFrameWidth - 1);
        const int clamped_top = clamp_int_local(search_top, TARGET_CORRIDOR_Y_TOP, corridor_bottom);
        const int clamped_bottom = clamp_int_local(search_bottom, TARGET_CORRIDOR_Y_TOP, corridor_bottom);
        if ((clamped_left > clamped_right) || (clamped_top > clamped_bottom))
        {
            return false;
        }

        for (int y = clamped_bottom; y >= clamped_top; --y)
        {
            const uint8_t *row_ptr = frame_yuyv + static_cast<size_t>(y) * frame_stride_bytes;
            int lane_left = 0;
            int lane_right = kFrameWidth - 1;
            estimate_lane_bounds(lane_snapshot, lane_bounds_cache, y, &lane_left, &lane_right);
            lane_left = std::max(lane_left, clamped_left);
            lane_right = std::min(lane_right, clamped_right);
            if (lane_left > lane_right)
            {
                continue;
            }

            for (int x = lane_left; x <= lane_right; ++x)
            {
                if (is_red_pixel_in_row(row_ptr, x))
                {
                    *seed_y = y;
                    *seed_x = x;
                    return true;
                }
            }
        }

        return false;
    }

    /**
     * 实现说明：
     * 1. 把连通域像素写入全局掩码图。
     * 2. 主要服务于上位机调试可视化。
     */
    void mark_component_mask(int x, int y)
    {
        if ((x >= 0) && (x < kFrameWidth) && (y >= 0) && (y < kFrameHeight))
        {
            final_cv_mask[y][x] = 255;
        }
    }

    /**
     * 实现说明：
     * 1. 从单行 YUYV 数据里解析某个像素的 Y/U/V 分量。
     * 2. 供双线性采样流程复用，减少重复代码。
     */
    inline void load_yuyv_pixel_from_row(const uint8_t *row_ptr, int x, int *yy, int *uu, int *vv)
    {
        const int pair_offset = (x & ~1) * 2;
        *yy = static_cast<int>(row_ptr[pair_offset + ((x & 1) ? 2 : 0)]);
        *uu = static_cast<int>(row_ptr[pair_offset + 1]);
        *vv = static_cast<int>(row_ptr[pair_offset + 3]);
    }

    /**
     * 实现说明：
     * 1. 对原始 YUYV 图像执行双线性插值采样，并直接转换成 RGB。
     * 2. 采样坐标会被裁剪到有效画面范围，适合 ROI 透视展开。
     */
    void sample_yuyv_rgb_bilinear(
        const uint8_t *frame_yuyv,
        uint32_t stride_bytes,
        float sample_x,
        float sample_y,
        uint8_t *dst_rgb)
    {
        const float x = clamp_float_local(sample_x, 0.0f, static_cast<float>(kFrameWidth - 1));
        const float y = clamp_float_local(sample_y, 0.0f, static_cast<float>(kFrameHeight - 1));
        const int x0 = clamp_int_local(static_cast<int>(x), 0, kFrameWidth - 1);
        const int y0 = clamp_int_local(static_cast<int>(y), 0, kFrameHeight - 1);
        const int x1 = clamp_int_local(x0 + 1, 0, kFrameWidth - 1);
        const int y1 = clamp_int_local(y0 + 1, 0, kFrameHeight - 1);
        const int wx = clamp_int_local(
            static_cast<int>((x - static_cast<float>(x0)) * 256.0f + 0.5f),
            0,
            256);
        const int wy = clamp_int_local(
            static_cast<int>((y - static_cast<float>(y0)) * 256.0f + 0.5f),
            0,
            256);

        const uint8_t *row0 = frame_yuyv + static_cast<size_t>(y0) * stride_bytes;
        const uint8_t *row1 = frame_yuyv + static_cast<size_t>(y1) * stride_bytes;
        int y00 = 0;
        int u00 = 0;
        int v00 = 0;
        int y10 = 0;
        int u10 = 0;
        int v10 = 0;
        int y01 = 0;
        int u01 = 0;
        int v01 = 0;
        int y11 = 0;
        int u11 = 0;
        int v11 = 0;
        load_yuyv_pixel_from_row(row0, x0, &y00, &u00, &v00);
        load_yuyv_pixel_from_row(row0, x1, &y10, &u10, &v10);
        load_yuyv_pixel_from_row(row1, x0, &y01, &u01, &v01);
        load_yuyv_pixel_from_row(row1, x1, &y11, &u11, &v11);

        const int yy = bilinear_mix_256(
            y00,
            y10,
            y01,
            y11,
            wx,
            wy);
        const int uu = bilinear_mix_256(
                           u00,
                           u10,
                           u01,
                           u11,
                           wx,
                           wy) -
                       128;
        const int vv = bilinear_mix_256(
                           v00,
                           v10,
                           v01,
                           v11,
                           wx,
                           wy) -
                       128;

        dst_rgb[0] = clamp_u8_local(yy + ((359 * vv + 128) >> 8));
        dst_rgb[1] = clamp_u8_local(yy - ((88 * uu + 183 * vv + 128) >> 8));
        dst_rgb[2] = clamp_u8_local(yy + ((454 * uu + 128) >> 8));
    }

    /**
     * 实现说明：
     * 1. 将原图中的目标四边形区域展开成规则矩形 RGB 图像。
     * 2. 每个输出像素沿左右边界线性插值后，再回到原图做双线性采样。
     */
    void sample_quad_to_rgb(
        const uint8_t *frame_yuyv,
        uint32_t stride_bytes,
        const target_point2f_t quad[4],
        int output_width,
        int output_height,
        uint8_t *dst_rgb)
    {
        if ((nullptr == dst_rgb) || (output_width <= 1) || (output_height <= 1))
        {
            return;
        }

        const float inv_output_h = 1.0f / static_cast<float>(output_height - 1);
        const float inv_output_w = 1.0f / static_cast<float>(output_width - 1);
        for (int dy = 0; dy < output_height; ++dy)
        {
            const float ty = static_cast<float>(dy) * inv_output_h;
            const float left_x = quad[0].x + (quad[3].x - quad[0].x) * ty;
            const float left_y = quad[0].y + (quad[3].y - quad[0].y) * ty;
            const float right_x = quad[1].x + (quad[2].x - quad[1].x) * ty;
            const float right_y = quad[1].y + (quad[2].y - quad[1].y) * ty;
            const float step_x = (right_x - left_x) * inv_output_w;
            const float step_y = (right_y - left_y) * inv_output_w;
            float sample_x = left_x;
            float sample_y = left_y;
            uint8_t *dst_row = &dst_rgb[static_cast<size_t>(dy) * output_width * 3U];
            for (int dx = 0; dx < output_width; ++dx)
            {
                sample_yuyv_rgb_bilinear(
                    frame_yuyv,
                    stride_bytes,
                    sample_x,
                    sample_y,
                    dst_row);
                sample_x += step_x;
                sample_y += step_y;
                dst_row += 3;
            }
        }
    }

    /**
     * 实现说明：
     * 1. 对目标裁剪图做轻量锐化，提升边缘和字符纹理。
     * 2. 使用线程局部缓存保存输入副本，避免边写边读相互污染。
     */
    void sharpen_rgb_patch(uint8_t *rgb_data, int width, int height)
    {
        if ((nullptr == rgb_data) || (width < 3) || (height < 3))
        {
            return;
        }

        constexpr size_t kSharpenBufferBytes = static_cast<size_t>(TARGET_CROP_SIZE) * TARGET_CROP_SIZE * 3U;
        static thread_local std::array<uint8_t, kSharpenBufferBytes> source{};
        const size_t pixel_bytes = static_cast<size_t>(width) * height * 3U;
        std::memcpy(source.data(), rgb_data, pixel_bytes);
        const int row_stride = width * 3;

        for (int y = 1; y < (height - 1); ++y)
        {
            const uint8_t *src_prev = source.data() + (y - 1) * row_stride;
            const uint8_t *src_curr = source.data() + y * row_stride;
            const uint8_t *src_next = source.data() + (y + 1) * row_stride;
            uint8_t *dst_curr = rgb_data + y * row_stride;
            for (int x = 1; x < (width - 1); ++x)
            {
                const int pixel_offset = x * 3;
                for (int channel = 0; channel < 3; ++channel)
                {
                    const int center = static_cast<int>(src_curr[pixel_offset + channel]);
                    const int left = static_cast<int>(src_curr[pixel_offset + channel - 3]);
                    const int right = static_cast<int>(src_curr[pixel_offset + channel + 3]);
                    const int up = static_cast<int>(src_prev[pixel_offset + channel]);
                    const int down = static_cast<int>(src_next[pixel_offset + channel]);
                    const int blur = (center * 4 + left + right + up + down) / 8;
                    const int sharpened = center + ((center - blur) * 3) / 2;
                    dst_curr[pixel_offset + channel] = clamp_u8_local(sharpened);
                }
            }
        }
    }
}

uint8_t final_cv_mask[240][320] = {0};

/**
 * 实现说明：
 * 1. 完成单帧红色目标检测，包括种子搜索、连通域扩张、IPM 几何拟合和可选 ROI 裁剪。
 * 2. 优先围绕上一帧结果做局部搜索，失败后再回退到整条目标走廊的全局扫描。
 * 3. 检测成功后会同步刷新时序跟踪状态、调试字段和目标裁剪图。
 * 副作用：
 * 会更新 `final_cv_mask` 与全局时序种子缓存。
 */
Red_Target_t Find_Target_Board_From_YUYV(
    const uint8_t *frame_yuyv,
    size_t frame_yuyv_size,
    uint32_t frame_stride_bytes,
    uint32_t frame_width,
    uint32_t frame_height,
    const TargetDetectorLaneSnapshot *lane_snapshot,
    TargetDetectorDebugExport *debug_export,
    bool generate_target_roi)
{
    using steady_clock = std::chrono::steady_clock;

    perf_stage_accumulator perf_acc{};
    PerfCommitOnExit perf_commit{&perf_acc};
    Red_Target_t result{};
    result.debug_fail_code = TARGET_DEBUG_FAIL_NO_RED_SEED;
    result.target_roi_width = TARGET_CROP_SIZE;
    result.target_roi_height = TARGET_CROP_SIZE;
    result.debug_temporal_valid = g_target_temporal_seed_state.valid ? 1 : 0;
    result.debug_temporal_miss_frames = g_target_temporal_seed_state.miss_frames;
    clear_mask_export(debug_export);
    reset_debug_export(debug_export);

    if ((nullptr == frame_yuyv) ||
        (frame_width != static_cast<uint32_t>(kFrameWidth)) ||
        (frame_height != static_cast<uint32_t>(kFrameHeight)) ||
        (frame_stride_bytes < static_cast<uint32_t>(kFrameWidth * 2)) ||
        (frame_yuyv_size < static_cast<size_t>(frame_stride_bytes) * frame_height))
    {
        result.debug_fail_code = TARGET_DEBUG_FAIL_INVALID_CROP;
        return result;
    }

    int seed_y = -1;
    int seed_x = -1;
    bool seed_from_no_lane_fallback = false;
    const int corridor_bottom = effective_bottom_row_for_target(lane_snapshot);
    TargetLaneBoundsCache lane_bounds_cache{};
    build_lane_bounds_cache(lane_snapshot, &lane_bounds_cache);

    const auto seed_search_begin = steady_clock::now();
    if (g_target_temporal_seed_state.valid)
    {
        const target_rect_t &prev_rect = g_target_temporal_seed_state.rect;
        const int roi_margin_x =
            std::min(kTemporalSearchMarginXMax, std::max(24, prev_rect.width * 2));
        const int roi_margin_y =
            std::min(kTemporalSearchMarginYMax, std::max(20, prev_rect.height * 2));
        const int search_left = prev_rect.x - roi_margin_x;
        const int search_right = prev_rect.x + prev_rect.width - 1 + roi_margin_x;
        const int search_top = prev_rect.y - roi_margin_y;
        const int search_bottom = prev_rect.y + prev_rect.height - 1 + roi_margin_y;
        result.debug_search_roi_x = clamp_int_local(search_left, 0, kFrameWidth - 1);
        result.debug_search_roi_w =
            clamp_int_local(search_right, 0, kFrameWidth - 1) - result.debug_search_roi_x + 1;
        find_seed_pixel_in_window(
            frame_yuyv,
            frame_stride_bytes,
            lane_snapshot,
            &lane_bounds_cache,
            search_left,
            search_right,
            search_top,
            search_bottom,
            &seed_y,
            &seed_x);
    }

    if (seed_y < 0)
    {
        result.debug_search_roi_x = 0;
        result.debug_search_roi_w = kFrameWidth;
        find_seed_pixel_in_window(
            frame_yuyv,
            frame_stride_bytes,
            lane_snapshot,
            &lane_bounds_cache,
            0,
            kFrameWidth - 1,
            TARGET_CORRIDOR_Y_TOP,
            corridor_bottom,
            &seed_y,
            &seed_x);
    }

    // 近距离兜底：目标板太大时会超出车道边界，前两次搜索被 lane_bounds 裁剪
    // 导致找不到种子或连通域被切碎。这里再做一次不限制车道边界的全局搜索。
    if (seed_y < 0)
    {
        find_seed_pixel_in_window(
            frame_yuyv,
            frame_stride_bytes,
            nullptr,  // 不传 lane_snapshot，强制 estimate_lane_bounds 返回全宽
            nullptr,  // 不传 lane_bounds_cache
            0,
            kFrameWidth - 1,
            TARGET_CORRIDOR_Y_TOP,
            corridor_bottom,
            &seed_y,
            &seed_x);
        if (seed_y >= 0)
        {
            seed_from_no_lane_fallback = true;
        }
    }
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_TARGET_SEED_SEARCH,
        std::chrono::duration<double, std::milli>(steady_clock::now() - seed_search_begin).count());

    if (seed_y < 0)
    {
        g_target_temporal_seed_state.valid = false;
        g_target_temporal_seed_state.miss_frames += 1;
        result.debug_temporal_valid = 0;
        result.debug_temporal_miss_frames = g_target_temporal_seed_state.miss_frames;
        copy_mask_export(debug_export);
        return result;
    }

    const auto bfs_begin = steady_clock::now();
    const uint16_t visit_generation = begin_visit_generation();
    int queue_head = 0;
    int queue_tail = 0;
    g_visit_mask_generation[seed_y][seed_x] = visit_generation;
    g_queue[queue_tail++] = seed_y * kFrameWidth + seed_x;

    int min_x = kFrameWidth - 1;
    int max_x = 0;
    int min_y = kFrameHeight - 1;
    int max_y = 0;
    int pixel_count = 0;
    double sum_ipm_x = 0.0;
    double sum_ipm_y = 0.0;

    const float (*rot_matrix)[3] = (nullptr != lane_snapshot) ? lane_snapshot->rot : kFallbackRot;
    const float (*inv_rot_matrix)[3] = (nullptr != lane_snapshot) ? lane_snapshot->inv_rot : kFallbackInvRot;

    while (queue_head < queue_tail)
    {
        const int packed = g_queue[queue_head++];
        const int x = packed % kFrameWidth;
        const int y = packed / kFrameWidth;
        const int component_index = pixel_count;

        min_x = std::min(min_x, x);
        max_x = std::max(max_x, x);
        min_y = std::min(min_y, y);
        max_y = std::max(max_y, y);
        mark_component_mask(x, y);

        const target_point2f_t ipm_pt =
            raw_to_ipm(static_cast<float>(x), static_cast<float>(y), rot_matrix);
        g_component_ipm_x[component_index] = ipm_pt.x;
        g_component_ipm_y[component_index] = ipm_pt.y;
        sum_ipm_x += ipm_pt.x;
        sum_ipm_y += ipm_pt.y;
        ++pixel_count;

        const int nx[4] = {x - 1, x + 1, x, x};
        const int ny[4] = {y, y, y - 1, y + 1};
        for (int index = 0; index < 4; ++index)
        {
            const int px = nx[index];
            const int py = ny[index];
            if ((px < 0) || (px >= kFrameWidth) || (py < TARGET_CORRIDOR_Y_TOP) || (py > corridor_bottom))
            {
                continue;
            }
            if (!seed_from_no_lane_fallback && lane_bounds_cache.ready)
            {
                const size_t lane_row = static_cast<size_t>(py);
                if ((px < lane_bounds_cache.left_bound[lane_row]) ||
                    (px > lane_bounds_cache.right_bound[lane_row]))
                {
                    continue;
                }
            }
            if (g_visit_mask_generation[py][px] == visit_generation)
            {
                continue;
            }
            if (!is_red_pixel(frame_yuyv, frame_stride_bytes, px, py))
            {
                continue;
            }
            g_visit_mask_generation[py][px] = visit_generation;
            if (queue_tail < kQueueCapacity)
            {
                g_queue[queue_tail++] = py * kFrameWidth + px;
            }
        }
    }
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_TARGET_COMPONENT_BFS,
        std::chrono::duration<double, std::milli>(steady_clock::now() - bfs_begin).count());

    result.debug_raw_mask_pixels = pixel_count;
    result.debug_mask_pixels = pixel_count;
    result.debug_candidate_count = (pixel_count > 0) ? 1 : 0;
    result.debug_contour_count = (pixel_count > 0) ? 1 : 0;
    result.debug_roi_pixel_count = pixel_count;

    if ((pixel_count < kTargetAreaMin) || (pixel_count > kTargetAreaMax))
    {
        g_target_temporal_seed_state.valid = false;
        g_target_temporal_seed_state.miss_frames += 1;
        result.debug_temporal_valid = 0;
        result.debug_temporal_miss_frames = g_target_temporal_seed_state.miss_frames;
        result.debug_fail_code = TARGET_DEBUG_FAIL_COMPONENT_TOO_SMALL;
        copy_mask_export(debug_export);
        return result;
    }

    const int component_width = max_x - min_x + 1;
    const int component_height = max_y - min_y + 1;
    const float component_ratio =
        static_cast<float>(std::max(component_width, component_height)) /
        static_cast<float>(std::max(1, std::min(component_width, component_height)));
    if ((component_ratio < kTargetAspectRatioMin) || (component_ratio > kTargetAspectRatioMax))
    {
        g_target_temporal_seed_state.valid = false;
        g_target_temporal_seed_state.miss_frames += 1;
        result.debug_temporal_valid = 0;
        result.debug_temporal_miss_frames = g_target_temporal_seed_state.miss_frames;
        result.debug_fail_code = TARGET_DEBUG_FAIL_COMPONENT_TOO_SMALL;
        result.debug_rotated_body_rejected = 1;
        result.debug_rotated_body_area_ratio = component_ratio;
        copy_mask_export(debug_export);
        return result;
    }

    result.found = true;
    result.debug_fail_code = TARGET_DEBUG_FAIL_NONE;
    result.red_rect.x = min_x;
    result.red_rect.y = min_y;
    result.red_rect.width = component_width;
    result.red_rect.height = component_height;
    result.lab_roi = {0, 0, kFrameWidth, corridor_bottom + 1};
    result.max_area = static_cast<double>(pixel_count);
    result.max_width = result.red_rect.width;
    result.max_ratio =
        static_cast<float>(result.red_rect.width) /
        static_cast<float>(std::max(1, result.red_rect.height));

    const target_point2f_t ipm_center = {
        static_cast<float>(sum_ipm_x / pixel_count),
        static_cast<float>(sum_ipm_y / pixel_count)};

    const auto pca_begin = steady_clock::now();
    double cov_xx = 0.0;
    double cov_xy = 0.0;
    double cov_yy = 0.0;
    for (int index = 0; index < pixel_count; ++index)
    {
        const double dx = static_cast<double>(g_component_ipm_x[index] - ipm_center.x);
        const double dy = static_cast<double>(g_component_ipm_y[index] - ipm_center.y);
        cov_xx += dx * dx;
        cov_xy += dx * dy;
        cov_yy += dy * dy;
    }

    const float theta = 0.5f * std::atan2(
                                   static_cast<float>(2.0 * cov_xy),
                                   static_cast<float>(cov_xx - cov_yy + 1e-9));
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_TARGET_PCA,
        std::chrono::duration<double, std::milli>(steady_clock::now() - pca_begin).count());

    const auto geometry_begin = steady_clock::now();
    const float raw_center_x = static_cast<float>(result.red_rect.x + result.red_rect.width * 0.5f);
    const float raw_center_y = static_cast<float>(result.red_rect.y + result.red_rect.height * 0.5f);
    target_point2f_t forward_dir = estimate_forward_dir_ipm(
        lane_snapshot,
        &lane_bounds_cache,
        static_cast<int>(raw_center_x),
        static_cast<int>(raw_center_y));
    target_point2f_t lane_lateral = {-forward_dir.y, forward_dir.x};

    target_point2f_t major_dir = {std::cos(theta), std::sin(theta)};
    if (point_dot(major_dir, lane_lateral) < 0.0f)
    {
        major_dir = point_scale(major_dir, -1.0f);
    }
    major_dir = point_normalize(major_dir, lane_lateral);

    target_point2f_t minor_dir = {-major_dir.y, major_dir.x};
    if (point_dot(minor_dir, forward_dir) < 0.0f)
    {
        minor_dir = point_scale(minor_dir, -1.0f);
    }
    minor_dir = point_normalize(minor_dir, forward_dir);

    float min_major = 1e9f;
    float max_major = -1e9f;
    float min_minor = 1e9f;
    float max_minor = -1e9f;
    for (int index = 0; index < pixel_count; ++index)
    {
        const target_point2f_t rel = {
            g_component_ipm_x[index] - ipm_center.x,
            g_component_ipm_y[index] - ipm_center.y};
        const float major_proj = point_dot(rel, major_dir);
        const float minor_proj = point_dot(rel, minor_dir);
        min_major = std::min(min_major, major_proj);
        max_major = std::max(max_major, major_proj);
        min_minor = std::min(min_minor, minor_proj);
        max_minor = std::max(max_minor, minor_proj);
    }
    const float marker_min_major = min_major;
    const float marker_max_major = max_major;
    const float marker_min_minor = min_minor;
    const float marker_max_minor = max_minor;

    const target_point2f_t ipm_top_left = point_add(
        ipm_center,
        point_add(point_scale(major_dir, marker_min_major), point_scale(minor_dir, marker_max_minor)));
    const target_point2f_t ipm_top_right = point_add(
        ipm_center,
        point_add(point_scale(major_dir, marker_max_major), point_scale(minor_dir, marker_max_minor)));
    const target_point2f_t ipm_bottom_right = point_add(
        ipm_center,
        point_add(point_scale(major_dir, marker_max_major), point_scale(minor_dir, marker_min_minor)));
    const target_point2f_t ipm_bottom_left = point_add(
        ipm_center,
        point_add(point_scale(major_dir, marker_min_major), point_scale(minor_dir, marker_min_minor)));

    const target_point2f_t ipm_bottom_center = point_scale(point_add(ipm_bottom_left, ipm_bottom_right), 0.5f);
    const target_point2f_t ipm_top_center = point_scale(point_add(ipm_top_left, ipm_top_right), 0.5f);

    const float marker_width_ipm = std::max(4.0f, point_norm(point_sub(ipm_top_right, ipm_top_left)));
    const float marker_height_ipm = std::max(2.0f, point_norm(point_sub(ipm_top_center, ipm_bottom_center)));

    const target_point2f_t marker_ipm_pts[4] = {
        ipm_top_left,
        ipm_top_right,
        ipm_bottom_right,
        ipm_bottom_left,
    };
    target_point2f_t marker_raw_pts[4];
    for (int index = 0; index < 4; ++index)
    {
        marker_raw_pts[index] = ipm_to_raw(marker_ipm_pts[index].x, marker_ipm_pts[index].y, inv_rot_matrix);
    }

    float marker_min_raw_x = marker_raw_pts[0].x;
    float marker_max_raw_x = marker_raw_pts[0].x;
    float marker_min_raw_y = marker_raw_pts[0].y;
    float marker_max_raw_y = marker_raw_pts[0].y;
    for (int index = 1; index < 4; ++index)
    {
        marker_min_raw_x = std::min(marker_min_raw_x, marker_raw_pts[index].x);
        marker_max_raw_x = std::max(marker_max_raw_x, marker_raw_pts[index].x);
        marker_min_raw_y = std::min(marker_min_raw_y, marker_raw_pts[index].y);
        marker_max_raw_y = std::max(marker_max_raw_y, marker_raw_pts[index].y);
    }
    result.red_rect.x = clamp_int_local(static_cast<int>(std::floor(marker_min_raw_x)), 0, kFrameWidth - 1);
    result.red_rect.y = clamp_int_local(static_cast<int>(std::floor(marker_min_raw_y)), 0, kFrameHeight - 1);
    result.red_rect.width = std::max(
        1,
        clamp_int_local(static_cast<int>(std::ceil(marker_max_raw_x)), 0, kFrameWidth - 1) - result.red_rect.x + 1);
    result.red_rect.height = std::max(
        1,
        clamp_int_local(static_cast<int>(std::ceil(marker_max_raw_y)), 0, kFrameHeight - 1) - result.red_rect.y + 1);

    result.ipm_corners[0] = ipm_top_left;
    result.ipm_corners[1] = ipm_top_right;
    result.ipm_corners[2] = ipm_bottom_right;
    result.ipm_corners[3] = ipm_bottom_left;

    const float crop_major_pad = std::max(
        kCropImageLateralPadMinIpm,
        marker_width_ipm * kCropImageWidthExpandRatio);
    const float crop_gap_minor = std::max(
        kCropImageGapMinIpm,
        marker_height_ipm * kCropImageGapRatio);
    const float crop_height_ipm = std::max(
        marker_height_ipm * kCropImageHeightByMarkerHeight,
        marker_width_ipm * kCropImageHeightByMarkerWidth);

    const float crop_min_major = marker_min_major - crop_major_pad;
    const float crop_max_major = marker_max_major + crop_major_pad;
    const float crop_bottom_minor = marker_max_minor + crop_gap_minor;
    const float crop_top_minor = crop_bottom_minor + crop_height_ipm;

    result.crop_ipm_pts[0] = point_add(
        ipm_center,
        point_add(point_scale(major_dir, crop_min_major), point_scale(minor_dir, crop_top_minor)));
    result.crop_ipm_pts[1] = point_add(
        ipm_center,
        point_add(point_scale(major_dir, crop_max_major), point_scale(minor_dir, crop_top_minor)));
    result.crop_ipm_pts[2] = point_add(
        ipm_center,
        point_add(point_scale(major_dir, crop_max_major), point_scale(minor_dir, crop_bottom_minor)));
    result.crop_ipm_pts[3] = point_add(
        ipm_center,
        point_add(point_scale(major_dir, crop_min_major), point_scale(minor_dir, crop_bottom_minor)));

    for (int index = 0; index < 4; ++index)
    {
        result.trap_pts[index] = ipm_to_raw(
            result.crop_ipm_pts[index].x,
            result.crop_ipm_pts[index].y,
            inv_rot_matrix);
    }

    result.debug_left_candidate_score = 0.0f;
    result.debug_right_candidate_score = 0.0f;
    result.debug_crop_side = 0;
    result.debug_refined_best_score = static_cast<float>(pixel_count);
    result.debug_refine_stage = 1;
    result.target_roi_width = TARGET_CROP_SIZE;
    result.target_roi_height = static_cast<uint16_t>(clamp_int_local(
        static_cast<int>(std::lround(
            static_cast<float>(TARGET_CROP_SIZE) *
            (crop_height_ipm / std::max(1e-3f, crop_max_major - crop_min_major)))),
        16,
        TARGET_CROP_SIZE));
    perf_stage_accumulator_add(
        perf_acc,
        PERF_STAGE_TARGET_GEOMETRY,
        std::chrono::duration<double, std::milli>(steady_clock::now() - geometry_begin).count());

    if (generate_target_roi)
    {
        const auto crop_sample_begin = steady_clock::now();
        sample_quad_to_rgb(
            frame_yuyv,
            frame_stride_bytes,
            result.trap_pts,
            result.target_roi_width,
            result.target_roi_height,
            result.target_roi_rgb);
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_TARGET_CROP_SAMPLE,
            std::chrono::duration<double, std::milli>(steady_clock::now() - crop_sample_begin).count());
        const auto crop_sharpen_begin = steady_clock::now();
        sharpen_rgb_patch(result.target_roi_rgb, result.target_roi_width, result.target_roi_height);
        perf_stage_accumulator_add(
            perf_acc,
            PERF_STAGE_TARGET_CROP_SHARPEN,
            std::chrono::duration<double, std::milli>(steady_clock::now() - crop_sharpen_begin).count());
        result.target_roi_valid = true;
    }

    g_target_temporal_seed_state.valid = true;
    g_target_temporal_seed_state.rect = result.red_rect;
    g_target_temporal_seed_state.miss_frames = 0;
    result.debug_temporal_valid = 1;
    result.debug_temporal_miss_frames = 0;
    copy_mask_export(debug_export);
    return result;
}

/**
 * 实现说明：
 * 1. 清空单帧检测器的全局掩码与时序跟踪状态。
 * 2. 用于初始化、异常恢复或外部显式重置。
 */
void Reset_Target_Board_Detector_State(void)
{
    std::memset(final_cv_mask, 0, sizeof(final_cv_mask));
    g_target_temporal_seed_state = TargetTemporalSeedState{};
}

/**
 * 实现说明：
 * 1. 对外提供一个显式的检测器重置入口。
 * 2. 当前实现直接转调真正的状态清理函数。
 */
void Request_Target_Board_Detector_Reset(void)
{
    Reset_Target_Board_Detector_State();
}

/**
 * 实现说明：
 * 1. 目标检测器热身接口。
 * 2. 目前主要通过一次复位确保全局缓存处于干净初始状态。
 */
void Warmup_Target_Board_Detector(void)
{
    Reset_Target_Board_Detector_State();
}
