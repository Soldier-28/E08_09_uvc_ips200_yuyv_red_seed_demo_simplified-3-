#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "fast_viewer_bridge.hpp"

#include "my_headfile.hpp"
#include "zf_driver_udp.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <sys/socket.h>

extern float rptsn[MT9V03X_HH][2];
extern int rptsn_num;
extern int far_ipts0[MT9V03X_HH][2];
extern int far_ipts1[MT9V03X_HH][2];
extern int far_ipts0_num;
extern int far_ipts1_num;
extern float true_Lpt0_x;
extern float true_Lpt0_y;
extern float true_Lpt1_x;
extern float true_Lpt1_y;
extern int none_left_line;
extern int none_right_line;
extern int have_left_line;
extern int have_right_line;
extern bool debug_target_found;
extern bool target_ai_valid;
extern int target_ai_class_id;
extern float target_ai_confidence;
extern char target_ai_label[TARGET_AI_LABEL_MAX_LEN];
extern int target_debug_thres_l_max;
extern int target_debug_real_l;
extern bool target_is_blind_passing;
extern uint8_t final_cv_mask[MT9V03X_H][MT9V03X_W];
extern uint32_t target_view_frame_id;
extern bool target_view_roi_valid;
extern uint16_t target_view_roi_width;
extern uint16_t target_view_roi_height;
extern uint8_t target_view_roi_rgb[TARGET_VIEW_ROI_MAX_RGB_BYTES];
extern uint8_t target_view_roi_gray[TARGET_VIEW_ROI_MAX_GRAY_BYTES];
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
extern int image_left_search_start_x;
extern int image_left_search_start_y;
extern int image_right_search_start_x;
extern int image_right_search_start_y;
extern int image_tc264_longest_white_x;
extern int image_tc264_longest_white_top_y;
extern int image_tc264_longest_white_scan_y;
extern int image_out_of_bounds_zero_height_frames;
extern int image_out_of_bounds_locked;
extern int image_tc264_white_peak_preference_used;
extern int image_tc264_white_peak_sample_count;
extern int image_tc264_white_peak_accepted_count;
extern int image_tc264_white_peak_selected_rank;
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
extern int circle_tc264_white_peak_preference;
extern int circle_debug_patch_active;
extern int circle_debug_patch_kind;
extern int circle_debug_patch_start_source;
extern int circle_debug_patch_target_idx;
extern int circle_debug_patch_steps;
extern float circle_debug_patch_start_x;
extern float circle_debug_patch_start_y;
extern float circle_debug_patch_end_x;
extern float circle_debug_patch_end_y;
extern float circle_debug_patch_ctrl_x;
extern float circle_debug_patch_ctrl_y;
extern float circle_debug_patch_curve_factor;
extern float circle_debug_patch_dist;
extern int debug_aim_x;
extern int debug_aim_y;
extern float debug_dn;
extern float control_debug_current_pure_angle;
extern int control_debug_weak_geometry;
extern float control_debug_centerline_y_span;
extern float control_debug_centerline_max_gap;
extern int control_debug_aim_idx;

namespace
{
constexpr uint32_t FAST_VIEWER_MAGIC       = 0x5646534cU; // "LSFV"
constexpr uint8_t  FAST_VIEWER_FORMAT_MJPG = 1;
constexpr uint8_t  FAST_VIEWER_FORMAT_META = 2;
constexpr uint8_t  FAST_VIEWER_FORMAT_GRAY8 = 3;
constexpr uint8_t  FAST_VIEWER_FORMAT_META_SYNC = 4;
constexpr uint8_t  FAST_VIEWER_AUX_IMAGE_NONE = 0;
constexpr uint8_t  FAST_VIEWER_AUX_IMAGE_GRAY8 = 1;
constexpr uint8_t  FAST_VIEWER_AUX_IMAGE_MASK1 = 2;
constexpr uint8_t  FAST_VIEWER_AUX_IMAGE_RGB888 = 3;
constexpr uint8_t  FAST_VIEWER_FLAG_BEGIN  = 0x01;
constexpr uint8_t  FAST_VIEWER_FLAG_END    = 0x02;
constexpr size_t   FAST_VIEWER_MAX_CHUNKS  = 128;
constexpr size_t   FAST_VIEWER_MAX_AUX_PAYLOAD_BYTES =
    std::max(
        static_cast<size_t>(TARGET_VIEW_ROI_MAX_RGB_BYTES),
        (static_cast<size_t>(MT9V03X_W) * static_cast<size_t>(MT9V03X_H) + 7U) / 8U);
constexpr uint16_t FAST_VIEWER_META_VERSION = 11;
constexpr uint16_t FAST_VIEWER_SYNC_META_VERSION = 7;
constexpr bool     FAST_VIEWER_INCLUDE_LAB_MASK = false;
constexpr int      FAST_VIEWER_AIM_MIN_CENTERLINE_POINTS = 3;
constexpr float    FAST_VIEWER_AIM_MIN_DISTANCE_PX = 1.0f;

enum fast_viewer_meta_flags : uint32_t
{
    META_FLAG_TARGET_FOUND        = 1u << 0,
    META_FLAG_LPT0_FOUND          = 1u << 1,
    META_FLAG_LPT1_FOUND          = 1u << 2,
    META_FLAG_FAR_LPT0_FOUND      = 1u << 3,
    META_FLAG_FAR_LPT1_FOUND      = 1u << 4,
    META_FLAG_STRAIGHT0           = 1u << 5,
    META_FLAG_STRAIGHT1           = 1u << 6,
    META_FLAG_BLIND_PATCH_ACTIVE  = 1u << 7,
    META_FLAG_TARGET_BLIND_PASS   = 1u << 8,
    META_FLAG_TARGET_AI_VALID     = 1u << 9,
    META_FLAG_TARGET_AI_READY     = 1u << 10,
};

#pragma pack(push, 1)
struct fast_viewer_packet_header
{
    uint32_t magic;
    uint32_t frame_id;
    uint32_t frame_size;
    uint32_t chunk_offset;
    uint16_t chunk_size;
    uint16_t chunk_index;
    uint16_t chunk_count;
    uint16_t width;
    uint16_t height;
    uint8_t  format;
    uint8_t  flags;
    uint32_t timestamp_ms;
};

struct fast_viewer_meta_point_i16
{
    int16_t x;
    int16_t y;
};

struct fast_viewer_e08_meta_payload
{
    uint16_t version;
    uint16_t reserved;
    uint32_t frame_id;
    uint32_t source_timestamp_ms;
    uint16_t image_width;
    uint16_t image_height;
    int16_t  line_scan_begin_y_value;
    int16_t  reserved_head_value;
    uint16_t raw_left_count;
    uint16_t raw_right_count;
    uint16_t far_left_count;
    uint16_t far_right_count;
    uint16_t bird_left_count;
    uint16_t bird_right_count;
    uint16_t bird_mid_count;
    uint32_t flags;
    int16_t  cross_type_value;
    int16_t  circle_type_value;
    int16_t  track_type_value;
    int16_t  target_state_value;
    int16_t  target_override_track_type_value;
    int16_t  lpt0_index;
    int16_t  lpt1_index;
    int16_t  far_lpt0_index;
    int16_t  far_lpt1_index;
    int32_t  cross_enc_count_value;
    int32_t  none_left_line_value;
    int32_t  none_right_line_value;
    int32_t  have_left_line_value;
    int32_t  have_right_line_value;
    int32_t  target_red_x_value;
    int32_t  target_red_y_value;
    int32_t  target_red_w_value;
    int32_t  target_red_h_value;
    int32_t  target_debug_width_value;
    int32_t  target_debug_thres_a_value;
    int32_t  target_debug_thres_b_value;
    int32_t  target_debug_thres_l_max_value;
    int32_t  target_debug_real_a_value;
    int32_t  target_debug_real_b_value;
    int32_t  target_debug_real_l_value;
    int32_t  target_debug_enc_diff_value;
    fast_viewer_meta_point_i16 start0;
    fast_viewer_meta_point_i16 start1;
    fast_viewer_meta_point_i16 lpt0_raw;
    fast_viewer_meta_point_i16 lpt1_raw;
    fast_viewer_meta_point_i16 far_lpt0_raw;
    fast_viewer_meta_point_i16 far_lpt1_raw;
    fast_viewer_meta_point_i16 car_pos;
    fast_viewer_meta_point_i16 reserved_point;
    fast_viewer_meta_point_i16 target_trap[4];
    fast_viewer_meta_point_i16 target_ipm[4];
    char cross_state_info_text[64];
    float guide_value;
    float guide_up_value;
    float guide_up_up_value;
    float pure_angle_value;
    float pure_angle_up_value;
    float pure_angle_up_up_value;
    float aim_distance_up_value;
    float aim_distance_up_up_value;
    float car_cx_value;
    float car_cy_value;
    float dn_value;
    float target_shift_offset_value;
    float target_debug_area_value;
    float target_debug_ratio_value;
    float conf_value;
    float compute_ms_value;
    float osc_channels[8];
    fast_viewer_meta_point_i16 raw_left[MT9V03X_HH];
    fast_viewer_meta_point_i16 raw_right[MT9V03X_HH];
    fast_viewer_meta_point_i16 far_left[MT9V03X_HH];
    fast_viewer_meta_point_i16 far_right[MT9V03X_HH];
    fast_viewer_meta_point_i16 bird_left[MT9V03X_HH];
    fast_viewer_meta_point_i16 bird_right[MT9V03X_HH];
    fast_viewer_meta_point_i16 bird_mid[MT9V03X_HH];
    uint16_t raw_mid_count;
    fast_viewer_meta_point_i16 raw_mid[MT9V03X_HH];
    int16_t  lab_roi_x_value;
    int16_t  lab_roi_y_value;
    int16_t  lab_roi_w_value;
    int16_t  lab_roi_h_value;
    fast_viewer_meta_point_i16 target_crop_ipm[4];
    float    target_debug_track_delta_value;
    float    target_debug_left_score_value;
    float    target_debug_right_score_value;
    float    target_debug_temporal_iou_value;
    int16_t  target_debug_track_dir_value;
    int16_t  target_debug_crop_side_value;
    int16_t  target_debug_hold_side_value;
    int16_t  target_debug_contour_count_value;
    int16_t  target_debug_candidate_count_value;
    int16_t  target_debug_refined_contour_count_value;
    int16_t  reserved_debug_value;
    float    target_debug_refined_best_score_value;
    int16_t  lab_lane_profile_y_value;
    int16_t  lab_lane_profile_h_value;
    int16_t  lab_lane_left_values[TARGET_LAB_LANE_PROFILE_CAPACITY];
    int16_t  lab_lane_right_values[TARGET_LAB_LANE_PROFILE_CAPACITY];
    float    current_steer_error_value;
    float    straight_curve_error_threshold_value;
    float    curve_bypass_centerline_shift_scale_value;
    int32_t  bypass_exit_encoder_threshold_value;
    float    bypass_fast_steer_boost_value;
    int16_t  bypass_mode_value;
    int16_t  bypass_turn_dir_value;
    int16_t  bypass_curve_side_value;
    int16_t  bypass_exit_red_lost_value;
    int16_t  bypass_exit_encoder_ready_value;
    int16_t  bypass_curve_scan_widen_active_value;
    int16_t  bypass_fast_steer_boost_active_value;
    float    bypass_fast_steer_boost_applied_value;
    int16_t  bypass_centerline_rule_value;
    int16_t  bypass_centerline_valid_value;
    int16_t  bypass_exit_require_both_value;
    int16_t  reserved_bypass_value;
    fast_viewer_meta_point_i16 left_search_start;
    fast_viewer_meta_point_i16 right_search_start;
    fast_viewer_meta_point_i16 aim_point_ipm;
    fast_viewer_meta_point_i16 aim_point_raw;
    fast_viewer_meta_point_i16 longest_white_top_point;
    int16_t  circle_peak_preference_used_value;
    int16_t  circle_peak_preference_next_value;
    int16_t  circle_patch_active_value;
    int16_t  circle_patch_kind_value;
    int16_t  circle_patch_start_source_value;
    int16_t  circle_patch_target_idx_value;
    int16_t  circle_patch_steps_value;
    int16_t  tc264_white_peak_sample_count_value;
    int16_t  tc264_white_peak_accepted_count_value;
    int16_t  tc264_white_peak_selected_rank_value;
    int16_t  tc264_white_peak_fallback_to_global_value;
    int16_t  reserved_circle_debug_value;
    fast_viewer_meta_point_i16 circle_patch_start;
    fast_viewer_meta_point_i16 circle_patch_end;
    fast_viewer_meta_point_i16 circle_patch_control;
    float    circle_patch_curve_factor_value;
    float    circle_patch_dist_value;
    fast_viewer_meta_point_i16 tc264_white_peak_global;
    fast_viewer_meta_point_i16 tc264_white_peak_first;
    fast_viewer_meta_point_i16 tc264_white_peak_second;
    int16_t  tc264_white_peak_global_height_value;
    int16_t  tc264_white_peak_first_height_value;
    int16_t  tc264_white_peak_second_height_value;
    int16_t  reserved_peak_debug_value;
    float    candidate_angle_value;
    float    centerline_y_span_value;
    float    centerline_max_gap_value;
    int16_t  weak_geometry_value;
    int16_t  aim_idx_value;
    int16_t  motor_speed_left_value;
    int16_t  motor_speed_right_value;
    float    mixer_base_pwm_value;
    float    mixer_turn_pwm_value;
    float    mixer_raw_left_pwm_value;
    float    mixer_raw_right_pwm_value;
    float    mixer_mixed_left_pwm_value;
    float    mixer_mixed_right_pwm_value;
    float    mixer_blend_value;
    float    mixer_outer_base_scale_value;
    float    mixer_outer_turn_scale_value;
    float    mixer_inner_turn_scale_value;
    int16_t  mixer_active_value;
    int16_t  mixer_outer_wheel_value;
    int16_t  mixer_inner_wheel_value;
    int16_t  reserved_mixer_debug_value;
    float    speed_pid_kp_value;
    float    speed_pid_ki_value;
    float    speed_pid_kd_value;
    float    speed_pid_target_value;
    float    speed_pid_current_value;
    float    speed_pid_error_before_value;
    float    speed_pid_error_value;
    float    speed_pid_sum_before_value;
    float    speed_pid_sum_after_unclamped_value;
    float    speed_pid_sum_error_value;
    float    speed_pid_integral_limit_value;
    float    speed_pid_out_limit_value;
    float    speed_pid_effective_ki_value;
    float    speed_pid_p_term_value;
    float    speed_pid_i_term_value;
    float    speed_pid_d_term_value;
    float    speed_pid_raw_out_value;
    float    speed_pid_out_value;
    int16_t  speed_pid_flags_value;
    int16_t  reserved_speed_pid_value;
    float    steer_angle_pid_kp_value;
    float    steer_angle_pid_ki_value;
    float    steer_angle_pid_kd_value;
    float    steer_angle_pid_target_value;
    float    steer_angle_pid_current_value;
    float    steer_angle_pid_error_before_value;
    float    steer_angle_pid_error_value;
    float    steer_angle_pid_sum_before_value;
    float    steer_angle_pid_sum_after_unclamped_value;
    float    steer_angle_pid_sum_error_value;
    float    steer_angle_pid_integral_limit_value;
    float    steer_angle_pid_out_limit_value;
    float    steer_angle_pid_effective_ki_value;
    float    steer_angle_pid_p_term_value;
    float    steer_angle_pid_i_term_value;
    float    steer_angle_pid_d_term_value;
    float    steer_angle_pid_raw_out_value;
    float    steer_angle_pid_out_value;
    int16_t  steer_angle_pid_flags_value;
    int16_t  reserved_steer_angle_pid_value;
    float    steer_gyro_pid_kp_value;
    float    steer_gyro_pid_ki_value;
    float    steer_gyro_pid_kd_value;
    float    steer_gyro_pid_target_value;
    float    steer_gyro_pid_current_value;
    float    steer_gyro_pid_error_before_value;
    float    steer_gyro_pid_error_value;
    float    steer_gyro_pid_sum_before_value;
    float    steer_gyro_pid_sum_after_unclamped_value;
    float    steer_gyro_pid_sum_error_value;
    float    steer_gyro_pid_integral_limit_value;
    float    steer_gyro_pid_out_limit_value;
    float    steer_gyro_pid_effective_ki_value;
    float    steer_gyro_pid_p_term_value;
    float    steer_gyro_pid_i_term_value;
    float    steer_gyro_pid_d_term_value;
    float    steer_gyro_pid_raw_out_value;
    float    steer_gyro_pid_out_value;
    int16_t  steer_gyro_pid_flags_value;
    int16_t  reserved_steer_gyro_pid_value;
    float    speed_decision_aim_speed_value;
    float    speed_decision_target_speed_value;
    float    speed_decision_min_speed_value;
    float    speed_decision_guide_value;
    float    speed_decision_guide_up_value;
    float    speed_decision_pure_angle_value;
    float    speed_decision_scale_value;
    int16_t  dynamic_speed_active_value;
    int16_t  speed_integral_action_value;
    int16_t  steer_integral_action_value;
    int16_t  reserved_pid_debug_value;
    float    speed_decision_curve_left_target_speed_value;
    float    speed_decision_curve_right_target_speed_value;
    float    speed_decision_curve_outer_target_speed_value;
    float    speed_decision_curve_inner_target_speed_value;
    float    speed_decision_curve_inner_target_ratio_value;
    int16_t  speed_decision_curve_target_active_value;
    int16_t  speed_decision_curve_outer_wheel_value;
    int16_t  speed_decision_curve_inner_wheel_value;
    int16_t  reserved_curve_target_debug_value;
};

static_assert(
    offsetof(fast_viewer_e08_meta_payload, reserved_peak_debug_value) +
        sizeof(fast_viewer_e08_meta_payload::reserved_peak_debug_value) -
        offsetof(fast_viewer_e08_meta_payload, circle_peak_preference_used_value) ==
    64,
    "fast viewer metadata circle/peak debug tail must stay 64 bytes");

struct fast_viewer_e08_sync_meta_payload
{
    uint16_t version;
    uint16_t reserved;
    uint32_t frame_id;
    uint32_t source_timestamp_ms;
    uint16_t image_width;
    uint16_t image_height;
    int16_t  line_scan_begin_y_value;
    int16_t  reserved_head_value;
    uint16_t raw_left_count;
    uint16_t raw_right_count;
    uint16_t far_left_count;
    uint16_t far_right_count;
    uint16_t bird_left_count;
    uint16_t bird_right_count;
    uint16_t bird_mid_count;
    uint16_t raw_mid_count;
    uint32_t flags;
    fast_viewer_meta_point_i16 start0;
    fast_viewer_meta_point_i16 start1;
    fast_viewer_meta_point_i16 lpt0_raw;
    fast_viewer_meta_point_i16 lpt1_raw;
    fast_viewer_meta_point_i16 far_lpt0_raw;
    fast_viewer_meta_point_i16 far_lpt1_raw;
    fast_viewer_meta_point_i16 car_pos;
    fast_viewer_meta_point_i16 target_trap[4];
    fast_viewer_meta_point_i16 target_ipm[4];
    fast_viewer_meta_point_i16 target_crop_ipm[4];
    float compute_ms_value;
    fast_viewer_meta_point_i16 raw_left[MT9V03X_HH];
    fast_viewer_meta_point_i16 raw_right[MT9V03X_HH];
    fast_viewer_meta_point_i16 far_left[MT9V03X_HH];
    fast_viewer_meta_point_i16 far_right[MT9V03X_HH];
    fast_viewer_meta_point_i16 bird_left[MT9V03X_HH];
    fast_viewer_meta_point_i16 bird_right[MT9V03X_HH];
    fast_viewer_meta_point_i16 bird_mid[MT9V03X_HH];
    fast_viewer_meta_point_i16 raw_mid[MT9V03X_HH];
    fast_viewer_meta_point_i16 left_search_start;
    fast_viewer_meta_point_i16 right_search_start;
    fast_viewer_meta_point_i16 aim_point_ipm;
    fast_viewer_meta_point_i16 aim_point_raw;
    float guide_value;
    float candidate_angle_value;
    float centerline_y_span_value;
    float centerline_max_gap_value;
    int16_t weak_geometry_value;
    int16_t aim_idx_value;
    int32_t target_debug_enc_diff_value;
};

struct fast_viewer_lab_mask_tail_header
{
    uint16_t width;
    uint16_t height;
    uint32_t payload_size;
    uint8_t  format;
    uint8_t  reserved[3];
};

struct fast_viewer_meta_packet
{
    fast_viewer_e08_meta_payload payload{};
    fast_viewer_lab_mask_tail_header tail{};
};
#pragma pack(pop)

struct fast_viewer_metadata_send_buffer
{
    fast_viewer_meta_packet packet{};
    uint8_t aux_payload[FAST_VIEWER_MAX_AUX_PAYLOAD_BYTES]{};
    size_t total_size = sizeof(fast_viewer_meta_packet);

    /**
     * 实现说明：
     * 1. 返回整块元数据发送缓冲的起始地址。
     * 2. 该地址既包含固定头，也可能在尾部拼接附加图像负载。
     * 注意：返回指针直接指向对象内部存储，调用方不得越界访问。
     * 副作用：无。
     */
    const uint8_t *payload_data() const
    {
        return reinterpret_cast<const uint8_t *>(&packet);
    }
};

struct fast_viewer_control_snapshot
{
    float osc_channels[8];
    float compute_ms;
    float mixer_base_pwm;
    float mixer_turn_pwm;
    float mixer_raw_left_pwm;
    float mixer_raw_right_pwm;
    float mixer_mixed_left_pwm;
    float mixer_mixed_right_pwm;
    float mixer_blend;
    float mixer_outer_base_scale;
    float mixer_outer_turn_scale;
    float mixer_inner_turn_scale;
    int16_t mixer_active;
    int16_t mixer_outer_wheel;
    int16_t mixer_inner_wheel;
    FastViewerPidDebugSnapshot speed_pid;
    FastViewerPidDebugSnapshot steer_angle_pid;
    FastViewerPidDebugSnapshot steer_gyro_pid;
    FastViewerSpeedDecisionDebug speed_decision;
};

std::unique_ptr<zf_driver_udp> g_udp_sender;
size_t g_chunk_size_bytes = FAST_VIEWER_CHUNK_SIZE_DEFAULT;
std::mutex g_control_mutex;
fast_viewer_control_snapshot g_control_snapshot{};

void write_control_snapshot_locked(
    fast_viewer_control_snapshot &snapshot,
    float vision_angle,
    float target_yaw_rate,
    float real_yaw_rate,
    float target_speed,
    float real_speed,
    float steer_output,
    float left_pwm,
    float right_pwm)
{
    snapshot.osc_channels[0] = target_yaw_rate;
    snapshot.osc_channels[1] = real_yaw_rate;
    snapshot.osc_channels[2] = steer_output;
    snapshot.osc_channels[3] = vision_angle;
    snapshot.osc_channels[4] = target_speed;
    snapshot.osc_channels[5] = real_speed;
    snapshot.osc_channels[6] = left_pwm;
    snapshot.osc_channels[7] = right_pwm;
}

void write_motor_mixer_snapshot_locked(
    fast_viewer_control_snapshot &snapshot,
    float base_pwm,
    float turn_pwm,
    float raw_left_pwm,
    float raw_right_pwm,
    float mixed_left_pwm,
    float mixed_right_pwm,
    float mixer_blend,
    float outer_base_scale,
    float outer_turn_scale,
    float inner_turn_scale,
    int mixer_active,
    int outer_wheel,
    int inner_wheel)
{
    snapshot.mixer_base_pwm = base_pwm;
    snapshot.mixer_turn_pwm = turn_pwm;
    snapshot.mixer_raw_left_pwm = raw_left_pwm;
    snapshot.mixer_raw_right_pwm = raw_right_pwm;
    snapshot.mixer_mixed_left_pwm = mixed_left_pwm;
    snapshot.mixer_mixed_right_pwm = mixed_right_pwm;
    snapshot.mixer_blend = mixer_blend;
    snapshot.mixer_outer_base_scale = outer_base_scale;
    snapshot.mixer_outer_turn_scale = outer_turn_scale;
    snapshot.mixer_inner_turn_scale = inner_turn_scale;
    snapshot.mixer_active = static_cast<int16_t>(mixer_active);
    snapshot.mixer_outer_wheel = static_cast<int16_t>(outer_wheel);
    snapshot.mixer_inner_wheel = static_cast<int16_t>(inner_wheel);
}

void write_pid_debug_snapshot_locked(
    fast_viewer_control_snapshot &snapshot,
    const FastViewerPidDebugSnapshot &speed_pid,
    const FastViewerPidDebugSnapshot &steer_angle_pid,
    const FastViewerPidDebugSnapshot &steer_gyro_pid,
    const FastViewerSpeedDecisionDebug &speed_decision)
{
    snapshot.speed_pid = speed_pid;
    snapshot.steer_angle_pid = steer_angle_pid;
    snapshot.steer_gyro_pid = steer_gyro_pid;
    snapshot.speed_decision = speed_decision;
}

struct fast_viewer_send_context
{
    bool initialized = false;
    bool layout_valid = false;
    uint8_t layout_format = 0;
    uint32_t layout_width = 0;
    uint32_t layout_height = 0;
    uint32_t layout_payload_size = 0;
    size_t layout_chunk_size_bytes = 0;
    size_t layout_chunk_count = 0;
    std::array<fast_viewer_packet_header, FAST_VIEWER_MAX_CHUNKS> headers{};
    std::array<struct iovec, FAST_VIEWER_MAX_CHUNKS * 2U> iovecs{};
    std::array<struct mmsghdr, FAST_VIEWER_MAX_CHUNKS> messages{};
    std::array<uint32_t, FAST_VIEWER_MAX_CHUNKS> chunk_offsets{};

    /**
     * 实现说明：
     * 1. 首次使用时预先绑定每个分片的 header iovec 和 payload iovec。
     * 2. 之后发送不同帧时只需更新偏移和实际 payload 指针，避免重复搭建消息数组。
     * 注意：该初始化只与分片结构有关，不依赖具体帧尺寸。
     * 副作用：会修改上下文内部的 iovec 和消息描述符缓存。
     */
    void ensure_initialized()
    {
        if(initialized)
        {
            return;
        }

        for(size_t chunk_index = 0; chunk_index < FAST_VIEWER_MAX_CHUNKS; ++chunk_index)
        {
            iovecs[chunk_index * 2U].iov_base = &headers[chunk_index];
            iovecs[chunk_index * 2U].iov_len = sizeof(fast_viewer_packet_header);
            messages[chunk_index].msg_hdr.msg_iov = &iovecs[chunk_index * 2U];
            messages[chunk_index].msg_hdr.msg_iovlen = 2;
        }
        initialized = true;
    }

    /**
     * 实现说明：
     * 1. 当载荷格式、尺寸或分片布局变化时，重新生成每个分片的固定头信息。
     * 2. 同时缓存每片的偏移量和长度，便于真正发送时只更新帧号、时间戳和 payload 指针。
     * 注意：若布局未变化则直接复用上一次结果，减少元数据准备开销。
     * 副作用：会覆盖 `headers`、`iovecs`、`chunk_offsets` 等布局缓存。
     */
    void ensure_payload_layout(
        uint8_t format,
        uint32_t width,
        uint32_t height,
        size_t payload_size,
        size_t chunk_size_bytes,
        size_t chunk_count)
    {
        if(layout_valid &&
           (layout_format == format) &&
           (layout_width == width) &&
           (layout_height == height) &&
           (layout_payload_size == payload_size) &&
           (layout_chunk_size_bytes == chunk_size_bytes) &&
           (layout_chunk_count == chunk_count))
        {
            return;
        }

        layout_valid = true;
        layout_format = format;
        layout_width = width;
        layout_height = height;
        layout_payload_size = static_cast<uint32_t>(payload_size);
        layout_chunk_size_bytes = chunk_size_bytes;
        layout_chunk_count = chunk_count;

        for(size_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index)
        {
            const size_t chunk_offset = chunk_index * chunk_size_bytes;
            const size_t remain_bytes = payload_size - chunk_offset;
            const uint16_t chunk_size = static_cast<uint16_t>(
                std::min(remain_bytes, chunk_size_bytes));

            chunk_offsets[chunk_index] = static_cast<uint32_t>(chunk_offset);

            fast_viewer_packet_header &header = headers[chunk_index];
            header.magic = FAST_VIEWER_MAGIC;
            header.frame_id = 0;
            header.frame_size = static_cast<uint32_t>(payload_size);
            header.chunk_offset = static_cast<uint32_t>(chunk_offset);
            header.chunk_size = chunk_size;
            header.chunk_index = static_cast<uint16_t>(chunk_index);
            header.chunk_count = static_cast<uint16_t>(chunk_count);
            header.width = static_cast<uint16_t>(width);
            header.height = static_cast<uint16_t>(height);
            header.format = format;
            header.flags = 0;
            if(0U == chunk_index)
            {
                header.flags |= FAST_VIEWER_FLAG_BEGIN;
            }
            if((chunk_index + 1U) == chunk_count)
            {
                header.flags |= FAST_VIEWER_FLAG_END;
            }
            header.timestamp_ms = 0;

            iovecs[chunk_index * 2U + 1U].iov_len = chunk_size;
        }
    }
};

struct fast_viewer_metadata_common_cache
{
    bool valid = false;
    uint32_t frame_id = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t source_timestamp_ms = 0;
    uint32_t flags = 0;
    int16_t line_scan_begin_y_value = 0;
    fast_viewer_control_snapshot control_snapshot{};
    fast_viewer_meta_point_i16 start0{};
    fast_viewer_meta_point_i16 start1{};
    fast_viewer_meta_point_i16 lpt0_raw{};
    fast_viewer_meta_point_i16 lpt1_raw{};
    fast_viewer_meta_point_i16 far_lpt0_raw{};
    fast_viewer_meta_point_i16 far_lpt1_raw{};
    fast_viewer_meta_point_i16 car_pos{};
    fast_viewer_meta_point_i16 reserved_point{};
    fast_viewer_meta_point_i16 left_search_start{};
    fast_viewer_meta_point_i16 right_search_start{};
    fast_viewer_meta_point_i16 aim_point_ipm{};
    fast_viewer_meta_point_i16 aim_point_raw{};
    fast_viewer_meta_point_i16 target_trap[4]{};
    fast_viewer_meta_point_i16 target_ipm[4]{};
    fast_viewer_meta_point_i16 target_crop_ipm[4]{};
    uint16_t raw_left_count = 0;
    uint16_t raw_right_count = 0;
    uint16_t far_left_count = 0;
    uint16_t far_right_count = 0;
    uint16_t bird_left_count = 0;
    uint16_t bird_right_count = 0;
    uint16_t bird_mid_count = 0;
    uint16_t raw_mid_count = 0;
    fast_viewer_meta_point_i16 raw_left[MT9V03X_HH]{};
    fast_viewer_meta_point_i16 raw_right[MT9V03X_HH]{};
    fast_viewer_meta_point_i16 far_left[MT9V03X_HH]{};
    fast_viewer_meta_point_i16 far_right[MT9V03X_HH]{};
    fast_viewer_meta_point_i16 bird_left[MT9V03X_HH]{};
    fast_viewer_meta_point_i16 bird_right[MT9V03X_HH]{};
    fast_viewer_meta_point_i16 bird_mid[MT9V03X_HH]{};
    fast_viewer_meta_point_i16 raw_mid[MT9V03X_HH]{};
};

/**
 * 实现说明：
 * 1. 使用单调时钟生成毫秒级时间戳。
 * 2. 结果裁剪到 32 位无符号范围，便于写入网络协议头。
 * 注意：该时间戳只用于相对时序展示，不表示真实 Unix 时间。
 * 副作用：无。
 */
uint32_t monotonic_ms()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count() & 0xffffffffULL);
}

/**
 * 实现说明：
 * 1. 先把浮点值四舍五入为长整型。
 * 2. 再裁剪到 int16 可表示范围，避免网络协议字段溢出。
 * 注意：viewer 侧元数据点坐标统一复用这一量化逻辑。
 * 副作用：无。
 */
int16_t clamp_i16(float value)
{
    const long rounded = std::lround(value);
    if(rounded > 32767L)
    {
        return 32767;
    }
    if(rounded < -32768L)
    {
        return -32768;
    }
    return static_cast<int16_t>(rounded);
}

/**
 * 实现说明：
 * 1. 构造一个约定的无效点坐标 `(-1, -1)`。
 * 2. 上位机可据此区分“本帧不存在该点”和“点在有效区域内”。
 * 注意：该哨兵值在协议两端需保持一致。
 * 副作用：无。
 */
fast_viewer_meta_point_i16 invalid_point()
{
    return {-1, -1};
}

/**
 * 实现说明：
 * 1. 把浮点坐标量化并封装成协议点结构。
 * 2. 横纵坐标均使用 `clamp_i16` 做统一裁剪。
 * 注意：适用于原图和鸟瞰图两类点，语义由调用方决定。
 * 副作用：无。
 */
fast_viewer_meta_point_i16 make_point(float x, float y)
{
    return {clamp_i16(x), clamp_i16(y)};
}

/**
 * 实现说明：
 * 1. 把鸟瞰图点反投影到当前原图坐标系。
 * 2. 再转换为适合网络传输的 int16 点结构。
 * 注意：依赖 `image_project_ipm_to_raw_x/y` 已正确适配当前 crop 语义。
 * 副作用：无。
 */
fast_viewer_meta_point_i16 project_bird_to_raw(float x, float y)
{
    return make_point(
        static_cast<float>(image_project_ipm_to_raw_x(x, y)),
        static_cast<float>(image_project_ipm_to_raw_y(x, y)));
}

/**
 * 实现说明：
 * 1. 汇总当前帧各类状态位，如目标检测、角点、长直道、盲补线和 AI 分类状态。
 * 2. 将这些状态编码到一个位标志字段中，便于 viewer 侧快速判断。
 * 注意：函数只组合状态，不修改任何业务变量。
 * 副作用：无。
 */
uint32_t compose_metadata_flags()
{
    uint32_t flags = 0;
    if(debug_target_found)         flags |= META_FLAG_TARGET_FOUND;
    if(Lpt0_found)                 flags |= META_FLAG_LPT0_FOUND;
    if(Lpt1_found)                 flags |= META_FLAG_LPT1_FOUND;
    if(far_Lpt0_found)             flags |= META_FLAG_FAR_LPT0_FOUND;
    if(far_Lpt1_found)             flags |= META_FLAG_FAR_LPT1_FOUND;
    if(is_straight0)               flags |= META_FLAG_STRAIGHT0;
    if(is_straight1)               flags |= META_FLAG_STRAIGHT1;
    if(blind_patch_active)         flags |= META_FLAG_BLIND_PATCH_ACTIVE;
    if(target_is_blind_passing)    flags |= META_FLAG_TARGET_BLIND_PASS;
    if(target_ai_class_id >= 0)    flags |= META_FLAG_TARGET_AI_READY;
    if(target_ai_valid)            flags |= META_FLAG_TARGET_AI_VALID;
    return flags;
}

bool target_overlay_matches_frame(uint32_t frame_id)
{
    return (target_view_frame_id == frame_id) && (frame_id > 0U);
}

/**
 * 实现说明：
 * 1. 把原图整型点集拷贝到元数据点数组中。
 * 2. 超过容量时自动截断，剩余槽位填充为无效点。
 * 注意：返回值是最终实际拷贝的点数。
 * 副作用：会覆盖 `dst` 缓冲区内容。
 */
uint16_t copy_int_points(
    fast_viewer_meta_point_i16 *dst,
    const int src[][2],
    int count)
{
    const int safe_count = std::max(0, std::min(count, MT9V03X_HH));
    for(int index = 0; index < safe_count; ++index)
    {
        dst[index] = make_point(static_cast<float>(src[index][0]), static_cast<float>(src[index][1]));
    }
    for(int index = safe_count; index < MT9V03X_HH; ++index)
    {
        dst[index] = invalid_point();
    }
    return static_cast<uint16_t>(safe_count);
}

/**
 * 实现说明：
 * 1. 把鸟瞰图浮点点集直接量化后复制到元数据数组。
 * 2. 复制策略与 `copy_int_points` 保持一致，保证未使用槽位显式失效。
 * 注意：不会做坐标系转换，只负责数值量化。
 * 副作用：会覆盖 `dst` 缓冲区内容。
 */
uint16_t copy_float_points(
    fast_viewer_meta_point_i16 *dst,
    const float src[][2],
    int count)
{
    const int safe_count = std::max(0, std::min(count, MT9V03X_HH));
    for(int index = 0; index < safe_count; ++index)
    {
        dst[index] = make_point(src[index][0], src[index][1]);
    }
    for(int index = safe_count; index < MT9V03X_HH; ++index)
    {
        dst[index] = invalid_point();
    }
    return static_cast<uint16_t>(safe_count);
}

/**
 * 实现说明：
 * 1. 先把鸟瞰图点逐个反投影到原图。
 * 2. 再复制到元数据数组中，并把多余槽位填成无效点。
 * 注意：主要用于把中线等鸟瞰结果投到原图 viewer 叠加层。
 * 副作用：会覆盖 `dst` 缓冲区内容。
 */
uint16_t copy_projected_float_points(
    fast_viewer_meta_point_i16 *dst,
    const float src[][2],
    int count)
{
    const int safe_count = std::max(0, std::min(count, MT9V03X_HH));
    for(int index = 0; index < safe_count; ++index)
    {
        dst[index] = project_bird_to_raw(src[index][0], src[index][1]);
    }
    for(int index = safe_count; index < MT9V03X_HH; ++index)
    {
        dst[index] = invalid_point();
    }
    return static_cast<uint16_t>(safe_count);
}

/**
 * 实现说明：
 * 1. 构建一份当前帧共享的元数据公共缓存，包括控制量、角点、边线、目标框和调试点。
 * 2. 若同一线程内重复请求相同帧号和尺寸，则直接复用上一份缓存，避免多次重复拷贝大数组。
 * 3. 缓存中既保留原图点，也保留鸟瞰点和回投原图后的中线。
 * 注意：该缓存是线程局部的，不跨线程共享。
 * 副作用：会读取大量全局状态并刷新线程局部缓存对象。
 */
const fast_viewer_metadata_common_cache &build_metadata_common_cache(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height)
{
    static thread_local fast_viewer_metadata_common_cache cache{};
    if(cache.valid &&
       (cache.frame_id == frame_id) &&
       (cache.width == width) &&
       (cache.height == height))
    {
        return cache;
    }

    cache = {};
    cache.valid = true;
    cache.frame_id = frame_id;
    cache.width = width;
    cache.height = height;
    cache.source_timestamp_ms = monotonic_ms();
    cache.flags = compose_metadata_flags();
    cache.line_scan_begin_y_value = clamp_i16(static_cast<float>(zebra_get_line_scan_begin_y()));

    {
        std::lock_guard<std::mutex> lock(g_control_mutex);
        cache.control_snapshot = g_control_snapshot;
    }

    cache.start0 =
        (start0_x > 0) ? make_point(static_cast<float>(start0_x), static_cast<float>(start0_y)) : invalid_point();
    cache.start1 =
        (start1_x > 0) ? make_point(static_cast<float>(start1_x), static_cast<float>(start1_y)) : invalid_point();
    cache.lpt0_raw = Lpt0_found ? project_bird_to_raw(true_Lpt0_x, true_Lpt0_y) : invalid_point();
    cache.lpt1_raw = Lpt1_found ? project_bird_to_raw(true_Lpt1_x, true_Lpt1_y) : invalid_point();
    cache.far_lpt0_raw =
        (far_Lpt0_found && far_Lpt0_rpts0s_id >= 0 && far_Lpt0_rpts0s_id < far_rpts0s_num)
            ? project_bird_to_raw(far_rpts0s[far_Lpt0_rpts0s_id][0], far_rpts0s[far_Lpt0_rpts0s_id][1])
            : invalid_point();
    cache.far_lpt1_raw =
        (far_Lpt1_found && far_Lpt1_rpts1s_id >= 0 && far_Lpt1_rpts1s_id < far_rpts1s_num)
            ? project_bird_to_raw(far_rpts1s[far_Lpt1_rpts1s_id][0], far_rpts1s[far_Lpt1_rpts1s_id][1])
            : invalid_point();
    cache.car_pos = ((cx > 0.0f) || (cy > 0.0f)) ? make_point(cx, cy) : invalid_point();
    cache.reserved_point =
        (image_tc264_longest_white_x >= 0) && (image_tc264_longest_white_scan_y >= 0)
            ? make_point(
                  static_cast<float>(image_tc264_longest_white_x),
                  static_cast<float>(image_tc264_longest_white_scan_y))
            : invalid_point();
    cache.left_search_start =
        (image_left_search_start_x > 0)
            ? make_point(static_cast<float>(image_left_search_start_x), static_cast<float>(image_left_search_start_y))
            : invalid_point();
    cache.right_search_start =
        (image_right_search_start_x > 0)
            ? make_point(static_cast<float>(image_right_search_start_x), static_cast<float>(image_right_search_start_y))
            : invalid_point();
    const bool aim_line_context_valid =
        (rptsn_num >= FAST_VIEWER_AIM_MIN_CENTERLINE_POINTS) ||
        (circle_debug_patch_active != 0);
    const bool aim_point_valid =
        aim_line_context_valid &&
        (debug_dn > FAST_VIEWER_AIM_MIN_DISTANCE_PX);
    cache.aim_point_ipm = aim_point_valid
        ? make_point(static_cast<float>(debug_aim_x), static_cast<float>(debug_aim_y))
        : invalid_point();
    cache.aim_point_raw = aim_point_valid
        ? project_bird_to_raw(static_cast<float>(debug_aim_x), static_cast<float>(debug_aim_y))
        : invalid_point();

    for(int index = 0; index < 4; ++index)
    {
        cache.target_trap[index] = debug_target_found
            ? make_point(target_trap_x[index], target_trap_y[index])
            : invalid_point();
        cache.target_ipm[index] = debug_target_found
            ? make_point(target_ipm_x[index], target_ipm_y[index])
            : invalid_point();
        cache.target_crop_ipm[index] = debug_target_found
            ? make_point(target_crop_ipm_x[index], target_crop_ipm_y[index])
            : invalid_point();
    }

    cache.raw_left_count = copy_int_points(cache.raw_left, ipts0, ipts0_num);
    cache.raw_right_count = copy_int_points(cache.raw_right, ipts1, ipts1_num);
    cache.far_left_count = copy_int_points(cache.far_left, far_ipts0, far_ipts0_num);
    cache.far_right_count = copy_int_points(cache.far_right, far_ipts1, far_ipts1_num);
    cache.bird_left_count = copy_float_points(cache.bird_left, rpts0s, rpts0s_num);
    cache.bird_right_count = copy_float_points(cache.bird_right, rpts1s, rpts1s_num);
    cache.bird_mid_count = copy_float_points(cache.bird_mid, rptsn, rptsn_num);
    cache.raw_mid_count = copy_projected_float_points(cache.raw_mid, rptsn, rptsn_num);

    return cache;
}

/**
 * 实现说明：
 * 1. 先检查 payload、socket 和分片数量是否合法。
 * 2. 再为当前帧填充每个分片的帧号、时间戳和 payload 指针，并调用 `sendmmsg` 一次性发送。
 * 3. 全部分片发送成功后返回发送包数，否则返回失败。
 * 注意：当 socket 暂时不可写时会静默吞掉 `EAGAIN/EWOULDBLOCK`，由上层决定是否重试。
 * 副作用：会通过 UDP socket 向 viewer 发送数据包。
 */
bool send_chunked_payload(
    uint8_t format,
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    const uint8_t *payload_ptr,
    size_t payload_size,
    uint32_t &packet_count)
{
    packet_count = 0;

    if((nullptr == payload_ptr) || (0U == payload_size) || !g_udp_sender)
    {
        return false;
    }

    const size_t chunk_count = (payload_size + g_chunk_size_bytes - 1U) / g_chunk_size_bytes;
    if((0U == chunk_count) || (chunk_count > FAST_VIEWER_MAX_CHUNKS) || (payload_size > 0xffffffffULL))
    {
        return false;
    }

    const int socket_fd = g_udp_sender->get_socket_fd();
    if(socket_fd < 0)
    {
        return false;
    }

    const uint32_t frame_timestamp_ms = monotonic_ms();
    static thread_local fast_viewer_send_context send_context{};
    send_context.ensure_initialized();
    send_context.ensure_payload_layout(
        format,
        width,
        height,
        payload_size,
        g_chunk_size_bytes,
        chunk_count);

    for(size_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index)
    {
        fast_viewer_packet_header &header = send_context.headers[chunk_index];
        header.frame_id = frame_id;
        header.timestamp_ms = frame_timestamp_ms;

        struct iovec &payload_iov = send_context.iovecs[chunk_index * 2U + 1U];
        payload_iov.iov_base = const_cast<uint8_t *>(
            payload_ptr + send_context.chunk_offsets[chunk_index]);

        send_context.messages[chunk_index].msg_len = 0;
    }

    const int sent_packets = sendmmsg(
        socket_fd,
        send_context.messages.data(),
        static_cast<unsigned int>(chunk_count),
        MSG_DONTWAIT);
    if(sent_packets < 0)
    {
        if((EAGAIN != errno) && (EWOULDBLOCK != errno))
        {
            POLL_PRINTF("fast viewer sendmmsg failed, errno=%d\r\n", errno);
        }
        return false;
    }

    if(static_cast<size_t>(sent_packets) != chunk_count)
    {
        return false;
    }

    packet_count = static_cast<uint32_t>(chunk_count);
    return true;
}

/**
 * 实现说明：
 * 1. 把公共缓存中的状态量、点集和调试指标展开写入完整版 E08 元数据载荷。
 * 2. 同时拼接一段便于人类查看的状态字符串，集中展示十字、AI 和绕行信息。
 * 3. 该载荷保留目标检测、路径几何和状态信息；控制相关字段统一清零。
 * 注意：函数假设 `payload` 已由调用方提供足够空间。
 * 副作用：会完整覆盖传入 `payload`。
 */
void fill_metadata_payload(
    fast_viewer_e08_meta_payload &payload,
    uint32_t frame_id,
    uint32_t width,
    uint32_t height)
{
    const fast_viewer_metadata_common_cache &cache = build_metadata_common_cache(frame_id, width, height);
    const bool target_overlay_valid = target_overlay_matches_frame(frame_id);
    payload.version = FAST_VIEWER_META_VERSION;
    payload.reserved = 0;
    payload.frame_id = frame_id;
    payload.source_timestamp_ms = cache.source_timestamp_ms;
    payload.image_width = static_cast<uint16_t>(width);
    payload.image_height = static_cast<uint16_t>(height);
    payload.line_scan_begin_y_value = cache.line_scan_begin_y_value;
    payload.reserved_head_value = 0;
    payload.flags = cache.flags;
    if(!target_overlay_valid)
    {
        payload.flags &= ~(META_FLAG_TARGET_FOUND | META_FLAG_TARGET_AI_VALID | META_FLAG_TARGET_AI_READY);
    }

    payload.cross_type_value = static_cast<int16_t>(cross_type);
    payload.circle_type_value = static_cast<int16_t>(circle_type);
    payload.track_type_value = static_cast<int16_t>(track_type);
    payload.target_state_value = static_cast<int16_t>(target_state);
    payload.target_override_track_type_value = static_cast<int16_t>(target_override_track_type);
    payload.lpt0_index = static_cast<int16_t>(Lpt0_found ? Lpt0_rpts0s_id : -1);
    payload.lpt1_index = static_cast<int16_t>(Lpt1_found ? Lpt1_rpts1s_id : -1);
    payload.far_lpt0_index = static_cast<int16_t>(far_Lpt0_found ? far_Lpt0_rpts0s_id : -1);
    payload.far_lpt1_index = static_cast<int16_t>(far_Lpt1_found ? far_Lpt1_rpts1s_id : -1);

    payload.cross_enc_count_value = static_cast<int32_t>(cross_enc_count);
    payload.none_left_line_value = static_cast<int32_t>(none_left_line);
    payload.none_right_line_value = static_cast<int32_t>(none_right_line);
    payload.have_left_line_value = static_cast<int32_t>(have_left_line);
    payload.have_right_line_value = static_cast<int32_t>(have_right_line);
    payload.target_red_x_value = target_overlay_valid ? static_cast<int32_t>(target_red_x) : 0;
    payload.target_red_y_value = target_overlay_valid ? static_cast<int32_t>(target_red_y) : 0;
    payload.target_red_w_value = target_overlay_valid ? static_cast<int32_t>(target_red_w) : 0;
    payload.target_red_h_value = target_overlay_valid ? static_cast<int32_t>(target_red_h) : 0;
    payload.target_debug_width_value = target_overlay_valid ? static_cast<int32_t>(target_debug_width) : 0;
    payload.target_debug_thres_a_value = target_overlay_valid ? static_cast<int32_t>(target_debug_thres_a) : 0;
    payload.target_debug_thres_b_value = target_overlay_valid ? static_cast<int32_t>(target_debug_thres_b) : 0;
    payload.target_debug_thres_l_max_value = target_overlay_valid ? static_cast<int32_t>(target_debug_thres_l_max) : 0;
    payload.target_debug_real_a_value = target_overlay_valid ? static_cast<int32_t>(target_debug_real_a) : 0;
    payload.target_debug_real_b_value = target_overlay_valid ? static_cast<int32_t>(target_debug_real_b) : 0;
    payload.target_debug_real_l_value = target_overlay_valid ? static_cast<int32_t>(target_debug_real_l) : 0;
    payload.target_debug_enc_diff_value = target_overlay_valid ? static_cast<int32_t>(target_debug_enc_diff) : 0;

    payload.start0 = cache.start0;
    payload.start1 = cache.start1;
    payload.lpt0_raw = cache.lpt0_raw;
    payload.lpt1_raw = cache.lpt1_raw;
    payload.far_lpt0_raw = cache.far_lpt0_raw;
    payload.far_lpt1_raw = cache.far_lpt1_raw;
    payload.car_pos = cache.car_pos;
    payload.reserved_point = cache.reserved_point;

    if(target_overlay_valid)
    {
        std::memcpy(payload.target_trap, cache.target_trap, sizeof(payload.target_trap));
        std::memcpy(payload.target_ipm, cache.target_ipm, sizeof(payload.target_ipm));
    }
    else
    {
        for(auto &point : payload.target_trap)
        {
            point = invalid_point();
        }
        for(auto &point : payload.target_ipm)
        {
            point = invalid_point();
        }
    }

    std::snprintf(
        payload.cross_state_info_text,
        sizeof(payload.cross_state_info_text),
        "%s | ai:%s(%d)@%.3f%s | bm:%d dir:%d cs:%d ex:%d/%d",
        cross_state_info,
        (target_ai_label[0] != '\0') ? target_ai_label : "-",
        target_ai_class_id,
        target_ai_confidence,
        target_ai_valid ? ":ok" : "",
        static_cast<int>(bypass_mode),
        static_cast<int>(bypass_turn_dir),
        static_cast<int>(bypass_curve_side),
        bypass_exit_red_lost ? 1 : 0,
        bypass_exit_encoder_ready ? 1 : 0);

    payload.guide_value = Guide;
    payload.guide_up_value = Guide_up;
    payload.guide_up_up_value = Guide_up_up;
    payload.pure_angle_value = pure_angle;
    payload.pure_angle_up_value = pure_angle_up;
    payload.pure_angle_up_up_value = pure_angle_up_up;
    payload.aim_distance_up_value = AIM_DISTANCE_UP;
    payload.aim_distance_up_up_value = AIM_DISTANCE_UP_UP;
    payload.car_cx_value = cx;
    payload.car_cy_value = cy;
    payload.dn_value = debug_dn;
    payload.target_shift_offset_value = target_overlay_valid ? target_shift_offset : 0.0f;
    payload.target_debug_area_value = target_overlay_valid ? static_cast<float>(target_debug_area) : 0.0f;
    payload.target_debug_ratio_value = target_overlay_valid ? target_debug_ratio : 0.0f;
    payload.conf_value = conf;
    payload.compute_ms_value = cache.control_snapshot.compute_ms;
    std::memset(payload.osc_channels, 0, sizeof(payload.osc_channels));

    payload.raw_left_count = cache.raw_left_count;
    payload.raw_right_count = cache.raw_right_count;
    payload.far_left_count = cache.far_left_count;
    payload.far_right_count = cache.far_right_count;
    payload.bird_left_count = cache.bird_left_count;
    payload.bird_right_count = cache.bird_right_count;
    payload.bird_mid_count = cache.bird_mid_count;
    payload.raw_mid_count = cache.raw_mid_count;
    std::memcpy(payload.raw_left, cache.raw_left, sizeof(payload.raw_left));
    std::memcpy(payload.raw_right, cache.raw_right, sizeof(payload.raw_right));
    std::memcpy(payload.far_left, cache.far_left, sizeof(payload.far_left));
    std::memcpy(payload.far_right, cache.far_right, sizeof(payload.far_right));
    std::memcpy(payload.bird_left, cache.bird_left, sizeof(payload.bird_left));
    std::memcpy(payload.bird_right, cache.bird_right, sizeof(payload.bird_right));
    std::memcpy(payload.bird_mid, cache.bird_mid, sizeof(payload.bird_mid));
    std::memcpy(payload.raw_mid, cache.raw_mid, sizeof(payload.raw_mid));
    payload.lab_roi_x_value = target_overlay_valid ? clamp_i16(static_cast<float>(target_lab_roi_x)) : 0;
    payload.lab_roi_y_value = target_overlay_valid ? clamp_i16(static_cast<float>(target_lab_roi_y)) : 0;
    payload.lab_roi_w_value = target_overlay_valid ? clamp_i16(static_cast<float>(target_lab_roi_w)) : 0;
    payload.lab_roi_h_value = target_overlay_valid ? clamp_i16(static_cast<float>(target_lab_roi_h)) : 0;

    if(target_overlay_valid)
    {
        std::memcpy(payload.target_crop_ipm, cache.target_crop_ipm, sizeof(payload.target_crop_ipm));
    }
    else
    {
        for(auto &point : payload.target_crop_ipm)
        {
            point = invalid_point();
        }
    }

    payload.target_debug_track_delta_value = target_overlay_valid ? target_debug_track_delta : 0.0f;
    payload.target_debug_left_score_value = target_overlay_valid ? target_debug_left_score : 0.0f;
    payload.target_debug_right_score_value = target_overlay_valid ? target_debug_right_score : 0.0f;
    payload.target_debug_temporal_iou_value = target_overlay_valid ? target_debug_temporal_iou : 0.0f;
    payload.target_debug_track_dir_value = target_overlay_valid ? static_cast<int16_t>(target_debug_track_dir) : 0;
    payload.target_debug_crop_side_value = target_overlay_valid ? static_cast<int16_t>(target_debug_crop_side) : 0;
    payload.target_debug_hold_side_value = target_overlay_valid ? static_cast<int16_t>(target_debug_hold_side) : 0;
    payload.target_debug_contour_count_value = target_overlay_valid ? static_cast<int16_t>(target_debug_contour_count) : 0;
    payload.target_debug_candidate_count_value = target_overlay_valid ? static_cast<int16_t>(target_debug_candidate_count) : 0;
    payload.target_debug_refined_contour_count_value =
        target_overlay_valid ? static_cast<int16_t>(target_debug_refined_contour_count) : 0;
    payload.reserved_debug_value = target_overlay_valid ? static_cast<int16_t>(target_ai_class_id) : -1;
    payload.target_debug_refined_best_score_value = target_overlay_valid ? target_debug_refined_best_score : 0.0f;
    payload.lab_lane_profile_y_value = target_overlay_valid ? clamp_i16(static_cast<float>(target_lab_lane_profile_y)) : 0;
    payload.lab_lane_profile_h_value = target_overlay_valid ? clamp_i16(static_cast<float>(target_lab_lane_profile_h)) : 0;
    for(int row = 0; row < TARGET_LAB_LANE_PROFILE_CAPACITY; ++row)
    {
        payload.lab_lane_left_values[row] = target_overlay_valid ? static_cast<int16_t>(target_lab_lane_left[row]) : 0;
        payload.lab_lane_right_values[row] = target_overlay_valid ? static_cast<int16_t>(target_lab_lane_right[row]) : 0;
    }
    payload.current_steer_error_value = current_steer_error;
    payload.straight_curve_error_threshold_value = straight_curve_error_threshold;
    payload.curve_bypass_centerline_shift_scale_value = curve_bypass_centerline_shift_scale;
    payload.bypass_exit_encoder_threshold_value = bypass_exit_encoder_threshold;
    payload.bypass_fast_steer_boost_value = bypass_fast_steer_boost;
    payload.bypass_mode_value = static_cast<int16_t>(bypass_mode);
    payload.bypass_turn_dir_value = static_cast<int16_t>(bypass_turn_dir);
    payload.bypass_curve_side_value = static_cast<int16_t>(bypass_curve_side);
    payload.bypass_exit_red_lost_value = static_cast<int16_t>(bypass_exit_red_lost ? 1 : 0);
    payload.bypass_exit_encoder_ready_value = static_cast<int16_t>(bypass_exit_encoder_ready ? 1 : 0);
    payload.bypass_curve_scan_widen_active_value =
        static_cast<int16_t>(bypass_curve_scan_widen_active ? 1 : 0);
    payload.bypass_fast_steer_boost_active_value =
        static_cast<int16_t>(bypass_fast_steer_boost_active ? 1 : 0);
    payload.bypass_fast_steer_boost_applied_value = bypass_fast_steer_boost_applied;
    payload.bypass_centerline_rule_value = static_cast<int16_t>(bypass_centerline_rule);
    payload.bypass_centerline_valid_value = static_cast<int16_t>(bypass_centerline_valid ? 1 : 0);
    payload.bypass_exit_require_both_value = static_cast<int16_t>(bypass_exit_require_both ? 1 : 0);
    payload.reserved_bypass_value = 0;
    payload.left_search_start = cache.left_search_start;
    payload.right_search_start = cache.right_search_start;
    payload.aim_point_ipm = cache.aim_point_ipm;
    payload.aim_point_raw = cache.aim_point_raw;
    payload.longest_white_top_point =
        ((image_tc264_longest_white_x >= 0) && (image_tc264_longest_white_top_y >= 0))
            ? make_point(
                  static_cast<float>(image_tc264_longest_white_x),
                  static_cast<float>(image_tc264_longest_white_top_y))
            : invalid_point();
    payload.circle_peak_preference_used_value =
        static_cast<int16_t>(image_tc264_white_peak_preference_used);
    payload.circle_peak_preference_next_value =
        static_cast<int16_t>(circle_tc264_white_peak_preference);
    payload.circle_patch_active_value = static_cast<int16_t>(circle_debug_patch_active ? 1 : 0);
    payload.circle_patch_kind_value = static_cast<int16_t>(circle_debug_patch_kind);
    payload.circle_patch_start_source_value = static_cast<int16_t>(circle_debug_patch_start_source);
    payload.circle_patch_target_idx_value = static_cast<int16_t>(circle_debug_patch_target_idx);
    payload.circle_patch_steps_value = static_cast<int16_t>(circle_debug_patch_steps);
    payload.tc264_white_peak_sample_count_value =
        static_cast<int16_t>(image_tc264_white_peak_sample_count);
    payload.tc264_white_peak_accepted_count_value =
        static_cast<int16_t>(image_tc264_white_peak_accepted_count);
    payload.tc264_white_peak_selected_rank_value =
        static_cast<int16_t>(image_tc264_white_peak_selected_rank);
    payload.tc264_white_peak_fallback_to_global_value =
        static_cast<int16_t>(image_tc264_white_peak_fallback_to_global);
    payload.reserved_circle_debug_value =
        static_cast<int16_t>(image_out_of_bounds_zero_height_frames);
    payload.circle_patch_start = circle_debug_patch_active
        ? make_point(circle_debug_patch_start_x, circle_debug_patch_start_y)
        : invalid_point();
    payload.circle_patch_end = circle_debug_patch_active
        ? make_point(circle_debug_patch_end_x, circle_debug_patch_end_y)
        : invalid_point();
    payload.circle_patch_control = circle_debug_patch_active
        ? make_point(circle_debug_patch_ctrl_x, circle_debug_patch_ctrl_y)
        : invalid_point();
    payload.circle_patch_curve_factor_value =
        circle_debug_patch_active ? circle_debug_patch_curve_factor : 0.0f;
    payload.circle_patch_dist_value = circle_debug_patch_active ? circle_debug_patch_dist : 0.0f;
    payload.tc264_white_peak_global =
        (image_tc264_white_peak_global_x >= 0)
            ? make_point(
                  static_cast<float>(image_tc264_white_peak_global_x),
                  static_cast<float>(image_tc264_white_peak_global_top_y))
            : invalid_point();
    payload.tc264_white_peak_first =
        (image_tc264_white_peak_first_x >= 0)
            ? make_point(
                  static_cast<float>(image_tc264_white_peak_first_x),
                  static_cast<float>(image_tc264_white_peak_first_top_y))
            : invalid_point();
    payload.tc264_white_peak_second =
        (image_tc264_white_peak_second_x >= 0)
            ? make_point(
                  static_cast<float>(image_tc264_white_peak_second_x),
                  static_cast<float>(image_tc264_white_peak_second_top_y))
            : invalid_point();
    payload.tc264_white_peak_global_height_value =
        static_cast<int16_t>(image_tc264_white_peak_global_height);
    payload.tc264_white_peak_first_height_value =
        static_cast<int16_t>(image_tc264_white_peak_first_height);
    payload.tc264_white_peak_second_height_value =
        static_cast<int16_t>(image_tc264_white_peak_second_height);
    payload.reserved_peak_debug_value = static_cast<int16_t>(image_out_of_bounds_locked ? 1 : 0);
    payload.candidate_angle_value = control_debug_current_pure_angle;
    payload.centerline_y_span_value = control_debug_centerline_y_span;
    payload.centerline_max_gap_value = control_debug_centerline_max_gap;
    payload.weak_geometry_value = static_cast<int16_t>(control_debug_weak_geometry ? 1 : 0);
    payload.aim_idx_value = static_cast<int16_t>(control_debug_aim_idx);
    payload.motor_speed_left_value = 0;
    payload.motor_speed_right_value = 0;
    payload.mixer_base_pwm_value = 0.0f;
    payload.mixer_turn_pwm_value = 0.0f;
    payload.mixer_raw_left_pwm_value = 0.0f;
    payload.mixer_raw_right_pwm_value = 0.0f;
    payload.mixer_mixed_left_pwm_value = 0.0f;
    payload.mixer_mixed_right_pwm_value = 0.0f;
    payload.mixer_blend_value = 0.0f;
    payload.mixer_outer_base_scale_value = 0.0f;
    payload.mixer_outer_turn_scale_value = 0.0f;
    payload.mixer_inner_turn_scale_value = 0.0f;
    payload.mixer_active_value = 0;
    payload.mixer_outer_wheel_value = 0;
    payload.mixer_inner_wheel_value = 0;
    payload.reserved_mixer_debug_value = 0;
    payload.speed_pid_kp_value = 0.0f;
    payload.speed_pid_ki_value = 0.0f;
    payload.speed_pid_kd_value = 0.0f;
    payload.speed_pid_target_value = 0.0f;
    payload.speed_pid_current_value = 0.0f;
    payload.speed_pid_error_before_value = 0.0f;
    payload.speed_pid_error_value = 0.0f;
    payload.speed_pid_sum_before_value = 0.0f;
    payload.speed_pid_sum_after_unclamped_value = 0.0f;
    payload.speed_pid_sum_error_value = 0.0f;
    payload.speed_pid_integral_limit_value = 0.0f;
    payload.speed_pid_out_limit_value = 0.0f;
    payload.speed_pid_effective_ki_value = 0.0f;
    payload.speed_pid_p_term_value = 0.0f;
    payload.speed_pid_i_term_value = 0.0f;
    payload.speed_pid_d_term_value = 0.0f;
    payload.speed_pid_raw_out_value = 0.0f;
    payload.speed_pid_out_value = 0.0f;
    payload.speed_pid_flags_value = 0;
    payload.reserved_speed_pid_value = 0;
    payload.steer_angle_pid_kp_value = 0.0f;
    payload.steer_angle_pid_ki_value = 0.0f;
    payload.steer_angle_pid_kd_value = 0.0f;
    payload.steer_angle_pid_target_value = 0.0f;
    payload.steer_angle_pid_current_value = 0.0f;
    payload.steer_angle_pid_error_before_value = 0.0f;
    payload.steer_angle_pid_error_value = 0.0f;
    payload.steer_angle_pid_sum_before_value = 0.0f;
    payload.steer_angle_pid_sum_after_unclamped_value = 0.0f;
    payload.steer_angle_pid_sum_error_value = 0.0f;
    payload.steer_angle_pid_integral_limit_value = 0.0f;
    payload.steer_angle_pid_out_limit_value = 0.0f;
    payload.steer_angle_pid_effective_ki_value = 0.0f;
    payload.steer_angle_pid_p_term_value = 0.0f;
    payload.steer_angle_pid_i_term_value = 0.0f;
    payload.steer_angle_pid_d_term_value = 0.0f;
    payload.steer_angle_pid_raw_out_value = 0.0f;
    payload.steer_angle_pid_out_value = 0.0f;
    payload.steer_angle_pid_flags_value = 0;
    payload.reserved_steer_angle_pid_value = 0;
    payload.steer_gyro_pid_kp_value = 0.0f;
    payload.steer_gyro_pid_ki_value = 0.0f;
    payload.steer_gyro_pid_kd_value = 0.0f;
    payload.steer_gyro_pid_target_value = 0.0f;
    payload.steer_gyro_pid_current_value = 0.0f;
    payload.steer_gyro_pid_error_before_value = 0.0f;
    payload.steer_gyro_pid_error_value = 0.0f;
    payload.steer_gyro_pid_sum_before_value = 0.0f;
    payload.steer_gyro_pid_sum_after_unclamped_value = 0.0f;
    payload.steer_gyro_pid_sum_error_value = 0.0f;
    payload.steer_gyro_pid_integral_limit_value = 0.0f;
    payload.steer_gyro_pid_out_limit_value = 0.0f;
    payload.steer_gyro_pid_effective_ki_value = 0.0f;
    payload.steer_gyro_pid_p_term_value = 0.0f;
    payload.steer_gyro_pid_i_term_value = 0.0f;
    payload.steer_gyro_pid_d_term_value = 0.0f;
    payload.steer_gyro_pid_raw_out_value = 0.0f;
    payload.steer_gyro_pid_out_value = 0.0f;
    payload.steer_gyro_pid_flags_value = 0;
    payload.reserved_steer_gyro_pid_value = 0;
    payload.speed_decision_aim_speed_value = 0.0f;
    payload.speed_decision_target_speed_value = 0.0f;
    payload.speed_decision_min_speed_value = 0.0f;
    payload.speed_decision_guide_value = 0.0f;
    payload.speed_decision_guide_up_value = 0.0f;
    payload.speed_decision_pure_angle_value = 0.0f;
    payload.speed_decision_scale_value = 0.0f;
    payload.dynamic_speed_active_value = 0;
    payload.speed_integral_action_value = 0;
    payload.steer_integral_action_value = 0;
    payload.reserved_pid_debug_value = 0;
    payload.speed_decision_curve_left_target_speed_value = 0.0f;
    payload.speed_decision_curve_right_target_speed_value = 0.0f;
    payload.speed_decision_curve_outer_target_speed_value = 0.0f;
    payload.speed_decision_curve_inner_target_speed_value = 0.0f;
    payload.speed_decision_curve_inner_target_ratio_value = 0.0f;
    payload.speed_decision_curve_target_active_value = 0;
    payload.speed_decision_curve_outer_wheel_value = 0;
    payload.speed_decision_curve_inner_wheel_value = 0;
    payload.reserved_curve_target_debug_value = 0;
}

/**
 * 实现说明：
 * 1. 基于公共缓存组装一份与图像帧强同步的精简元数据载荷。
 * 2. 仅保留 viewer 按帧重建关键叠加所需的信息，减少同步元数据体积。
 * 注意：该载荷不包含完整版文本和全部调试字段。
 * 副作用：会完整覆盖传入 `payload`。
 */
void fill_sync_metadata_payload(
    fast_viewer_e08_sync_meta_payload &payload,
    uint32_t frame_id,
    uint32_t width,
    uint32_t height)
{
    const fast_viewer_metadata_common_cache &cache = build_metadata_common_cache(frame_id, width, height);
    payload.version = FAST_VIEWER_SYNC_META_VERSION;
    payload.reserved = 0;
    payload.frame_id = frame_id;
    payload.source_timestamp_ms = cache.source_timestamp_ms;
    payload.image_width = static_cast<uint16_t>(width);
    payload.image_height = static_cast<uint16_t>(height);
    payload.line_scan_begin_y_value = cache.line_scan_begin_y_value;
    payload.reserved_head_value = 0;
    payload.flags = cache.flags;
    payload.start0 = cache.start0;
    payload.start1 = cache.start1;
    payload.lpt0_raw = cache.lpt0_raw;
    payload.lpt1_raw = cache.lpt1_raw;
    payload.far_lpt0_raw = cache.far_lpt0_raw;
    payload.far_lpt1_raw = cache.far_lpt1_raw;
    payload.car_pos = cache.car_pos;
    std::memcpy(payload.target_trap, cache.target_trap, sizeof(payload.target_trap));
    std::memcpy(payload.target_ipm, cache.target_ipm, sizeof(payload.target_ipm));
    std::memcpy(payload.target_crop_ipm, cache.target_crop_ipm, sizeof(payload.target_crop_ipm));
    payload.compute_ms_value = cache.control_snapshot.compute_ms;
    payload.raw_left_count = cache.raw_left_count;
    payload.raw_right_count = cache.raw_right_count;
    payload.far_left_count = cache.far_left_count;
    payload.far_right_count = cache.far_right_count;
    payload.bird_left_count = cache.bird_left_count;
    payload.bird_right_count = cache.bird_right_count;
    payload.bird_mid_count = cache.bird_mid_count;
    payload.raw_mid_count = cache.raw_mid_count;
    std::memcpy(payload.raw_left, cache.raw_left, sizeof(payload.raw_left));
    std::memcpy(payload.raw_right, cache.raw_right, sizeof(payload.raw_right));
    std::memcpy(payload.far_left, cache.far_left, sizeof(payload.far_left));
    std::memcpy(payload.far_right, cache.far_right, sizeof(payload.far_right));
    std::memcpy(payload.bird_left, cache.bird_left, sizeof(payload.bird_left));
    std::memcpy(payload.bird_right, cache.bird_right, sizeof(payload.bird_right));
    std::memcpy(payload.bird_mid, cache.bird_mid, sizeof(payload.bird_mid));
    std::memcpy(payload.raw_mid, cache.raw_mid, sizeof(payload.raw_mid));
    payload.left_search_start = cache.left_search_start;
    payload.right_search_start = cache.right_search_start;
    payload.aim_point_ipm = cache.aim_point_ipm;
    payload.aim_point_raw = cache.aim_point_raw;
    payload.guide_value = Guide;
    payload.candidate_angle_value = control_debug_current_pure_angle;
    payload.centerline_y_span_value = control_debug_centerline_y_span;
    payload.centerline_max_gap_value = control_debug_centerline_max_gap;
    payload.weak_geometry_value = static_cast<int16_t>(control_debug_weak_geometry ? 1 : 0);
    payload.aim_idx_value = static_cast<int16_t>(control_debug_aim_idx);
    payload.target_debug_enc_diff_value = static_cast<int32_t>(target_debug_enc_diff);
}

/**
 * 实现说明：
 * 1. 先填充固定格式的完整版元数据载荷。
 * 2. 若目标 ROI 可用，则在尾部附带灰度 ROI；否则根据配置附带压缩后的 Lab 掩膜。
 * 3. 同时更新尾部头信息与总发送字节数，供统一分片发送函数使用。
 * 注意：附加图像采用单独尾部协议描述，viewer 侧需按 `tail.format` 解码。
 * 副作用：会覆盖线程局部发送缓冲和可能的附加 payload。
 */
void fill_metadata_send_buffer(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    fast_viewer_metadata_send_buffer &buffer)
{
    fill_metadata_payload(buffer.packet.payload, frame_id, width, height);

    int roi_x = target_lab_roi_x;
    int roi_y = target_lab_roi_y;
    int roi_w = target_lab_roi_w;
    int roi_h = target_lab_roi_h;
    if((roi_x < 0) || (roi_y < 0) || (roi_w <= 0) || (roi_h <= 0))
    {
        roi_x = 0;
        roi_y = 0;
        roi_w = 0;
        roi_h = 0;
    }
    else
    {
        roi_x = std::max(0, std::min(roi_x, MT9V03X_W - 1));
        roi_y = std::max(0, std::min(roi_y, MT9V03X_H - 1));
        roi_w = std::max(0, std::min(roi_w, MT9V03X_W - roi_x));
        roi_h = std::max(0, std::min(roi_h, MT9V03X_H - roi_y));
    }

    uint16_t aux_w = 0U;
    uint16_t aux_h = 0U;
    size_t aux_payload_size = 0U;
    uint8_t aux_format = FAST_VIEWER_AUX_IMAGE_NONE;
    const uint8_t *aux_payload_ptr = nullptr;
    if(target_overlay_matches_frame(frame_id) &&
       target_view_roi_valid &&
       (target_view_roi_width > 0U) &&
       (target_view_roi_height > 0U))
    {
        const size_t roi_pixel_count =
            static_cast<size_t>(target_view_roi_width) * static_cast<size_t>(target_view_roi_height);
        const size_t roi_rgb_bytes = roi_pixel_count * 3U;
        if(roi_rgb_bytes <= sizeof(target_view_roi_rgb))
        {
            aux_w = target_view_roi_width;
            aux_h = target_view_roi_height;
            aux_payload_size = roi_rgb_bytes;
            aux_format = FAST_VIEWER_AUX_IMAGE_RGB888;
            aux_payload_ptr = target_view_roi_rgb;
        }
    }
    else if(FAST_VIEWER_INCLUDE_LAB_MASK)
    {
        aux_w = static_cast<uint16_t>(roi_w);
        aux_h = static_cast<uint16_t>(roi_h);
        const size_t mask_pixel_count = static_cast<size_t>(aux_w) * static_cast<size_t>(aux_h);
        aux_payload_size = (mask_pixel_count + 7U) / 8U;
        aux_format = FAST_VIEWER_AUX_IMAGE_MASK1;
    }

    fast_viewer_lab_mask_tail_header &tail = buffer.packet.tail;
    tail.width = aux_w;
    tail.height = aux_h;
    tail.payload_size = static_cast<uint32_t>(aux_payload_size);
    tail.format = aux_format;
    tail.reserved[0] = 0U;
    tail.reserved[1] = 0U;
    tail.reserved[2] = 0U;

    buffer.total_size = sizeof(buffer.packet) + aux_payload_size;
    uint8_t *packed_ptr = buffer.aux_payload;
    if(((FAST_VIEWER_AUX_IMAGE_GRAY8 == aux_format) ||
        (FAST_VIEWER_AUX_IMAGE_RGB888 == aux_format)) &&
       (nullptr != packed_ptr) &&
       (nullptr != aux_payload_ptr) &&
       (aux_payload_size > 0U))
    {
        std::memcpy(packed_ptr, aux_payload_ptr, aux_payload_size);
    }
    else if((FAST_VIEWER_AUX_IMAGE_MASK1 == aux_format) &&
            FAST_VIEWER_INCLUDE_LAB_MASK &&
            (nullptr != packed_ptr) &&
            (aux_payload_size > 0U))
    {
        std::memset(packed_ptr, 0, aux_payload_size);
        size_t bit_index = 0U;
        for(int y = 0; y < roi_h; ++y)
        {
            for(int x = 0; x < roi_w; ++x, ++bit_index)
            {
                if(final_cv_mask[roi_y + y][roi_x + x] > 0U)
                {
                    packed_ptr[bit_index >> 3U] |= static_cast<uint8_t>(1U << (bit_index & 7U));
                }
            }
        }
    }

}

}

/**
 * 实现说明：
 * 1. 先清理旧的 UDP 发送器状态，确保重复初始化不会残留旧连接。
 * 2. 检查 IP、端口和分片大小后创建并初始化 UDP 发送对象。
 * 3. 分片大小会被限制在协议允许范围内。
 * 注意：该函数只建立发送链路，不会主动发送任何数据。
 * 副作用：会重置全局 UDP 发送器并更新全局分片大小。
 */
int fast_viewer_bridge_init(const char *viewer_ip, uint32_t viewer_port, size_t chunk_size_bytes)
{
    fast_viewer_bridge_deinit();

    if((nullptr == viewer_ip) || ('\0' == viewer_ip[0]) || (0U == viewer_port))
    {
        return -1;
    }

    g_chunk_size_bytes = std::max(
        static_cast<size_t>(FAST_VIEWER_CHUNK_SIZE_MIN),
        std::min(chunk_size_bytes, static_cast<size_t>(FAST_VIEWER_CHUNK_SIZE_MAX)));

    g_udp_sender = std::make_unique<zf_driver_udp>();
    if(0 != g_udp_sender->init(viewer_ip, viewer_port))
    {
        g_udp_sender.reset();
        return -1;
    }

    return 0;
}

/**
 * 实现说明：
 * 1. 释放全局 UDP 发送器对象。
 * 2. 释放后后续发送接口会因链路未启用而直接失败。
 * 注意：这是一个幂等清理操作，可重复调用。
 * 副作用：会关闭 viewer 发送链路。
 */
void fast_viewer_bridge_deinit(void)
{
    g_udp_sender.reset();
}

/**
 * 实现说明：
 * 1. 通过判断全局 UDP 发送器是否存在来确认链路是否已启用。
 * 2. 不访问网络，也不检查远端是否真实在线。
 * 注意：仅表示本地发送侧准备完毕。
 * 副作用：无。
 */
bool fast_viewer_bridge_is_enabled(void)
{
    return static_cast<bool>(g_udp_sender);
}

/**
 * 实现说明：
 * 1. 把控制环关键观测量写入共享快照。
 * 2. viewer 元数据在发送时会读取这份快照，与图像帧一起展示。
 * 注意：使用互斥锁保护，避免图像线程和控制线程并发读写冲突。
 * 副作用：会更新全局控制快照缓冲。
 */
void fast_viewer_bridge_publish_control(
    float vision_angle,
    float target_yaw_rate,
    float real_yaw_rate,
    float target_speed,
    float real_speed,
    float steer_output,
    float left_pwm,
    float right_pwm)
{
    std::lock_guard<std::mutex> lock(g_control_mutex);
    write_control_snapshot_locked(
        g_control_snapshot,
        vision_angle,
        target_yaw_rate,
        real_yaw_rate,
        target_speed,
        real_speed,
        steer_output,
        left_pwm,
        right_pwm);
}

/**
 * 实现说明：
 * 1. 将混控前后 PWM 与当前系数写入共享控制快照。
 * 2. 离线包解析后可直接按命名字段判断内外轮差速是否合理。
 * 注意：字段只用于调试，不参与控制回路计算。
 * 副作用：会更新全局控制快照缓冲。
 */
void fast_viewer_bridge_publish_motor_mixer_debug(
    float base_pwm,
    float turn_pwm,
    float raw_left_pwm,
    float raw_right_pwm,
    float mixed_left_pwm,
    float mixed_right_pwm,
    float mixer_blend,
    float outer_base_scale,
    float outer_turn_scale,
    float inner_turn_scale,
    int mixer_active,
    int outer_wheel,
    int inner_wheel)
{
    std::lock_guard<std::mutex> lock(g_control_mutex);
    write_motor_mixer_snapshot_locked(
        g_control_snapshot,
        base_pwm,
        turn_pwm,
        raw_left_pwm,
        raw_right_pwm,
        mixed_left_pwm,
        mixed_right_pwm,
        mixer_blend,
        outer_base_scale,
        outer_turn_scale,
        inner_turn_scale,
        mixer_active,
        outer_wheel,
        inner_wheel);
}

/**
 * 实现说明：
 * 1. 在同一把锁内写入控制量和混控量，保证同一份元数据里的字段同源。
 * 2. 主要用于后续离线包判断 k_inner_turn 扫描效果。
 * 注意：字段只用于上位机显示和离线分析。
 * 副作用：会更新全局控制快照缓冲。
 */
void fast_viewer_bridge_publish_control_with_motor_mixer_debug(
    float vision_angle,
    float target_yaw_rate,
    float real_yaw_rate,
    float target_speed,
    float real_speed,
    float steer_output,
    float left_pwm,
    float right_pwm,
    float base_pwm,
    float turn_pwm,
    float raw_left_pwm,
    float raw_right_pwm,
    float mixed_left_pwm,
    float mixed_right_pwm,
    float mixer_blend,
    float outer_base_scale,
    float outer_turn_scale,
    float inner_turn_scale,
    int mixer_active,
    int outer_wheel,
    int inner_wheel)
{
    std::lock_guard<std::mutex> lock(g_control_mutex);
    write_control_snapshot_locked(
        g_control_snapshot,
        vision_angle,
        target_yaw_rate,
        real_yaw_rate,
        target_speed,
        real_speed,
        steer_output,
        left_pwm,
        right_pwm);
    write_motor_mixer_snapshot_locked(
        g_control_snapshot,
        base_pwm,
        turn_pwm,
        raw_left_pwm,
        raw_right_pwm,
        mixed_left_pwm,
        mixed_right_pwm,
        mixer_blend,
        outer_base_scale,
        outer_turn_scale,
        inner_turn_scale,
        mixer_active,
        outer_wheel,
        inner_wheel);
}

void fast_viewer_bridge_publish_pid_debug(
    const FastViewerPidDebugSnapshot &speed_pid,
    const FastViewerPidDebugSnapshot &steer_angle_pid,
    const FastViewerPidDebugSnapshot &steer_gyro_pid,
    const FastViewerSpeedDecisionDebug &speed_decision)
{
    std::lock_guard<std::mutex> lock(g_control_mutex);
    write_pid_debug_snapshot_locked(
        g_control_snapshot,
        speed_pid,
        steer_angle_pid,
        steer_gyro_pid,
        speed_decision);
}

void fast_viewer_bridge_publish_control_with_motor_mixer_and_pid_debug(
    float vision_angle,
    float target_yaw_rate,
    float real_yaw_rate,
    float target_speed,
    float real_speed,
    float steer_output,
    float left_pwm,
    float right_pwm,
    float base_pwm,
    float turn_pwm,
    float raw_left_pwm,
    float raw_right_pwm,
    float mixed_left_pwm,
    float mixed_right_pwm,
    float mixer_blend,
    float outer_base_scale,
    float outer_turn_scale,
    float inner_turn_scale,
    int mixer_active,
    int outer_wheel,
    int inner_wheel,
    const FastViewerPidDebugSnapshot &speed_pid,
    const FastViewerPidDebugSnapshot &steer_angle_pid,
    const FastViewerPidDebugSnapshot &steer_gyro_pid,
    const FastViewerSpeedDecisionDebug &speed_decision)
{
    std::lock_guard<std::mutex> lock(g_control_mutex);
    write_control_snapshot_locked(
        g_control_snapshot,
        vision_angle,
        target_yaw_rate,
        real_yaw_rate,
        target_speed,
        real_speed,
        steer_output,
        left_pwm,
        right_pwm);
    write_motor_mixer_snapshot_locked(
        g_control_snapshot,
        base_pwm,
        turn_pwm,
        raw_left_pwm,
        raw_right_pwm,
        mixed_left_pwm,
        mixed_right_pwm,
        mixer_blend,
        outer_base_scale,
        outer_turn_scale,
        inner_turn_scale,
        mixer_active,
        outer_wheel,
        inner_wheel);
    write_pid_debug_snapshot_locked(
        g_control_snapshot,
        speed_pid,
        steer_angle_pid,
        steer_gyro_pid,
        speed_decision);
}

/**
 * 实现说明：
 * 1. 把最近一帧图像处理耗时写入共享快照。
 * 2. viewer 元数据随后会把该值带给上位机。
 * 注意：耗时值被压缩为 `float` 存储。
 * 副作用：会更新全局控制快照中的 `compute_ms`。
 */
void fast_viewer_bridge_publish_compute_ms(double compute_ms)
{
    std::lock_guard<std::mutex> lock(g_control_mutex);
    g_control_snapshot.compute_ms = static_cast<float>(compute_ms);
}

/**
 * 实现说明：
 * 1. 将 JPEG 帧参数直接转交给统一的分片发送函数。
 * 2. 格式字段固定标记为 MJPG。
 * 注意：函数自身不再额外检查 JPEG 内容合法性。
 * 副作用：成功时会通过 UDP 发送 MJPG 分片。
 */
bool fast_viewer_bridge_send_mjpg_frame(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    const uint8_t *frame_ptr,
    size_t frame_size,
    uint32_t &packet_count)
{
    return send_chunked_payload(
        FAST_VIEWER_FORMAT_MJPG,
        frame_id,
        width,
        height,
        frame_ptr,
        frame_size,
        packet_count);
}

/**
 * 实现说明：
 * 1. 将灰度原始帧参数转交给统一的分片发送函数。
 * 2. 格式字段固定标记为 Gray8。
 * 注意：调用方需保证 `frame_size` 与宽高匹配。
 * 副作用：成功时会通过 UDP 发送 Gray8 分片。
 */
bool fast_viewer_bridge_send_gray8_frame(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    const uint8_t *frame_ptr,
    size_t frame_size,
    uint32_t &packet_count)
{
    return send_chunked_payload(
        FAST_VIEWER_FORMAT_GRAY8,
        frame_id,
        width,
        height,
        frame_ptr,
        frame_size,
        packet_count);
}

/**
 * 实现说明：
 * 1. 使用线程局部发送缓冲构建完整版元数据包。
 * 2. 再按元数据格式走统一分片发送逻辑。
 * 注意：线程局部缓冲可避免不同发送线程之间互相覆盖。
 * 副作用：成功时会发送完整版 viewer 元数据。
 */
bool fast_viewer_bridge_send_metadata(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    uint32_t &packet_count)
{
    static thread_local fast_viewer_metadata_send_buffer payload;
    fill_metadata_send_buffer(frame_id, width, height, payload);
    return send_chunked_payload(
        FAST_VIEWER_FORMAT_META,
        frame_id,
        width,
        height,
        payload.payload_data(),
        payload.total_size,
        packet_count);
}

/**
 * 实现说明：
 * 1. 构建精简同步元数据载荷。
 * 2. 再复用统一分片发送路径发往上位机。
 * 注意：该接口强调与图像帧的一致性，字段相对更精简。
 * 副作用：成功时会发送同步元数据分片。
 */
bool fast_viewer_bridge_send_sync_metadata(
    uint32_t frame_id,
    uint32_t width,
    uint32_t height,
    uint32_t &packet_count)
{
    static thread_local fast_viewer_metadata_send_buffer payload;
    fill_metadata_send_buffer(frame_id, width, height, payload);
    return send_chunked_payload(
        FAST_VIEWER_FORMAT_META_SYNC,
        frame_id,
        width,
        height,
        payload.payload_data(),
        payload.total_size,
        packet_count);
}
