#include "road.hpp"

// 全局变量初始化
enum road_type_e road_type = ROAD_NORMAL;

/**
 * 实现说明：
 * 1. 仅在普通巡线阶段生效，若车辆正处于圆环、十字或盲行状态则直接跳过。
 * 2. 结合近端/远端角度、边线点数和历史状态，在直道、入弯、弯中、出弯与 S 弯间切换。
 * 注意：当前判据完全依赖经验阈值，适合本赛道标定，不应视为通用曲率估计算法。
 * 副作用：会更新全局 `road_type`，从而影响后续上层策略判断。
 */
void check_road(void) {
    // 只有在非十字、非圆环、非盲跑状态下，才进行普通赛道类型判断
    if (circle_type == CIRCLE_NONE && cross_type == CROSS_NONE && !target_is_blind_passing) {
        
        // 1. 长直道判断
        if (fabs(pure_angle_up_up) < 0.75f && fabs(pure_angle_up) < 0.75f && 
           (road_type == ROAD_NORMAL || road_type == CURVE_S_CURVE)) {
            road_type = LONG_STRAIGHT;
        }
        // 2. 普通直道判断 (远端有角度，但近端没角度，说明快入弯了)
        else if (fabs(pure_angle) < 2.0f && fabs(Guide_up_up) > 15.0f && 
                (road_type == LONG_STRAIGHT || road_type == SHORT_STRAIGHT)) {
            road_type = ROAD_NORMAL;
        }
        // 3. 准备入弯 / S弯判断
        else if (2.0f < fabs(pure_angle) && fabs(pure_angle) < 5.5f && 
                (road_type == CURVE_NONE || road_type == ROAD_NORMAL)) {
            if (rpts0s_num < 40 || rpts1s_num < 40) road_type = CURVE_NEAR;
            else road_type = CURVE_S_CURVE;
        }
        // 4. 弯道中判断
        else if (fabs(pure_angle) >= 5.5f && 
                (road_type == CURVE_NEAR || road_type == CURVE_CURVE)) {
            road_type = CURVE_IN;
        }
        // 5. 出弯 / 连续弯判断
        else if (2.0f < fabs(pure_angle) && fabs(pure_angle) < 5.5f && road_type == CURVE_IN) {
            if (fabs(pure_angle) < 2.2f) {
                if (pure_angle_up_up > 4.2f || fabs(Guide_up_up) > 45.0f) road_type = CURVE_CURVE;
                else road_type = CURVE_OUT;
            }
        }
        // 6. 出弯结束，回归正常
        else if (fabs(pure_angle) < 1.0f && road_type == CURVE_OUT) {
            road_type = ROAD_NORMAL;
        }
        // 7. S弯连续触发
        else if (road_type == CURVE_S_CURVE && rpts0s_num < 55 && rpts1s_num < 55 && fabs(Guide_up_up) > 45.0f) {
            road_type = CURVE_IN;
        }
    }
}
