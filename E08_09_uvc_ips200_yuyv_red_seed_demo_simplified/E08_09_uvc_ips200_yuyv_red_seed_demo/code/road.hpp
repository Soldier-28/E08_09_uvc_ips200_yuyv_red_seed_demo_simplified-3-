#ifndef _ROAD_HPP_
#define _ROAD_HPP_

/*
 * 道路形态模块。
 * 用于给控制层提供“当前更像直道还是弯道”的粗分类结果。
 */

#include "my_headfile.hpp"

// 定义道路类型枚举
enum road_type_e {
    ROAD_NORMAL = 0,
    CURVE_NONE,
    CURVE_NEAR,
    CURVE_IN,
    CURVE_OUT,
    CURVE_CURVE,
    CURVE_S_CURVE,
    LONG_STRAIGHT,
    SHORT_STRAIGHT
};

extern enum road_type_e road_type;

/**
 * 功能：根据当前边线与角度特征更新赛道形态状态。
 * 参数：无。
 * 返回：无。
 * 说明：只提供粗粒度的道路分类结果，供速度控制或特殊元素策略参考。
 */
void check_road(void);

#endif
