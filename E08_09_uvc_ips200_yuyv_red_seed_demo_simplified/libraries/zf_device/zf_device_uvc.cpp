/*********************************************************************************************************************
* LS2K0300 Opensourec Library 即（LS2K0300 开源库）是一个基于官方 SDK 接口的第三方开源库
* Copyright (c) 2022 SEEKFREE 逐飞科技
*
* 本文件是LS2K0300 开源库的一部分
*
* LS2K0300 开源库 是免费软件
* 您可以根据自由软件基金会发布的 GPL（GNU General Public License，即 GNU通用公共许可证）的条款
* 即 GPL 的第3版（即 GPL3.0）或（您选择的）任何后来的版本，重新发布和/或修改它
*
* 本开源库的发布是希望它能发挥作用，但并未对其作任何的保证
* 甚至没有隐含的适销性或适合特定用途的保证
* 更多细节请参见 GPL
*
* 您应该在收到本开源库的同时收到一份 GPL 的副本
* 如果没有，请参阅<https://www.gnu.org/licenses/>
*
* 额外注明：
* 本开源库使用 GPL3.0 开源许可证协议 以上许可申明为译文版本
* 许可申明英文版在 libraries/doc 文件夹下的 GPL3_permission_statement.txt 文件中
* 许可证副本在 libraries 文件夹下 即该文件夹下的 LICENSE 文件
* 欢迎各位使用并传播本程序 但修改内容时必须保留逐飞科技的版权声明（即本声明）
*
* 文件名称          main
* 公司名称          成都逐飞科技有限公司
* 适用平台          LS2K0300
* 店铺链接          https://seekfree.taobao.com/
*
* 修改记录
* 日期              作者           备注
* 2025-12-27        大W            first version
* 2026-01-14        补充           添加自动曝光相关接口
********************************************************************************************************************/

#include "zf_device_uvc.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iostream>

#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <unistd.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

namespace
{
constexpr uint32_t ZF_UVC_BUFFER_COUNT = 4;
constexpr int      ZF_UVC_WAIT_TIMEOUT_SECONDS = 2;

int xioctl(int fd, unsigned long request, void *arg)
{
    int ret = -1;
    do
    {
        ret = ioctl(fd, request, arg);
    }
    while((-1 == ret) && (EINTR == errno));

    return ret;
}

const char *pixel_format_to_string(uint32_t pixel_format)
{
    switch(pixel_format)
    {
        case V4L2_PIX_FMT_YUYV:  return "YUYV";
        case V4L2_PIX_FMT_MJPEG: return "MJPG";
        default:                 return "UNKNOWN";
    }
}

void resize_frame_to_output_if_needed(cv::Mat &frame)
{
    if(frame.empty())
    {
        return;
    }

    if((frame.cols == static_cast<int>(UVC_WIDTH)) && (frame.rows == static_cast<int>(UVC_HEIGHT)))
    {
        return;
    }

    const double scale_x = static_cast<double>(UVC_WIDTH) / static_cast<double>(frame.cols);
    const double scale_y = static_cast<double>(UVC_HEIGHT) / static_cast<double>(frame.rows);
    const double scale = std::min(scale_x, scale_y);
    const int resized_width = std::max(1, static_cast<int>(frame.cols * scale + 0.5));
    const int resized_height = std::max(1, static_cast<int>(frame.rows * scale + 0.5));

    cv::Mat resized_frame;
    cv::resize(frame, resized_frame, cv::Size(resized_width, resized_height), 0.0, 0.0, cv::INTER_AREA);

    cv::Mat output_frame(UVC_HEIGHT, UVC_WIDTH, frame.type(), cv::Scalar::all(0));
    const int offset_x = std::max(0, (static_cast<int>(UVC_WIDTH) - resized_width) / 2);
    const int offset_y = std::max(0, static_cast<int>(UVC_HEIGHT) - resized_height);
    resized_frame.copyTo(output_frame(cv::Rect(offset_x, offset_y, resized_width, resized_height)));
    frame = output_frame;
}
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 构造函数，初始化成员变量
// 参数说明 无
// 返回参数 无
// 使用示例 zf_device_uvc uvc_obj;
// 备注信息 初始化指针为空，摄像头状态为未打开
//-------------------------------------------------------------------------------------------------------------------
zf_device_uvc::zf_device_uvc()
    : capture_backend(CAPTURE_BACKEND_NONE),
      camera_fd(-1),
      current_buffer_index(-1),
      active_pixel_format(0),
      frame_width(UVC_WIDTH),
      frame_height(UVC_HEIGHT),
      frame_stride_bytes(0),
      frame_fps(UVC_FPS),
      current_buffer_bytes_used(0),
      stream_started(false),
      gray_image(nullptr),
      rgb_image(nullptr),
      rgb_swapped_image(nullptr),
      bottom_crop_rows(0U),
      frame_bgr_ready(false),
      frame_gray_ready(false),
      frame_rgb_ready(false),
      frame_rgb_swapped_ready(false),
      frame_yuyv_cropped_ready(false),
      frame_encoded_cropped_ready(false)
{
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 析构函数，释放摄像头资源
// 参数说明 无
// 返回参数 无
// 使用示例 自动调用，无需手动调用
// 备注信息 摄像头打开时才执行释放操作，防止重复释放
//-------------------------------------------------------------------------------------------------------------------
zf_device_uvc::~zf_device_uvc()
{
    close_camera();
}

void zf_device_uvc::invalidate_frame_cache()
{
    gray_image = nullptr;
    rgb_image = nullptr;
    rgb_swapped_image = nullptr;
    frame_bgr_ready = false;
    frame_gray_ready = false;
    frame_rgb_ready = false;
    frame_rgb_swapped_ready = false;
    frame_yuyv_cropped_ready = false;
    frame_encoded_cropped_ready = false;
}

void zf_device_uvc::reset_frame_storage()
{
    frame_mjpg.release();
    frame_gray.release();
    frame_rgb.release();
    frame_rgb_swapped.release();
    frame_yuyv_cropped.clear();
    frame_encoded_cropped.clear();
    invalidate_frame_cache();
}

void zf_device_uvc::apply_bottom_crop_to_mat(cv::Mat &frame) const
{
    if(frame.empty() || (0U == bottom_crop_rows))
    {
        return;
    }

    const int crop_rows = std::min(frame.rows, static_cast<int>(bottom_crop_rows));
    const int keep_rows = frame.rows - crop_rows;
    if(keep_rows < frame.rows)
    {
        frame.rowRange(keep_rows, frame.rows).setTo(cv::Scalar::all(0));
    }
}

bool zf_device_uvc::ensure_cropped_yuyv_frame()
{
    if(frame_yuyv_cropped_ready)
    {
        return true;
    }

    if((CAPTURE_BACKEND_V4L2_YUYV != capture_backend) || (0U == bottom_crop_rows))
    {
        return false;
    }

    const uint8_t *buffer_data = current_buffer_data();
    if((nullptr == buffer_data) || (0U == current_buffer_bytes_used) || (0U == frame_stride_bytes))
    {
        return false;
    }

    frame_yuyv_cropped.resize(current_buffer_bytes_used);
    std::memcpy(frame_yuyv_cropped.data(), buffer_data, current_buffer_bytes_used);

    const uint32_t available_rows = static_cast<uint32_t>(
        std::min<size_t>(frame_height, current_buffer_bytes_used / frame_stride_bytes));
    const uint32_t keep_rows =
        (bottom_crop_rows >= available_rows) ? 0U : (available_rows - bottom_crop_rows);

    for(uint32_t row = keep_rows; row < available_rows; ++row)
    {
        uint8_t *dst = frame_yuyv_cropped.data() + static_cast<size_t>(row) * frame_stride_bytes;
        for(uint32_t offset = 0; (offset + 3U) < frame_stride_bytes; offset += 4U)
        {
            dst[offset + 0U] = 0U;
            dst[offset + 1U] = 128U;
            dst[offset + 2U] = 0U;
            dst[offset + 3U] = 128U;
        }
    }

    frame_yuyv_cropped_ready = true;
    return true;
}

bool zf_device_uvc::is_v4l2_backend() const
{
    return (CAPTURE_BACKEND_V4L2_YUYV == capture_backend) || (CAPTURE_BACKEND_V4L2_MJPG == capture_backend);
}

const uint8_t *zf_device_uvc::current_buffer_data() const
{
    return current_buffer_data_locked();
}

const uint8_t *zf_device_uvc::current_buffer_data_locked() const
{
    if((current_buffer_index < 0) || (static_cast<size_t>(current_buffer_index) >= mapped_buffers.size()))
    {
        return nullptr;
    }

    return static_cast<const uint8_t *>(mapped_buffers[static_cast<size_t>(current_buffer_index)].start);
}

bool zf_device_uvc::queue_buffer(uint32_t index)
{
    struct v4l2_buffer buffer;
    std::memset(&buffer, 0, sizeof(buffer));
    buffer.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buffer.memory = V4L2_MEMORY_MMAP;
    buffer.index  = index;

    return (0 == xioctl(camera_fd, VIDIOC_QBUF, &buffer));
}

void zf_device_uvc::release_current_buffer()
{
    std::lock_guard<std::mutex> lock(buffer_state_mutex);
    if(!is_v4l2_backend() || (current_buffer_index < 0))
    {
        return;
    }

    mapped_buffer &buffer = mapped_buffers[static_cast<size_t>(current_buffer_index)];
    if(0U == buffer.hold_count)
    {
        if(!queue_buffer(static_cast<uint32_t>(current_buffer_index)))
        {
            std::cerr << "re-queue v4l2 buffer failed: " << std::strerror(errno) << std::endl;
        }
        else
        {
            buffer.queued = true;
        }
    }

    current_buffer_index = -1;
    current_buffer_bytes_used = 0;
}

void zf_device_uvc::close_camera()
{
    release_current_buffer();

    if(stream_started && (camera_fd >= 0))
    {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        if(0 != xioctl(camera_fd, VIDIOC_STREAMOFF, &type))
        {
            std::cerr << "stream off failed: " << std::strerror(errno) << std::endl;
        }
    }
    stream_started = false;

    for(mapped_buffer &buffer : mapped_buffers)
    {
        if((nullptr != buffer.start) && (0 != buffer.length))
        {
            munmap(buffer.start, buffer.length);
        }
        buffer.start = nullptr;
        buffer.length = 0;
        buffer.hold_count = 0U;
        buffer.queued = false;
    }
    mapped_buffers.clear();

    if(camera_fd >= 0)
    {
        close(camera_fd);
        camera_fd = -1;
    }

    if(cap.isOpened())
    {
        cap.release();
    }

    capture_backend = CAPTURE_BACKEND_NONE;
    active_pixel_format = 0;
    frame_width = UVC_WIDTH;
    frame_height = UVC_HEIGHT;
    frame_stride_bytes = 0;
    frame_fps = UVC_FPS;
    current_buffer_index = -1;
    current_buffer_bytes_used = 0;
    reset_frame_storage();
}

bool zf_device_uvc::decode_mjpg_frame(int read_mode, cv::Mat &output)
{
    const uint8_t *buffer_data = current_buffer_data();
    if((nullptr == buffer_data) || (0 == current_buffer_bytes_used))
    {
        return false;
    }

    cv::Mat encoded_data(1, static_cast<int>(current_buffer_bytes_used), CV_8UC1, const_cast<uint8_t *>(buffer_data));
    const int decode_flags =
        ((cv::IMREAD_GRAYSCALE == read_mode) || (cv::IMREAD_COLOR == read_mode))
            ? (read_mode | cv::IMREAD_IGNORE_ORIENTATION)
            : read_mode;
    cv::imdecode(encoded_data, decode_flags, &output);
    return !output.empty();
}

bool zf_device_uvc::ensure_bgr_frame()
{
    if(frame_bgr_ready)
    {
        return true;
    }

    if(CAPTURE_BACKEND_OPENCV == capture_backend)
    {
        resize_frame_to_output_if_needed(frame_mjpg);
        apply_bottom_crop_to_mat(frame_mjpg);
        frame_bgr_ready = !frame_mjpg.empty();
        return frame_bgr_ready;
    }

    if(CAPTURE_BACKEND_V4L2_YUYV == capture_backend)
    {
        const uint8_t *buffer_data = current_buffer_data();
        if(0U != bottom_crop_rows)
        {
            if(!ensure_cropped_yuyv_frame())
            {
                return false;
            }
            buffer_data = frame_yuyv_cropped.data();
        }
        if(nullptr == buffer_data)
        {
            return false;
        }

        cv::Mat yuyv_frame(
            static_cast<int>(frame_height),
            static_cast<int>(frame_width),
            CV_8UC2,
            const_cast<uint8_t *>(buffer_data),
            frame_stride_bytes);
        cv::cvtColor(yuyv_frame, frame_mjpg, cv::COLOR_YUV2BGR_YUY2);
        resize_frame_to_output_if_needed(frame_mjpg);
        apply_bottom_crop_to_mat(frame_mjpg);
        frame_bgr_ready = !frame_mjpg.empty();
        return frame_bgr_ready;
    }

    if(CAPTURE_BACKEND_V4L2_MJPG == capture_backend)
    {
        frame_bgr_ready = decode_mjpg_frame(cv::IMREAD_COLOR, frame_mjpg);
        resize_frame_to_output_if_needed(frame_mjpg);
        apply_bottom_crop_to_mat(frame_mjpg);
        return frame_bgr_ready;
    }

    return false;
}

bool zf_device_uvc::ensure_gray_frame()
{
    if(frame_gray_ready)
    {
        return true;
    }

    if(CAPTURE_BACKEND_V4L2_YUYV == capture_backend)
    {
        const uint8_t *buffer_data = current_buffer_data();
        if(0U != bottom_crop_rows)
        {
            if(!ensure_cropped_yuyv_frame())
            {
                return false;
            }
            buffer_data = frame_yuyv_cropped.data();
        }
        if(nullptr == buffer_data)
        {
            return false;
        }

        frame_gray.create(static_cast<int>(frame_height), static_cast<int>(frame_width), CV_8UC1);
        for(uint32_t row = 0; row < frame_height; ++row)
        {
            const uint8_t *src = buffer_data + row * frame_stride_bytes;
            uint8_t *dst = frame_gray.ptr<uint8_t>(static_cast<int>(row));
            for(uint32_t col = 0; col < frame_width; ++col)
            {
                dst[col] = src[col * 2];
            }
        }

        resize_frame_to_output_if_needed(frame_gray);
        apply_bottom_crop_to_mat(frame_gray);
        frame_gray_ready = true;
        return true;
    }

    if(CAPTURE_BACKEND_V4L2_MJPG == capture_backend)
    {
        if(frame_bgr_ready && !frame_mjpg.empty())
        {
            cv::cvtColor(frame_mjpg, frame_gray, cv::COLOR_BGR2GRAY);
            resize_frame_to_output_if_needed(frame_gray);
            apply_bottom_crop_to_mat(frame_gray);
            frame_gray_ready = !frame_gray.empty();
            return frame_gray_ready;
        }

        frame_gray_ready = decode_mjpg_frame(cv::IMREAD_GRAYSCALE, frame_gray);
        resize_frame_to_output_if_needed(frame_gray);
        apply_bottom_crop_to_mat(frame_gray);
        return frame_gray_ready;
    }

    if(!ensure_bgr_frame())
    {
        return false;
    }

    cv::cvtColor(frame_mjpg, frame_gray, cv::COLOR_BGR2GRAY);
    resize_frame_to_output_if_needed(frame_gray);
    apply_bottom_crop_to_mat(frame_gray);
    frame_gray_ready = !frame_gray.empty();
    return frame_gray_ready;
}

bool zf_device_uvc::ensure_rgb_frame()
{
    if(frame_rgb_ready)
    {
        return true;
    }

    if(!ensure_bgr_frame())
    {
        return false;
    }

    cv::cvtColor(frame_mjpg, frame_rgb, cv::COLOR_BGR2BGR565);
    frame_rgb_ready = !frame_rgb.empty();
    return frame_rgb_ready;
}

bool zf_device_uvc::ensure_swapped_rgb_frame()
{
    if(frame_rgb_swapped_ready)
    {
        return true;
    }

    if(!ensure_rgb_frame())
    {
        return false;
    }

    frame_rgb_swapped.create(frame_rgb.rows, frame_rgb.cols, frame_rgb.type());

    const uint16_t *src = reinterpret_cast<const uint16_t *>(frame_rgb.ptr(0));
    uint16_t *dst = reinterpret_cast<uint16_t *>(frame_rgb_swapped.ptr(0));
    const size_t pixel_count = frame_rgb.total();

    for(size_t i = 0; i < pixel_count; ++i)
    {
        const uint16_t pixel = src[i];
        dst[i] = static_cast<uint16_t>((pixel << 8) | (pixel >> 8));
    }

    frame_rgb_swapped_ready = true;
    return true;
}

bool zf_device_uvc::init_v4l2_backend(
    const char *path,
    uint32_t pixel_format,
    uint32_t request_width,
    uint32_t request_height,
    uint32_t request_fps)
{
    close_camera();

    camera_fd = open(path, O_RDWR | O_NONBLOCK, 0);
    if(camera_fd < 0)
    {
        return false;
    }

    struct v4l2_capability capability;
    std::memset(&capability, 0, sizeof(capability));
    if(0 != xioctl(camera_fd, VIDIOC_QUERYCAP, &capability))
    {
        close_camera();
        return false;
    }

    if(!(capability.capabilities & V4L2_CAP_VIDEO_CAPTURE) || !(capability.capabilities & V4L2_CAP_STREAMING))
    {
        close_camera();
        return false;
    }

    struct v4l2_format format;
    std::memset(&format, 0, sizeof(format));
    format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width = request_width;
    format.fmt.pix.height = request_height;
    format.fmt.pix.pixelformat = pixel_format;
    format.fmt.pix.field = V4L2_FIELD_ANY;
    if(0 != xioctl(camera_fd, VIDIOC_S_FMT, &format))
    {
        close_camera();
        return false;
    }

    if((format.fmt.pix.pixelformat != pixel_format) ||
       (format.fmt.pix.width != request_width) ||
       (format.fmt.pix.height != request_height))
    {
        close_camera();
        return false;
    }

    frame_width = format.fmt.pix.width;
    frame_height = format.fmt.pix.height;
    frame_stride_bytes = format.fmt.pix.bytesperline;
    if(0 == frame_stride_bytes)
    {
        frame_stride_bytes = (V4L2_PIX_FMT_YUYV == pixel_format) ? (frame_width * 2U) : 0U;
    }

    struct v4l2_streamparm stream_param;
    std::memset(&stream_param, 0, sizeof(stream_param));
    stream_param.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    stream_param.parm.capture.timeperframe.numerator = 1;
    stream_param.parm.capture.timeperframe.denominator = (request_fps > 0U) ? request_fps : UVC_FPS;
    if(0 == xioctl(camera_fd, VIDIOC_S_PARM, &stream_param))
    {
        if(stream_param.parm.capture.timeperframe.numerator > 0)
        {
            frame_fps =
                static_cast<double>(stream_param.parm.capture.timeperframe.denominator) /
                static_cast<double>(stream_param.parm.capture.timeperframe.numerator);
        }
    }

    struct v4l2_requestbuffers request;
    std::memset(&request, 0, sizeof(request));
    request.count = ZF_UVC_BUFFER_COUNT;
    request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    request.memory = V4L2_MEMORY_MMAP;
    if(0 != xioctl(camera_fd, VIDIOC_REQBUFS, &request))
    {
        close_camera();
        return false;
    }

    if(request.count < 2)
    {
        close_camera();
        return false;
    }

    mapped_buffers.resize(request.count);
    for(uint32_t i = 0; i < request.count; ++i)
    {
        struct v4l2_buffer buffer;
        std::memset(&buffer, 0, sizeof(buffer));
        buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buffer.memory = V4L2_MEMORY_MMAP;
        buffer.index = i;
        if(0 != xioctl(camera_fd, VIDIOC_QUERYBUF, &buffer))
        {
            close_camera();
            return false;
        }

        mapped_buffers[i].length = buffer.length;
        mapped_buffers[i].start = mmap(nullptr, buffer.length, PROT_READ | PROT_WRITE, MAP_SHARED, camera_fd, buffer.m.offset);
        if(MAP_FAILED == mapped_buffers[i].start)
        {
            mapped_buffers[i].start = nullptr;
            mapped_buffers[i].length = 0;
            mapped_buffers[i].hold_count = 0U;
            mapped_buffers[i].queued = false;
            close_camera();
            return false;
        }
        mapped_buffers[i].hold_count = 0U;
        mapped_buffers[i].queued = false;

        if(!queue_buffer(i))
        {
            close_camera();
            return false;
        }
        mapped_buffers[i].queued = true;
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if(0 != xioctl(camera_fd, VIDIOC_STREAMON, &type))
    {
        close_camera();
        return false;
    }

    stream_started = true;
    active_pixel_format = pixel_format;
    capture_backend = (V4L2_PIX_FMT_YUYV == pixel_format) ? CAPTURE_BACKEND_V4L2_YUYV : CAPTURE_BACKEND_V4L2_MJPG;
    current_buffer_index = -1;
    current_buffer_bytes_used = 0;
    invalidate_frame_cache();
    return true;
}

bool zf_device_uvc::init_opencv_backend(const char *path, uint32_t request_width, uint32_t request_height)
{
    close_camera();

    if(!cap.open(path, cv::CAP_V4L2) && !cap.open(path))
    {
        cap.release();
        return false;
    }

    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('Y', 'U', 'Y', 'V'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, request_width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, request_height);
    cap.set(cv::CAP_PROP_FPS, UVC_FPS);

    capture_backend = CAPTURE_BACKEND_OPENCV;
    frame_width = static_cast<uint32_t>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    frame_height = static_cast<uint32_t>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    frame_fps = cap.get(cv::CAP_PROP_FPS);
    if(frame_width == 0U)
    {
        frame_width = request_width;
    }
    if(frame_height == 0U)
    {
        frame_height = request_height;
    }
    if(frame_fps <= 0.0)
    {
        frame_fps = UVC_FPS;
    }

    invalidate_frame_cache();
    return true;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 阻塞式等待刷新图像帧
// 参数说明 无
// 返回参数 int8 0-获取图像成功  -1-获取图像失败/帧为空/未初始化
// 使用示例 int8 res = uvc_obj.wait_image_refresh();
// 备注信息 仅采集图像帧，不做格式转换，提高采集效率
//-------------------------------------------------------------------------------------------------------------------
int8 zf_device_uvc::wait_image_refresh()
{
    if(CAPTURE_BACKEND_OPENCV == capture_backend)
    {
        if(!cap.isOpened())
        {
            std::cerr << "camera not init, can not get frame!" << std::endl;
            return -1;
        }

        try
        {
            if(!cap.read(frame_mjpg) || frame_mjpg.empty())
            {
                std::cerr << "未获取到有效图像帧" << std::endl;
                invalidate_frame_cache();
                return -1;
            }
        }
        catch(const cv::Exception &e)
        {
            std::cerr << "OpenCV 异常: " << e.what() << std::endl;
            invalidate_frame_cache();
            return -1;
        }

        invalidate_frame_cache();
        resize_frame_to_output_if_needed(frame_mjpg);
        apply_bottom_crop_to_mat(frame_mjpg);
        frame_bgr_ready = true;
        return 0;
    }

    if(!is_v4l2_backend() || (camera_fd < 0))
    {
        std::cerr << "camera not init, can not get frame!" << std::endl;
        return -1;
    }

    release_current_buffer();

    fd_set read_set;
    FD_ZERO(&read_set);
    FD_SET(camera_fd, &read_set);

    struct timeval timeout;
    timeout.tv_sec = ZF_UVC_WAIT_TIMEOUT_SECONDS;
    timeout.tv_usec = 0;

    int select_ret = -1;
    do
    {
        select_ret = select(camera_fd + 1, &read_set, nullptr, nullptr, &timeout);
    }
    while((-1 == select_ret) && (EINTR == errno));

    if(0 == select_ret)
    {
        std::cerr << "wait v4l2 frame timeout." << std::endl;
        return -1;
    }

    if(select_ret < 0)
    {
        std::cerr << "wait v4l2 frame failed: " << std::strerror(errno) << std::endl;
        return -1;
    }

    struct v4l2_buffer buffer;
    std::memset(&buffer, 0, sizeof(buffer));
    buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buffer.memory = V4L2_MEMORY_MMAP;

    while(0 != xioctl(camera_fd, VIDIOC_DQBUF, &buffer))
    {
        if(EAGAIN == errno)
        {
            continue;
        }

        std::cerr << "dequeue v4l2 buffer failed: " << std::strerror(errno) << std::endl;
        return -1;
    }

    if(buffer.index >= mapped_buffers.size())
    {
        std::cerr << "dequeue invalid v4l2 buffer index." << std::endl;
        return -1;
    }

    {
        std::lock_guard<std::mutex> lock(buffer_state_mutex);
        mapped_buffers[buffer.index].queued = false;
        current_buffer_index = static_cast<int>(buffer.index);
        current_buffer_bytes_used = buffer.bytesused;
    }
    invalidate_frame_cache();
    return 0;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取灰度图像数据指针
// 参数说明 无
// 返回参数 uint8_t* 灰度图像首地址指针，NULL-未获取到有效图像
// 使用示例 uint8_t *p_img = uvc_obj.get_gray_image_ptr();
// 备注信息 内部完成必要的格式转换，尽量减少中间缓存
//-------------------------------------------------------------------------------------------------------------------
uint8_t* zf_device_uvc::get_gray_image_ptr()
{
    if(!ensure_gray_frame())
    {
        gray_image = nullptr;
        return nullptr;
    }

    gray_image = reinterpret_cast<uint8_t *>(frame_gray.ptr(0));
    return gray_image;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取RGB彩色图像数据指针
// 参数说明 swap_bytes true-返回高低字节交换后的RGB565数据 false-返回原始BGR565数据
// 返回参数 uint16_t* RGB彩色图像首地址指针，NULL-未获取到有效图像
// 使用示例 uint16_t *p_img = uvc_obj.get_rgb_image_ptr(true);
// 备注信息 内部完成BGR转BGR565，支持TCP发送时直接拿到交换字节序的缓冲区
//-------------------------------------------------------------------------------------------------------------------
uint16_t* zf_device_uvc::get_rgb_image_ptr(bool swap_bytes)
{
    if(swap_bytes)
    {
        if(!ensure_swapped_rgb_frame())
        {
            rgb_swapped_image = nullptr;
            return nullptr;
        }

        rgb_swapped_image = reinterpret_cast<uint16_t *>(frame_rgb_swapped.ptr(0));
        return rgb_swapped_image;
    }

    if(!ensure_rgb_frame())
    {
        rgb_image = nullptr;
        return nullptr;
    }

    rgb_image = reinterpret_cast<uint16_t *>(frame_rgb.ptr(0));
    return rgb_image;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取BGR彩色图像 Mat 指针
// 参数说明 无
// 返回参数 const cv::Mat* 当前BGR图像 Mat 指针，NULL-未获取到有效图像
// 使用示例 const cv::Mat *mat = uvc_obj.get_bgr_mat_ptr();
// 备注信息 适合 OpenCV 算法直接使用，避免 BGR565 往返转换带来的额外 CPU 开销
//-------------------------------------------------------------------------------------------------------------------
const cv::Mat *zf_device_uvc::get_bgr_mat_ptr()
{
    if(!ensure_bgr_frame())
    {
        return nullptr;
    }

    return &frame_mjpg;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取摄像头当前的打开状态
// 参数说明 无
// 返回参数 bool true-已打开  false-未打开
// 使用示例 bool status = uvc_obj.isCameraOpened();
// 备注信息 直接返回摄像头状态标志位，非阻塞快速查询
//-------------------------------------------------------------------------------------------------------------------
bool zf_device_uvc::is_camera_opened() const
{
    return is_v4l2_backend() || cap.isOpened();
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 设置自动曝光模式（新增实现）
// 参数说明 auto_exposure_mode 自动曝光模式
// 返回参数 int8 0-设置成功  -1-设置失败/摄像头未打开
// 使用示例 int8 res = uvc_obj.set_auto_exposure(UVC_AUTO_EXPOSURE_ENABLE);
// 备注信息 适配LS2K0300平台，3=开启自动曝光，1=关闭自动曝光（手动模式）
//-------------------------------------------------------------------------------------------------------------------
int8 zf_device_uvc::set_auto_exposure(int32_t auto_exposure_mode)
{
    if(CAPTURE_BACKEND_OPENCV == capture_backend)
    {
        if(!cap.isOpened())
        {
            std::cerr << "camera not opened, can not set auto exposure!" << std::endl;
            return -1;
        }

        try
        {
            if(!cap.set(cv::CAP_PROP_AUTO_EXPOSURE, static_cast<double>(auto_exposure_mode)))
            {
                std::cerr << "set auto exposure mode failed!" << std::endl;
                return -1;
            }
        }
        catch(const cv::Exception &e)
        {
            std::cerr << "OpenCV 异常: " << e.what() << std::endl;
            return -1;
        }

        return 0;
    }

    if(!is_v4l2_backend() || (camera_fd < 0))
    {
        std::cerr << "camera not opened, can not set auto exposure!" << std::endl;
        return -1;
    }

    struct v4l2_control control;
    std::memset(&control, 0, sizeof(control));
    control.id = V4L2_CID_EXPOSURE_AUTO;
    control.value = auto_exposure_mode;

    if(0 != xioctl(camera_fd, VIDIOC_S_CTRL, &control))
    {
        std::cerr << "set auto exposure mode failed: " << std::strerror(errno) << std::endl;
        return -1;
    }

    return 0;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 设置手动曝光值
// 参数说明 exposure_value 曝光值（范围：0-1000，具体以摄像头支持为准，默认使用UVC_DEFAULT_EXPOSURE）
// 返回参数 int8 0-设置成功  -1-设置失败/摄像头未打开/处于自动曝光模式
// 使用示例 int8 res = uvc_obj.set_exposure_value(UVC_DEFAULT_EXPOSURE);
// 备注信息 仅在手动曝光模式下生效，自动曝光模式下此设置无效
//-------------------------------------------------------------------------------------------------------------------
int8 zf_device_uvc::set_exposure_value(int32_t exposure_value)
{
    if(CAPTURE_BACKEND_OPENCV == capture_backend)
    {
        if(!cap.isOpened())
        {
            std::cerr << "camera not opened, can not set exposure value!" << std::endl;
            return -1;
        }

        if(get_auto_exposure_mode() == UVC_AUTO_EXPOSURE_ENABLE)
        {
            std::cerr << "current is auto exposure mode, can not set fixed exposure value!" << std::endl;
            return -1;
        }

        try
        {
            if(!cap.set(cv::CAP_PROP_EXPOSURE, static_cast<double>(exposure_value)))
            {
                std::cerr << "set exposure value failed!" << std::endl;
                return -1;
            }
        }
        catch(const cv::Exception &e)
        {
            std::cerr << "OpenCV 异常: " << e.what() << std::endl;
            return -1;
        }

        return 0;
    }

    if(!is_v4l2_backend() || (camera_fd < 0))
    {
        std::cerr << "camera not opened, can not set exposure value!" << std::endl;
        return -1;
    }

    if(get_auto_exposure_mode() == UVC_AUTO_EXPOSURE_ENABLE)
    {
        std::cerr << "current is auto exposure mode, can not set fixed exposure value!" << std::endl;
        return -1;
    }

    struct v4l2_control control;
    std::memset(&control, 0, sizeof(control));
    control.id = V4L2_CID_EXPOSURE_ABSOLUTE;
    control.value = exposure_value;

    if(0 != xioctl(camera_fd, VIDIOC_S_CTRL, &control))
    {
        std::cerr << "set exposure value failed: " << std::strerror(errno) << std::endl;
        return -1;
    }

    return 0;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前自动曝光模式（新增实现）
// 参数说明 无
// 返回参数 double 当前自动曝光模式值（-1.0=获取失败/摄像头未打开）
// 使用示例 double mode = uvc_obj.get_auto_exposure_mode();
// 备注信息 用于验证自动曝光模式是否设置成功
//-------------------------------------------------------------------------------------------------------------------
double zf_device_uvc::get_auto_exposure_mode()
{
    if(CAPTURE_BACKEND_OPENCV == capture_backend)
    {
        if(!cap.isOpened())
        {
            std::cerr << "camera not opened, can not get auto exposure mode!" << std::endl;
            return -1.0;
        }

        try
        {
            return cap.get(cv::CAP_PROP_AUTO_EXPOSURE);
        }
        catch(const cv::Exception &e)
        {
            std::cerr << "OpenCV 异常: " << e.what() << std::endl;
            return -1.0;
        }
    }

    if(!is_v4l2_backend() || (camera_fd < 0))
    {
        std::cerr << "camera not opened, can not get auto exposure mode!" << std::endl;
        return -1.0;
    }

    struct v4l2_control control;
    std::memset(&control, 0, sizeof(control));
    control.id = V4L2_CID_EXPOSURE_AUTO;

    if(0 != xioctl(camera_fd, VIDIOC_G_CTRL, &control))
    {
        std::cerr << "get auto exposure mode failed: " << std::strerror(errno) << std::endl;
        return -1.0;
    }

    return static_cast<double>(control.value);
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前曝光值（新增实现）
// 参数说明 无
// 返回参数 double 当前曝光值（-1.0=获取失败/摄像头未打开）
// 使用示例 double value = uvc_obj.get_current_exposure();
// 备注信息 手动模式下返回设置的曝光值，自动模式下返回摄像头自动调节的值
//-------------------------------------------------------------------------------------------------------------------
double zf_device_uvc::get_current_exposure()
{
    if(CAPTURE_BACKEND_OPENCV == capture_backend)
    {
        if(!cap.isOpened())
        {
            std::cerr << "camera not opened, can not get current exposure value!" << std::endl;
            return -1.0;
        }

        try
        {
            return cap.get(cv::CAP_PROP_EXPOSURE);
        }
        catch(const cv::Exception &e)
        {
            std::cerr << "OpenCV 异常: " << e.what() << std::endl;
            return -1.0;
        }
    }

    if(!is_v4l2_backend() || (camera_fd < 0))
    {
        std::cerr << "camera not opened, can not get current exposure value!" << std::endl;
        return -1.0;
    }

    struct v4l2_control control;
    std::memset(&control, 0, sizeof(control));
    control.id = V4L2_CID_EXPOSURE_ABSOLUTE;

    if(0 != xioctl(camera_fd, VIDIOC_G_CTRL, &control))
    {
        std::cerr << "get current exposure value failed: " << std::strerror(errno) << std::endl;
        return -1.0;
    }

    return static_cast<double>(control.value);
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前原始编码图像数据指针
// 参数说明 size 可选输出参数，返回当前编码帧的字节长度
// 返回参数 const uint8_t* 当前编码图像首地址指针，NULL-当前帧不是原始MJPG/未获取到有效图像
// 使用示例 const uint8_t *ptr = uvc_obj.get_encoded_image_ptr(&size);
// 备注信息 仅在V4L2 MJPG直采路径下返回原始JPEG数据，适合极限低CPU的直传链路
//-------------------------------------------------------------------------------------------------------------------
const uint8_t *zf_device_uvc::get_encoded_image_ptr(size_t *size) const
{
    if(nullptr != size)
    {
        *size = 0;
    }

    if(CAPTURE_BACKEND_V4L2_MJPG != capture_backend)
    {
        return nullptr;
    }

    if(0U != bottom_crop_rows)
    {
        zf_device_uvc *self = const_cast<zf_device_uvc *>(this);
        if(!self->frame_encoded_cropped_ready)
        {
            if(!self->ensure_bgr_frame())
            {
                return nullptr;
            }

            const std::vector<int> encode_params = {
                cv::IMWRITE_JPEG_QUALITY,
                85,
            };
            if(!cv::imencode(".jpg", self->frame_mjpg, self->frame_encoded_cropped, encode_params))
            {
                self->frame_encoded_cropped.clear();
                return nullptr;
            }
            self->frame_encoded_cropped_ready = true;
        }

        if(nullptr != size)
        {
            *size = self->frame_encoded_cropped.size();
        }
        return self->frame_encoded_cropped.empty() ? nullptr : self->frame_encoded_cropped.data();
    }

    const uint8_t *buffer_data = current_buffer_data();
    if((nullptr == buffer_data) || (0 == current_buffer_bytes_used))
    {
        return nullptr;
    }

    if(nullptr != size)
    {
        *size = current_buffer_bytes_used;
    }

    return buffer_data;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前原始YUYV图像数据指针
// 参数说明 size 可选输出参数，返回当前原始帧字节长度
// 参数说明 stride_bytes 可选输出参数，返回当前行跨度字节数
// 返回参数 const uint8_t* 当前原始YUYV首地址指针，NULL-当前帧不是YUYV或未获取到有效图像
// 使用示例 const uint8_t *ptr = uvc_obj.get_yuyv_image_ptr(&size, &stride);
// 备注信息 仅在V4L2 YUYV直采路径下返回原始缓冲区，适合后台线程自行做颜色转换
//-------------------------------------------------------------------------------------------------------------------
const uint8_t *zf_device_uvc::get_yuyv_image_ptr(size_t *size, uint32_t *stride_bytes) const
{
    if(nullptr != size)
    {
        *size = 0;
    }
    if(nullptr != stride_bytes)
    {
        *stride_bytes = 0U;
    }

    if(CAPTURE_BACKEND_V4L2_YUYV != capture_backend)
    {
        return nullptr;
    }

    if(0U != bottom_crop_rows)
    {
        zf_device_uvc *self = const_cast<zf_device_uvc *>(this);
        if(!self->ensure_cropped_yuyv_frame())
        {
            return nullptr;
        }

        if(nullptr != size)
        {
            *size = self->frame_yuyv_cropped.size();
        }
        if(nullptr != stride_bytes)
        {
            *stride_bytes = frame_stride_bytes;
        }
        return self->frame_yuyv_cropped.data();
    }

    const uint8_t *buffer_data = current_buffer_data_locked();
    if((nullptr == buffer_data) || (0 == current_buffer_bytes_used))
    {
        return nullptr;
    }

    if(nullptr != size)
    {
        *size = current_buffer_bytes_used;
    }
    if(nullptr != stride_bytes)
    {
        *stride_bytes = frame_stride_bytes;
    }

    return buffer_data;
}

int zf_device_uvc::retain_current_yuyv_buffer(
    const uint8_t *expected_ptr,
    size_t expected_size,
    uint32_t expected_stride_bytes)
{
    std::lock_guard<std::mutex> lock(buffer_state_mutex);
    if(CAPTURE_BACKEND_V4L2_YUYV != capture_backend)
    {
        return -1;
    }
    if(0U != bottom_crop_rows)
    {
        return -1;
    }
    if((nullptr == expected_ptr) || (current_buffer_index < 0) ||
       (static_cast<size_t>(current_buffer_index) >= mapped_buffers.size()))
    {
        return -1;
    }

    const uint8_t *buffer_data = current_buffer_data_locked();
    if(expected_ptr != buffer_data)
    {
        return -1;
    }
    if((expected_size > 0U) && (expected_size != current_buffer_bytes_used))
    {
        return -1;
    }
    if((expected_stride_bytes > 0U) && (expected_stride_bytes != frame_stride_bytes))
    {
        return -1;
    }

    mapped_buffer &buffer = mapped_buffers[static_cast<size_t>(current_buffer_index)];
    ++buffer.hold_count;
    return current_buffer_index;
}

void zf_device_uvc::release_retained_yuyv_buffer(int token)
{
    if(token < 0)
    {
        return;
    }

    std::lock_guard<std::mutex> lock(buffer_state_mutex);
    if((static_cast<size_t>(token) >= mapped_buffers.size()) ||
       (CAPTURE_BACKEND_V4L2_YUYV != capture_backend))
    {
        return;
    }

    mapped_buffer &buffer = mapped_buffers[static_cast<size_t>(token)];
    if(0U == buffer.hold_count)
    {
        return;
    }

    --buffer.hold_count;
    if((0U == buffer.hold_count) && !buffer.queued && (current_buffer_index != token))
    {
        if(!queue_buffer(static_cast<uint32_t>(token)))
        {
            std::cerr << "release retained v4l2 buffer failed: " << std::strerror(errno) << std::endl;
        }
        else
        {
            buffer.queued = true;
        }
    }
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 判断当前采集链路是否为原始MJPG编码流
// 参数说明 无
// 返回参数 bool true-当前链路为V4L2 MJPG直采 false-其他链路
// 使用示例 bool ok = uvc_obj.is_mjpg_encoded_stream();
// 备注信息 便于上层快速判断是否可以直接零解码发送原始JPEG帧
//-------------------------------------------------------------------------------------------------------------------
bool zf_device_uvc::is_mjpg_encoded_stream() const
{
    return (CAPTURE_BACKEND_V4L2_MJPG == capture_backend);
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 判断当前采集链路是否为原始YUYV流
// 参数说明 无
// 返回参数 bool true-当前链路为V4L2 YUYV直采 false-其他链路
// 使用示例 bool ok = uvc_obj.is_yuyv_raw_stream();
// 备注信息 便于上层快速判断是否可以直接拿到原始YUYV缓冲区
//-------------------------------------------------------------------------------------------------------------------
bool zf_device_uvc::is_yuyv_raw_stream() const
{
    return (CAPTURE_BACKEND_V4L2_YUYV == capture_backend);
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前实际图像宽度
// 参数说明 无
// 返回参数 uint32_t 当前宽度
// 使用示例 uint32_t width = uvc_obj.get_frame_width();
// 备注信息 返回驱动协商后的实际宽度
//-------------------------------------------------------------------------------------------------------------------
uint32_t zf_device_uvc::get_frame_width() const
{
    return frame_width;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前实际图像高度
// 参数说明 无
// 返回参数 uint32_t 当前高度
// 使用示例 uint32_t height = uvc_obj.get_frame_height();
// 备注信息 返回驱动协商后的实际高度
//-------------------------------------------------------------------------------------------------------------------
uint32_t zf_device_uvc::get_frame_height() const
{
    return frame_height;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前实际图像帧率
// 参数说明 无
// 返回参数 double 当前帧率
// 使用示例 double fps = uvc_obj.get_frame_fps();
// 备注信息 返回驱动协商后的实际帧率，失败时为初始化时的目标值
//-------------------------------------------------------------------------------------------------------------------
double zf_device_uvc::get_frame_fps() const
{
    return frame_fps;
}

bool zf_device_uvc::set_bottom_crop_rows(uint32_t rows)
{
    if(rows >= UVC_HEIGHT)
    {
        return false;
    }

    if(bottom_crop_rows != rows)
    {
        bottom_crop_rows = rows;
        invalidate_frame_cache();
    }
    return true;
}

uint32_t zf_device_uvc::get_bottom_crop_rows() const
{
    return bottom_crop_rows;
}

uint32_t zf_device_uvc::get_effective_image_height() const
{
    const uint32_t crop_rows = std::min(bottom_crop_rows, frame_height);
    const uint32_t effective_height = frame_height - crop_rows;
    return (effective_height > 0U) ? effective_height : 1U;
}

uint32_t zf_device_uvc::get_effective_bottom_row() const
{
    const uint32_t effective_height = get_effective_image_height();
    return (effective_height > 0U) ? (effective_height - 1U) : 0U;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 获取当前BGR图像帧
// 参数说明 无
// 返回参数 cv::Mat 当前图像帧的副本（空Mat=获取失败/摄像头未打开）
// 使用示例 cv::Mat src_img = uvc_dev.get_frame_mjpg();
// 备注信息 兼容旧接口命名，内部会按需把当前帧解码/转换为BGR格式
//-------------------------------------------------------------------------------------------------------------------
cv::Mat zf_device_uvc::get_frame_mjpg() const
{
    zf_device_uvc *self = const_cast<zf_device_uvc *>(this);
    if(!self->ensure_bgr_frame())
    {
        return cv::Mat();
    }

    return self->frame_mjpg.clone();
}

int8 zf_device_uvc::init_with_v4l2_format(
    const char *path,
    uint32_t pixel_format,
    uint32_t request_width,
    uint32_t request_height,
    uint32_t request_fps)
{
    if((nullptr == path) || ('\0' == path[0]))
    {
        std::cerr << "error: invalid uvc path." << std::endl;
        return -1;
    }

    if(!init_v4l2_backend(path, pixel_format, request_width, request_height, request_fps))
    {
        std::cerr << "error: init v4l2 with forced format failed." << std::endl;
        return -1;
    }

    set_auto_exposure(UVC_INIT_EXPOSURE_MODE);
    if(UVC_INIT_EXPOSURE_MODE != UVC_AUTO_EXPOSURE_ENABLE)
    {
        set_exposure_value(UVC_DEFAULT_EXPOSURE);
    }

    std::cout << "find uvc camera Successfully. backend=V4L2 mmap, pixel_format="
              << pixel_format_to_string(active_pixel_format)
              << ", capture_resolution=" << frame_width << "x" << frame_height
              << ", output_resolution=" << UVC_WIDTH << "x" << UVC_HEIGHT
              << std::endl;
    std::cout << "get uvc width = " << frame_width << std::endl;
    std::cout << "get uvc height = " << frame_height << std::endl;
    std::cout << "get uvc fps = " << frame_fps << std::endl;
    return 0;
}

//-------------------------------------------------------------------------------------------------------------------
// 函数简介 UVC摄像头初始化配置
// 参数说明 path 摄像头设备节点路径，例如："/dev/video0"
// 返回参数 int8 0-初始化成功  -1-初始化失败
// 使用示例 int8 res = uvc_obj.init("/dev/video0");
// 备注信息 优先尝试V4L2 mmap + YUYV 320x240@90fps 原始采集，不再默认走 1080p/720p MJPG
//-------------------------------------------------------------------------------------------------------------------
int8 zf_device_uvc::init(const char *path)
{
    if(init_v4l2_backend(path, V4L2_PIX_FMT_YUYV, UVC_WIDTH, UVC_HEIGHT, UVC_FPS))
    {
        std::cout << "find uvc camera Successfully. backend=V4L2 mmap, pixel_format="
                  << pixel_format_to_string(active_pixel_format)
                  << ", capture_resolution=" << frame_width << "x" << frame_height
                  << ", output_resolution=" << UVC_WIDTH << "x" << UVC_HEIGHT
                  << ", output_mode=direct_raw_yuyv" << std::endl;
    }
    else if(init_v4l2_backend(path, V4L2_PIX_FMT_MJPEG, UVC_WIDTH, UVC_HEIGHT, UVC_FPS))
    {
        std::cout << "find uvc camera Successfully. backend=V4L2 mmap, pixel_format="
                  << pixel_format_to_string(active_pixel_format)
                  << ", capture_resolution=" << frame_width << "x" << frame_height
                  << ", output_resolution=" << UVC_WIDTH << "x" << UVC_HEIGHT
                  << ", output_mode=direct_mjpg_fallback" << std::endl;
    }
    else if(init_opencv_backend(path, UVC_WIDTH, UVC_HEIGHT))
    {
        std::cout << "find uvc camera Successfully. backend=OpenCV VideoCapture"
                  << ", capture_resolution=" << frame_width << "x" << frame_height
                  << ", output_resolution=" << UVC_WIDTH << "x" << UVC_HEIGHT
                  << ", output_mode=opencv_fallback" << std::endl;
    }
    else
    {
        std::cerr << "error: no find uvc camera ." << std::endl;
        return -1;
    }

    set_auto_exposure(UVC_INIT_EXPOSURE_MODE);
    if(UVC_INIT_EXPOSURE_MODE != UVC_AUTO_EXPOSURE_ENABLE)
    {
        set_exposure_value(UVC_DEFAULT_EXPOSURE);
    }

    std::cout << "get uvc width = " << frame_width << std::endl;
    std::cout << "get uvc height = " << frame_height << std::endl;
    std::cout << "get uvc fps = " << frame_fps << std::endl;
    return 0;
}
