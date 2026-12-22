// Internal helpers shared by the AI SDK DLL implementations.
#ifndef AI_SDK_SRC_SDK_INTERNAL_H_
#define AI_SDK_SRC_SDK_INTERNAL_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_format.pb.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/tasks/cc/components/containers/category.h"
#include "mediapipe/tasks/cc/components/containers/classification_result.h"
#include "mediapipe/tasks/cc/components/containers/detection_result.h"
#include "mediapipe/tasks/cc/components/containers/embedding_result.h"
#include "mediapipe/tasks/cc/components/containers/landmark.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/vision/core/running_mode.h"
#include "ai_sdk/common.h"

namespace aisdk {
namespace internal {

inline Status FromAbsl(const absl::Status& status) {
  if (status.ok()) return Status::Ok();
  return Status::Error(static_cast<int>(status.code()), std::string(status.message()));
}

inline mediapipe::tasks::core::BaseOptions MakeBaseOptions(const ModuleOptions& options) {
  mediapipe::tasks::core::BaseOptions base;
  base.model_asset_path = options.model_path;
  if (options.delegate == static_cast<int>(Delegate::kGpu)) {
    base.delegate = mediapipe::tasks::core::BaseOptions::Delegate::GPU;
    mediapipe::tasks::core::BaseOptions::GpuOptions gpu;
    switch (options.gpu_precision) {
      case 1:
        gpu.precision =
            mediapipe::tasks::core::BaseOptions::GpuOptions::FP16;
        break;
      case 2:
        gpu.precision =
            mediapipe::tasks::core::BaseOptions::GpuOptions::FP32;
        break;
      default:
        gpu.precision =
            mediapipe::tasks::core::BaseOptions::GpuOptions::DEFAULT;
        break;
    }
    base.delegate_options = gpu;
  } else {
    base.delegate = mediapipe::tasks::core::BaseOptions::Delegate::CPU;
    if (options.cpu_threads > 0) {
      mediapipe::tasks::core::BaseOptions::CpuOptions cpu;
      cpu.num_threads = options.cpu_threads;
      base.delegate_options = cpu;
    }
  }
  return base;
}

inline mediapipe::tasks::vision::core::RunningMode ToUpstreamRunningMode(
    RunningMode mode) {
  switch (mode) {
    case RunningMode::kVideo:
      return mediapipe::tasks::vision::core::RunningMode::VIDEO;
    case RunningMode::kLiveStream:
      return mediapipe::tasks::vision::core::RunningMode::LIVE_STREAM;
    case RunningMode::kImage:
    default:
      return mediapipe::tasks::vision::core::RunningMode::IMAGE;
  }
}

// Converts the SDK RGB/RGBA image into a MediaPipe Image (copies pixels).
inline bool ToMpImage(const Image& in, mediapipe::Image* out, Status* status) {
  if (in.width <= 0 || in.height <= 0) {
    *status = Status::Error(3, "image has invalid dimensions");
    return false;
  }
  if (in.channels != 3 && in.channels != 4) {
    *status = Status::Error(3, "image must have 3 (RGB) or 4 (RGBA) channels");
    return false;
  }
  const size_t expected =
      static_cast<size_t>(in.width) * static_cast<size_t>(in.height) * in.channels;
  if (in.data.size() < expected) {
    *status = Status::Error(3, "image pixel data is too small");
    return false;
  }
  const mediapipe::ImageFormat::Format fmt =
      in.channels == 3 ? mediapipe::ImageFormat::SRGB
                       : mediapipe::ImageFormat::SRGBA;
  auto frame = std::make_shared<mediapipe::ImageFrame>();
  frame->CopyPixelData(fmt, in.width, in.height, in.data.data(),
                       mediapipe::ImageFrame::kDefaultAlignmentBoundary);
  *out = mediapipe::Image(std::move(frame));
  return true;
}

// Reads a MediaPipe Image mask (GRAY8 or VEC32F1 float) as uint8 0..255.
inline bool ReadMaskUint8(const mediapipe::Image& image, int* width, int* height,
                          std::vector<uint8_t>* out, Status* status) {
  const auto frame = image.GetImageFrameSharedPtr();
  if (!frame || frame->IsEmpty()) {
    *status = Status::Error(13, "empty mask image");
    return false;
  }
  *width = frame->Width();
  *height = frame->Height();
  const size_t count = static_cast<size_t>(*width) * (*height);
  out->resize(count);
  if (frame->Format() == mediapipe::ImageFormat::VEC32F1) {
    std::vector<float> buf(count);
    frame->CopyToBuffer(buf.data(), static_cast<int>(count));
    for (size_t i = 0; i < count; ++i) {
      float v = buf[i];
      if (!(v >= 0.0f)) v = 0.0f;  // also handles NaN
      if (v > 1.0f) v = 1.0f;
      (*out)[i] = static_cast<uint8_t>(v * 255.0f + 0.5f);
    }
    return true;
  }
  if (frame->Format() == mediapipe::ImageFormat::GRAY8) {
    frame->CopyToBuffer(out->data(), static_cast<int>(count));
    return true;
  }
  *status = Status::Error(13, "unsupported mask image format");
  return false;
}

// Reads a MediaPipe Image mask (VEC32F1 or GRAY8) as float 0..1.
inline bool ReadMaskFloat(const mediapipe::Image& image, int* width, int* height,
                          std::vector<float>* out, Status* status) {
  const auto frame = image.GetImageFrameSharedPtr();
  if (!frame || frame->IsEmpty()) {
    *status = Status::Error(13, "empty mask image");
    return false;
  }
  *width = frame->Width();
  *height = frame->Height();
  const size_t count = static_cast<size_t>(*width) * (*height);
  out->resize(count);
  if (frame->Format() == mediapipe::ImageFormat::VEC32F1) {
    frame->CopyToBuffer(out->data(), static_cast<int>(count));
    return true;
  }
  if (frame->Format() == mediapipe::ImageFormat::GRAY8) {
    std::vector<uint8_t> buf(count);
    frame->CopyToBuffer(buf.data(), static_cast<int>(count));
    for (size_t i = 0; i < count; ++i) {
      (*out)[i] = static_cast<float>(buf[i]) / 255.0f;
    }
    return true;
  }
  *status = Status::Error(13, "unsupported mask image format");
  return false;
}

inline void ConvertCategory(
    const mediapipe::tasks::components::containers::Category& in, Category* out) {
  out->index = in.index;
  out->score = in.score;
  out->category_name = in.category_name.value_or("");
  out->display_name = in.display_name.value_or("");
}

inline void ConvertCategories(
    const std::vector<mediapipe::tasks::components::containers::Category>& in,
    std::vector<Category>* out) {
  out->reserve(in.size());
  for (const auto& c : in) {
    Category dst;
    ConvertCategory(c, &dst);
    out->push_back(std::move(dst));
  }
}

inline void ConvertLandmarks(
    const mediapipe::tasks::components::containers::NormalizedLandmarks& in,
    LandmarkList* out) {
  out->landmarks.clear();
  out->landmarks.reserve(in.landmarks.size());
  for (const auto& l : in.landmarks) {
    Landmark dst;
    dst.x = l.x;
    dst.y = l.y;
    dst.z = l.z;
    if (l.visibility.has_value()) {
      dst.visibility = *l.visibility;
      dst.has_visibility = true;
    }
    if (l.presence.has_value()) {
      dst.presence = *l.presence;
      dst.has_presence = true;
    }
    out->landmarks.push_back(dst);
  }
}

inline void ConvertLandmarks(
    const mediapipe::tasks::components::containers::Landmarks& in, LandmarkList* out) {
  out->landmarks.clear();
  out->landmarks.reserve(in.landmarks.size());
  for (const auto& l : in.landmarks) {
    Landmark dst;
    dst.x = l.x;
    dst.y = l.y;
    dst.z = l.z;
    if (l.visibility.has_value()) {
      dst.visibility = *l.visibility;
      dst.has_visibility = true;
    }
    if (l.presence.has_value()) {
      dst.presence = *l.presence;
      dst.has_presence = true;
    }
    out->landmarks.push_back(dst);
  }
}

inline void ConvertClassifications(
    const std::vector<mediapipe::tasks::components::containers::Classifications>& in,
    std::vector<std::vector<Category>>* out) {
  out->clear();
  out->reserve(in.size());
  for (const auto& cls : in) {
    std::vector<Category> cats;
    ConvertCategories(cls.categories, &cats);
    out->push_back(std::move(cats));
  }
}

inline void ConvertClassificationsToResult(
    const mediapipe::tasks::components::containers::ClassificationResult& in,
    ClassificationResult* out) {
  out->classifications.clear();
  out->timestamp_ms = in.timestamp_ms.value_or(-1);
  for (const auto& cls : in.classifications) {
    std::vector<Category> cats;
    ConvertCategories(cls.categories, &cats);
    out->classifications.push_back(std::move(cats));
  }
}

inline void ConvertDetectionResult(
    const mediapipe::tasks::components::containers::DetectionResult& in,
    DetectionResult* out) {
  out->detections.clear();
  out->detections.reserve(in.detections.size());
  for (const auto& d : in.detections) {
    Detection dst;
    ConvertCategories(d.categories, &dst.categories);
    dst.bounding_box.left = d.bounding_box.left;
    dst.bounding_box.top = d.bounding_box.top;
    dst.bounding_box.right = d.bounding_box.right;
    dst.bounding_box.bottom = d.bounding_box.bottom;
    if (d.keypoints.has_value()) {
      dst.keypoints.reserve(d.keypoints->size());
      for (const auto& k : *d.keypoints) {
        dst.keypoints.push_back(Point2f{k.x, k.y});
      }
    }
    out->detections.push_back(std::move(dst));
  }
}

inline void ConvertEmbeddingResult(
    const mediapipe::tasks::components::containers::EmbeddingResult& in,
    EmbeddingResult* out) {
  out->embeddings.clear();
  out->timestamp_ms = in.timestamp_ms.value_or(-1);
  out->embeddings.reserve(in.embeddings.size());
  for (const auto& e : in.embeddings) {
    Embedding dst;
    dst.float_embedding = e.float_embedding;
    dst.quantized_embedding = e.quantized_embedding;
    dst.head_index = e.head_index;
    dst.head_name = e.head_name.value_or("");
    out->embeddings.push_back(std::move(dst));
  }
}

}  // namespace internal
}  // namespace aisdk

#endif  // AI_SDK_SRC_SDK_INTERNAL_H_
