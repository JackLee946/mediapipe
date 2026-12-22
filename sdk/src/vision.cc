// AI SDK vision module implementations (face/hand/pose/objects/...).
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/tasks/cc/vision/core/image_processing_options.h"
#include "mediapipe/tasks/cc/vision/core/running_mode.h"
#include "mediapipe/tasks/cc/vision/face_detector/face_detector.h"
#include "mediapipe/tasks/cc/vision/face_landmarker/face_landmarker.h"
#include "mediapipe/tasks/cc/vision/face_landmarker/face_landmarks_connections.h"
#include "mediapipe/tasks/cc/vision/gesture_recognizer/gesture_recognizer.h"
#include "mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarker.h"
#include "mediapipe/tasks/cc/vision/hand_landmarker/hand_landmarks_connections.h"
#include "mediapipe/tasks/cc/vision/holistic_landmarker/holistic_landmarker.h"
#include "mediapipe/tasks/cc/vision/image_classifier/image_classifier.h"
#include "mediapipe/tasks/cc/vision/image_embedder/image_embedder.h"
#include "mediapipe/tasks/cc/vision/image_segmenter/image_segmenter.h"
#include "mediapipe/tasks/cc/vision/object_detector/object_detector.h"
#include "mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarker.h"
#include "mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarks_connections.h"
#include "ai_sdk/common.h"
#include "ai_sdk/vision.h"
#include "sdk_internal.h"

namespace aisdk {
namespace vision {
namespace {

using ::aisdk::internal::ConvertEmbeddingResult;
using ::aisdk::internal::ConvertLandmarks;
using ::aisdk::internal::FromAbsl;
using ::aisdk::internal::MakeBaseOptions;
using ::aisdk::internal::ToMpImage;
using ::aisdk::internal::ToUpstreamRunningMode;

// ---------------------------------------------------------------------------
// Result converters (shared by synchronous and callback paths)
// ---------------------------------------------------------------------------
DetectionResult ToDetectionResult(
    const mediapipe::tasks::components::containers::DetectionResult& in) {
  DetectionResult out;
  out.detections.reserve(in.detections.size());
  for (const auto& d : in.detections) {
    Detection dst;
    aisdk::internal::ConvertCategories(d.categories, &dst.categories);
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
    out.detections.push_back(std::move(dst));
  }
  return out;
}

FaceLandmarkerResult ToFaceLandmarkerResult(
    const mediapipe::tasks::vision::face_landmarker::FaceLandmarkerResult& in) {
  FaceLandmarkerResult out;
  out.face_landmarks.reserve(in.face_landmarks.size());
  for (const auto& fl : in.face_landmarks) {
    LandmarkList list;
    ConvertLandmarks(fl, &list);
    out.face_landmarks.push_back(std::move(list));
  }
  if (in.face_blendshapes.has_value()) {
    std::vector<std::vector<Category>> blended;
    aisdk::internal::ConvertClassifications(*in.face_blendshapes, &blended);
    out.face_blendshapes = std::move(blended);
  }
  if (in.facial_transformation_matrixes.has_value()) {
    for (const auto& matrix : *in.facial_transformation_matrixes) {
      // Matrix is Eigen::MatrixXf (column-major by default). Flatten to a
      // row-major 4x4 array so callers can index m[r*4+c].
      std::vector<float> flat(static_cast<size_t>(matrix.rows()) *
                              static_cast<size_t>(matrix.cols()));
      for (int r = 0; r < matrix.rows(); ++r) {
        for (int c = 0; c < matrix.cols(); ++c) {
          flat[static_cast<size_t>(r) * matrix.cols() + c] = matrix(r, c);
        }
      }
      out.facial_transformation_matrixes.push_back(std::move(flat));
    }
  }
  return out;
}

HandLandmarkerResult ToHandLandmarkerResult(
    const mediapipe::tasks::vision::hand_landmarker::HandLandmarkerResult& in) {
  HandLandmarkerResult out;
  for (const auto& cls : in.handedness) {
    std::vector<Category> cats;
    for (const auto& c : cls.categories) {
      Category dst;
      dst.index = c.index;
      dst.score = c.score;
      dst.category_name = c.category_name.value_or("");
      dst.display_name = c.display_name.value_or("");
      cats.push_back(std::move(dst));
    }
    out.handedness.push_back(std::move(cats));
  }
  for (const auto& hl : in.hand_landmarks) {
    LandmarkList list;
    ConvertLandmarks(hl, &list);
    out.hand_landmarks.push_back(std::move(list));
  }
  for (const auto& hl : in.hand_world_landmarks) {
    LandmarkList list;
    ConvertLandmarks(hl, &list);
    out.hand_world_landmarks.push_back(std::move(list));
  }
  return out;
}

PoseLandmarkerResult ToPoseLandmarkerResult(
    const mediapipe::tasks::vision::pose_landmarker::PoseLandmarkerResult& in) {
  PoseLandmarkerResult out;
  for (const auto& pl : in.pose_landmarks) {
    LandmarkList list;
    ConvertLandmarks(pl, &list);
    out.pose_landmarks.push_back(std::move(list));
  }
  for (const auto& pl : in.pose_world_landmarks) {
    LandmarkList list;
    ConvertLandmarks(pl, &list);
    out.pose_world_landmarks.push_back(std::move(list));
  }
  if (in.segmentation_masks.has_value()) {
    for (const auto& mask : *in.segmentation_masks) {
      int w = 0;
      int h = 0;
      std::vector<uint8_t> pixels;
      Status mask_st;
      if (aisdk::internal::ReadMaskUint8(mask, &w, &h, &pixels, &mask_st)) {
        out.segmentation_masks.push_back(std::move(pixels));
        out.mask_width = w;
        out.mask_height = h;
      }
    }
  }
  return out;
}

HolisticLandmarkerResult ToHolisticLandmarkerResult(
    const mediapipe::tasks::vision::holistic_landmarker::HolisticLandmarkerResult&
        in) {
  HolisticLandmarkerResult out;
  ConvertLandmarks(in.face_landmarks, &out.face_landmarks);
  if (in.face_blendshapes.has_value()) {
    for (const auto& c : *in.face_blendshapes) {
      Category dst;
      dst.index = c.index;
      dst.score = c.score;
      dst.category_name = c.category_name.value_or("");
      dst.display_name = c.display_name.value_or("");
      out.face_blendshapes.push_back(std::move(dst));
    }
  }
  ConvertLandmarks(in.pose_landmarks, &out.pose_landmarks);
  ConvertLandmarks(in.pose_world_landmarks, &out.pose_world_landmarks);
  ConvertLandmarks(in.left_hand_landmarks, &out.left_hand_landmarks);
  ConvertLandmarks(in.right_hand_landmarks, &out.right_hand_landmarks);
  ConvertLandmarks(in.left_hand_world_landmarks,
                   &out.left_hand_world_landmarks);
  ConvertLandmarks(in.right_hand_world_landmarks,
                   &out.right_hand_world_landmarks);
  if (in.pose_segmentation_masks.has_value()) {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> pixels;
    Status mask_st;
    if (aisdk::internal::ReadMaskUint8(*in.pose_segmentation_masks, &w, &h,
                                        &pixels, &mask_st)) {
      out.pose_segmentation_mask = std::move(pixels);
      out.mask_width = w;
      out.mask_height = h;
    }
  }
  return out;
}

GestureRecognizerResult ToGestureRecognizerResult(
    const mediapipe::tasks::vision::gesture_recognizer::GestureRecognizerResult&
        in) {
  GestureRecognizerResult out;
  auto convert = [](const mediapipe::ClassificationList& list,
                    std::vector<Category>* cats) {
    for (const auto& c : list.classification()) {
      Category dst;
      dst.index = c.index();
      dst.score = c.score();
      dst.category_name = c.label();
      dst.display_name = c.display_name();
      cats->push_back(std::move(dst));
    }
  };
  for (const auto& list : in.gestures) {
    std::vector<Category> cats;
    convert(list, &cats);
    out.gestures.push_back(std::move(cats));
  }
  for (const auto& list : in.handedness) {
    std::vector<Category> cats;
    convert(list, &cats);
    out.handedness.push_back(std::move(cats));
  }
  for (const auto& list : in.hand_landmarks) {
    LandmarkList lm;
    for (const auto& l : list.landmark()) {
      Landmark dst;
      dst.x = l.x();
      dst.y = l.y();
      dst.z = l.z();
      if (l.has_visibility()) {
        dst.visibility = l.visibility();
        dst.has_visibility = true;
      }
      if (l.has_presence()) {
        dst.presence = l.presence();
        dst.has_presence = true;
      }
      lm.landmarks.push_back(dst);
    }
    out.hand_landmarks.push_back(std::move(lm));
  }
  for (const auto& list : in.hand_world_landmarks) {
    LandmarkList lm;
    for (const auto& l : list.landmark()) {
      Landmark dst;
      dst.x = l.x();
      dst.y = l.y();
      dst.z = l.z();
      if (l.has_visibility()) {
        dst.visibility = l.visibility();
        dst.has_visibility = true;
      }
      if (l.has_presence()) {
        dst.presence = l.presence();
        dst.has_presence = true;
      }
      lm.landmarks.push_back(dst);
    }
    out.hand_world_landmarks.push_back(std::move(lm));
  }
  return out;
}

ClassificationResult ToClassificationResult(
    const mediapipe::tasks::components::containers::ClassificationResult& in) {
  ClassificationResult out;
  out.timestamp_ms = in.timestamp_ms.value_or(-1);
  for (const auto& cls : in.classifications) {
    std::vector<Category> cats;
    aisdk::internal::ConvertCategories(cls.categories, &cats);
    out.classifications.push_back(std::move(cats));
  }
  return out;
}

SegmentationResult ToSegmentationResult(
    const mediapipe::tasks::vision::image_segmenter::ImageSegmenterResult& in,
    const std::vector<std::string>& labels) {
  SegmentationResult out;
  out.labels = labels;
  if (in.category_mask.has_value()) {
    int w = 0;
    int h = 0;
    Status mask_st;
    if (!aisdk::internal::ReadMaskUint8(*in.category_mask, &w, &h,
                                        &out.category_mask, &mask_st)) {
      return out;
    }
    out.width = w;
    out.height = h;
  }
  if (in.confidence_masks.has_value()) {
    for (const auto& mask : *in.confidence_masks) {
      int w = 0;
      int h = 0;
      std::vector<float> pixels;
      Status mask_st;
      if (!aisdk::internal::ReadMaskFloat(mask, &w, &h, &pixels, &mask_st)) {
        return out;
      }
      out.confidence_masks.push_back(std::move(pixels));
      if (out.width == 0) {
        out.width = w;
        out.height = h;
      }
    }
  }
  return out;
}

// ===========================================================================
// FaceDetector
// ===========================================================================
class FaceDetectorImpl : public IFaceDetector {
 public:
  explicit FaceDetectorImpl(
      std::unique_ptr<mediapipe::tasks::vision::face_detector::FaceDetector> impl)
      : impl_(std::move(impl)) {}

  Status Detect(const Image& image, DetectionResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "FaceDetector is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Detect(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToDetectionResult(*res);
    return Status::Ok();
  }

  Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                        DetectionResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "FaceDetector is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->DetectForVideo(std::move(mp_image),
                                     static_cast<uint64_t>(timestamp_ms));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToDetectionResult(*res);
    return Status::Ok();
  }

  Status DetectAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "FaceDetector is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->DetectAsync(std::move(mp_image),
                                       static_cast<uint64_t>(timestamp_ms)));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::face_detector::FaceDetector> impl_;
};

// ===========================================================================
// FaceLandmarker
// ===========================================================================
class FaceLandmarkerImpl : public IFaceLandmarker {
 public:
  explicit FaceLandmarkerImpl(std::unique_ptr<
                              mediapipe::tasks::vision::face_landmarker::
                                  FaceLandmarker> impl)
      : impl_(std::move(impl)) {}

  Status Detect(const Image& image, FaceLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "FaceLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Detect(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToFaceLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                        FaceLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "FaceLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->DetectForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToFaceLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "FaceLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->DetectAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::face_landmarker::FaceLandmarker>
      impl_;
};

// ===========================================================================
// HandLandmarker
// ===========================================================================
class HandLandmarkerImpl : public IHandLandmarker {
 public:
  explicit HandLandmarkerImpl(std::unique_ptr<
                              mediapipe::tasks::vision::hand_landmarker::
                                  HandLandmarker> impl)
      : impl_(std::move(impl)) {}

  Status Detect(const Image& image, HandLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "HandLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Detect(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToHandLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                        HandLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "HandLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->DetectForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToHandLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "HandLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->DetectAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::hand_landmarker::HandLandmarker>
      impl_;
};

// ===========================================================================
// PoseLandmarker
// ===========================================================================
class PoseLandmarkerImpl : public IPoseLandmarker {
 public:
  explicit PoseLandmarkerImpl(std::unique_ptr<
                              mediapipe::tasks::vision::pose_landmarker::
                                  PoseLandmarker> impl)
      : impl_(std::move(impl)) {}

  Status Detect(const Image& image, PoseLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "PoseLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Detect(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToPoseLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                        PoseLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "PoseLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->DetectForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToPoseLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "PoseLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->DetectAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::pose_landmarker::PoseLandmarker>
      impl_;
};

// ===========================================================================
// HolisticLandmarker
// ===========================================================================
class HolisticLandmarkerImpl : public IHolisticLandmarker {
 public:
  explicit HolisticLandmarkerImpl(std::unique_ptr<
                                  mediapipe::tasks::vision::holistic_landmarker::
                                      HolisticLandmarker> impl)
      : impl_(std::move(impl)) {}

  Status Detect(const Image& image,
                HolisticLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "HolisticLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Detect(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToHolisticLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                        HolisticLandmarkerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "HolisticLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->DetectForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToHolisticLandmarkerResult(*res);
    return Status::Ok();
  }

  Status DetectAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "HolisticLandmarker is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->DetectAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::holistic_landmarker::
                      HolisticLandmarker>
      impl_;
};

// ===========================================================================
// GestureRecognizer
// ===========================================================================
class GestureRecognizerImpl : public IGestureRecognizer {
 public:
  explicit GestureRecognizerImpl(std::unique_ptr<
                                 mediapipe::tasks::vision::gesture_recognizer::
                                     GestureRecognizer> impl)
      : impl_(std::move(impl)) {}

  Status Recognize(const Image& image,
                   GestureRecognizerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "GestureRecognizer is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Recognize(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToGestureRecognizerResult(*res);
    return Status::Ok();
  }

  Status RecognizeForVideo(const Image& image, int64_t timestamp_ms,
                           GestureRecognizerResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "GestureRecognizer is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->RecognizeForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToGestureRecognizerResult(*res);
    return Status::Ok();
  }

  Status RecognizeAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "GestureRecognizer is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->RecognizeAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::gesture_recognizer::
                      GestureRecognizer>
      impl_;
};

// ===========================================================================
// ObjectDetector
// ===========================================================================
class ObjectDetectorImpl : public IObjectDetector {
 public:
  explicit ObjectDetectorImpl(std::unique_ptr<
                              mediapipe::tasks::vision::ObjectDetector> impl)
      : impl_(std::move(impl)) {}

  Status Detect(const Image& image, DetectionResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ObjectDetector is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Detect(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToDetectionResult(*res);
    return Status::Ok();
  }

  Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                        DetectionResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ObjectDetector is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->DetectForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToDetectionResult(*res);
    return Status::Ok();
  }

  Status DetectAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "ObjectDetector is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->DetectAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::ObjectDetector> impl_;
};

// ===========================================================================
// ImageClassifier
// ===========================================================================
class ImageClassifierImpl : public IImageClassifier {
 public:
  explicit ImageClassifierImpl(std::unique_ptr<
                               mediapipe::tasks::vision::image_classifier::
                                   ImageClassifier> impl)
      : impl_(std::move(impl)) {}

  Status Classify(const Image& image, ClassificationResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ImageClassifier is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Classify(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToClassificationResult(*res);
    return Status::Ok();
  }

  Status ClassifyForVideo(const Image& image, int64_t timestamp_ms,
                          ClassificationResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ImageClassifier is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->ClassifyForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToClassificationResult(*res);
    return Status::Ok();
  }

  Status ClassifyAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "ImageClassifier is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->ClassifyAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::image_classifier::ImageClassifier>
      impl_;
};

// ===========================================================================
// ImageEmbedder
// ===========================================================================
class ImageEmbedderImpl : public IImageEmbedder {
 public:
  explicit ImageEmbedderImpl(std::unique_ptr<
                             mediapipe::tasks::vision::image_embedder::
                                 ImageEmbedder> impl)
      : impl_(std::move(impl)) {}

  Status Embed(const Image& image, EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ImageEmbedder is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Embed(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    ConvertEmbeddingResult(*res, result);
    return Status::Ok();
  }

  Status EmbedForVideo(const Image& image, int64_t timestamp_ms,
                       EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ImageEmbedder is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->EmbedForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    ConvertEmbeddingResult(*res, result);
    return Status::Ok();
  }

  Status EmbedAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "ImageEmbedder is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->EmbedAsync(std::move(mp_image), timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::image_embedder::ImageEmbedder>
      impl_;
};

// ===========================================================================
// ImageSegmenter
// ===========================================================================
class ImageSegmenterImpl : public IImageSegmenter {
 public:
  explicit ImageSegmenterImpl(std::unique_ptr<
                              mediapipe::tasks::vision::image_segmenter::
                                  ImageSegmenter> impl)
      : impl_(std::move(impl)) {}

  Status Segment(const Image& image, SegmentationResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ImageSegmenter is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->Segment(std::move(mp_image));
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToSegmentationResult(*res, impl_->GetLabels());
    return Status::Ok();
  }

  Status SegmentForVideo(const Image& image, int64_t timestamp_ms,
                         SegmentationResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "ImageSegmenter is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->SegmentForVideo(std::move(mp_image), timestamp_ms);
    if (!res.ok()) return FromAbsl(res.status());
    *result = ToSegmentationResult(*res, impl_->GetLabels());
    return Status::Ok();
  }

  Status SegmentAsync(const Image& image, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "ImageSegmenter is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!ToMpImage(image, &mp_image, &st)) return st;
    return FromAbsl(impl_->SegmentAsync(std::move(mp_image), timestamp_ms));
  }

  std::vector<std::string> Labels() override {
    if (!impl_) return {};
    return impl_->GetLabels();
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::vision::image_segmenter::ImageSegmenter>
      impl_;
};

}  // namespace

// ===========================================================================
// Factories
// ===========================================================================
Status CreateFaceDetector(const FaceDetectorOptions& options,
                          std::unique_ptr<IFaceDetector>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::face_detector::FaceDetectorOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->min_detection_confidence = options.min_detection_confidence;
  opts->min_suppression_threshold = options.min_suppression_threshold;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<
                       mediapipe::tasks::vision::face_detector::FaceDetectorResult>
                       result,
                   const mediapipe::Image&, uint64_t timestamp_ms) {
          StreamResult<DetectionResult> stream;
          stream.timestamp_ms = static_cast<int64_t>(timestamp_ms);
          if (result.ok()) {
            stream.result = ToDetectionResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res = mediapipe::tasks::vision::face_detector::FaceDetector::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<FaceDetectorImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateFaceLandmarker(const FaceLandmarkerOptions& options,
                            std::unique_ptr<IFaceLandmarker>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::face_landmarker::FaceLandmarkerOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->num_faces = options.num_faces;
  opts->min_face_detection_confidence =
      options.min_face_detection_confidence;
  opts->min_face_presence_confidence =
      options.min_face_presence_confidence;
  opts->min_tracking_confidence = options.min_tracking_confidence;
  opts->output_face_blendshapes = options.output_face_blendshapes;
  opts->output_facial_transformation_matrixes =
      options.output_facial_transformation_matrixes;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::face_landmarker::
                                      FaceLandmarkerResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<FaceLandmarkerResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            stream.result = ToFaceLandmarkerResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res = mediapipe::tasks::vision::face_landmarker::FaceLandmarker::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<FaceLandmarkerImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateHandLandmarker(const HandLandmarkerOptions& options,
                            std::unique_ptr<IHandLandmarker>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::hand_landmarker::HandLandmarkerOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->num_hands = options.num_hands;
  opts->min_hand_detection_confidence =
      options.min_hand_detection_confidence;
  opts->min_hand_presence_confidence =
      options.min_hand_presence_confidence;
  opts->min_tracking_confidence = options.min_tracking_confidence;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::hand_landmarker::HandLandmarkerResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<HandLandmarkerResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            stream.result = ToHandLandmarkerResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res = mediapipe::tasks::vision::hand_landmarker::HandLandmarker::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<HandLandmarkerImpl>(std::move(*res));
  return Status::Ok();
}

Status CreatePoseLandmarker(const PoseLandmarkerOptions& options,
                            std::unique_ptr<IPoseLandmarker>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::pose_landmarker::PoseLandmarkerOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->num_poses = options.num_poses;
  opts->min_pose_detection_confidence =
      options.min_pose_detection_confidence;
  opts->min_pose_presence_confidence =
      options.min_pose_presence_confidence;
  opts->min_tracking_confidence = options.min_tracking_confidence;
  opts->output_segmentation_masks = options.output_segmentation_masks;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::pose_landmarker::
                                      PoseLandmarkerResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<PoseLandmarkerResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            stream.result = ToPoseLandmarkerResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res = mediapipe::tasks::vision::pose_landmarker::PoseLandmarker::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<PoseLandmarkerImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateHolisticLandmarker(const HolisticLandmarkerOptions& options,
                                std::unique_ptr<IHolisticLandmarker>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<mediapipe::tasks::vision::holistic_landmarker::
                                   HolisticLandmarkerOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->min_face_detection_confidence =
      options.min_face_detection_confidence;
  opts->min_face_suppression_threshold =
      options.min_face_suppression_threshold;
  opts->min_face_presence_confidence =
      options.min_face_presence_confidence;
  opts->min_hand_landmarks_confidence =
      options.min_hand_landmarks_confidence;
  opts->min_pose_detection_confidence =
      options.min_pose_detection_confidence;
  opts->min_pose_suppression_threshold =
      options.min_pose_suppression_threshold;
  opts->min_pose_presence_confidence =
      options.min_pose_presence_confidence;
  opts->output_face_blendshapes = options.output_face_blendshapes;
  opts->output_pose_segmentation_masks =
      options.output_pose_segmentation_masks;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::
                                      holistic_landmarker::
                                          HolisticLandmarkerResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<HolisticLandmarkerResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            stream.result = ToHolisticLandmarkerResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res = mediapipe::tasks::vision::holistic_landmarker::
      HolisticLandmarker::Create(std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<HolisticLandmarkerImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateGestureRecognizer(const GestureRecognizerOptions& options,
                               std::unique_ptr<IGestureRecognizer>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<mediapipe::tasks::vision::gesture_recognizer::
                                   GestureRecognizerOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->num_hands = options.num_hands;
  opts->min_hand_detection_confidence =
      options.min_hand_detection_confidence;
  opts->min_hand_presence_confidence =
      options.min_hand_presence_confidence;
  opts->min_tracking_confidence = options.min_tracking_confidence;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::gesture_recognizer::
                                      GestureRecognizerResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<GestureRecognizerResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            stream.result = ToGestureRecognizerResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res =
      mediapipe::tasks::vision::gesture_recognizer::GestureRecognizer::Create(
          std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<GestureRecognizerImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateObjectDetector(const ObjectDetectorOptions& options,
                            std::unique_ptr<IObjectDetector>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::ObjectDetectorOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->max_results = options.max_results;
  opts->score_threshold = options.score_threshold;
  opts->non_max_suppression_options.multiclass_nms = options.multiclass_nms;
  opts->non_max_suppression_options.min_suppression_threshold =
      options.min_suppression_threshold;
  opts->category_allowlist = options.category_allowlist;
  opts->category_denylist = options.category_denylist;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<
                       mediapipe::tasks::vision::ObjectDetectorResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<DetectionResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            stream.result = ToDetectionResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res = mediapipe::tasks::vision::ObjectDetector::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<ObjectDetectorImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateImageClassifier(const ImageClassifierOptions& options,
                             std::unique_ptr<IImageClassifier>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::image_classifier::ImageClassifierOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->classifier_options.max_results = options.max_results;
  opts->classifier_options.score_threshold = options.score_threshold;
  opts->classifier_options.category_allowlist = options.category_allowlist;
  opts->classifier_options.category_denylist = options.category_denylist;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::image_classifier::
                                      ImageClassifierResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<ClassificationResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            stream.result = ToClassificationResult(*result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res =
      mediapipe::tasks::vision::image_classifier::ImageClassifier::Create(
          std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<ImageClassifierImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateImageEmbedder(const ImageEmbedderOptions& options,
                           std::unique_ptr<IImageEmbedder>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::image_embedder::ImageEmbedderOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->embedder_options.l2_normalize = options.l2_normalize;
  opts->embedder_options.quantize = options.quantize;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::image_embedder::
                                      ImageEmbedderResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<EmbeddingResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            ConvertEmbeddingResult(*result, &stream.result);
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res = mediapipe::tasks::vision::image_embedder::ImageEmbedder::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<ImageEmbedderImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateImageSegmenter(const ImageSegmenterOptions& options,
                            std::unique_ptr<IImageSegmenter>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == RunningMode::kLiveStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "live stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::vision::image_segmenter::ImageSegmenterOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode = ToUpstreamRunningMode(options.running_mode);
  opts->output_confidence_masks = options.output_confidence_masks;
  opts->output_category_mask = options.output_category_mask;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::vision::image_segmenter::
                                      ImageSegmenterResult> result,
                   const mediapipe::Image&, int64_t timestamp_ms) {
          StreamResult<SegmentationResult> stream;
          stream.timestamp_ms = timestamp_ms;
          if (result.ok()) {
            // Labels come from the task's graph config via impl_; callers of
            // the stream API can also query Labels() on the module.
            stream.result = ToSegmentationResult(*result, {});
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res =
      mediapipe::tasks::vision::image_segmenter::ImageSegmenter::Create(
          std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<ImageSegmenterImpl>(std::move(*res));
  return Status::Ok();
}

// ===========================================================================
// Utility: DrawLandmarks
// ===========================================================================
namespace {

void DrawLine(Image* img, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g,
              uint8_t b, int thickness = 2) {
  const int w = img->width;
  const int h = img->height;
  const int ch = img->channels;
  int dx = std::abs(x1 - x0);
  int dy = std::abs(y1 - y0);
  int sx = x0 < x1 ? 1 : -1;
  int sy = y0 < y1 ? 1 : -1;
  int err = dx - dy;
  auto plot = [&](int x, int y) {
    for (int ox = -thickness / 2; ox <= thickness / 2; ++ox) {
      for (int oy = -thickness / 2; oy <= thickness / 2; ++oy) {
        int px = x + ox;
        int py = y + oy;
        if (px < 0 || py < 0 || px >= w || py >= h) continue;
        uint8_t* p = &img->data[(static_cast<size_t>(py) * w + px) * ch];
        p[0] = r;
        if (ch > 1) p[1] = g;
        if (ch > 2) p[2] = b;
      }
    }
  };
  for (;;) {
    plot(x0, y0);
    if (x0 == x1 && y0 == y1) break;
    int e2 = 2 * err;
    if (e2 > -dy) {
      err -= dy;
      x0 += sx;
    }
    if (e2 < dx) {
      err += dx;
      y0 += sy;
    }
  }
}

void DrawCircle(Image* img, int cx, int cy, int radius, uint8_t r, uint8_t g,
                uint8_t b) {
  const int w = img->width;
  const int h = img->height;
  const int ch = img->channels;
  for (int y = -radius; y <= radius; ++y) {
    for (int x = -radius; x <= radius; ++x) {
      if (x * x + y * y > radius * radius) continue;
      int px = cx + x;
      int py = cy + y;
      if (px < 0 || py < 0 || px >= w || py >= h) continue;
      uint8_t* p = &img->data[(static_cast<size_t>(py) * w + px) * ch];
      p[0] = r;
      if (ch > 1) p[1] = g;
      if (ch > 2) p[2] = b;
    }
  }
}

}  // namespace

Status DrawLandmarks(const Image& image, const std::string& kind,
                     const std::vector<LandmarkList>& lists,
                     Image* out_image) {
  if (!out_image) return Status::Error(3, "out_image is null");
  *out_image = image;
  if (out_image->width <= 0 || out_image->height <= 0 ||
      out_image->channels < 3) {
    return Status::Error(3, "invalid image");
  }
  std::vector<std::pair<int, int>> edges;
  uint8_t r = 0, g = 255, b = 0;
  if (kind == "face") {
    for (const auto& e :
         mediapipe::tasks::vision::face_landmarker::FaceLandmarksConnections::
             kFaceLandmarksConnectors) {
      edges.emplace_back(e[0], e[1]);
    }
    r = 0;
    g = 200;
    b = 255;
  } else if (kind == "hand") {
    for (const auto& e :
         mediapipe::tasks::vision::hand_landmarker::kHandConnections) {
      edges.emplace_back(e[0], e[1]);
    }
    r = 255;
    g = 128;
    b = 0;
  } else if (kind == "pose") {
    for (const auto& e :
         mediapipe::tasks::vision::pose_landmarker::kPoseLandmarksConnections) {
      edges.emplace_back(e[0], e[1]);
    }
    r = 255;
    g = 64;
    b = 64;
  } else {
    return Status::Error(3, "unknown landmark kind: " + kind);
  }
  for (const auto& list : lists) {
    const auto& lm = list.landmarks;
    const int n = static_cast<int>(lm.size());
    for (const auto& e : edges) {
      if (e.first < 0 || e.second < 0 || e.first >= n || e.second >= n) continue;
      const int x0 = static_cast<int>(lm[e.first].x * out_image->width);
      const int y0 = static_cast<int>(lm[e.first].y * out_image->height);
      const int x1 = static_cast<int>(lm[e.second].x * out_image->width);
      const int y1 = static_cast<int>(lm[e.second].y * out_image->height);
      DrawLine(out_image, x0, y0, x1, y1, r, g, b);
    }
    for (int i = 0; i < n; ++i) {
      const int x = static_cast<int>(lm[i].x * out_image->width);
      const int y = static_cast<int>(lm[i].y * out_image->height);
      DrawCircle(out_image, x, y, 2, 255, 255, 255);
    }
  }
  return Status::Ok();
}

Status DrawDetections(const Image& image, const DetectionResult& detections,
                      Image* out_image) {
  if (!out_image) return Status::Error(3, "out_image is null");
  *out_image = image;
  if (out_image->width <= 0 || out_image->height <= 0 ||
      out_image->channels < 3) {
    return Status::Error(3, "invalid image");
  }
  for (const auto& det : detections.detections) {
    const Rect& b = det.bounding_box;
    const int l = b.left;
    const int t = b.top;
    const int r = b.right;
    const int bt = b.bottom;
    DrawLine(out_image, l, t, r, t, 255, 64, 64, 3);
    DrawLine(out_image, r, t, r, bt, 255, 64, 64, 3);
    DrawLine(out_image, r, bt, l, bt, 255, 64, 64, 3);
    DrawLine(out_image, l, bt, l, t, 255, 64, 64, 3);
    for (const auto& k : det.keypoints) {
      const int x = static_cast<int>(k.x * out_image->width);
      const int y = static_cast<int>(k.y * out_image->height);
      DrawCircle(out_image, x, y, 3, 255, 255, 0);
    }
  }
  return Status::Ok();
}

}  // namespace vision
}  // namespace aisdk
