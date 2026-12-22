// AI SDK - Vision modules (single DLL: aisdk_vision.dll).
//
// Modules: FaceDetector, FaceLandmarker, HandLandmarker, PoseLandmarker,
//          HolisticLandmarker, GestureRecognizer, ObjectDetector,
//          ImageClassifier, ImageEmbedder, ImageSegmenter.
//
// Running modes (see aisdk::RunningMode / VisionOptions):
//   * kImage      - synchronous single-image call (Detect/Classify/Embed/...).
//   * kVideo      - synchronous per-frame call (DetectForVideo/...), passing an
//                   increasing timestamp in milliseconds.
//   * kLiveStream - asynchronous push (DetectAsync/...), results are delivered
//                   to the callback supplied in the module's Options.
#ifndef AI_SDK_VISION_H_
#define AI_SDK_VISION_H_

#include "ai_sdk/common.h"

namespace aisdk {
namespace vision {

// ---------------------------------------------------------------------------
// FaceDetector
// ---------------------------------------------------------------------------
struct FaceDetectorOptions : VisionOptions {
  float min_detection_confidence = 0.5f;
  float min_suppression_threshold = 0.3f;
  // LIVE_STREAM mode only: receives one result per DetectAsync() call.
  std::function<void(const StreamResult<DetectionResult>&)> result_callback;
};

class IFaceDetector : public IModule {
 public:
  virtual Status Detect(const Image& image, DetectionResult* result) = 0;
  virtual Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                                DetectionResult* result) = 0;
  virtual Status DetectAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateFaceDetector(const FaceDetectorOptions& options,
                                    std::unique_ptr<IFaceDetector>* out);

// ---------------------------------------------------------------------------
// FaceLandmarker
// ---------------------------------------------------------------------------
struct FaceLandmarkerResult {
  // Normalized landmarks per face (x, y, z in [0,1], typical 468/478 points).
  std::vector<LandmarkList> face_landmarks;
  // Per-face blendshape categories (same order as face_landmarks), only
  // populated when options.output_face_blendshapes is set.
  std::vector<std::vector<Category>> face_blendshapes;
  // Per-face 4x4 row-major transformation matrix (16 floats), only populated
  // when options.output_facial_transformation_matrixes is set.
  std::vector<std::vector<float>> facial_transformation_matrixes;
};

struct FaceLandmarkerOptions : VisionOptions {
  int num_faces = 1;
  float min_face_detection_confidence = 0.5f;
  float min_face_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
  bool output_face_blendshapes = false;
  bool output_facial_transformation_matrixes = false;
  std::function<void(const StreamResult<FaceLandmarkerResult>&)>
      result_callback;
};

class IFaceLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image, FaceLandmarkerResult* result) = 0;
  virtual Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                                FaceLandmarkerResult* result) = 0;
  virtual Status DetectAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateFaceLandmarker(const FaceLandmarkerOptions& options,
                                      std::unique_ptr<IFaceLandmarker>* out);

// ---------------------------------------------------------------------------
// HandLandmarker
// ---------------------------------------------------------------------------
struct HandLandmarkerResult {
  // Per-hand handedness categories (e.g. "Left"/"Right").
  std::vector<std::vector<Category>> handedness;
  // Per-hand 21 normalized landmarks.
  std::vector<LandmarkList> hand_landmarks;
  // Per-hand 21 world landmarks (meters).
  std::vector<LandmarkList> hand_world_landmarks;
};

struct HandLandmarkerOptions : VisionOptions {
  int num_hands = 1;
  float min_hand_detection_confidence = 0.5f;
  float min_hand_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
  std::function<void(const StreamResult<HandLandmarkerResult>&)>
      result_callback;
};

class IHandLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image, HandLandmarkerResult* result) = 0;
  virtual Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                                HandLandmarkerResult* result) = 0;
  virtual Status DetectAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateHandLandmarker(const HandLandmarkerOptions& options,
                                      std::unique_ptr<IHandLandmarker>* out);

// ---------------------------------------------------------------------------
// PoseLandmarker
// ---------------------------------------------------------------------------
struct PoseLandmarkerResult {
  std::vector<LandmarkList> pose_landmarks;
  std::vector<LandmarkList> pose_world_landmarks;
  // Optional per-pose segmentation mask (size of the input image, 0..255),
  // only populated when options.output_segmentation_masks is set.
  std::vector<std::vector<uint8_t>> segmentation_masks;
  int mask_width = 0;
  int mask_height = 0;
};

struct PoseLandmarkerOptions : VisionOptions {
  int num_poses = 1;
  float min_pose_detection_confidence = 0.5f;
  float min_pose_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
  bool output_segmentation_masks = false;
  std::function<void(const StreamResult<PoseLandmarkerResult>&)>
      result_callback;
};

class IPoseLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image, PoseLandmarkerResult* result) = 0;
  virtual Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                                PoseLandmarkerResult* result) = 0;
  virtual Status DetectAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreatePoseLandmarker(const PoseLandmarkerOptions& options,
                                      std::unique_ptr<IPoseLandmarker>* out);

// ---------------------------------------------------------------------------
// HolisticLandmarker (face + pose + both hands)
// ---------------------------------------------------------------------------
struct HolisticLandmarkerResult {
  LandmarkList face_landmarks;
  std::vector<Category> face_blendshapes;
  LandmarkList pose_landmarks;
  LandmarkList pose_world_landmarks;
  LandmarkList left_hand_landmarks;
  LandmarkList right_hand_landmarks;
  LandmarkList left_hand_world_landmarks;
  LandmarkList right_hand_world_landmarks;
  std::vector<uint8_t> pose_segmentation_mask;
  int mask_width = 0;
  int mask_height = 0;
};

struct HolisticLandmarkerOptions : VisionOptions {
  float min_face_detection_confidence = 0.5f;
  float min_face_suppression_threshold = 0.3f;
  float min_face_presence_confidence = 0.5f;
  float min_hand_landmarks_confidence = 0.5f;
  float min_pose_detection_confidence = 0.5f;
  float min_pose_suppression_threshold = 0.3f;
  float min_pose_presence_confidence = 0.5f;
  bool output_face_blendshapes = false;
  bool output_pose_segmentation_masks = false;
  std::function<void(const StreamResult<HolisticLandmarkerResult>&)>
      result_callback;
};

class IHolisticLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image,
                        HolisticLandmarkerResult* result) = 0;
  virtual Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                                HolisticLandmarkerResult* result) = 0;
  virtual Status DetectAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateHolisticLandmarker(
    const HolisticLandmarkerOptions& options,
    std::unique_ptr<IHolisticLandmarker>* out);

// ---------------------------------------------------------------------------
// GestureRecognizer
// ---------------------------------------------------------------------------
struct GestureRecognizerResult {
  // Per-hand gesture categories (e.g. "Victory", "Thumb_Up").
  std::vector<std::vector<Category>> gestures;
  std::vector<std::vector<Category>> handedness;
  std::vector<LandmarkList> hand_landmarks;
  std::vector<LandmarkList> hand_world_landmarks;
};

struct GestureRecognizerOptions : VisionOptions {
  int num_hands = 1;
  float min_hand_detection_confidence = 0.5f;
  float min_hand_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
  std::function<void(const StreamResult<GestureRecognizerResult>&)>
      result_callback;
};

class IGestureRecognizer : public IModule {
 public:
  virtual Status Recognize(const Image& image,
                           GestureRecognizerResult* result) = 0;
  virtual Status RecognizeForVideo(const Image& image, int64_t timestamp_ms,
                                   GestureRecognizerResult* result) = 0;
  virtual Status RecognizeAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateGestureRecognizer(
    const GestureRecognizerOptions& options,
    std::unique_ptr<IGestureRecognizer>* out);

// ---------------------------------------------------------------------------
// ObjectDetector
// ---------------------------------------------------------------------------
struct ObjectDetectorOptions : VisionOptions {
  int max_results = -1;
  float score_threshold = 0.0f;
  float min_suppression_threshold = 0.3f;
  bool multiclass_nms = false;
  std::vector<std::string> category_allowlist;
  std::vector<std::string> category_denylist;
  std::function<void(const StreamResult<DetectionResult>&)> result_callback;
};

class IObjectDetector : public IModule {
 public:
  virtual Status Detect(const Image& image, DetectionResult* result) = 0;
  virtual Status DetectForVideo(const Image& image, int64_t timestamp_ms,
                                DetectionResult* result) = 0;
  virtual Status DetectAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateObjectDetector(const ObjectDetectorOptions& options,
                                      std::unique_ptr<IObjectDetector>* out);

// ---------------------------------------------------------------------------
// ImageClassifier
// ---------------------------------------------------------------------------
struct ImageClassifierOptions : VisionOptions {
  int max_results = -1;
  float score_threshold = 0.0f;
  std::vector<std::string> category_allowlist;
  std::vector<std::string> category_denylist;
  std::function<void(const StreamResult<ClassificationResult>&)>
      result_callback;
};

class IImageClassifier : public IModule {
 public:
  virtual Status Classify(const Image& image,
                          ClassificationResult* result) = 0;
  virtual Status ClassifyForVideo(const Image& image, int64_t timestamp_ms,
                                  ClassificationResult* result) = 0;
  virtual Status ClassifyAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateImageClassifier(const ImageClassifierOptions& options,
                                       std::unique_ptr<IImageClassifier>* out);

// ---------------------------------------------------------------------------
// ImageEmbedder
// ---------------------------------------------------------------------------
struct ImageEmbedderOptions : VisionOptions {
  bool l2_normalize = false;
  bool quantize = false;
  std::function<void(const StreamResult<EmbeddingResult>&)> result_callback;
};

class IImageEmbedder : public IModule {
 public:
  virtual Status Embed(const Image& image, EmbeddingResult* result) = 0;
  virtual Status EmbedForVideo(const Image& image, int64_t timestamp_ms,
                               EmbeddingResult* result) = 0;
  virtual Status EmbedAsync(const Image& image, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateImageEmbedder(const ImageEmbedderOptions& options,
                                     std::unique_ptr<IImageEmbedder>* out);

// ---------------------------------------------------------------------------
// ImageSegmenter
// ---------------------------------------------------------------------------
struct ImageSegmenterOptions : VisionOptions {
  bool output_confidence_masks = true;
  bool output_category_mask = true;
  std::function<void(const StreamResult<SegmentationResult>&)>
      result_callback;
};

class IImageSegmenter : public IModule {
 public:
  virtual Status Segment(const Image& image, SegmentationResult* result) = 0;
  virtual Status SegmentForVideo(const Image& image, int64_t timestamp_ms,
                                 SegmentationResult* result) = 0;
  virtual Status SegmentAsync(const Image& image, int64_t timestamp_ms) = 0;
  virtual std::vector<std::string> Labels() = 0;
};

AISDK_API Status CreateImageSegmenter(const ImageSegmenterOptions& options,
                                      std::unique_ptr<IImageSegmenter>* out);

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------
// Draws skeleton connections for a landmark list (needs >= 1 list). Used by
// demo tools; `kind` is one of "face", "hand", "pose".
AISDK_API Status DrawLandmarks(const Image& image,
                               const std::string& kind,
                               const std::vector<LandmarkList>& lists,
                               Image* out_image);

// Draws detection bounding boxes and keypoints onto a copy of `image`.
AISDK_API Status DrawDetections(const Image& image,
                                const DetectionResult& detections,
                                Image* out_image);

}  // namespace vision
}  // namespace aisdk

#endif  // AI_SDK_VISION_H_
