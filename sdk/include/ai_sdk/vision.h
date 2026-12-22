// AI SDK - Vision modules (single DLL: aisdk_vision.dll).
//
// Modules: FaceDetector, FaceLandmarker, HandLandmarker, PoseLandmarker,
//          HolisticLandmarker, GestureRecognizer, ObjectDetector,
//          ImageClassifier, ImageEmbedder, ImageSegmenter.
//
// All vision modules run in IMAGE mode (single image per call) through this
// interface.
#ifndef AI_SDK_VISION_H_
#define AI_SDK_VISION_H_

#include "ai_sdk/common.h"

namespace aisdk {
namespace vision {

// ---------------------------------------------------------------------------
// FaceDetector
// ---------------------------------------------------------------------------
struct FaceDetectorOptions : ModuleOptions {
  float min_detection_confidence = 0.5f;
  float min_suppression_threshold = 0.3f;
};

class IFaceDetector : public IModule {
 public:
  virtual Status Detect(const Image& image, DetectionResult* result) = 0;
};

AISDK_API Status CreateFaceDetector(const FaceDetectorOptions& options,
                                    std::unique_ptr<IFaceDetector>* out);

// ---------------------------------------------------------------------------
// FaceLandmarker
// ---------------------------------------------------------------------------
struct FaceLandmarkerOptions : ModuleOptions {
  int num_faces = 1;
  float min_face_detection_confidence = 0.5f;
  float min_face_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
  bool output_face_blendshapes = false;
  bool output_facial_transformation_matrixes = false;
};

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

class IFaceLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image, FaceLandmarkerResult* result) = 0;
};

AISDK_API Status CreateFaceLandmarker(const FaceLandmarkerOptions& options,
                                      std::unique_ptr<IFaceLandmarker>* out);

// ---------------------------------------------------------------------------
// HandLandmarker
// ---------------------------------------------------------------------------
struct HandLandmarkerOptions : ModuleOptions {
  int num_hands = 1;
  float min_hand_detection_confidence = 0.5f;
  float min_hand_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
};

struct HandLandmarkerResult {
  // Per-hand handedness categories (e.g. "Left"/"Right").
  std::vector<std::vector<Category>> handedness;
  // Per-hand 21 normalized landmarks.
  std::vector<LandmarkList> hand_landmarks;
  // Per-hand 21 world landmarks (meters).
  std::vector<LandmarkList> hand_world_landmarks;
};

class IHandLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image, HandLandmarkerResult* result) = 0;
};

AISDK_API Status CreateHandLandmarker(const HandLandmarkerOptions& options,
                                      std::unique_ptr<IHandLandmarker>* out);

// ---------------------------------------------------------------------------
// PoseLandmarker
// ---------------------------------------------------------------------------
struct PoseLandmarkerOptions : ModuleOptions {
  int num_poses = 1;
  float min_pose_detection_confidence = 0.5f;
  float min_pose_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
  bool output_segmentation_masks = false;
};

struct PoseLandmarkerResult {
  std::vector<LandmarkList> pose_landmarks;
  std::vector<LandmarkList> pose_world_landmarks;
  // Optional per-pose segmentation mask (size of the input image, 0..255),
  // only populated when options.output_segmentation_masks is set.
  std::vector<std::vector<uint8_t>> segmentation_masks;
  int mask_width = 0;
  int mask_height = 0;
};

class IPoseLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image, PoseLandmarkerResult* result) = 0;
};

AISDK_API Status CreatePoseLandmarker(const PoseLandmarkerOptions& options,
                                      std::unique_ptr<IPoseLandmarker>* out);

// ---------------------------------------------------------------------------
// HolisticLandmarker (face + pose + both hands)
// ---------------------------------------------------------------------------
struct HolisticLandmarkerOptions : ModuleOptions {
  float min_face_detection_confidence = 0.5f;
  float min_face_suppression_threshold = 0.3f;
  float min_face_presence_confidence = 0.5f;
  float min_hand_landmarks_confidence = 0.5f;
  float min_pose_detection_confidence = 0.5f;
  float min_pose_suppression_threshold = 0.3f;
  float min_pose_presence_confidence = 0.5f;
  bool output_face_blendshapes = false;
  bool output_pose_segmentation_masks = false;
};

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

class IHolisticLandmarker : public IModule {
 public:
  virtual Status Detect(const Image& image,
                        HolisticLandmarkerResult* result) = 0;
};

AISDK_API Status CreateHolisticLandmarker(
    const HolisticLandmarkerOptions& options,
    std::unique_ptr<IHolisticLandmarker>* out);

// ---------------------------------------------------------------------------
// GestureRecognizer
// ---------------------------------------------------------------------------
struct GestureRecognizerOptions : ModuleOptions {
  int num_hands = 1;
  float min_hand_detection_confidence = 0.5f;
  float min_hand_presence_confidence = 0.5f;
  float min_tracking_confidence = 0.5f;
};

struct GestureRecognizerResult {
  // Per-hand gesture categories (e.g. "Victory", "Thumb_Up").
  std::vector<std::vector<Category>> gestures;
  std::vector<std::vector<Category>> handedness;
  std::vector<LandmarkList> hand_landmarks;
  std::vector<LandmarkList> hand_world_landmarks;
};

class IGestureRecognizer : public IModule {
 public:
  virtual Status Recognize(const Image& image,
                           GestureRecognizerResult* result) = 0;
};

AISDK_API Status CreateGestureRecognizer(
    const GestureRecognizerOptions& options,
    std::unique_ptr<IGestureRecognizer>* out);

// ---------------------------------------------------------------------------
// ObjectDetector
// ---------------------------------------------------------------------------
struct ObjectDetectorOptions : ModuleOptions {
  int max_results = -1;
  float score_threshold = 0.0f;
  float min_suppression_threshold = 0.3f;
  bool multiclass_nms = false;
  std::vector<std::string> category_allowlist;
  std::vector<std::string> category_denylist;
};

class IObjectDetector : public IModule {
 public:
  virtual Status Detect(const Image& image, DetectionResult* result) = 0;
};

AISDK_API Status CreateObjectDetector(const ObjectDetectorOptions& options,
                                      std::unique_ptr<IObjectDetector>* out);

// ---------------------------------------------------------------------------
// ImageClassifier
// ---------------------------------------------------------------------------
struct ImageClassifierOptions : ModuleOptions {
  int max_results = -1;
  float score_threshold = 0.0f;
  std::vector<std::string> category_allowlist;
  std::vector<std::string> category_denylist;
};

class IImageClassifier : public IModule {
 public:
  virtual Status Classify(const Image& image,
                          ClassificationResult* result) = 0;
};

AISDK_API Status CreateImageClassifier(const ImageClassifierOptions& options,
                                       std::unique_ptr<IImageClassifier>* out);

// ---------------------------------------------------------------------------
// ImageEmbedder
// ---------------------------------------------------------------------------
struct ImageEmbedderOptions : ModuleOptions {
  bool l2_normalize = false;
  bool quantize = false;
};

class IImageEmbedder : public IModule {
 public:
  virtual Status Embed(const Image& image, EmbeddingResult* result) = 0;
};

AISDK_API Status CreateImageEmbedder(const ImageEmbedderOptions& options,
                                     std::unique_ptr<IImageEmbedder>* out);

// ---------------------------------------------------------------------------
// ImageSegmenter
// ---------------------------------------------------------------------------
struct ImageSegmenterOptions : ModuleOptions {
  bool output_confidence_masks = true;
  bool output_category_mask = true;
};

class IImageSegmenter : public IModule {
 public:
  virtual Status Segment(const Image& image, SegmentationResult* result) = 0;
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
