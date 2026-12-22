// AI SDK - unified C++ interface over MediaPipe Tasks (Windows DLL edition).
//
// All modules share the same conventions:
//   * Every module derives from aisdk::IModule (Close()).
//   * All results are plain structs declared in this header set.
//   * Creation goes through a CreateXxx(const XxxOptions&, std::unique_ptr<IXxx>*)
//     factory exported by the corresponding DLL.
#ifndef AI_SDK_COMMON_H_
#define AI_SDK_COMMON_H_

#include <cstdint>
#include <string>
#include <vector>

#ifdef _WIN32
#ifdef AISDK_BUILDING_DLL
#define AISDK_API __declspec(dllexport)
#else
#define AISDK_API __declspec(dllimport)
#endif
#else
#define AISDK_API __attribute__((visibility("default")))
#endif

#ifdef _MSC_VER
// Results carry STL containers across the DLL boundary. Both the DLL and its
// consumers are built with the same MSVC toolchain and dynamic CRT (/MD), so
// this is safe; silence the informational C4251 warnings.
#pragma warning(push)
#pragma warning(disable : 4251 4275)
#endif

namespace aisdk {

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------
struct Status {
  int code = 0;  // 0 means success.
  std::string message;

  bool ok() const { return code == 0; }

  static Status Ok() { return Status{}; }
  static Status Error(int code, std::string msg) {
    Status s;
    s.code = code;
    s.message = std::move(msg);
    return s;
  }
};

// ---------------------------------------------------------------------------
// Shared input types
// ---------------------------------------------------------------------------
struct Image {
  // 8-bit per channel; channels must be 3 (RGB) or 4 (RGBA).
  int width = 0;
  int height = 0;
  int channels = 3;
  std::vector<uint8_t> data;  // row-major, tightly packed

  bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
};

struct AudioClip {
  // Mono/multi-channel float PCM in [-1, 1], interleaved by channel:
  // samples[(sample_index * channels) + channel].
  int sample_rate = 16000;
  int channels = 1;
  std::vector<float> samples;
};

// ---------------------------------------------------------------------------
// Shared result types
// ---------------------------------------------------------------------------
struct Category {
  int index = -1;
  float score = 0.0f;
  std::string category_name;
  std::string display_name;
};

// One classifier head's output or one set of classes.
struct ClassificationResult {
  std::vector<std::vector<Category>> classifications;
  int64_t timestamp_ms = -1;
};

struct Landmark {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float visibility = 0.0f;
  float presence = 0.0f;
  bool has_visibility = false;
  bool has_presence = false;
};

struct LandmarkList {
  std::vector<Landmark> landmarks;
};

struct Point2f {
  float x = 0.0f;
  float y = 0.0f;
};

struct Rect {
  int left = 0;
  int top = 0;
  int right = 0;
  int bottom = 0;

  int width() const { return right - left; }
  int height() const { return bottom - top; }
};

struct Detection {
  std::vector<Category> categories;
  Rect bounding_box;
  std::vector<Point2f> keypoints;
};

struct DetectionResult {
  std::vector<Detection> detections;
};

struct Embedding {
  std::vector<float> float_embedding;
  std::string quantized_embedding;
  int head_index = 0;
  std::string head_name;
};

struct EmbeddingResult {
  std::vector<Embedding> embeddings;
  int64_t timestamp_ms = -1;
};

struct SegmentationResult {
  int width = 0;
  int height = 0;
  // Per-pixel class index (GRAY8), valid when options.request_category_mask is
  // set.
  std::vector<uint8_t> category_mask;
  // Per-class probability masks (row-major, width*height floats each), valid
  // when options.request_confidence_masks is set.
  std::vector<std::vector<float>> confidence_masks;
  std::vector<std::string> labels;
};

// ---------------------------------------------------------------------------
// Module base + common creation options
// ---------------------------------------------------------------------------
struct ModuleOptions {
  // Path to the model asset (.task / .tflite).
  std::string model_path;
  // 0 = CPU (the GPU delegate is not built in this CPU-only build).
  int delegate = 0;
  // -1 = choose automatically.
  int cpu_threads = -1;
};

class IModule {
 public:
  virtual ~IModule() = default;
  // Releases the underlying MediaPipe task. Safe to call multiple times.
  virtual Status Close() = 0;
};

}  // namespace aisdk

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#endif  // AI_SDK_COMMON_H_
