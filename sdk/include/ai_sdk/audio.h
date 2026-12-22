// AI SDK - Audio modules (single DLL: aisdk_audio.dll).
//
// Modules: AudioClassifier, AudioEmbedder.
#ifndef AI_SDK_AUDIO_H_
#define AI_SDK_AUDIO_H_

#include "ai_sdk/common.h"

namespace aisdk {
namespace audio {

// ---------------------------------------------------------------------------
// AudioClassifier (e.g. yamnet_audio_classifier_with_metadata.tflite)
// ---------------------------------------------------------------------------
struct AudioClassifierOptions : ModuleOptions {
  int max_results = -1;
  float score_threshold = 0.0f;
  std::vector<std::string> category_allowlist;
  std::vector<std::string> category_denylist;
  // kClips: synchronous Classify() over a whole clip.
  // kStream: asynchronous ClassifyAsync() blocks, results delivered to
  // result_callback.
  AudioRunningMode running_mode = AudioRunningMode::kClips;
  std::function<void(const StreamResult<std::vector<ClassificationResult>>&)>
      result_callback;
};

class IAudioClassifier : public IModule {
 public:
  // Classifies a whole clip. Returns one ClassificationResult per processed
  // chunk (timestamp_ms set when the clip is split).
  virtual Status Classify(const AudioClip& clip,
                          std::vector<ClassificationResult>* results) = 0;
  // Stream mode: feeds a block of audio starting at timestamp_ms. The
  // underlying task may invoke result_callback multiple times per block.
  virtual Status ClassifyAsync(const AudioClip& clip, int64_t timestamp_ms) = 0;
};

AISDK_API Status CreateAudioClassifier(const AudioClassifierOptions& options,
                                       std::unique_ptr<IAudioClassifier>* out);

// ---------------------------------------------------------------------------
// AudioEmbedder (LiteRT-LM embedding model, e.g. yamnet_embedding_metadata)
// ---------------------------------------------------------------------------
struct AudioEmbedderOptions : ModuleOptions {
  bool l2_normalize = false;
  bool quantize = false;
};

class IAudioEmbedder : public IModule {
 public:
  virtual Status Embed(const AudioClip& clip,
                       std::vector<EmbeddingResult>* results) = 0;
};

AISDK_API Status CreateAudioEmbedder(const AudioEmbedderOptions& options,
                                     std::unique_ptr<IAudioEmbedder>* out);

}  // namespace audio
}  // namespace aisdk

#endif  // AI_SDK_AUDIO_H_
