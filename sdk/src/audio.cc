// AI SDK audio module implementations (classifier + embedder).
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "mediapipe/framework/formats/matrix.h"
#include "mediapipe/tasks/cc/audio/audio_classifier/audio_classifier.h"
#include "mediapipe/tasks/cc/audio/audio_embedder/audio_embedder.h"
#include "mediapipe/tasks/cc/audio/core/running_mode.h"
#include "ai_sdk/audio.h"
#include "ai_sdk/common.h"
#include "sdk_internal.h"

namespace aisdk {
namespace audio {
namespace {

using ::aisdk::internal::FromAbsl;
using ::aisdk::internal::MakeBaseOptions;

// Builds an Eigen Matrix (channels x samples) from the interleaved AudioClip.
mediapipe::Matrix ToMatrix(const AudioClip& clip) {
  const int channels = clip.channels > 0 ? clip.channels : 1;
  const int samples =
      static_cast<int>(clip.samples.size()) / channels;
  mediapipe::Matrix m(channels, samples);
  for (int s = 0; s < samples; ++s) {
    for (int c = 0; c < channels; ++c) {
      m(c, s) = clip.samples[static_cast<size_t>(s) * channels + c];
    }
  }
  return m;
}

class AudioClassifierImpl : public IAudioClassifier {
 public:
  explicit AudioClassifierImpl(std::unique_ptr<
                               mediapipe::tasks::audio::audio_classifier::
                                   AudioClassifier> impl)
      : impl_(std::move(impl)) {}

  Status Classify(const AudioClip& clip,
                  std::vector<ClassificationResult>* results) override {
    if (!results) return Status::Error(3, "results is null");
    if (!impl_) return Status::Error(9, "AudioClassifier is closed");
    if (clip.samples.empty()) return Status::Error(3, "audio clip is empty");
    auto res = impl_->Classify(ToMatrix(clip),
                               static_cast<double>(clip.sample_rate));
    if (!res.ok()) return FromAbsl(res.status());
    results->clear();
    results->reserve(res->size());
    for (const auto& r : *res) {
      ClassificationResult out;
      aisdk::internal::ConvertClassificationsToResult(r, &out);
      results->push_back(std::move(out));
    }
    return Status::Ok();
  }

  Status ClassifyAsync(const AudioClip& clip, int64_t timestamp_ms) override {
    if (!impl_) return Status::Error(9, "AudioClassifier is closed");
    if (clip.samples.empty()) return Status::Error(3, "audio clip is empty");
    return FromAbsl(impl_->ClassifyAsync(ToMatrix(clip),
                                         static_cast<double>(clip.sample_rate),
                                         timestamp_ms));
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<
      mediapipe::tasks::audio::audio_classifier::AudioClassifier>
      impl_;
};

class AudioEmbedderImpl : public IAudioEmbedder {
 public:
  explicit AudioEmbedderImpl(std::unique_ptr<
                             mediapipe::tasks::audio::audio_embedder::
                                 AudioEmbedder> impl)
      : impl_(std::move(impl)) {}

  Status Embed(const AudioClip& clip,
               std::vector<EmbeddingResult>* results) override {
    if (!results) return Status::Error(3, "results is null");
    if (!impl_) return Status::Error(9, "AudioEmbedder is closed");
    if (clip.samples.empty()) return Status::Error(3, "audio clip is empty");
    auto res = impl_->Embed(ToMatrix(clip),
                            static_cast<double>(clip.sample_rate));
    if (!res.ok()) return FromAbsl(res.status());
    results->clear();
    results->reserve(res->size());
    for (const auto& r : *res) {
      EmbeddingResult out;
      aisdk::internal::ConvertEmbeddingResult(r, &out);
      results->push_back(std::move(out));
    }
    return Status::Ok();
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::audio::audio_embedder::AudioEmbedder>
      impl_;
};

}  // namespace

Status CreateAudioClassifier(const AudioClassifierOptions& options,
                             std::unique_ptr<IAudioClassifier>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.running_mode == AudioRunningMode::kStream &&
      !options.result_callback) {
    return Status::Error(3,
                         "audio stream mode requires result_callback to be set");
  }
  auto opts = std::make_unique<
      mediapipe::tasks::audio::audio_classifier::AudioClassifierOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->running_mode =
      options.running_mode == AudioRunningMode::kStream
          ? mediapipe::tasks::audio::core::RunningMode::AUDIO_STREAM
          : mediapipe::tasks::audio::core::RunningMode::AUDIO_CLIPS;
  opts->classifier_options.max_results = options.max_results;
  opts->classifier_options.score_threshold = options.score_threshold;
  opts->classifier_options.category_allowlist = options.category_allowlist;
  opts->classifier_options.category_denylist = options.category_denylist;
  if (options.result_callback) {
    auto callback = options.result_callback;
    opts->result_callback =
        [callback](absl::StatusOr<mediapipe::tasks::audio::audio_classifier::
                                      AudioClassifierResult> result) {
          StreamResult<std::vector<ClassificationResult>> stream;
          if (result.ok()) {
            ClassificationResult out;
            aisdk::internal::ConvertClassificationsToResult(*result, &out);
            stream.timestamp_ms = out.timestamp_ms;
            stream.result.push_back(std::move(out));
          } else {
            stream.status = FromAbsl(result.status());
          }
          callback(stream);
        };
  }
  auto res =
      mediapipe::tasks::audio::audio_classifier::AudioClassifier::Create(
          std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<AudioClassifierImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateAudioEmbedder(const AudioEmbedderOptions& options,
                           std::unique_ptr<IAudioEmbedder>* out) {
  if (!out) return Status::Error(3, "out is null");
  auto opts = std::make_unique<
      mediapipe::tasks::audio::audio_embedder::AudioEmbedderOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->embedder_options.l2_normalize = options.l2_normalize;
  opts->embedder_options.quantize = options.quantize;
  auto res = mediapipe::tasks::audio::audio_embedder::AudioEmbedder::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<AudioEmbedderImpl>(std::move(*res));
  return Status::Ok();
}

}  // namespace audio
}  // namespace aisdk
