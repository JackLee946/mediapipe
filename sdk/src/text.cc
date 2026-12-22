// AI SDK text module implementations (language detector, classifier, embedder).
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mediapipe/tasks/cc/text/language_detector/language_detector.h"
#include "mediapipe/tasks/cc/text/text_classifier/text_classifier.h"
#include "mediapipe/tasks/cc/text/text_embedder/text_embedder.h"
#include "ai_sdk/common.h"
#include "ai_sdk/text.h"
#include "sdk_internal.h"

namespace aisdk {
namespace text {
namespace {

using ::aisdk::internal::FromAbsl;
using ::aisdk::internal::MakeBaseOptions;

class LanguageDetectorImpl : public ILanguageDetector {
 public:
  explicit LanguageDetectorImpl(std::unique_ptr<
                                mediapipe::tasks::text::language_detector::
                                    LanguageDetector> impl)
      : impl_(std::move(impl)) {}

  Status Detect(const std::string& text,
                std::vector<LanguagePrediction>* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "LanguageDetector is closed");
    auto res = impl_->Detect(absl::string_view(text));
    if (!res.ok()) return FromAbsl(res.status());
    result->clear();
    result->reserve(res->size());
    for (const auto& p : *res) {
      result->push_back(LanguagePrediction{p.language_code, p.probability});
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
  std::unique_ptr<
      mediapipe::tasks::text::language_detector::LanguageDetector>
      impl_;
};

class TextClassifierImpl : public ITextClassifier {
 public:
  explicit TextClassifierImpl(std::unique_ptr<
                              mediapipe::tasks::text::text_classifier::
                                  TextClassifier> impl)
      : impl_(std::move(impl)) {}

  Status Classify(const std::string& text,
                  ClassificationResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "TextClassifier is closed");
    auto res = impl_->Classify(absl::string_view(text));
    if (!res.ok()) return FromAbsl(res.status());
    result->classifications.clear();
    result->timestamp_ms = -1;
    for (const auto& cls : res->classifications) {
      std::vector<Category> cats;
      aisdk::internal::ConvertCategories(cls.categories, &cats);
      result->classifications.push_back(std::move(cats));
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
  std::unique_ptr<mediapipe::tasks::text::text_classifier::TextClassifier>
      impl_;
};

class TextEmbedderImpl : public ITextEmbedder {
 public:
  explicit TextEmbedderImpl(std::unique_ptr<
                            mediapipe::tasks::text::text_embedder::
                                TextEmbedder> impl)
      : impl_(std::move(impl)) {}

  Status Embed(const std::string& text, EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "TextEmbedder is closed");
    auto res = impl_->Embed(absl::string_view(text));
    if (!res.ok()) return FromAbsl(res.status());
    aisdk::internal::ConvertEmbeddingResult(*res, result);
    return Status::Ok();
  }

  Status Close() override {
    if (!impl_) return Status::Ok();
    Status st = FromAbsl(impl_->Close());
    impl_.reset();
    return st;
  }

 private:
  std::unique_ptr<mediapipe::tasks::text::text_embedder::TextEmbedder> impl_;
};

}  // namespace

Status CreateLanguageDetector(const LanguageDetectorOptions& options,
                              std::unique_ptr<ILanguageDetector>* out) {
  if (!out) return Status::Error(3, "out is null");
  auto opts = std::make_unique<mediapipe::tasks::text::language_detector::
                                   LanguageDetectorOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->classifier_options.max_results = options.max_results;
  opts->classifier_options.score_threshold = options.score_threshold;
  auto res =
      mediapipe::tasks::text::language_detector::LanguageDetector::Create(
          std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<LanguageDetectorImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateTextClassifier(const TextClassifierOptions& options,
                            std::unique_ptr<ITextClassifier>* out) {
  if (!out) return Status::Error(3, "out is null");
  auto opts = std::make_unique<
      mediapipe::tasks::text::text_classifier::TextClassifierOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->classifier_options.max_results = options.max_results;
  opts->classifier_options.score_threshold = options.score_threshold;
  opts->classifier_options.category_allowlist = options.category_allowlist;
  opts->classifier_options.category_denylist = options.category_denylist;
  auto res = mediapipe::tasks::text::text_classifier::TextClassifier::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<TextClassifierImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateTextEmbedder(const TextEmbedderOptions& options,
                          std::unique_ptr<ITextEmbedder>* out) {
  if (!out) return Status::Error(3, "out is null");
  auto opts = std::make_unique<
      mediapipe::tasks::text::text_embedder::TextEmbedderOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->embedder_options.l2_normalize = options.l2_normalize;
  opts->embedder_options.quantize = options.quantize;
  if (!options.sentence_piece_model_path.empty()) {
    opts->sentence_piece_model_path = options.sentence_piece_model_path;
  }
  auto res = mediapipe::tasks::text::text_embedder::TextEmbedder::Create(
      std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<TextEmbedderImpl>(std::move(*res));
  return Status::Ok();
}

Status CosineSimilarity(const std::vector<float>& a,
                        const std::vector<float>& b,
                        double* out_similarity) {
  if (!out_similarity) return Status::Error(3, "out_similarity is null");
  if (a.size() != b.size() || a.empty()) {
    return Status::Error(3, "embedding sizes differ or are empty");
  }
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (na <= 0.0 || nb <= 0.0) {
    return Status::Error(3, "zero-norm embedding");
  }
  *out_similarity = dot / std::sqrt(na * nb);
  return Status::Ok();
}

}  // namespace text
}  // namespace aisdk
