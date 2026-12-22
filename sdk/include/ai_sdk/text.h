// AI SDK - Text modules (single DLL: aisdk_text.dll).
//
// Modules: LanguageDetector, TextClassifier, TextEmbedder.
#ifndef AI_SDK_TEXT_H_
#define AI_SDK_TEXT_H_

#include "ai_sdk/common.h"

namespace aisdk {
namespace text {

// ---------------------------------------------------------------------------
// LanguageDetector (language_detector.tflite)
// ---------------------------------------------------------------------------
struct LanguageDetectorOptions : ModuleOptions {
  int max_results = -1;
  float score_threshold = 0.0f;
};

struct LanguagePrediction {
  std::string language_code;  // e.g. "en", "zh"
  float probability = 0.0f;
};

class ILanguageDetector : public IModule {
 public:
  virtual Status Detect(const std::string& text,
                        std::vector<LanguagePrediction>* result) = 0;
};

AISDK_API Status CreateLanguageDetector(const LanguageDetectorOptions& options,
                                        std::unique_ptr<ILanguageDetector>* out);

// ---------------------------------------------------------------------------
// TextClassifier (bert_text_classifier.tflite)
// ---------------------------------------------------------------------------
struct TextClassifierOptions : ModuleOptions {
  int max_results = -1;
  float score_threshold = 0.0f;
  std::vector<std::string> category_allowlist;
  std::vector<std::string> category_denylist;
};

class ITextClassifier : public IModule {
 public:
  virtual Status Classify(const std::string& text,
                          ClassificationResult* result) = 0;
};

AISDK_API Status CreateTextClassifier(const TextClassifierOptions& options,
                                      std::unique_ptr<ITextClassifier>* out);

// ---------------------------------------------------------------------------
// TextEmbedder (mobilebert_embedding_with_metadata.tflite, gecko.task, ...)
// ---------------------------------------------------------------------------
struct TextEmbedderOptions : ModuleOptions {
  bool l2_normalize = false;
  bool quantize = false;
  // Optional explicit SentencePiece model path (for models without metadata).
  std::string sentence_piece_model_path;
};

class ITextEmbedder : public IModule {
 public:
  virtual Status Embed(const std::string& text, EmbeddingResult* result) = 0;
};

AISDK_API Status CreateTextEmbedder(const TextEmbedderOptions& options,
                                    std::unique_ptr<ITextEmbedder>* out);

// Cosine similarity between two float embeddings, range [-1, 1].
AISDK_API Status CosineSimilarity(const std::vector<float>& a,
                                  const std::vector<float>& b,
                                  double* out_similarity);

}  // namespace text
}  // namespace aisdk

#endif  // AI_SDK_TEXT_H_
