// AI SDK retrieval module implementations (universal embedder + semantic
// retriever).
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mediapipe/tasks/cc/core/embedding_provider.h"
#include "mediapipe/tasks/cc/retrieval/semantic_retriever/semantic_retriever.h"
#include "mediapipe/tasks/cc/retrieval/semantic_retriever/text_chunker.h"
#include "mediapipe/tasks/cc/retrieval/universal_embedder/universal_embedder.h"
#include "ai_sdk/common.h"
#include "ai_sdk/retrieval.h"
#include "in_memory_store.h"
#include "sdk_internal.h"

namespace aisdk {
namespace retrieval {
namespace {

using ::aisdk::internal::FromAbsl;
using ::aisdk::internal::MakeBaseOptions;

class UniversalEmbedderImpl : public IUniversalEmbedder {
 public:
  explicit UniversalEmbedderImpl(std::unique_ptr<
                                 mediapipe::tasks::retrieval::universal_embedder::
                                     UniversalEmbedder> impl)
      : impl_(std::move(impl)) {}

  Status EmbedText(const std::string& text,
                   EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "UniversalEmbedder is closed");
    auto res = impl_->EmbedText(absl::string_view(text));
    if (!res.ok()) return FromAbsl(res.status());
    aisdk::internal::ConvertEmbeddingResult(*res, result);
    return Status::Ok();
  }

  Status EmbedImage(const std::string& image_bytes,
                    EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "UniversalEmbedder is closed");
    auto res = impl_->EmbedImage(absl::string_view(image_bytes));
    if (!res.ok()) return FromAbsl(res.status());
    aisdk::internal::ConvertEmbeddingResult(*res, result);
    return Status::Ok();
  }

  Status EmbedImage(const Image& image, EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "UniversalEmbedder is closed");
    mediapipe::Image mp_image;
    Status st;
    if (!aisdk::internal::ToMpImage(image, &mp_image, &st)) return st;
    auto res = impl_->EmbedImage(mp_image);
    if (!res.ok()) return FromAbsl(res.status());
    aisdk::internal::ConvertEmbeddingResult(*res, result);
    return Status::Ok();
  }

  Status EmbedAudio(const AudioClip& clip,
                    EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "UniversalEmbedder is closed");
    if (clip.samples.empty()) return Status::Error(3, "audio clip is empty");
    auto res = impl_->EmbedAudio(clip.samples,
                                 static_cast<double>(clip.sample_rate),
                                 clip.channels > 0 ? clip.channels : 1);
    if (!res.ok()) return FromAbsl(res.status());
    aisdk::internal::ConvertEmbeddingResult(*res, result);
    return Status::Ok();
  }

  Status EmbedAudioBytes(const std::string& audio_bytes,
                         EmbeddingResult* result) override {
    if (!result) return Status::Error(3, "result is null");
    if (!impl_) return Status::Error(9, "UniversalEmbedder is closed");
    auto res = impl_->EmbedAudioBytes(absl::string_view(audio_bytes));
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
  std::unique_ptr<mediapipe::tasks::retrieval::universal_embedder::UniversalEmbedder> impl_;
};

absl::flat_hash_map<std::string, std::string> ToMetadataMap(
    const std::vector<std::pair<std::string, std::string>>& metadata) {
  absl::flat_hash_map<std::string, std::string> map;
  for (const auto& kv : metadata) map[kv.first] = kv.second;
  return map;
}

std::vector<mediapipe::tasks::core::TaskPart> ToTaskParts(
    const std::vector<ContentPart>& parts) {
  std::vector<mediapipe::tasks::core::TaskPart> out;
  out.reserve(parts.size());
  for (const auto& p : parts) {
    switch (p.kind) {
      case ContentPart::kText:
        out.emplace_back(mediapipe::tasks::core::TextPart{p.text});
        break;
      case ContentPart::kImage: {
        mediapipe::tasks::core::ImagePart part;
        part.file_path = p.file_path;
        part.image_bytes = p.image_bytes;
        out.emplace_back(std::move(part));
        break;
      }
      case ContentPart::kAudio: {
        mediapipe::tasks::core::AudioPart part;
        part.file_path = p.file_path;
        part.audio_data = p.audio_data;
        out.emplace_back(std::move(part));
        break;
      }
    }
  }
  return out;
}

class SemanticRetrieverImpl : public ISemanticRetriever {
 public:
  // `embedder` must outlive the retriever: the retriever's EmbeddingProvider
  // holds a raw pointer to the embedder instance.
  SemanticRetrieverImpl(
      std::unique_ptr<mediapipe::tasks::retrieval::SemanticRetriever> impl,
      std::unique_ptr<
          mediapipe::tasks::retrieval::universal_embedder::UniversalEmbedder> embedder)
      : impl_(std::move(impl)), embedder_(std::move(embedder)) {}

  Status InsertDocument(
      const std::string& id, const std::string& text,
      const std::vector<std::pair<std::string, std::string>>& metadata)
      override {
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    return FromAbsl(
        impl_->InsertDocument(id, text, ToMetadataMap(metadata)));
  }

  Status InsertContent(
      const std::string& id, const std::vector<ContentPart>& parts,
      const std::vector<std::pair<std::string, std::string>>& metadata)
      override {
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    return FromAbsl(
        impl_->InsertContent(id, ToTaskParts(parts), ToMetadataMap(metadata)));
  }

  Status InsertImage(
      const std::string& id, const std::string& file_path,
      const std::vector<std::pair<std::string, std::string>>& metadata)
      override {
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    return FromAbsl(impl_->InsertImage(id, file_path, ToMetadataMap(metadata)));
  }

  Status InsertAudio(
      const std::string& id, const std::string& file_path,
      const std::vector<std::pair<std::string, std::string>>& metadata)
      override {
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    return FromAbsl(impl_->InsertAudio(id, file_path, ToMetadataMap(metadata)));
  }

  Status Retrieve(const std::string& query, int limit, float min_similarity,
                  std::vector<RetrievalRecord>* results) override {
    if (!results) return Status::Error(3, "results is null");
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    auto res = impl_->Retrieve(query, limit, min_similarity);
    if (!res.ok()) return FromAbsl(res.status());
    ConvertRecords(*res, results);
    return Status::Ok();
  }

  Status RetrieveContent(const std::vector<ContentPart>& query_parts,
                         int limit, float min_similarity,
                         std::vector<RetrievalRecord>* results) override {
    if (!results) return Status::Error(3, "results is null");
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    auto res =
        impl_->Retrieve(ToTaskParts(query_parts), limit, min_similarity);
    if (!res.ok()) return FromAbsl(res.status());
    ConvertRecords(*res, results);
    return Status::Ok();
  }

  Status Delete(const std::string& id) override {
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    return FromAbsl(impl_->Delete(id));
  }

  Status GetAllRecordIds(std::vector<std::string>* ids) override {
    if (!ids) return Status::Error(3, "ids is null");
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    auto res = impl_->GetAllRecordIds();
    if (!res.ok()) return FromAbsl(res.status());
    *ids = std::move(*res);
    return Status::Ok();
  }

  Status DeleteAll() override {
    if (!impl_) return Status::Error(9, "SemanticRetriever is closed");
    return FromAbsl(impl_->DeleteAll());
  }

  Status Close() override {
    // Destroy the retriever before the embedder it points to.
    impl_.reset();
    if (embedder_) {
      Status st = FromAbsl(embedder_->Close());
      embedder_.reset();
      return st;
    }
    return Status::Ok();
  }

 private:
  static void ConvertRecords(
      const std::vector<mediapipe::tasks::retrieval::MemoryRecord>& in,
      std::vector<RetrievalRecord>* out) {
    out->clear();
    out->reserve(in.size());
    for (const auto& rec : in) {
      RetrievalRecord r;
      r.id = rec.record_id();
      r.text = rec.text();
      r.score = rec.similarity_score();
      if (rec.has_metadata()) {
        for (const auto& kv : rec.metadata().key_value_pairs()) {
          r.metadata.emplace_back(kv.key(), kv.value());
        }
      }
      out->push_back(std::move(r));
    }
  }

  std::unique_ptr<mediapipe::tasks::retrieval::SemanticRetriever> impl_;
  std::unique_ptr<mediapipe::tasks::retrieval::universal_embedder::UniversalEmbedder> embedder_;
};

}  // namespace

Status CreateUniversalEmbedder(const UniversalEmbedderOptions& options,
                               std::unique_ptr<IUniversalEmbedder>* out) {
  if (!out) return Status::Error(3, "out is null");
  auto opts = std::make_unique<mediapipe::tasks::retrieval::universal_embedder::
                                   UniversalEmbedderOptions>();
  opts->base_options = MakeBaseOptions(options);
  opts->l2_normalize = options.l2_normalize;
  if (options.max_input_length > 0) {
    opts->max_input_length = options.max_input_length;
  }
  if (options.vision_tokens_per_image > 0) {
    opts->vision_tokens_per_image = options.vision_tokens_per_image;
  }
  auto res =
      mediapipe::tasks::retrieval::universal_embedder::UniversalEmbedder::Create(std::move(opts));
  if (!res.ok()) return FromAbsl(res.status());
  *out = std::make_unique<UniversalEmbedderImpl>(std::move(*res));
  return Status::Ok();
}

Status CreateSemanticRetriever(const SemanticRetrieverOptions& options,
                               std::unique_ptr<ISemanticRetriever>* out) {
  if (!out) return Status::Error(3, "out is null");
  if (options.embedder_model_path.empty()) {
    return Status::Error(3, "embedder_model_path must be specified");
  }
  auto embedder_opts = std::make_unique<mediapipe::tasks::retrieval::universal_embedder::
                                            UniversalEmbedderOptions>();
  embedder_opts->base_options.model_asset_path = options.embedder_model_path;
  embedder_opts->base_options.delegate =
      mediapipe::tasks::core::BaseOptions::CPU;
  embedder_opts->l2_normalize = options.l2_normalize;
  auto embedder_or = mediapipe::tasks::retrieval::universal_embedder::UniversalEmbedder::Create(
      std::move(embedder_opts));
  if (!embedder_or.ok()) return FromAbsl(embedder_or.status());
  std::unique_ptr<mediapipe::tasks::retrieval::universal_embedder::UniversalEmbedder> embedder =
      std::move(*embedder_or);

  // SDK-local in-memory store: the upstream SQLite prebuilt library cannot be
  // linked on this toolchain (see in_memory_store.h).
  std::unique_ptr<mediapipe::tasks::retrieval::MemoryStore> store =
      std::make_unique<aisdk::internal::InMemoryStore>();

  mediapipe::tasks::retrieval::SemanticRetrieverComponents components;
  components.base_options.model_asset_path = options.embedder_model_path;
  components.base_options.delegate =
      mediapipe::tasks::core::BaseOptions::CPU;
  components.memory_store = std::move(store);
  components.embedding_provider = embedder->GetProvider();
  components.text_chunker =
      std::make_unique<mediapipe::tasks::retrieval::DefaultTextChunker>(
          options.chunk_size, options.chunk_overlap,
          options.chunk_by_word
              ? mediapipe::tasks::retrieval::ChunkingMode::kWord
              : mediapipe::tasks::retrieval::ChunkingMode::kCharacter);
  auto retriever_or =
      mediapipe::tasks::retrieval::SemanticRetriever::Create(
          std::move(components));
  if (!retriever_or.ok()) return FromAbsl(retriever_or.status());
  *out = std::make_unique<SemanticRetrieverImpl>(std::move(*retriever_or),
                                                 std::move(embedder));
  return Status::Ok();
}

}  // namespace retrieval
}  // namespace aisdk
