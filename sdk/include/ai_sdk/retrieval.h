// AI SDK - Retrieval modules (single DLL: aisdk_retrieval.dll).
//
// Modules: UniversalEmbedder (text/image/audio multimodal embeddings),
//          SemanticRetriever (document/image/audio memory + nearest-neighbour
//          retrieval backed by SQLite vector store).
#ifndef AI_SDK_RETRIEVAL_H_
#define AI_SDK_RETRIEVAL_H_

#include "ai_sdk/common.h"

namespace aisdk {
namespace retrieval {

// ---------------------------------------------------------------------------
// UniversalEmbedder (LiteRT-LM embedding model, e.g. embedding_gemma.task)
// ---------------------------------------------------------------------------
struct UniversalEmbedderOptions : ModuleOptions {
  bool l2_normalize = true;
  int max_input_length = 0;          // 0 = model default
  int vision_tokens_per_image = 0;   // 0 = model default
};

class IUniversalEmbedder : public IModule {
 public:
  virtual Status EmbedText(const std::string& text,
                           EmbeddingResult* result) = 0;
  // Raw encoded image bytes (JPEG/PNG contents).
  virtual Status EmbedImage(const std::string& image_bytes,
                            EmbeddingResult* result) = 0;
  virtual Status EmbedImage(const Image& image, EmbeddingResult* result) = 0;
  // Interleaved float PCM samples (mono/multi-channel, in [-1, 1]).
  virtual Status EmbedAudio(const AudioClip& clip,
                            EmbeddingResult* result) = 0;
  // Encoded audio bytes (WAV/FLAC/MP3).
  virtual Status EmbedAudioBytes(const std::string& audio_bytes,
                                 EmbeddingResult* result) = 0;
};

AISDK_API Status CreateUniversalEmbedder(
    const UniversalEmbedderOptions& options,
    std::unique_ptr<IUniversalEmbedder>* out);

// ---------------------------------------------------------------------------
// SemanticRetriever
//
// Owns a SQLite-backed memory store and an embedding model (via an internal
// UniversalEmbedder configured with `embedder_model_path`).
// ---------------------------------------------------------------------------
struct SemanticRetrieverOptions {
  // Path to an embedding model (.task / .litertlm) used to embed documents,
  // images, audio and queries.
  std::string embedder_model_path;
  // SQLite database file path. Empty means an in-memory database.
  std::string database_path;
  // Dimension of the embedding vectors (must match the embedding model).
  int embedding_dimension = 768;
  // Default text chunking settings.
  int chunk_size = 512;
  int chunk_overlap = 100;
  bool chunk_by_word = false;
  bool l2_normalize = true;
};

struct RetrievalRecord {
  std::string id;
  std::string text;
  float score = 0.0f;
  std::vector<std::pair<std::string, std::string>> metadata;
};

// A content part for multimodal insert/query.
struct ContentPart {
  enum Kind { kText = 0, kImage = 1, kAudio = 2 };
  Kind kind = kText;
  std::string text;        // kText
  std::string file_path;   // kImage / kAudio (used when bytes/samples empty)
  std::string image_bytes; // kImage raw encoded bytes (optional)
  std::vector<float> audio_data;  // kAudio mono PCM (optional)
};

class ISemanticRetriever : public IModule {
 public:
  virtual Status InsertDocument(
      const std::string& id, const std::string& text,
      const std::vector<std::pair<std::string, std::string>>& metadata) = 0;
  virtual Status InsertContent(
      const std::string& id, const std::vector<ContentPart>& parts,
      const std::vector<std::pair<std::string, std::string>>& metadata) = 0;
  virtual Status InsertImage(
      const std::string& id, const std::string& file_path,
      const std::vector<std::pair<std::string, std::string>>& metadata) = 0;
  virtual Status InsertAudio(
      const std::string& id, const std::string& file_path,
      const std::vector<std::pair<std::string, std::string>>& metadata) = 0;
  virtual Status Retrieve(
      const std::string& query, int limit, float min_similarity,
      std::vector<RetrievalRecord>* results) = 0;
  virtual Status RetrieveContent(
      const std::vector<ContentPart>& query_parts, int limit,
      float min_similarity, std::vector<RetrievalRecord>* results) = 0;
  virtual Status Delete(const std::string& id) = 0;
  virtual Status GetAllRecordIds(std::vector<std::string>* ids) = 0;
  virtual Status DeleteAll() = 0;
};

AISDK_API Status CreateSemanticRetriever(
    const SemanticRetrieverOptions& options,
    std::unique_ptr<ISemanticRetriever>* out);

}  // namespace retrieval
}  // namespace aisdk

#endif  // AI_SDK_RETRIEVAL_H_
