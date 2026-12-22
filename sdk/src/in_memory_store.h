// SDK-local in-memory MemoryStore implementation.
//
// The upstream SQLite-backed store ships as a prebuilt
// `libsqlite_memory_store.lib` whose C++ symbols are mangled with the `__u`
// std namespace (a different MSVC STL codegen than the rest of this build), so
// it cannot be linked into aisdk_retrieval.dll. This header provides a small
// drop-in MemoryStore that keeps MemoryRecords in memory and does brute-force
// cosine-similarity nearest-neighbour search — enough for the SemanticRetriever
// API surface exposed by the SDK.
#ifndef AI_SDK_SRC_IN_MEMORY_STORE_H_
#define AI_SDK_SRC_IN_MEMORY_STORE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mediapipe/tasks/cc/retrieval/semantic_retriever/memory_store.h"

namespace aisdk {
namespace internal {

class InMemoryStore : public mediapipe::tasks::retrieval::MemoryStore {
 public:
  using MemoryRecord = mediapipe::tasks::retrieval::MemoryRecord;

  absl::Status Insert(MemoryRecord record) override {
    const std::string id = record.record_id();
    if (id.empty()) {
      return absl::InvalidArgumentError("record_id must not be empty");
    }
    records_[id] = std::move(record);
    return absl::OkStatus();
  }

  absl::Status InsertBatch(
      absl::Span<const MemoryRecord> records) override {
    for (const auto& record : records) {
      absl::Status st = Insert(record);
      if (!st.ok()) return st;
    }
    return absl::OkStatus();
  }

  absl::StatusOr<std::vector<MemoryRecord>> GetNearestRecords(
      std::vector<float> query_embeddings, int top_k,
      float min_similarity_score) override {
    return GetNearestRecords(std::move(query_embeddings), top_k,
                             min_similarity_score,
                             absl::flat_hash_map<std::string, std::string>());
  }

  absl::StatusOr<std::vector<MemoryRecord>> GetNearestRecords(
      std::vector<float> query_embeddings, int top_k,
      float min_similarity_score,
      const absl::flat_hash_map<std::string, std::string>& metadata_filter)
      override {
    std::vector<std::pair<float, const MemoryRecord*>> scored;
    for (const auto& kv : records_) {
      const MemoryRecord& record = kv.second;
      if (!MatchesFilter(record, metadata_filter)) continue;
      std::vector<float> emb(record.embeddings().begin(),
                             record.embeddings().end());
      if (emb.size() != query_embeddings.size() || emb.empty()) continue;
      const float sim = Cosine(query_embeddings, emb);
      if (sim < min_similarity_score) continue;
      scored.emplace_back(sim, &record);
    }
    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<MemoryRecord> out;
    const int n = std::min<int>(top_k, static_cast<int>(scored.size()));
    out.reserve(n);
    for (int i = 0; i < n; ++i) {
      MemoryRecord copy = *scored[i].second;
      copy.set_similarity_score(scored[i].first);
      out.push_back(std::move(copy));
    }
    return out;
  }

  absl::Status Delete(absl::string_view text) override {
    std::vector<std::string> to_remove;
    for (const auto& kv : records_) {
      if (kv.second.text() == text) to_remove.push_back(kv.first);
    }
    for (const auto& id : to_remove) records_.erase(id);
    return absl::OkStatus();
  }

  absl::StatusOr<std::vector<MemoryRecord>> GetRecords(
      const std::vector<std::string>& ids) override {
    std::vector<MemoryRecord> out;
    out.reserve(ids.size());
    for (const auto& id : ids) {
      auto it = records_.find(id);
      if (it != records_.end()) out.push_back(it->second);
    }
    return out;
  }

  absl::Status DeleteById(absl::string_view id) override {
    records_.erase(std::string(id));
    return absl::OkStatus();
  }

  absl::Status DeleteByMetadata(
      const absl::flat_hash_map<std::string, std::string>& metadata_filter)
      override {
    if (metadata_filter.empty()) {
      return absl::InvalidArgumentError("metadata_filter cannot be empty.");
    }
    std::vector<std::string> to_remove;
    for (const auto& kv : records_) {
      if (MatchesFilter(kv.second, metadata_filter)) to_remove.push_back(kv.first);
    }
    for (const auto& id : to_remove) records_.erase(id);
    return absl::OkStatus();
  }

  absl::StatusOr<std::vector<std::pair<std::string, MemoryRecord>>>
  GetAllRecords() override {
    std::vector<std::pair<std::string, MemoryRecord>> out;
    out.reserve(records_.size());
    for (const auto& kv : records_) out.emplace_back(kv.first, kv.second);
    return out;
  }

  absl::StatusOr<std::vector<std::string>> GetAllRecordIds() override {
    // Match SemanticRetriever semantics: return root record ids only (chunks
    // carry parent_id and are reported through their parent).
    std::vector<std::string> ids;
    ids.reserve(records_.size());
    for (const auto& kv : records_) {
      if (kv.second.parent_id().empty()) ids.push_back(kv.first);
    }
    return ids;
  }

  absl::Status DeleteAll() override {
    records_.clear();
    return absl::OkStatus();
  }

 private:
  static bool MatchesFilter(
      const MemoryRecord& record,
      const absl::flat_hash_map<std::string, std::string>& filter) {
    if (filter.empty()) return true;
    if (!record.has_metadata()) return false;
    for (const auto& f : filter) {
      bool found = false;
      for (const auto& kv : record.metadata().key_value_pairs()) {
        if (kv.key() == f.first && kv.value() == f.second) {
          found = true;
          break;
        }
      }
      if (!found) return false;
    }
    return true;
  }

  static float Cosine(const std::vector<float>& a,
                      const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      dot += static_cast<double>(a[i]) * b[i];
      na += static_cast<double>(a[i]) * a[i];
      nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return static_cast<float>(dot / std::sqrt(na * nb));
  }

  absl::flat_hash_map<std::string, MemoryRecord> records_;
};

}  // namespace internal
}  // namespace aisdk

#endif  // AI_SDK_SRC_IN_MEMORY_STORE_H_
