// Smoke test for the AI SDK DLLs. Mirrors how an external consumer uses the SDK:
// include/ai_sdk/*.h + import libraries (.if.lib) + the DLLs on PATH.
//
// Usage:
//   aisdk_smoke.exe <assets_dir>
// The assets dir should contain the model files and sample images listed below.

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "ai_sdk/audio.h"
#include "ai_sdk/common.h"
#include "ai_sdk/text.h"
#include "ai_sdk/vision.h"

using namespace aisdk::vision;
using namespace aisdk::audio;
using namespace aisdk::text;

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& what, const aisdk::Status& st) {
  if (ok) {
    std::printf("[ OK ] %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("[FAIL] %s -> code=%d msg=%s\n", what.c_str(), st.code,
                st.message.c_str());
  }
}

std::string Join(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  if (dir.back() == '/' || dir.back() == '\\') return dir + name;
  return dir + "/" + name;
}

bool LoadImage(const std::string& path, aisdk::Image* out) {
  int w = 0, h = 0, c = 0;
  unsigned char* data = stbi_load(path.c_str(), &w, &h, &c, 3);
  if (!data) return false;
  out->width = w;
  out->height = h;
  out->channels = 3;
  out->data.assign(data, data + static_cast<size_t>(w) * h * 3);
  stbi_image_free(data);
  return true;
}

// Minimal WAV reader: 16-bit PCM -> float mono (supports stereo by averaging).
bool LoadWav(const std::string& path, aisdk::AudioClip* out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::vector<uint8_t> buf;
  std::fseek(f, 0, SEEK_END);
  long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (size <= 0) {
    std::fclose(f);
    return false;
  }
  buf.resize(static_cast<size_t>(size));
  if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
    std::fclose(f);
    return false;
  }
  std::fclose(f);
  if (buf.size() < 44 || std::string(reinterpret_cast<char*>(buf.data()), 4) != "RIFF") {
    return false;
  }
  const uint8_t* p = buf.data();
  uint32_t pos = 12;
  int channels = 0;
  int sample_rate = 0;
  int bits = 0;
  int data_offset = -1;
  uint32_t data_size = 0;
  while (pos + 8 <= buf.size()) {
    uint32_t chunk_size = *reinterpret_cast<const uint32_t*>(p + pos + 4);
    if (std::string(reinterpret_cast<const char*>(p + pos), 4) == "fmt ") {
      channels = *reinterpret_cast<const uint16_t*>(p + pos + 10);
      sample_rate = *reinterpret_cast<const uint32_t*>(p + pos + 12);
      bits = *reinterpret_cast<const uint16_t*>(p + pos + 22);
    } else if (std::string(reinterpret_cast<const char*>(p + pos), 4) == "data") {
      data_offset = static_cast<int>(pos + 8);
      data_size = chunk_size;
      break;
    }
    pos += 8 + chunk_size + (chunk_size & 1);
  }
  if (data_offset < 0 || channels <= 0 || bits != 16) return false;
  const int16_t* pcm = reinterpret_cast<const int16_t*>(p + data_offset);
  const size_t sample_count = data_size / sizeof(int16_t);
  out->sample_rate = sample_rate;
  out->channels = 1;
  out->samples.resize(sample_count / channels);
  for (size_t i = 0; i < out->samples.size(); ++i) {
    float v = 0.0f;
    for (int c = 0; c < channels; ++c) {
      v += static_cast<float>(pcm[i * channels + c]) / 32768.0f;
    }
    out->samples[i] = v / channels;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string assets = argc > 1 ? argv[1] : ".";

  // -------------------------------------------------------------------------
  // Vision
  // -------------------------------------------------------------------------
  aisdk::Image portrait;
  if (!LoadImage(Join(assets, "portrait.jpg"), &portrait)) {
    std::printf("[FAIL] cannot load portrait.jpg\n");
    return 2;
  }
  aisdk::Image hands_img;
  const bool has_hands = LoadImage(Join(assets, "pointing_up.jpg"), &hands_img);
  aisdk::Image pose_img;
  const bool has_pose = LoadImage(Join(assets, "pose.jpg"), &pose_img);
  aisdk::Image objs_img;
  const bool has_objs = LoadImage(Join(assets, "multi_objects.jpg"), &objs_img);

  {
    FaceDetectorOptions opts;
    opts.model_path = Join(assets, "face_detection_short_range.tflite");
    std::unique_ptr<aisdk::vision::IFaceDetector> det;
    auto st = aisdk::vision::CreateFaceDetector(opts, &det);
    Check(st.ok() && det, "Vision.FaceDetector.Create", st);
    if (st.ok()) {
      aisdk::DetectionResult res;
      st = det->Detect(portrait, &res);
      Check(st.ok() && !res.detections.empty(),
            "Vision.FaceDetector.Detect (detections=" +
                std::to_string(res.detections.size()) + ")",
            st);
      if (!res.detections.empty()) {
        const auto& d = res.detections[0];
        std::printf("       bbox=[%d,%d,%d,%d] keypoints=%zu\n", d.bounding_box.left,
                    d.bounding_box.top, d.bounding_box.right, d.bounding_box.bottom,
                    d.keypoints.size());
      }
      det->Close();
    }
  }

  {
    FaceLandmarkerOptions opts;
    opts.model_path = Join(assets, "face_landmarker_v2_with_blendshapes.task");
    opts.output_face_blendshapes = true;
    opts.output_facial_transformation_matrixes = true;
    std::unique_ptr<aisdk::vision::IFaceLandmarker> lm;
    auto st = aisdk::vision::CreateFaceLandmarker(opts, &lm);
    Check(st.ok() && lm, "Vision.FaceLandmarker.Create", st);
    if (st.ok()) {
      FaceLandmarkerResult res;
      st = lm->Detect(portrait, &res);
      const bool ok = st.ok() && !res.face_landmarks.empty() &&
                      res.face_landmarks[0].landmarks.size() >= 400;
      Check(ok,
            "Vision.FaceLandmarker.Detect (faces=" +
                std::to_string(res.face_landmarks.size()) + ", landmarks=" +
                std::to_string(res.face_landmarks.empty()
                                   ? 0
                                   : res.face_landmarks[0].landmarks.size()) +
                ", blendshapes=" +
                std::to_string(res.face_blendshapes.empty()
                                   ? 0
                                   : res.face_blendshapes[0].size()) +
                ", matrices=" +
                std::to_string(res.facial_transformation_matrixes.size()) + ")",
            st);
      lm->Close();
    }
  }

  {
    HandLandmarkerOptions opts;
    opts.model_path = Join(assets, "hand_landmarker.task");
    std::unique_ptr<aisdk::vision::IHandLandmarker> lm;
    auto st = aisdk::vision::CreateHandLandmarker(opts, &lm);
    Check(st.ok() && lm, "Vision.HandLandmarker.Create", st);
    if (st.ok() && has_hands) {
      HandLandmarkerResult res;
      st = lm->Detect(hands_img, &res);
      Check(st.ok() && !res.hand_landmarks.empty() &&
                res.hand_landmarks[0].landmarks.size() == 21,
            "Vision.HandLandmarker.Detect (hands=" +
                std::to_string(res.hand_landmarks.size()) + ")",
            st);
      lm->Close();
    }
  }

  {
    PoseLandmarkerOptions opts;
    opts.model_path = Join(assets, "pose_landmarker.task");
    opts.output_segmentation_masks = true;
    std::unique_ptr<aisdk::vision::IPoseLandmarker> lm;
    auto st = aisdk::vision::CreatePoseLandmarker(opts, &lm);
    Check(st.ok() && lm, "Vision.PoseLandmarker.Create", st);
    if (st.ok() && has_pose) {
      PoseLandmarkerResult res;
      st = lm->Detect(pose_img, &res);
      Check(st.ok() && !res.pose_landmarks.empty() &&
                res.pose_landmarks[0].landmarks.size() >= 30,
            "Vision.PoseLandmarker.Detect (poses=" +
                std::to_string(res.pose_landmarks.size()) +
                ", mask=" + std::to_string(res.mask_width) + "x" +
                std::to_string(res.mask_height) + ")",
            st);
      lm->Close();
    }
  }

  {
    HolisticLandmarkerOptions opts;
    opts.model_path = Join(assets, "holistic_landmarker.task");
    std::unique_ptr<aisdk::vision::IHolisticLandmarker> lm;
    auto st = aisdk::vision::CreateHolisticLandmarker(opts, &lm);
    Check(st.ok() && lm, "Vision.HolisticLandmarker.Create", st);
    if (st.ok() && has_pose) {
      HolisticLandmarkerResult res;
      st = lm->Detect(pose_img, &res);
      Check(st.ok() && res.pose_landmarks.landmarks.size() >= 30,
            "Vision.HolisticLandmarker.Detect (face=" +
                std::to_string(res.face_landmarks.landmarks.size()) +
                ", pose=" + std::to_string(res.pose_landmarks.landmarks.size()) +
                ", hands=" +
                std::to_string(res.left_hand_landmarks.landmarks.size() +
                               res.right_hand_landmarks.landmarks.size()) + ")",
            st);
      lm->Close();
    }
  }

  {
    GestureRecognizerOptions opts;
    opts.model_path = Join(assets, "gesture_recognizer.task");
    std::unique_ptr<aisdk::vision::IGestureRecognizer> gr;
    auto st = aisdk::vision::CreateGestureRecognizer(opts, &gr);
    Check(st.ok() && gr, "Vision.GestureRecognizer.Create", st);
    if (st.ok() && has_hands) {
      GestureRecognizerResult res;
      st = gr->Recognize(hands_img, &res);
      Check(st.ok() && !res.gestures.empty(),
            "Vision.GestureRecognizer.Recognize (gestures=" +
                std::to_string(res.gestures.size()) + ")",
            st);
      gr->Close();
    }
  }

  {
    ObjectDetectorOptions opts;
    opts.model_path = Join(assets,
                           "coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.tflite");
    opts.max_results = 5;
    std::unique_ptr<aisdk::vision::IObjectDetector> od;
    auto st = aisdk::vision::CreateObjectDetector(opts, &od);
    Check(st.ok() && od, "Vision.ObjectDetector.Create", st);
    if (st.ok() && has_objs) {
      aisdk::DetectionResult res;
      st = od->Detect(objs_img, &res);
      Check(st.ok() && !res.detections.empty(),
            "Vision.ObjectDetector.Detect (detections=" +
                std::to_string(res.detections.size()) + ")",
            st);
      od->Close();
    }
  }

  {
    ImageClassifierOptions opts;
    opts.model_path = Join(assets, "mobilenet_v2_1.0_224.tflite");
    opts.max_results = 3;
    std::unique_ptr<aisdk::vision::IImageClassifier> ic;
    auto st = aisdk::vision::CreateImageClassifier(opts, &ic);
    Check(st.ok() && ic, "Vision.ImageClassifier.Create", st);
    if (st.ok()) {
      aisdk::ClassificationResult res;
      st = ic->Classify(portrait, &res);
      Check(st.ok() && !res.classifications.empty() &&
                !res.classifications[0].empty(),
            "Vision.ImageClassifier.Classify (top=" +
                (res.classifications.empty() || res.classifications[0].empty()
                     ? std::string("-")
                     : res.classifications[0][0].category_name) +
                ")",
            st);
      ic->Close();
    }
  }

  {
    ImageEmbedderOptions opts;
    opts.model_path = Join(assets, "mobilenet_v3_small_100_224_embedder.tflite");
    opts.l2_normalize = true;
    std::unique_ptr<aisdk::vision::IImageEmbedder> ie;
    auto st = aisdk::vision::CreateImageEmbedder(opts, &ie);
    Check(st.ok() && ie, "Vision.ImageEmbedder.Create", st);
    if (st.ok()) {
      aisdk::EmbeddingResult r1;
      st = ie->Embed(portrait, &r1);
      aisdk::EmbeddingResult r2;
      auto st2 = ie->Embed(portrait, &r2);
      Check(st.ok() && st2.ok() && !r1.embeddings.empty() &&
                !r1.embeddings[0].float_embedding.empty(),
            "Vision.ImageEmbedder.Embed (dim=" +
                std::to_string(r1.embeddings.empty()
                                   ? 0
                                   : r1.embeddings[0].float_embedding.size()) +
                ")",
            st);
      ie->Close();
    }
  }

  {
    ImageSegmenterOptions opts;
    opts.model_path = Join(assets, "deeplabv3.tflite");
    opts.output_category_mask = true;
    opts.output_confidence_masks = true;
    std::unique_ptr<aisdk::vision::IImageSegmenter> is;
    auto st = aisdk::vision::CreateImageSegmenter(opts, &is);
    Check(st.ok() && is, "Vision.ImageSegmenter.Create", st);
    if (st.ok()) {
      aisdk::SegmentationResult res;
      st = is->Segment(portrait, &res);
      Check(st.ok() && !res.category_mask.empty() &&
                !res.confidence_masks.empty(),
            "Vision.ImageSegmenter.Segment (mask=" +
                std::to_string(res.width) + "x" + std::to_string(res.height) +
                ", classes=" + std::to_string(res.confidence_masks.size()) +
                ", labels=" + std::to_string(res.labels.size()) + ")",
            st);
      is->Close();
    }
  }

  // DrawLandmarks / DrawDetections utilities.
  {
    FaceDetectorOptions opts;
    opts.model_path = Join(assets, "face_detection_short_range.tflite");
    std::unique_ptr<aisdk::vision::IFaceDetector> det;
    auto st = aisdk::vision::CreateFaceDetector(opts, &det);
    if (st.ok()) {
      aisdk::DetectionResult res;
      st = det->Detect(portrait, &res);
      aisdk::Image drawn;
      auto st2 = st.ok() ? aisdk::vision::DrawDetections(portrait, res, &drawn)
                         : st;
      Check(st2.ok() && drawn.data.size() == portrait.data.size(),
            "Vision.DrawDetections (pixels=" + std::to_string(drawn.data.size()) +
                ")",
            st2);
      if (st2.ok() && !drawn.data.empty()) {
        std::printf("       drew %zu detections\n", res.detections.size());
      }
      det->Close();
    } else {
      Check(false, "Vision.DrawDetections.Create", st);
    }
  }

  // -------------------------------------------------------------------------
  // Audio
  // -------------------------------------------------------------------------
  aisdk::AudioClip speech;
  const bool has_speech =
      LoadWav(Join(assets, "speech_16000_hz_mono.wav"), &speech);
  if (!has_speech) std::printf("[WARN] speech_16000_hz_mono.wav not found\n");
  {
    AudioClassifierOptions opts;
    opts.model_path = Join(assets, "yamnet_audio_classifier_with_metadata.tflite");
    opts.max_results = 3;
    std::unique_ptr<aisdk::audio::IAudioClassifier> ac;
    auto st = aisdk::audio::CreateAudioClassifier(opts, &ac);
    Check(st.ok() && ac, "Audio.AudioClassifier.Create", st);
    if (st.ok() && has_speech) {
      std::vector<aisdk::ClassificationResult> res;
      st = ac->Classify(speech, &res);
      std::string top = "-";
      if (st.ok() && !res.empty() && !res[0].classifications.empty() &&
          !res[0].classifications[0].empty()) {
        top = res[0].classifications[0][0].category_name;
      }
      Check(st.ok() && !res.empty(), "Audio.AudioClassifier.Classify (top=" + top + ")",
            st);
      ac->Close();
    }
  }
  {
    AudioEmbedderOptions opts;
    opts.model_path = Join(assets, "yamnet_embedding_metadata.tflite");
    opts.l2_normalize = true;
    std::unique_ptr<aisdk::audio::IAudioEmbedder> ae;
    auto st = aisdk::audio::CreateAudioEmbedder(opts, &ae);
    if (!st.ok() && st.message.find("Unsupported file format") !=
                         std::string::npos) {
      // Upstream AudioEmbedder is backed by LiteRT-LM EmbeddingEngine, which
      // accepts only .litertlm or .task bundles with a TF_LITE_PREFILL_DECODE
      // member; plain yamnet_embedding_metadata.tflite is not supported.
      std::printf("[SKIP] Audio.AudioEmbedder.Create (model is a plain .tflite; "
                  "needs .litertlm/.task bundle)\n");
    } else {
      Check(st.ok() && ae, "Audio.AudioEmbedder.Create", st);
    }
    if (st.ok() && ae && has_speech) {
      std::vector<aisdk::EmbeddingResult> res;
      st = ae->Embed(speech, &res);
      Check(st.ok() && !res.empty() && !res[0].embeddings.empty() &&
                !res[0].embeddings[0].float_embedding.empty(),
            "Audio.AudioEmbedder.Embed (dim=" +
                std::to_string(res.empty() || res[0].embeddings.empty()
                                   ? 0
                                   : res[0].embeddings[0].float_embedding.size()) +
                ")",
            st);
      ae->Close();
    }
  }

  // -------------------------------------------------------------------------
  // Text
  // -------------------------------------------------------------------------
  {
    LanguageDetectorOptions opts;
    opts.model_path = Join(assets, "language_detector.tflite");
    std::unique_ptr<aisdk::text::ILanguageDetector> ld;
    auto st = aisdk::text::CreateLanguageDetector(opts, &ld);
    Check(st.ok() && ld, "Text.LanguageDetector.Create", st);
    if (st.ok()) {
      std::vector<aisdk::text::LanguagePrediction> res;
      st = ld->Detect("Hello world, this is an English sentence.", &res);
      Check(st.ok() && !res.empty(),
            "Text.LanguageDetector.Detect (top=" +
                (res.empty() ? std::string("-") : res[0].language_code) + ")",
            st);
      ld->Close();
    }
  }
  {
    TextClassifierOptions opts;
    opts.model_path = Join(assets, "bert_text_classifier.tflite");
    std::unique_ptr<aisdk::text::ITextClassifier> tc;
    auto st = aisdk::text::CreateTextClassifier(opts, &tc);
    Check(st.ok() && tc, "Text.TextClassifier.Create", st);
    if (st.ok()) {
      aisdk::ClassificationResult res;
      st = tc->Classify("This is a great movie, I really enjoyed it.", &res);
      Check(st.ok() && !res.classifications.empty(),
            "Text.TextClassifier.Classify (heads=" +
                std::to_string(res.classifications.size()) + ")",
            st);
      tc->Close();
    }
  }
  {
    TextEmbedderOptions opts;
    opts.model_path = Join(assets, "mobilebert_embedding_with_metadata.tflite");
    opts.l2_normalize = true;
    std::unique_ptr<aisdk::text::ITextEmbedder> te;
    auto st = aisdk::text::CreateTextEmbedder(opts, &te);
    Check(st.ok() && te, "Text.TextEmbedder.Create", st);
    if (st.ok()) {
      aisdk::EmbeddingResult r1;
      st = te->Embed("what a great and fantastic trip", &r1);
      aisdk::EmbeddingResult r2;
      auto st2 = te->Embed("it's a charming and often affecting journey", &r2);
      double sim = 0.0;
      auto st3 = aisdk::text::CosineSimilarity(r1.embeddings[0].float_embedding,
                                               r2.embeddings[0].float_embedding, &sim);
      Check(st.ok() && st2.ok() && st3.ok() && !r1.embeddings.empty(),
            "Text.TextEmbedder.Embed + CosineSimilarity (dim=" +
                std::to_string(r1.embeddings.empty()
                                   ? 0
                                   : r1.embeddings[0].float_embedding.size()) +
                ", sim=" + std::to_string(sim) + ")",
            st);
      te->Close();
    }
  }

  std::printf("\n%s (%d failure(s))\n", g_failures == 0 ? "ALL PASSED" : "FAILED",
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
