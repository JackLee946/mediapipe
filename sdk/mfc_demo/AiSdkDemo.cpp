// AI SDK MFC visual demo.
//
// A single-window MFC app that drives the aisdk_vision.dll / aisdk_audio.dll /
// aisdk_text.dll modules through the public C++ SDK interface:
//   * open an image, choose a vision module, run it, and see the annotated
//     result (bounding boxes / landmarks / segmentation overlay) plus a text
//     report;
//   * run text modules on typed text;
//   * open a WAV file and run the audio classifier.
//
// Build: see build_mfc_demo.bat (uses VS2019 ATL/MFC headers + VS2022 cl).

#define _CRT_SECURE_NO_WARNINGS

#include <afxwin.h>
#include <afxdlgs.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "ai_sdk/audio.h"
#include "ai_sdk/common.h"
#include "ai_sdk/text.h"
#include "ai_sdk/vision.h"

namespace {

const UINT kOpenImageId = 1001;
const UINT kRunVisionId = 1002;
const UINT kSaveResultId = 1003;
const UINT kOpenWavId = 1004;
const UINT kRunAudioId = 1005;
const UINT kTextInputId = 1006;
const UINT kTextComboId = 1007;
const UINT kRunTextId = 1008;
const UINT kResultEditId = 1009;
const UINT kStatusStaticId = 1010;
const UINT kVisionComboId = 1011;
const UINT kGpuCheckId = 1012;
const UINT kOpenCameraId = 1013;

// Posted from MediaPipe's callback thread to the UI thread with a heap
// allocated LiveOutput* as wParam.
const UINT kLiveResultMsg = WM_APP + 10;

const wchar_t kModelDirDefault[] = L"models";

// Parses `--models=<dir>` from the command line, if present.
CString ParseModelsArg(LPCWSTR cmd_line) {
  CString s(cmd_line ? cmd_line : L"");
  int pos = s.Find(L"--models=");
  if (pos < 0) return CString();
  CString rest = s.Mid(pos + 9);
  if (!rest.IsEmpty() && rest[0] == L'"') {
    int end = rest.Find(L'"', 1);
    if (end > 0) return rest.Mid(1, end - 1);
  }
  int space = rest.Find(L' ');
  if (space > 0) rest = rest.Left(space);
  return rest;
}

CString ExeDir() {
  wchar_t buf[MAX_PATH] = {0};
  ::GetModuleFileNameW(nullptr, buf, MAX_PATH);
  CString s(buf);
  int slash = s.ReverseFind(L'\\');
  return slash > 0 ? s.Left(slash) : CString();
}

bool FileExists(const CString& path) {
  DWORD attr = ::GetFileAttributesW(path);
  return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

std::string ToAnsi(const CString& s) {
  CStringA a(s);
  return std::string(a.GetString());
}

CString JoinPath(const CString& dir, const CString& name) {
  if (dir.IsEmpty()) return name;
  if (dir.Right(1) == L"\\" || dir.Right(1) == L"/") return dir + name;
  return dir + L"\\" + name;
}

// Decodes PNG/JPG/BMP into tightly packed RGB (3 channels).
bool LoadRgbImage(const CString& path, std::vector<uint8_t>* rgb, int* w,
                  int* h) {
  int width = 0, height = 0, channels = 0;
  CT2A ascii(path);
  unsigned char* data = stbi_load(ascii, &width, &height, &channels, 3);
  if (!data) return false;
  *w = width;
  *h = height;
  rgb->assign(data, data + static_cast<size_t>(width) * height * 3);
  stbi_image_free(data);
  return true;
}

bool SaveRgbImage(const CString& path, const std::vector<uint8_t>& rgb, int w,
                  int h) {
  if (rgb.empty() || w <= 0 || h <= 0) return false;
  CT2A ascii(path);
  const std::string p(ascii);
  const bool jpg =
      p.size() > 4 && (p.substr(p.size() - 4) == ".jpg" ||
                       p.substr(p.size() - 4) == ".JPG");
  if (jpg) {
    return stbi_write_jpg(ascii, w, h, 3, rgb.data(), 92) != 0;
  }
  return stbi_write_png(ascii, w, h, 3, rgb.data(), w * 3) != 0;
}

// Minimal 16-bit PCM WAV reader -> mono float clip.
bool LoadWavClip(const CString& path, aisdk::AudioClip* out) {
  FILE* f = _wfopen(path, L"rb");
  if (!f) return false;
  std::vector<uint8_t> buf;
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (size <= 44) {
    fclose(f);
    return false;
  }
  buf.resize(static_cast<size_t>(size));
  if (fread(buf.data(), 1, buf.size(), f) != buf.size()) {
    fclose(f);
    return false;
  }
  fclose(f);
  if (memcmp(buf.data(), "RIFF", 4) != 0) return false;
  const uint8_t* p = buf.data();
  uint32_t pos = 12;
  int channels = 0, sample_rate = 0, bits = 0;
  int data_offset = -1;
  uint32_t data_size = 0;
  while (pos + 8 <= buf.size()) {
    uint32_t chunk_size = *reinterpret_cast<const uint32_t*>(p + pos + 4);
    if (memcmp(p + pos, "fmt ", 4) == 0) {
      channels = *reinterpret_cast<const uint16_t*>(p + pos + 10);
      sample_rate = *reinterpret_cast<const uint32_t*>(p + pos + 12);
      bits = *reinterpret_cast<const uint16_t*>(p + pos + 22);
    } else if (memcmp(p + pos, "data", 4) == 0) {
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

CString Fmt(const wchar_t* fmt, ...) {
  wchar_t buf[1024];
  va_list args;
  va_start(args, fmt);
  _vsnwprintf_s(buf, _countof(buf), _TRUNCATE, fmt, args);
  va_end(args);
  return CString(buf);
}

}  // namespace

// Result of one LIVE_STREAM frame, posted from the inference callback thread
// to the UI thread.
struct LiveOutput {
  uint64_t gen = 0;
  int module = -1;
  int64_t timestamp_ms = -1;
  aisdk::Status status;
  CString report;
  std::vector<uint8_t> drawn;
  int width = 0;
  int height = 0;
};

// ===========================================================================
// Main frame
// ===========================================================================
class CMainFrame : public CFrameWnd {
 public:
  CMainFrame();
  void RunSelfTest(const CString& out_report_path);
  void RunCameraSelfTest(const CString& out_report_path);

 protected:
  afx_msg int OnCreate(LPCREATESTRUCT lpCreateStruct);
  afx_msg void OnSize(UINT nType, int cx, int cy);
  afx_msg void OnPaint();
  afx_msg BOOL OnEraseBkgnd(CDC* pDC);
  afx_msg void OnDestroy();
  afx_msg void OnOpenImage();
  afx_msg void OnOpenCamera();
  afx_msg void OnVisionModuleChanged();
  afx_msg LRESULT OnLiveResult(WPARAM wParam, LPARAM lParam);
  afx_msg void OnRunVision();
  afx_msg void OnSaveResult();
  afx_msg void OnOpenWav();
  afx_msg void OnRunAudio();
  afx_msg void OnRunText();

  DECLARE_MESSAGE_MAP()

 private:
  void LayoutControls(int cx, int cy);
  void SetStatus(const CString& text);
  void AppendResult(const CString& text);
  void ClearResult();
  void LoadImageFile(const CString& path);
  struct LiveModule {
    int module = -1;
    // Feeds one frame into the live-stream task (DetectAsync etc.).
    std::function<aisdk::Status(const aisdk::Image&, int64_t)> push;
    // Closes the task; called on the UI thread after the capture thread stops.
    std::function<void()> close;
  };
  bool StartCamera();
  void StopCamera();
  void CameraThreadMain();
  std::unique_ptr<LiveModule> CreateLiveModule(int module, uint64_t gen);
  template <typename T>
  void HandleLiveResult(uint64_t gen, int module,
                        const aisdk::StreamResult<T>& r);
  aisdk::Status RunVisionModule(int module, CString* report,
                                std::vector<uint8_t>* drawn);
  void ApplyDelegate(aisdk::ModuleOptions* opts) const;
  void OnToggleGpu();
  void SetPreview(std::vector<uint8_t>&& rgb, int w, int h);
  void RenderPreview(HDC dc, const CRect& rc);
  CString ModelPath(const wchar_t* name);

  // Vision module cache (lazily created).
  std::unique_ptr<aisdk::vision::IFaceDetector> face_det_;
  std::unique_ptr<aisdk::vision::IFaceLandmarker> face_lm_;
  std::unique_ptr<aisdk::vision::IHandLandmarker> hand_lm_;
  std::unique_ptr<aisdk::vision::IPoseLandmarker> pose_lm_;
  std::unique_ptr<aisdk::vision::IHolisticLandmarker> holistic_lm_;
  std::unique_ptr<aisdk::vision::IGestureRecognizer> gesture_;
  std::unique_ptr<aisdk::vision::IObjectDetector> object_det_;
  std::unique_ptr<aisdk::vision::IImageClassifier> img_cls_;
  std::unique_ptr<aisdk::vision::IImageEmbedder> img_emb_;
  std::unique_ptr<aisdk::vision::IImageSegmenter> img_seg_;
  // Text / audio module cache.
  std::unique_ptr<aisdk::text::ILanguageDetector> lang_det_;
  std::unique_ptr<aisdk::text::ITextClassifier> text_cls_;
  std::unique_ptr<aisdk::text::ITextEmbedder> text_emb_;
  std::unique_ptr<aisdk::audio::IAudioClassifier> audio_cls_;

  // Controls.
  CButton btn_open_image_;
  CButton btn_open_camera_;
  CComboBox combo_vision_;
  CButton check_gpu_;
  CButton btn_run_vision_;
  CButton btn_save_result_;
  CButton btn_open_wav_;
  CButton btn_run_audio_;
  CEdit edit_input_text_;
  CComboBox combo_text_;
  CButton btn_run_text_;
  CEdit edit_result_;
  CStatic static_status_;

  CRect preview_rect_;

  // Cached top-down 24-bit DIB of the preview image (rebuilt only when a new
  // frame arrives) and an offscreen memory DC for double-buffered painting.
  std::vector<uint8_t> prev_dib_;
  int prev_dib_w_ = 0;
  int prev_dib_h_ = 0;
  CDC mem_dc_;
  CBitmap mem_bmp_;
  bool mem_dc_ready_ = false;
  int mem_bmp_w_ = 0;
  int mem_bmp_h_ = 0;

  // Source image (RGB) and displayed preview image (RGB).
  std::vector<uint8_t> img_rgb_;
  int img_w_ = 0;
  int img_h_ = 0;
  std::vector<uint8_t> prev_rgb_;
  int prev_w_ = 0;
  int prev_h_ = 0;
  CString image_name_;
  CString wav_name_;
  aisdk::AudioClip wav_clip_;

  // Live camera (OpenCV VideoCapture, DirectShow) feeding a LIVE_STREAM task
  // through a dedicated capture thread.
  std::unique_ptr<cv::VideoCapture> cam_;
  bool camera_running_ = false;
  std::unique_ptr<LiveModule> live_;
  std::atomic<uint64_t> live_gen_{0};
  std::thread cam_thread_;
  std::atomic<bool> cam_thread_stop_{false};
  std::mutex live_mutex_;
  std::map<int64_t, std::shared_ptr<std::vector<uint8_t>>> pending_frames_;
  int live_w_ = 0;
  int live_h_ = 0;
  int64_t live_ts_ = 0;
  int64_t live_last_displayed_ts_ = -1;
  std::atomic<int> live_received_{0};
  std::atomic<int> live_ok_{0};
  CString last_live_error_;
  CString last_camera_report_;
  CString last_camera_status_;

  CString models_dir_;
  CString exe_dir_;
};

BEGIN_MESSAGE_MAP(CMainFrame, CFrameWnd)
  ON_WM_CREATE()
  ON_WM_SIZE()
  ON_WM_PAINT()
  ON_WM_ERASEBKGND()
  ON_WM_DESTROY()
  ON_BN_CLICKED(kOpenImageId, &CMainFrame::OnOpenImage)
  ON_BN_CLICKED(kOpenCameraId, &CMainFrame::OnOpenCamera)
  ON_CBN_SELCHANGE(kVisionComboId, &CMainFrame::OnVisionModuleChanged)
  ON_MESSAGE(kLiveResultMsg, &CMainFrame::OnLiveResult)
  ON_BN_CLICKED(kRunVisionId, &CMainFrame::OnRunVision)
  ON_BN_CLICKED(kSaveResultId, &CMainFrame::OnSaveResult)
  ON_BN_CLICKED(kOpenWavId, &CMainFrame::OnOpenWav)
  ON_BN_CLICKED(kRunAudioId, &CMainFrame::OnRunAudio)
  ON_BN_CLICKED(kRunTextId, &CMainFrame::OnRunText)
  ON_BN_CLICKED(kGpuCheckId, &CMainFrame::OnToggleGpu)
END_MESSAGE_MAP()

template <typename T>
void CMainFrame::HandleLiveResult(uint64_t gen, int module,
                                  const aisdk::StreamResult<T>& r) {
  if (gen != live_gen_.load()) return;
  CString report;
  std::vector<uint8_t> drawn;
  int w = 0;
  int h = 0;
  std::shared_ptr<std::vector<uint8_t>> frame_buf;
  {
    std::lock_guard<std::mutex> lock(live_mutex_);
    auto it = pending_frames_.find(r.timestamp_ms);
    if (it != pending_frames_.end()) {
      frame_buf = it->second;
      pending_frames_.erase(it);
    }
    w = live_w_;
    h = live_h_;
  }
  const aisdk::Status st = r.status;
  if (st.ok() && frame_buf && !frame_buf->empty() && w > 0 && h > 0) {
    aisdk::Image img;
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.data = *frame_buf;
    const T& res = r.result;
    if constexpr (std::is_same_v<T, aisdk::DetectionResult>) {
      if (module == 0) {
        report = Fmt(L"FaceDetector: %zu face(s)", res.detections.size());
      } else {
        report =
            Fmt(L"ObjectDetector: %zu detection(s)", res.detections.size());
      }
      for (size_t i = 0; i < res.detections.size(); ++i) {
        const auto& d = res.detections[i];
        CString label = L"?";
        float score = 0.0f;
        if (!d.categories.empty()) {
          label = CString(d.categories[0].category_name.c_str());
          score = d.categories[0].score;
        }
        report += Fmt(L"\r\n  #%zu %s (%.2f) bbox=(%d,%d)-(%d,%d)", i + 1,
                      label.GetString(), score, d.bounding_box.left,
                      d.bounding_box.top, d.bounding_box.right,
                      d.bounding_box.bottom);
      }
      aisdk::Image out;
      if (aisdk::vision::DrawDetections(img, res, &out).ok()) {
        drawn = std::move(out.data);
      }
    } else if constexpr (std::is_same_v<
                             T, aisdk::vision::FaceLandmarkerResult>) {
      report = Fmt(L"FaceLandmarker: %zu face(s)", res.face_landmarks.size());
      for (size_t i = 0; i < res.face_landmarks.size(); ++i) {
        report += Fmt(L"\r\n  #%zu landmarks=%zu", i + 1,
                      res.face_landmarks[i].landmarks.size());
      }
      aisdk::Image out;
      if (aisdk::vision::DrawLandmarks(img, "face", res.face_landmarks, &out)
              .ok()) {
        drawn = std::move(out.data);
      }
    } else if constexpr (std::is_same_v<
                             T, aisdk::vision::HandLandmarkerResult>) {
      report = Fmt(L"HandLandmarker: %zu hand(s)", res.hand_landmarks.size());
      for (size_t i = 0; i < res.hand_landmarks.size(); ++i) {
        report += Fmt(L"\r\n  #%zu landmarks=%zu", i + 1,
                      res.hand_landmarks[i].landmarks.size());
        if (i < res.handedness.size() && !res.handedness[i].empty()) {
          report += Fmt(L", %s (%.2f)",
                        CString(res.handedness[i][0].category_name.c_str())
                            .GetString(),
                        res.handedness[i][0].score);
        }
      }
      aisdk::Image out;
      if (aisdk::vision::DrawLandmarks(img, "hand", res.hand_landmarks, &out)
              .ok()) {
        drawn = std::move(out.data);
      }
    } else if constexpr (std::is_same_v<
                             T, aisdk::vision::PoseLandmarkerResult>) {
      report = Fmt(L"PoseLandmarker: %zu pose(s)", res.pose_landmarks.size());
      for (size_t i = 0; i < res.pose_landmarks.size(); ++i) {
        report += Fmt(L"\r\n  #%zu landmarks=%zu", i + 1,
                      res.pose_landmarks[i].landmarks.size());
      }
      aisdk::Image out;
      if (aisdk::vision::DrawLandmarks(img, "pose", res.pose_landmarks, &out)
              .ok()) {
        drawn = std::move(out.data);
      }
    } else if constexpr (std::is_same_v<
                             T, aisdk::vision::HolisticLandmarkerResult>) {
      report = Fmt(
          L"HolisticLandmarker: face=%zu, pose=%zu, left_hand=%zu, "
          L"right_hand=%zu",
          res.face_landmarks.landmarks.size(),
          res.pose_landmarks.landmarks.size(),
          res.left_hand_landmarks.landmarks.size(),
          res.right_hand_landmarks.landmarks.size());
      std::vector<aisdk::LandmarkList> lists;
      if (!res.face_landmarks.landmarks.empty()) {
        lists.push_back(res.face_landmarks);
      }
      if (!res.pose_landmarks.landmarks.empty()) {
        lists.push_back(res.pose_landmarks);
      }
      if (!res.left_hand_landmarks.landmarks.empty()) {
        lists.push_back(res.left_hand_landmarks);
      }
      if (!res.right_hand_landmarks.landmarks.empty()) {
        lists.push_back(res.right_hand_landmarks);
      }
      if (!lists.empty()) {
        aisdk::Image out;
        if (aisdk::vision::DrawLandmarks(img, "pose", lists, &out).ok()) {
          drawn = std::move(out.data);
        }
      }
    } else if constexpr (std::is_same_v<
                             T, aisdk::vision::GestureRecognizerResult>) {
      report = Fmt(L"GestureRecognizer: %zu hand(s)", res.gestures.size());
      for (size_t i = 0; i < res.gestures.size(); ++i) {
        CString g = L"-";
        if (!res.gestures[i].empty()) {
          g = CString(res.gestures[i][0].category_name.c_str());
        }
        CString h = L"-";
        if (i < res.handedness.size() && !res.handedness[i].empty()) {
          h = CString(res.handedness[i][0].category_name.c_str());
        }
        report += Fmt(L"\r\n  #%zu gesture=%s (%s)", i + 1, g.GetString(),
                      h.GetString());
      }
      aisdk::Image out;
      if (aisdk::vision::DrawLandmarks(img, "hand", res.hand_landmarks, &out)
              .ok()) {
        drawn = std::move(out.data);
      }
    } else if constexpr (std::is_same_v<T, aisdk::ClassificationResult>) {
      report = L"ImageClassifier:";
      for (size_t h = 0; h < res.classifications.size(); ++h) {
        for (size_t i = 0; i < res.classifications[h].size(); ++i) {
          const auto& c = res.classifications[h][i];
          report += Fmt(L"\r\n  %s: %.3f",
                        CString(c.display_name.empty()
                                    ? c.category_name.c_str()
                                    : c.display_name.c_str())
                            .GetString(),
                        c.score);
        }
      }
    } else if constexpr (std::is_same_v<T, aisdk::EmbeddingResult>) {
      report = Fmt(L"ImageEmbedder: %zu embedding head(s)",
                   res.embeddings.size());
      if (!res.embeddings.empty()) {
        const auto& v = res.embeddings[0].float_embedding;
        report += Fmt(L"\r\n  dim=%zu", v.size());
        CString first;
        const size_t n = v.size() < 8 ? v.size() : 8;
        for (size_t i = 0; i < n; ++i) first += Fmt(L" %.4f", v[i]);
        report += L"\r\n  first values:" + first;
      }
    } else if constexpr (std::is_same_v<T, aisdk::SegmentationResult>) {
      report = Fmt(L"ImageSegmenter: mask=%dx%d, classes=%zu, labels=%zu",
                   res.width, res.height, res.confidence_masks.size(),
                   res.labels.size());
      if (!res.category_mask.empty() &&
          res.width == img.width && res.height == img.height) {
        drawn = *frame_buf;
        for (int y = 0; y < img.height; ++y) {
          for (int x = 0; x < img.width; ++x) {
            const size_t p = static_cast<size_t>(y) * img.width + x;
            const uint8_t cls = res.category_mask[p];
            const uint8_t r = static_cast<uint8_t>((cls * 53 + 40) % 256);
            const uint8_t g = static_cast<uint8_t>((cls * 97 + 120) % 256);
            const uint8_t b = static_cast<uint8_t>((cls * 151 + 200) % 256);
            uint8_t* px = &drawn[p * 3];
            px[0] = static_cast<uint8_t>((px[0] + r) / 2);
            px[1] = static_cast<uint8_t>((px[1] + g) / 2);
            px[2] = static_cast<uint8_t>((px[2] + b) / 2);
          }
        }
      }
    }
    if (drawn.empty()) drawn = *frame_buf;
  }
  auto* out = new LiveOutput();
  out->gen = gen;
  out->module = module;
  out->timestamp_ms = r.timestamp_ms;
  out->status = st;
  out->report = std::move(report);
  out->drawn = std::move(drawn);
  out->width = w;
  out->height = h;
  if (!PostMessage(kLiveResultMsg, reinterpret_cast<WPARAM>(out), 0)) {
    delete out;
  }
}

CMainFrame::CMainFrame() {
  exe_dir_ = ExeDir();
}

int CMainFrame::OnCreate(LPCREATESTRUCT lpCreateStruct) {
  if (CFrameWnd::OnCreate(lpCreateStruct) == -1) return -1;

  const DWORD btn_style = WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON;
  btn_open_image_.Create(L"Open Image...", btn_style, CRect(0, 0, 0, 0), this,
                         kOpenImageId);
  btn_open_camera_.Create(L"Open Camera", btn_style, CRect(0, 0, 0, 0), this,
                          kOpenCameraId);
  combo_vision_.Create(WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
                       CRect(0, 0, 0, 0), this, kVisionComboId);
  check_gpu_.Create(L"GPU", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
                    CRect(0, 0, 0, 0), this, kGpuCheckId);
  btn_run_vision_.Create(L"Run Vision", btn_style, CRect(0, 0, 0, 0), this,
                         kRunVisionId);
  btn_save_result_.Create(L"Save Result...", btn_style, CRect(0, 0, 0, 0), this,
                          kSaveResultId);
  btn_open_wav_.Create(L"Open WAV...", btn_style, CRect(0, 0, 0, 0), this,
                       kOpenWavId);
  btn_run_audio_.Create(L"Run Audio", btn_style, CRect(0, 0, 0, 0), this,
                        kRunAudioId);
  btn_run_text_.Create(L"Run Text", btn_style, CRect(0, 0, 0, 0), this,
                       kRunTextId);

  edit_input_text_.Create(
      WS_CHILD | WS_VISIBLE | WS_BORDER | ES_MULTILINE | ES_AUTOVSCROLL |
          ES_WANTRETURN | WS_VSCROLL,
      CRect(0, 0, 0, 0), this, kTextInputId);
  edit_input_text_.SetWindowTextW(
      L"This is a great movie, I really enjoyed it.");
  combo_text_.Create(WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
                     CRect(0, 0, 0, 0), this, kTextComboId);
  edit_result_.Create(WS_CHILD | WS_VISIBLE | WS_BORDER | ES_MULTILINE |
                          ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL,
                      CRect(0, 0, 0, 0), this, kResultEditId);
  static_status_.Create(L"", WS_CHILD | WS_VISIBLE | SS_LEFT, CRect(0, 0, 0, 0),
                        this, kStatusStaticId);

  // Use the default GUI font for all controls.
  CFont* font = CFont::FromHandle(
      reinterpret_cast<HFONT>(::GetStockObject(DEFAULT_GUI_FONT)));
  btn_open_image_.SetFont(font);
  btn_open_camera_.SetFont(font);
  combo_vision_.SetFont(font);
  check_gpu_.SetFont(font);
  btn_run_vision_.SetFont(font);
  btn_save_result_.SetFont(font);
  btn_open_wav_.SetFont(font);
  btn_run_audio_.SetFont(font);
  btn_run_text_.SetFont(font);
  edit_input_text_.SetFont(font);
  combo_text_.SetFont(font);
  edit_result_.SetFont(font);
  static_status_.SetFont(font);

  combo_vision_.AddString(L"Face Detector");
  combo_vision_.AddString(L"Face Landmarker");
  combo_vision_.AddString(L"Hand Landmarker");
  combo_vision_.AddString(L"Pose Landmarker");
  combo_vision_.AddString(L"Holistic Landmarker");
  combo_vision_.AddString(L"Gesture Recognizer");
  combo_vision_.AddString(L"Object Detector");
  combo_vision_.AddString(L"Image Classifier");
  combo_vision_.AddString(L"Image Embedder");
  combo_vision_.AddString(L"Image Segmenter");
  combo_vision_.SetCurSel(0);

  combo_text_.AddString(L"Language Detector");
  combo_text_.AddString(L"Text Classifier");
  combo_text_.AddString(L"Text Embedder");
  combo_text_.SetCurSel(0);

  // Resolve the models directory.
  CString arg_models = ParseModelsArg(GetCommandLineW());
  if (!arg_models.IsEmpty() && FileExists(JoinPath(arg_models,
                                                   L"face_detection_short_range.tflite"))) {
    models_dir_ = arg_models;
  } else {
    const CString candidates[] = {
        JoinPath(exe_dir_, kModelDirDefault),
        JoinPath(exe_dir_, L"..\\models"),
        JoinPath(exe_dir_, L"..\\..\\models"),
        JoinPath(exe_dir_, L"..\\..\\sdk-dist\\models"),
        JoinPath(exe_dir_, L"..\\sdk-dist\\models"),
        CString(L"..\\models"),
        CString(L"models"),
    };
    for (const CString& c : candidates) {
      if (FileExists(JoinPath(c, L"face_detection_short_range.tflite"))) {
        models_dir_ = c;
        break;
      }
    }
    if (models_dir_.IsEmpty()) models_dir_ = candidates[0];
  }

  CRect rc;
  GetClientRect(&rc);
  LayoutControls(rc.Width(), rc.Height());
  SetStatus(models_dir_.IsEmpty()
                ? CString(L"Models dir not found (use --models=<dir>)")
                : L"Models: " + models_dir_);
  return 0;
}

void CMainFrame::LayoutControls(int cx, int cy) {
  const int kTop = 10;
  const int kRowH = 26;
  int x = 10;
  btn_open_image_.MoveWindow(x, kTop, 96, kRowH);
  x += 104;
  btn_open_camera_.MoveWindow(x, kTop, 96, kRowH);
  x += 104;
  combo_vision_.MoveWindow(x, kTop, 190, 240);
  x += 198;
  check_gpu_.MoveWindow(x, kTop + 3, 52, kRowH);
  x += 56;
  btn_run_vision_.MoveWindow(x, kTop, 88, kRowH);
  x += 96;
  btn_save_result_.MoveWindow(x, kTop, 96, kRowH);
  x += 104;
  btn_open_wav_.MoveWindow(x, kTop, 92, kRowH);
  x += 100;
  btn_run_audio_.MoveWindow(x, kTop, 88, kRowH);
  x += 96;

  const int panel_w = 380;
  const int panel_x = cx > panel_w + 30 ? cx - panel_w : 30;
  static_status_.MoveWindow(x, kTop + 4, panel_x - x - 12, kRowH);

  const int top = 46;
  preview_rect_.SetRect(10, top, panel_x - 10, cy - 10);
  if (preview_rect_.right < preview_rect_.left + 100)
    preview_rect_.right = preview_rect_.left + 100;
  if (preview_rect_.bottom < preview_rect_.top + 100)
    preview_rect_.bottom = preview_rect_.top + 100;

  const int px = panel_x;
  const int pw = cx - px - 10;
  edit_input_text_.MoveWindow(px + 2, top, pw - 4, 76);
  combo_text_.MoveWindow(px + 2, top + 84, 190, 220);
  btn_run_text_.MoveWindow(px + 200, top + 84, 92, kRowH);
  const int ry = top + 118;
  edit_result_.MoveWindow(px + 2, ry, pw - 4, cy - ry - 10);
}

void CMainFrame::OnSize(UINT nType, int cx, int cy) {
  CFrameWnd::OnSize(nType, cx, cy);
  if (::IsWindow(m_hWnd) && cx > 0 && cy > 0) {
    LayoutControls(cx, cy);
    // OnPaint recreates the offscreen bitmap when its size no longer matches.
    Invalidate(FALSE);
  }
}

BOOL CMainFrame::OnEraseBkgnd(CDC* /*pDC*/) {
  // The preview area is painted in OnPaint (double-buffered), so skip the
  // default background erase to avoid flicker.
  return TRUE;
}

void CMainFrame::RenderPreview(HDC dc, const CRect& rc) {
  if (rc.Width() <= 0 || rc.Height() <= 0) return;
  if (prev_dib_.empty() || prev_dib_w_ <= 0 || prev_dib_h_ <= 0) {
    CBrush bg(RGB(40, 40, 40));
    ::FillRect(dc, &rc, bg);
    ::SetBkMode(dc, TRANSPARENT);
    ::SetTextColor(dc, RGB(180, 180, 180));
    RECT r = rc;
    ::DrawTextW(dc, L"Open an image, pick a module and press Run Vision", -1,
                &r, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    return;
  }
  // Scale the frame to fit the preview rect (both up and down) while
  // preserving the aspect ratio.
  const int avail_w = rc.Width() - 8;
  const int avail_h = rc.Height() - 8;
  int dw = prev_dib_w_;
  int dh = prev_dib_h_;
  const double scale_w =
      static_cast<double>(avail_w) / static_cast<double>(prev_dib_w_);
  const double scale_h =
      static_cast<double>(avail_h) / static_cast<double>(prev_dib_h_);
  const double scale = std::min(scale_w, scale_h);
  dw = static_cast<int>(prev_dib_w_ * scale + 0.5);
  dh = static_cast<int>(prev_dib_h_ * scale + 0.5);
  if (dw < 1) dw = 1;
  if (dh < 1) dh = 1;
  const int ox = rc.left + (rc.Width() - dw) / 2;
  const int oy = rc.top + (rc.Height() - dh) / 2;

  // Fill the letterbox area, then blit the image.
  CBrush bg(RGB(40, 40, 40));
  ::FillRect(dc, &rc, bg);

  BITMAPINFO bmi;
  memset(&bmi, 0, sizeof(bmi));
  bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
  bmi.bmiHeader.biWidth = prev_dib_w_;
  bmi.bmiHeader.biHeight = -prev_dib_h_;  // top-down
  bmi.bmiHeader.biPlanes = 1;
  bmi.bmiHeader.biBitCount = 24;
  bmi.bmiHeader.biCompression = BI_RGB;
  ::SetStretchBltMode(dc, HALFTONE);
  ::SetBrushOrgEx(dc, 0, 0, nullptr);
  ::StretchDIBits(dc, ox, oy, dw, dh, 0, 0, prev_dib_w_, prev_dib_h_,
                  prev_dib_.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
}

void CMainFrame::OnPaint() {
  CPaintDC pdc(this);
  CRect client;
  GetClientRect(&client);
  if (client.Width() <= 0 || client.Height() <= 0) return;

  // Double buffering: compose the entire client area (window background plus
  // the preview) in an offscreen bitmap and blit it to the screen in a single
  // operation. In particular the preview rect is never filled on the screen
  // DC before the image is drawn, which is what caused the white flash.
  if (!mem_dc_ready_ || mem_bmp_w_ != client.Width() ||
      mem_bmp_h_ != client.Height()) {
    if (mem_dc_ready_) {
      mem_dc_.DeleteDC();
      mem_bmp_.DeleteObject();
      mem_dc_ready_ = false;
    }
    mem_dc_.CreateCompatibleDC(&pdc);
    mem_bmp_.CreateCompatibleBitmap(&pdc, client.Width(), client.Height());
    mem_dc_.SelectObject(&mem_bmp_);
    mem_bmp_w_ = client.Width();
    mem_bmp_h_ = client.Height();
    mem_dc_ready_ = true;
  }
  // The clip region of CPaintDC limits the BitBlt below to the invalid area.
  mem_dc_.FillSolidRect(&client, ::GetSysColor(COLOR_BTNFACE));
  CRect rc = preview_rect_;
  if (rc.Width() > 0 && rc.Height() > 0) {
    RenderPreview(mem_dc_.GetSafeHdc(), rc);
  }
  pdc.BitBlt(0, 0, client.Width(), client.Height(), &mem_dc_, 0, 0, SRCCOPY);
}

void CMainFrame::OnDestroy() {
  StopCamera();
  if (mem_dc_ready_) {
    mem_dc_.DeleteDC();
    mem_bmp_.DeleteObject();
    mem_dc_ready_ = false;
    mem_bmp_w_ = 0;
    mem_bmp_h_ = 0;
  }
  MSG msg;
  while (PeekMessage(&msg, m_hWnd, kLiveResultMsg, kLiveResultMsg,
                     PM_REMOVE)) {
    delete reinterpret_cast<LiveOutput*>(msg.wParam);
  }
  auto close = [](auto& ptr) {
    if (ptr) {
      ptr->Close();
      ptr.reset();
    }
  };
  close(face_det_);
  close(face_lm_);
  close(hand_lm_);
  close(pose_lm_);
  close(holistic_lm_);
  close(gesture_);
  close(object_det_);
  close(img_cls_);
  close(img_emb_);
  close(img_seg_);
  close(lang_det_);
  close(text_cls_);
  close(text_emb_);
  close(audio_cls_);
  CFrameWnd::OnDestroy();
}

void CMainFrame::SetStatus(const CString& text) {
  if (::IsWindow(static_status_.m_hWnd)) static_status_.SetWindowTextW(text);
}

void CMainFrame::AppendResult(const CString& text) {
  CString cur;
  edit_result_.GetWindowTextW(cur);
  if (!cur.IsEmpty()) cur += L"\r\n";
  cur += text;
  edit_result_.SetWindowTextW(cur);
  edit_result_.LineScroll(edit_result_.GetLineCount());
}

void CMainFrame::ClearResult() { edit_result_.SetWindowTextW(L""); }

void CMainFrame::SetPreview(std::vector<uint8_t>&& rgb, int w, int h) {
  prev_rgb_ = std::move(rgb);
  prev_w_ = w;
  prev_h_ = h;
  if (prev_w_ > 0 && prev_h_ > 0 && !prev_rgb_.empty()) {
    const int stride = ((prev_w_ * 3 + 3) / 4) * 4;
    prev_dib_.resize(static_cast<size_t>(stride) * prev_h_);
    for (int y = 0; y < prev_h_; ++y) {
      const uint8_t* src =
          prev_rgb_.data() + static_cast<size_t>(y) * prev_w_ * 3;
      uint8_t* dst = prev_dib_.data() + static_cast<size_t>(y) * stride;
      for (int x = 0; x < prev_w_; ++x) {
        dst[x * 3 + 0] = src[x * 3 + 2];
        dst[x * 3 + 1] = src[x * 3 + 1];
        dst[x * 3 + 2] = src[x * 3 + 0];
      }
    }
    prev_dib_w_ = prev_w_;
    prev_dib_h_ = prev_h_;
  } else {
    prev_dib_.clear();
    prev_dib_w_ = 0;
    prev_dib_h_ = 0;
  }
  InvalidateRect(preview_rect_, FALSE);
}

void CMainFrame::ApplyDelegate(aisdk::ModuleOptions* opts) const {
  if (check_gpu_.GetCheck() == BST_CHECKED) {
    opts->delegate = static_cast<int>(aisdk::Delegate::kGpu);
  } else {
    opts->delegate = static_cast<int>(aisdk::Delegate::kCpu);
  }
}

void CMainFrame::LoadImageFile(const CString& path) {
  std::vector<uint8_t> rgb;
  int w = 0, h = 0;
  if (!LoadRgbImage(path, &rgb, &w, &h)) {
    AfxMessageBox(L"Failed to decode the image file.", MB_ICONERROR);
    return;
  }
  img_rgb_ = std::move(rgb);
  img_w_ = w;
  img_h_ = h;
  int slash = CString(path).ReverseFind(L'\\');
  image_name_ = slash >= 0 ? CString(path).Mid(slash + 1) : CString(path);
  SetPreview(std::vector<uint8_t>(img_rgb_), img_w_, img_h_);
  SetStatus(Fmt(L"Loaded %s (%dx%d)", image_name_.GetString(), img_w_, img_h_));
}

CString CMainFrame::ModelPath(const wchar_t* name) {
  return JoinPath(models_dir_, name);
}

void CMainFrame::OnOpenImage() {
  if (camera_running_) StopCamera();
  CFileDialog dlg(TRUE, nullptr, nullptr, OFN_FILEMUSTEXIST | OFN_HIDEREADONLY,
                  L"Images (*.jpg;*.jpeg;*.png;*.bmp)|*.jpg;*.jpeg;*.png;*.bmp|All Files (*.*)|*.*||",
                  this);
  if (dlg.DoModal() == IDOK) {
    LoadImageFile(dlg.GetPathName());
    ClearResult();
  }
}

void CMainFrame::OnOpenCamera() {
  if (camera_running_) {
    StopCamera();
    return;
  }
  if (models_dir_.IsEmpty()) {
    AfxMessageBox(L"Models directory not found. Pass --models=<dir>.",
                  MB_ICONERROR);
    return;
  }
  if (!StartCamera()) {
    if (!last_live_error_.IsEmpty()) {
      AfxMessageBox(last_live_error_, MB_ICONERROR);
    } else {
      AfxMessageBox(L"Failed to open the camera (index 0). Check that the "
                    L"camera is connected and not used by another app.",
                    MB_ICONERROR);
    }
  }
}

bool CMainFrame::StartCamera() {
  if (camera_running_) return true;
  if (models_dir_.IsEmpty()) {
    last_live_error_ = L"Models directory not found. Pass --models=<dir>.";
    return false;
  }
  const int module = combo_vision_.GetCurSel();
  if (module < 0) {
    last_live_error_ = L"No vision module selected.";
    return false;
  }
  auto cap = std::make_unique<cv::VideoCapture>();
  // DirectShow first (reliable on Windows), then fall back to other backends.
  bool opened = cap->open(0, cv::CAP_DSHOW);
  if (!opened) opened = cap->open(0, cv::CAP_MSMF);
  if (!opened) opened = cap->open(0);
  if (!opened) {
    last_live_error_ = L"Failed to open the camera (index 0).";
    return false;
  }
  cap->set(cv::CAP_PROP_FRAME_WIDTH, 640);
  cap->set(cv::CAP_PROP_FRAME_HEIGHT, 480);

  last_live_error_.Empty();
  live_gen_.fetch_add(1);
  const uint64_t gen = live_gen_.load();
  live_ = CreateLiveModule(module, gen);
  if (!live_) {
    if (last_live_error_.IsEmpty()) {
      last_live_error_ = L"Failed to create the live-stream vision module.";
    }
    return false;
  }
  cam_ = std::move(cap);
  {
    std::lock_guard<std::mutex> lock(live_mutex_);
    pending_frames_.clear();
    live_w_ = 0;
    live_h_ = 0;
  }
  live_ts_ = 0;
  live_last_displayed_ts_ = -1;
  live_received_.store(0);
  live_ok_.store(0);
  last_camera_report_.Empty();
  last_camera_status_.Empty();
  camera_running_ = true;
  cam_thread_stop_.store(false);
  cam_thread_ = std::thread(&CMainFrame::CameraThreadMain, this);
  btn_open_camera_.SetWindowTextW(L"Stop Camera");
  ClearResult();
  SetStatus(L"Camera: starting...");
  return true;
}

void CMainFrame::StopCamera() {
  if (!camera_running_ && !cam_ && !live_) return;
  camera_running_ = false;
  cam_thread_stop_.store(true);
  if (cam_thread_.joinable()) cam_thread_.join();
  live_gen_.fetch_add(1);
  if (live_) {
    if (live_->close) live_->close();
    live_.reset();
  }
  if (cam_) {
    if (cam_->isOpened()) cam_->release();
    cam_.reset();
  }
  {
    std::lock_guard<std::mutex> lock(live_mutex_);
    pending_frames_.clear();
  }
  if (::IsWindow(btn_open_camera_.m_hWnd)) {
    btn_open_camera_.SetWindowTextW(L"Open Camera");
  }
  SetStatus(L"Camera stopped");
}

void CMainFrame::CameraThreadMain() {
  while (!cam_thread_stop_.load()) {
    if (!cam_ || !cam_->isOpened()) break;
    cv::Mat frame;
    if (!cam_->read(frame) || frame.empty()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      continue;
    }
    cv::Mat rgb;
    if (frame.channels() == 4) {
      cv::cvtColor(frame, rgb, cv::COLOR_BGRA2RGB);
    } else if (frame.channels() == 1) {
      cv::cvtColor(frame, rgb, cv::COLOR_GRAY2RGB);
    } else {
      cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);
    }
    if (rgb.depth() != CV_8U) rgb.convertTo(rgb, CV_8U);
    if (!rgb.isContinuous()) rgb = rgb.clone();
    const int w = rgb.cols;
    const int h = rgb.rows;
    if (w <= 0 || h <= 0) continue;
    auto buf = std::make_shared<std::vector<uint8_t>>(
        rgb.data, rgb.data + static_cast<size_t>(w) * h * 3);
    const int64_t now_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    const int64_t ts = std::max<int64_t>(live_ts_ + 1, now_ms);
    live_ts_ = ts;
    {
      std::lock_guard<std::mutex> lock(live_mutex_);
      pending_frames_[ts] = buf;
      live_w_ = w;
      live_h_ = h;
      // Bound the pending frame map if callbacks fall behind.
      while (pending_frames_.size() > 8) {
        pending_frames_.erase(pending_frames_.begin());
      }
    }
    LiveModule* live = live_.get();
    aisdk::Status st;
    if (live && live->push) {
      aisdk::Image img;
      img.width = w;
      img.height = h;
      img.channels = 3;
      img.data = *buf;
      st = live->push(img, ts);
    } else {
      st = aisdk::Status::Error(9, "live module not initialized");
    }
    if (!st.ok()) {
      auto* out = new LiveOutput();
      out->gen = live_gen_.load();
      out->module = live ? live->module : -1;
      out->timestamp_ms = ts;
      out->status = st;
      out->width = w;
      out->height = h;
      if (!PostMessage(kLiveResultMsg, reinterpret_cast<WPARAM>(out), 0)) {
        delete out;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
}

std::unique_ptr<CMainFrame::LiveModule> CMainFrame::CreateLiveModule(
    int module, uint64_t gen) {
  auto lm = std::make_unique<LiveModule>();
  lm->module = module;
  aisdk::Status st;
  switch (module) {
    case 0: {  // Face Detector
      aisdk::vision::FaceDetectorOptions o;
      o.model_path = ToAnsi(ModelPath(L"face_detection_short_range.tflite"));
      ApplyDelegate(&o);
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<aisdk::DetectionResult>&
                                  r) { HandleLiveResult(gen, 0, r); };
      std::unique_ptr<aisdk::vision::IFaceDetector> tmp;
      st = aisdk::vision::CreateFaceDetector(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IFaceDetector> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->DetectAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 1: {  // Face Landmarker
      aisdk::vision::FaceLandmarkerOptions o;
      o.model_path =
          ToAnsi(ModelPath(L"face_landmarker_v2_with_blendshapes.task"));
      ApplyDelegate(&o);
      o.output_face_blendshapes = true;
      o.output_facial_transformation_matrixes = true;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<
                                  aisdk::vision::FaceLandmarkerResult>& r) {
        HandleLiveResult(gen, 1, r);
      };
      std::unique_ptr<aisdk::vision::IFaceLandmarker> tmp;
      st = aisdk::vision::CreateFaceLandmarker(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IFaceLandmarker> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->DetectAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 2: {  // Hand Landmarker
      aisdk::vision::HandLandmarkerOptions o;
      o.model_path = ToAnsi(ModelPath(L"hand_landmarker.task"));
      ApplyDelegate(&o);
      o.num_hands = 2;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<
                                  aisdk::vision::HandLandmarkerResult>& r) {
        HandleLiveResult(gen, 2, r);
      };
      std::unique_ptr<aisdk::vision::IHandLandmarker> tmp;
      st = aisdk::vision::CreateHandLandmarker(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IHandLandmarker> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->DetectAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 3: {  // Pose Landmarker
      aisdk::vision::PoseLandmarkerOptions o;
      o.model_path = ToAnsi(ModelPath(L"pose_landmarker.task"));
      ApplyDelegate(&o);
      o.output_segmentation_masks = true;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<
                                  aisdk::vision::PoseLandmarkerResult>& r) {
        HandleLiveResult(gen, 3, r);
      };
      std::unique_ptr<aisdk::vision::IPoseLandmarker> tmp;
      st = aisdk::vision::CreatePoseLandmarker(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IPoseLandmarker> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->DetectAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 4: {  // Holistic Landmarker
      aisdk::vision::HolisticLandmarkerOptions o;
      o.model_path = ToAnsi(ModelPath(L"holistic_landmarker.task"));
      ApplyDelegate(&o);
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback =
          [this, gen](const aisdk::StreamResult<
                      aisdk::vision::HolisticLandmarkerResult>& r) {
            HandleLiveResult(gen, 4, r);
          };
      std::unique_ptr<aisdk::vision::IHolisticLandmarker> tmp;
      st = aisdk::vision::CreateHolisticLandmarker(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IHolisticLandmarker> det =
            std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->DetectAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 5: {  // Gesture Recognizer
      aisdk::vision::GestureRecognizerOptions o;
      o.model_path = ToAnsi(ModelPath(L"gesture_recognizer.task"));
      ApplyDelegate(&o);
      o.num_hands = 2;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<
                                  aisdk::vision::GestureRecognizerResult>& r) {
        HandleLiveResult(gen, 5, r);
      };
      std::unique_ptr<aisdk::vision::IGestureRecognizer> tmp;
      st = aisdk::vision::CreateGestureRecognizer(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IGestureRecognizer> det =
            std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->RecognizeAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 6: {  // Object Detector
      aisdk::vision::ObjectDetectorOptions o;
      o.model_path = ToAnsi(
          ModelPath(L"coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.tflite"));
      ApplyDelegate(&o);
      o.max_results = 10;
      o.score_threshold = 0.3f;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<aisdk::DetectionResult>&
                                  r) { HandleLiveResult(gen, 6, r); };
      std::unique_ptr<aisdk::vision::IObjectDetector> tmp;
      st = aisdk::vision::CreateObjectDetector(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IObjectDetector> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->DetectAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 7: {  // Image Classifier
      aisdk::vision::ImageClassifierOptions o;
      o.model_path = ToAnsi(ModelPath(L"mobilenet_v2_1.0_224.tflite"));
      ApplyDelegate(&o);
      o.max_results = 5;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<
                                  aisdk::ClassificationResult>& r) {
        HandleLiveResult(gen, 7, r);
      };
      std::unique_ptr<aisdk::vision::IImageClassifier> tmp;
      st = aisdk::vision::CreateImageClassifier(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IImageClassifier> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->ClassifyAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 8: {  // Image Embedder
      aisdk::vision::ImageEmbedderOptions o;
      o.model_path =
          ToAnsi(ModelPath(L"mobilenet_v3_small_100_224_embedder.tflite"));
      ApplyDelegate(&o);
      o.l2_normalize = true;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<aisdk::EmbeddingResult>&
                                  r) { HandleLiveResult(gen, 8, r); };
      std::unique_ptr<aisdk::vision::IImageEmbedder> tmp;
      st = aisdk::vision::CreateImageEmbedder(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IImageEmbedder> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->EmbedAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    case 9: {  // Image Segmenter
      aisdk::vision::ImageSegmenterOptions o;
      o.model_path = ToAnsi(ModelPath(L"deeplabv3.tflite"));
      ApplyDelegate(&o);
      o.output_category_mask = true;
      o.output_confidence_masks = true;
      o.running_mode = aisdk::RunningMode::kLiveStream;
      o.result_callback = [this, gen](
                              const aisdk::StreamResult<
                                  aisdk::SegmentationResult>& r) {
        HandleLiveResult(gen, 9, r);
      };
      std::unique_ptr<aisdk::vision::IImageSegmenter> tmp;
      st = aisdk::vision::CreateImageSegmenter(o, &tmp);
      if (st.ok()) {
        std::shared_ptr<aisdk::vision::IImageSegmenter> det = std::move(tmp);
        lm->push = [det](const aisdk::Image& img, int64_t ts) {
          return det->SegmentAsync(img, ts);
        };
        lm->close = [det]() { det->Close(); };
      }
      break;
    }
    default:
      st = aisdk::Status::Error(3, "unknown module");
  }
  if (!st.ok()) {
    last_live_error_ = CString(st.message.c_str());
    return nullptr;
  }
  return lm;
}

void CMainFrame::OnVisionModuleChanged() {
  if (!camera_running_) return;
  // Running mode and the live task are fixed at creation: restart the
  // pipeline with the newly selected module.
  StopCamera();
  if (models_dir_.IsEmpty()) return;
  if (!StartCamera() && !last_live_error_.IsEmpty()) {
    SetStatus(L"Camera restart failed: " + last_live_error_);
  }
}

LRESULT CMainFrame::OnLiveResult(WPARAM wParam, LPARAM /*lParam*/) {
  std::unique_ptr<LiveOutput> out(reinterpret_cast<LiveOutput*>(wParam));
  if (!out) return 0;
  if (out->gen != live_gen_.load() || !camera_running_) return 0;
  live_received_.fetch_add(1);
  if (!out->status.ok()) {
    CString item;
    if (out->module >= 0 && out->module < combo_vision_.GetCount()) {
      combo_vision_.GetLBText(out->module, item);
    }
    CString text = L"=== " + item + L" ===\r\nFAILED: code=" +
                   Fmt(L"%d ", out->status.code) +
                   CString(out->status.message.c_str());
    if (text != last_camera_report_) {
      edit_result_.SetWindowTextW(text);
      last_camera_report_ = text;
    }
    SetStatus(Fmt(L"Camera error: %s", item.GetString()));
    return 0;
  }
  live_ok_.fetch_add(1);
  if (out->timestamp_ms < live_last_displayed_ts_) return 0;
  live_last_displayed_ts_ = out->timestamp_ms;
  if (!out->drawn.empty() && out->width > 0 && out->height > 0) {
    SetPreview(std::move(out->drawn), out->width, out->height);
  }
  CString item;
  if (out->module >= 0 && out->module < combo_vision_.GetCount()) {
    combo_vision_.GetLBText(out->module, item);
  }
  CString text = L"=== " + item + L" ===\r\n" + out->report;
  if (text != last_camera_report_) {
    edit_result_.SetWindowTextW(text);
    edit_result_.LineScroll(edit_result_.GetLineCount());
    last_camera_report_ = text;
  }
  CString status = Fmt(L"Camera %dx%d | %s (live)", out->width, out->height,
                       item.GetString());
  if (status != last_camera_status_) {
    last_camera_status_ = status;
    SetStatus(status);
  }
  return 0;
}

void CMainFrame::OnSaveResult() {
  if (prev_rgb_.empty()) {
    AfxMessageBox(L"Nothing to save yet. Run a vision module first.");
    return;
  }
  CFileDialog dlg(FALSE, L"png", L"result.png",
                  OFN_OVERWRITEPROMPT | OFN_HIDEREADONLY,
                  L"PNG Image (*.png)|*.png|JPEG Image (*.jpg)|*.jpg||", this);
  if (dlg.DoModal() != IDOK) return;
  if (SaveRgbImage(dlg.GetPathName(), prev_rgb_, prev_w_, prev_h_)) {
    SetStatus(L"Saved: " + dlg.GetPathName());
  } else {
    AfxMessageBox(L"Failed to save the image.", MB_ICONERROR);
  }
}

void CMainFrame::OnOpenWav() {
  CFileDialog dlg(TRUE, L"wav", nullptr, OFN_FILEMUSTEXIST | OFN_HIDEREADONLY,
                  L"WAV Audio (*.wav)|*.wav|All Files (*.*)|*.*||", this);
  if (dlg.DoModal() != IDOK) return;
  aisdk::AudioClip clip;
  if (!LoadWavClip(dlg.GetPathName(), &clip)) {
    AfxMessageBox(
        L"Failed to load the WAV file (only 16-bit PCM mono/stereo is supported).",
        MB_ICONERROR);
    return;
  }
  wav_clip_ = std::move(clip);
  int slash = CString(dlg.GetPathName()).ReverseFind(L'\\');
  wav_name_ = slash >= 0 ? CString(dlg.GetPathName()).Mid(slash + 1)
                         : CString(dlg.GetPathName());
  SetStatus(Fmt(L"Loaded %s (%zu samples, %d Hz)", wav_name_.GetString(),
                wav_clip_.samples.size(), wav_clip_.sample_rate));
}

void CMainFrame::OnToggleGpu() {
  // The delegate is chosen when a module is created: drop cached modules so
  // the next run picks up the newly selected delegate.
  if (camera_running_) StopCamera();
  face_det_.reset();
  face_lm_.reset();
  hand_lm_.reset();
  pose_lm_.reset();
  holistic_lm_.reset();
  gesture_.reset();
  object_det_.reset();
  img_cls_.reset();
  img_emb_.reset();
  img_seg_.reset();
}

aisdk::Status CMainFrame::RunVisionModule(int module, CString* out_report,
                                          std::vector<uint8_t>* out_drawn) {
  if (img_rgb_.empty()) {
    return aisdk::Status::Error(3, "no image: open an image or camera first");
  }
  if (module < 0) {
    return aisdk::Status::Error(3, "no vision module selected");
  }

  aisdk::Image img;
  img.width = img_w_;
  img.height = img_h_;
  img.channels = 3;
  img.data = img_rgb_;

  CString report;
  std::vector<uint8_t> drawn;
  aisdk::Status st;

  switch (module) {
    case 0: {  // Face Detector
      if (!face_det_) {
        aisdk::vision::FaceDetectorOptions o;
        o.model_path = ToAnsi(ModelPath(L"face_detection_short_range.tflite"));
        ApplyDelegate(&o);
        st = aisdk::vision::CreateFaceDetector(o, &face_det_);
        if (!st.ok()) break;
      }
      aisdk::DetectionResult res;
      st = face_det_->Detect(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"FaceDetector: %zu face(s)", res.detections.size());
      for (size_t i = 0; i < res.detections.size(); ++i) {
        const auto& d = res.detections[i];
        report += Fmt(L"\r\n  #%zu bbox=(%d,%d)-(%d,%d) keypoints=%zu", i + 1,
                      d.bounding_box.left, d.bounding_box.top,
                      d.bounding_box.right, d.bounding_box.bottom,
                      d.keypoints.size());
        if (!d.categories.empty()) {
          report += Fmt(L" score=%.3f", d.categories[0].score);
        }
      }
      aisdk::Image out;
      st = aisdk::vision::DrawDetections(img, res, &out);
      if (st.ok()) drawn = std::move(out.data);
      break;
    }
    case 1: {  // Face Landmarker
      if (!face_lm_) {
        aisdk::vision::FaceLandmarkerOptions o;
        o.model_path = ToAnsi(ModelPath(L"face_landmarker_v2_with_blendshapes.task"));
        ApplyDelegate(&o);
        o.output_face_blendshapes = true;
        o.output_facial_transformation_matrixes = true;
        st = aisdk::vision::CreateFaceLandmarker(o, &face_lm_);
        if (!st.ok()) break;
      }
      aisdk::vision::FaceLandmarkerResult res;
      st = face_lm_->Detect(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"FaceLandmarker: %zu face(s)", res.face_landmarks.size());
      for (size_t i = 0; i < res.face_landmarks.size(); ++i) {
        report += Fmt(L"\r\n  #%zu landmarks=%zu", i + 1,
                      res.face_landmarks[i].landmarks.size());
        if (i < res.face_blendshapes.size() && !res.face_blendshapes[i].empty()) {
          const auto& top = res.face_blendshapes[i][0];
          report += Fmt(L", top blendshape=%s (%.2f)",
                        CString(top.category_name.c_str()).GetString(),
                        top.score);
        }
        if (i < res.facial_transformation_matrixes.size()) {
          report += Fmt(L", matrix[16]=%zu",
                        res.facial_transformation_matrixes[i].size());
        }
      }
      aisdk::Image out;
      st = aisdk::vision::DrawLandmarks(img, "face", res.face_landmarks, &out);
      if (st.ok()) drawn = std::move(out.data);
      break;
    }
    case 2: {  // Hand Landmarker
      if (!hand_lm_) {
        aisdk::vision::HandLandmarkerOptions o;
        o.model_path = ToAnsi(ModelPath(L"hand_landmarker.task"));
        ApplyDelegate(&o);
        o.num_hands = 2;
        st = aisdk::vision::CreateHandLandmarker(o, &hand_lm_);
        if (!st.ok()) break;
      }
      aisdk::vision::HandLandmarkerResult res;
      st = hand_lm_->Detect(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"HandLandmarker: %zu hand(s)", res.hand_landmarks.size());
      for (size_t i = 0; i < res.hand_landmarks.size(); ++i) {
        report += Fmt(L"\r\n  #%zu landmarks=%zu", i + 1,
                      res.hand_landmarks[i].landmarks.size());
        if (i < res.handedness.size() && !res.handedness[i].empty()) {
          report += Fmt(L", %s (%.2f)",
                        CString(res.handedness[i][0].category_name.c_str())
                            .GetString(),
                        res.handedness[i][0].score);
        }
      }
      aisdk::Image out;
      st = aisdk::vision::DrawLandmarks(img, "hand", res.hand_landmarks, &out);
      if (st.ok()) drawn = std::move(out.data);
      break;
    }
    case 3: {  // Pose Landmarker
      if (!pose_lm_) {
        aisdk::vision::PoseLandmarkerOptions o;
        o.model_path = ToAnsi(ModelPath(L"pose_landmarker.task"));
        ApplyDelegate(&o);
        o.output_segmentation_masks = true;
        st = aisdk::vision::CreatePoseLandmarker(o, &pose_lm_);
        if (!st.ok()) break;
      }
      aisdk::vision::PoseLandmarkerResult res;
      st = pose_lm_->Detect(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"PoseLandmarker: %zu pose(s)", res.pose_landmarks.size());
      for (size_t i = 0; i < res.pose_landmarks.size(); ++i) {
        report += Fmt(L"\r\n  #%zu landmarks=%zu", i + 1,
                      res.pose_landmarks[i].landmarks.size());
      }
      if (!res.segmentation_masks.empty()) {
        report += Fmt(L"\r\n  segmentation mask: %dx%d", res.mask_width,
                      res.mask_height);
      }
      aisdk::Image out;
      st = aisdk::vision::DrawLandmarks(img, "pose", res.pose_landmarks, &out);
      if (st.ok()) drawn = std::move(out.data);
      break;
    }
    case 4: {  // Holistic Landmarker
      if (!holistic_lm_) {
        aisdk::vision::HolisticLandmarkerOptions o;
        o.model_path =
            ToAnsi(ModelPath(L"holistic_landmarker.task"));
        ApplyDelegate(&o);
        st = aisdk::vision::CreateHolisticLandmarker(o, &holistic_lm_);
        if (!st.ok()) break;
      }
      aisdk::vision::HolisticLandmarkerResult res;
      st = holistic_lm_->Detect(img, &res);
      if (!st.ok()) break;
      report = Fmt(
          L"HolisticLandmarker: face=%zu, pose=%zu, left_hand=%zu, "
          L"right_hand=%zu",
          res.face_landmarks.landmarks.size(), res.pose_landmarks.landmarks.size(),
          res.left_hand_landmarks.landmarks.size(),
          res.right_hand_landmarks.landmarks.size());
      if (!res.face_blendshapes.empty()) {
        report += Fmt(L"\r\n  face blendshapes=%zu",
                      res.face_blendshapes.size());
      }
      std::vector<aisdk::LandmarkList> lists;
      if (!res.face_landmarks.landmarks.empty()) lists.push_back(res.face_landmarks);
      if (!res.pose_landmarks.landmarks.empty()) lists.push_back(res.pose_landmarks);
      if (!res.left_hand_landmarks.landmarks.empty()) lists.push_back(res.left_hand_landmarks);
      if (!res.right_hand_landmarks.landmarks.empty()) lists.push_back(res.right_hand_landmarks);
      aisdk::Image out;
      st = lists.empty()
               ? aisdk::Status::Ok()
               : aisdk::vision::DrawLandmarks(img, "pose", lists, &out);
      if (st.ok()) drawn = lists.empty() ? img.data : std::move(out.data);
      break;
    }
    case 5: {  // Gesture Recognizer
      if (!gesture_) {
        aisdk::vision::GestureRecognizerOptions o;
        o.model_path = ToAnsi(ModelPath(L"gesture_recognizer.task"));
        ApplyDelegate(&o);
        o.num_hands = 2;
        st = aisdk::vision::CreateGestureRecognizer(o, &gesture_);
        if (!st.ok()) break;
      }
      aisdk::vision::GestureRecognizerResult res;
      st = gesture_->Recognize(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"GestureRecognizer: %zu hand(s)", res.gestures.size());
      for (size_t i = 0; i < res.gestures.size(); ++i) {
        CString g = L"-";
        if (!res.gestures[i].empty()) {
          g = CString(res.gestures[i][0].category_name.c_str());
        }
        CString h = L"-";
        if (i < res.handedness.size() && !res.handedness[i].empty()) {
          h = CString(res.handedness[i][0].category_name.c_str());
        }
        report += Fmt(L"\r\n  #%zu gesture=%s (%s)", i + 1, g.GetString(),
                      h.GetString());
      }
      aisdk::Image out;
      st = aisdk::vision::DrawLandmarks(img, "hand", res.hand_landmarks, &out);
      if (st.ok()) drawn = std::move(out.data);
      break;
    }
    case 6: {  // Object Detector
      if (!object_det_) {
        aisdk::vision::ObjectDetectorOptions o;
        o.model_path = ToAnsi(ModelPath(L"coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.tflite"));
        ApplyDelegate(&o);
        o.max_results = 10;
        o.score_threshold = 0.3f;
        st = aisdk::vision::CreateObjectDetector(o, &object_det_);
        if (!st.ok()) break;
      }
      aisdk::DetectionResult res;
      st = object_det_->Detect(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"ObjectDetector: %zu detection(s)", res.detections.size());
      for (size_t i = 0; i < res.detections.size(); ++i) {
        const auto& d = res.detections[i];
        CString label = L"?";
        float score = 0.0f;
        if (!d.categories.empty()) {
          label = CString(d.categories[0].category_name.c_str());
          score = d.categories[0].score;
        }
        report += Fmt(L"\r\n  #%zu %s (%.2f) bbox=(%d,%d)-(%d,%d)", i + 1,
                      label.GetString(), score, d.bounding_box.left,
                      d.bounding_box.top, d.bounding_box.right,
                      d.bounding_box.bottom);
      }
      aisdk::Image out;
      st = aisdk::vision::DrawDetections(img, res, &out);
      if (st.ok()) drawn = std::move(out.data);
      break;
    }
    case 7: {  // Image Classifier
      if (!img_cls_) {
        aisdk::vision::ImageClassifierOptions o;
        o.model_path = ToAnsi(ModelPath(L"mobilenet_v2_1.0_224.tflite"));
        ApplyDelegate(&o);
        o.max_results = 5;
        st = aisdk::vision::CreateImageClassifier(o, &img_cls_);
        if (!st.ok()) break;
      }
      aisdk::ClassificationResult res;
      st = img_cls_->Classify(img, &res);
      if (!st.ok()) break;
      report = L"ImageClassifier:";
      for (size_t h = 0; h < res.classifications.size(); ++h) {
        for (size_t i = 0; i < res.classifications[h].size(); ++i) {
          const auto& c = res.classifications[h][i];
          report += Fmt(L"\r\n  %s: %.3f",
                        CString(c.display_name.empty() ? c.category_name.c_str()
                                                       : c.display_name.c_str())
                            .GetString(),
                        c.score);
        }
      }
      drawn = img_rgb_;
      break;
    }
    case 8: {  // Image Embedder
      if (!img_emb_) {
        aisdk::vision::ImageEmbedderOptions o;
        o.model_path = ToAnsi(ModelPath(L"mobilenet_v3_small_100_224_embedder.tflite"));
        ApplyDelegate(&o);
        o.l2_normalize = true;
        st = aisdk::vision::CreateImageEmbedder(o, &img_emb_);
        if (!st.ok()) break;
      }
      aisdk::EmbeddingResult res;
      st = img_emb_->Embed(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"ImageEmbedder: %zu embedding head(s)", res.embeddings.size());
      if (!res.embeddings.empty()) {
        const auto& v = res.embeddings[0].float_embedding;
        report += Fmt(L"\r\n  dim=%zu", v.size());
        CString first;
        const size_t n = v.size() < 8 ? v.size() : 8;
        for (size_t i = 0; i < n; ++i) {
          first += Fmt(L" %.4f", v[i]);
        }
        report += L"\r\n  first values:" + first;
      }
      drawn = img_rgb_;
      break;
    }
    case 9: {  // Image Segmenter
      if (!img_seg_) {
        aisdk::vision::ImageSegmenterOptions o;
        o.model_path = ToAnsi(ModelPath(L"deeplabv3.tflite"));
        ApplyDelegate(&o);
        o.output_category_mask = true;
        o.output_confidence_masks = true;
        st = aisdk::vision::CreateImageSegmenter(o, &img_seg_);
        if (!st.ok()) break;
      }
      aisdk::SegmentationResult res;
      st = img_seg_->Segment(img, &res);
      if (!st.ok()) break;
      report = Fmt(L"ImageSegmenter: mask=%dx%d, classes=%zu, labels=%zu",
                   res.width, res.height, res.confidence_masks.size(),
                   res.labels.size());
      for (size_t i = 0; i < res.labels.size() && i < 8; ++i) {
        report += Fmt(L"\r\n  label[%zu]=%s", i,
                      CString(res.labels[i].c_str()).GetString());
      }
      // Build a colored overlay from the category mask.
      drawn = img_rgb_;
      if (!res.category_mask.empty() && res.width == img_w_ &&
          res.height == img_h_) {
        for (int y = 0; y < img_h_; ++y) {
          for (int x = 0; x < img_w_; ++x) {
            const size_t p = static_cast<size_t>(y) * img_w_ + x;
            const uint8_t cls = res.category_mask[p];
            // Simple deterministic palette.
            const uint8_t r = static_cast<uint8_t>((cls * 53 + 40) % 256);
            const uint8_t g = static_cast<uint8_t>((cls * 97 + 120) % 256);
            const uint8_t b = static_cast<uint8_t>((cls * 151 + 200) % 256);
            uint8_t* px = &drawn[p * 3];
            px[0] = static_cast<uint8_t>((px[0] + r) / 2);
            px[1] = static_cast<uint8_t>((px[1] + g) / 2);
            px[2] = static_cast<uint8_t>((px[2] + b) / 2);
          }
        }
      }
      break;
    }
    default:
      st = aisdk::Status::Error(3, "unknown module");
  }


  if (st.ok()) {
    if (out_report) *out_report = report;
    if (out_drawn) *out_drawn = std::move(drawn);
  }
  return st;
}

void CMainFrame::OnRunVision() {
  if (img_rgb_.empty()) {
    AfxMessageBox(L"Open an image first.", MB_ICONINFORMATION);
    return;
  }
  const int module = combo_vision_.GetCurSel();
  if (module < 0) return;
  if (models_dir_.IsEmpty()) {
    AfxMessageBox(L"Models directory not found. Pass --models=<dir>.", MB_ICONERROR);
    return;
  }

  CString report;
  std::vector<uint8_t> drawn;
  aisdk::Status st = RunVisionModule(module, &report, &drawn);

  CString item;
  combo_vision_.GetLBText(module, item);
  if (!st.ok()) {
    AppendResult(L"=== " + item + L" ===\r\nFAILED: code=" +
                 Fmt(L"%d ", st.code) + CString(st.message.c_str()));
    return;
  }
  AppendResult(L"=== " + item + L" ===\r\n" + report);
  if (!drawn.empty()) SetPreview(std::move(drawn), img_w_, img_h_);
  SetStatus(L"Done: " + item);
}


void CMainFrame::RunSelfTest(const CString& out_report_path) {
  FILE* report = _wfopen(out_report_path, L"w, ccs=UTF-8");
  auto write = [&](const CString& line) {
    if (report) fputws(line, report);
  };
  if (models_dir_.IsEmpty()) {
    write(L"SELFTEST FAILED: models dir not found\r\n");
    if (report) fclose(report);
    return;
  }
  std::vector<uint8_t> rgb;
  int w = 0, h = 0;
  const CString img_candidates[] = {
      JoinPath(exe_dir_, L"../assets/portrait.jpg"),
      JoinPath(exe_dir_, L"../../assets/portrait.jpg"),
      JoinPath(exe_dir_, L"../../../assets/portrait.jpg"),
      CString(L"assets/portrait.jpg"),
      CString(L"portrait.jpg")};
  bool loaded = false;
  for (const CString& c : img_candidates) {
    if (FileExists(c) && LoadRgbImage(c, &rgb, &w, &h)) {
      loaded = true;
      break;
    }
  }
  if (!loaded) {
    write(L"SELFTEST FAILED: portrait.jpg not found\r\n");
    if (report) fclose(report);
    return;
  }
  write(Fmt(L"SELFTEST image %dx%d\r\n", w, h));
  aisdk::Image img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.data = rgb;

  aisdk::vision::FaceDetectorOptions fo;
  fo.model_path = ToAnsi(ModelPath(L"face_detection_short_range.tflite"));
  std::unique_ptr<aisdk::vision::IFaceDetector> det;
  auto st = aisdk::vision::CreateFaceDetector(fo, &det);
  write(Fmt(L"FaceDetector.Create: %s\r\n", st.ok() ? L"OK" : L"FAIL"));
  if (st.ok()) {
    aisdk::DetectionResult res;
    st = det->Detect(img, &res);
    aisdk::Image drawn;
    auto st2 = st.ok() ? aisdk::vision::DrawDetections(img, res, &drawn) : st;
    write(Fmt(L"FaceDetector.Detect: %s detections=%zu drawn=%zu\r\n",
              (st.ok() && st2.ok()) ? L"OK" : L"FAIL", res.detections.size(),
              drawn.data.size()));
    if (st2.ok()) {
      SetPreview(std::move(drawn.data), img.width, img.height);
      ClearResult();
      AppendResult(Fmt(L"FaceDetector: %zu face(s)", res.detections.size()));
    }
    det->Close();
  }

  aisdk::vision::FaceLandmarkerOptions flo;
  flo.model_path =
      ToAnsi(ModelPath(L"face_landmarker_v2_with_blendshapes.task"));
  flo.output_face_blendshapes = true;
  std::unique_ptr<aisdk::vision::IFaceLandmarker> flm;
  auto st3 = aisdk::vision::CreateFaceLandmarker(flo, &flm);
  if (st3.ok()) {
    aisdk::vision::FaceLandmarkerResult res;
    auto st4 = flm->Detect(img, &res);
    aisdk::Image drawn;
    auto st5 = st4.ok() ? aisdk::vision::DrawLandmarks(
                              img, "face", res.face_landmarks, &drawn)
                        : st4;
    write(Fmt(L"FaceLandmarker: %s face=%zu landmarks=%zu drawn=%zu\r\n",
              (st4.ok() && st5.ok()) ? L"OK" : L"FAIL",
              res.face_landmarks.size(),
              res.face_landmarks.empty()
                  ? 0
                  : res.face_landmarks[0].landmarks.size(),
              drawn.data.size()));
    if (st5.ok()) {
      SetPreview(std::move(drawn.data), img.width, img.height);
      AppendResult(Fmt(L"FaceLandmarker: %zu face(s), %zu landmarks",
                       res.face_landmarks.size(),
                       res.face_landmarks.empty()
                           ? 0
                           : res.face_landmarks[0].landmarks.size()));
    }
    flm->Close();
  } else {
    write(L"FaceLandmarker: FAIL\r\n");
  }

  aisdk::vision::ImageClassifierOptions co;
  co.model_path = ToAnsi(ModelPath(L"mobilenet_v2_1.0_224.tflite"));
  co.max_results = 3;
  std::unique_ptr<aisdk::vision::IImageClassifier> cls;
  auto st6 = aisdk::vision::CreateImageClassifier(co, &cls);
  if (st6.ok()) {
    aisdk::ClassificationResult res;
    auto st7 = cls->Classify(img, &res);
    CString top = L"-";
    if (st7.ok() && !res.classifications.empty() &&
        !res.classifications[0].empty()) {
      top = CString(
          res.classifications[0][0].category_name.empty()
              ? res.classifications[0][0].display_name.c_str()
              : res.classifications[0][0].category_name.c_str());
    }
    write(Fmt(L"ImageClassifier: %s top=%s\r\n", st7.ok() ? L"OK" : L"FAIL",
              top.GetString()));
    if (st7.ok()) AppendResult(L"ImageClassifier top: " + top);
    cls->Close();
  } else {
    write(L"ImageClassifier: FAIL\r\n");
  }
  write(L"SELFTEST DONE\r\n");
  if (report) fclose(report);
}

void CMainFrame::RunCameraSelfTest(const CString& out_report_path) {
  FILE* report = _wfopen(out_report_path, L"w, ccs=UTF-8");
  auto write = [&](const CString& line) {
    if (report) fputws(line, report);
  };
  auto finish = [&]() {
    if (report) fclose(report);
    report = nullptr;
    PostMessage(WM_CLOSE);
  };
  if (models_dir_.IsEmpty()) {
    write(L"CAMTEST FAILED: models dir not found\r\n");
    finish();
    return;
  }
  combo_vision_.SetCurSel(0);  // Face Detector
  if (!StartCamera()) {
    write(Fmt(L"CAMTEST FAILED: camera did not start (%s)\r\n",
              last_live_error_.GetString()));
    finish();
    return;
  }
  write(L"CAMTEST camera opened (live stream)\r\n");
  MSG msg;
  const ULONG_PTR start = GetTickCount64();
  while (GetTickCount64() - start < 8000 && live_received_.load() == 0) {
    while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) {
      TranslateMessage(&msg);
      DispatchMessage(&msg);
    }
    Sleep(10);
  }
  if (live_ok_.load() > 0) {
    write(Fmt(L"CAMTEST FaceDetector live result: OK (received=%d)\r\n",
              live_received_.load()));
  } else {
    write(Fmt(L"CAMTEST FAILED: no live result within 8s (received=%d)\r\n",
              live_received_.load()));
  }
  write(L"CAMTEST DONE\r\n");
  StopCamera();
  finish();
}

void CMainFrame::OnRunAudio() {
  if (wav_clip_.samples.empty()) {
    AfxMessageBox(L"Open a WAV file first.", MB_ICONINFORMATION);
    return;
  }
  if (models_dir_.IsEmpty()) {
    AfxMessageBox(L"Models directory not found. Pass --models=<dir>.", MB_ICONERROR);
    return;
  }
  aisdk::Status st;
  if (!audio_cls_) {
    aisdk::audio::AudioClassifierOptions o;
    o.model_path = ToAnsi(ModelPath(L"yamnet_audio_classifier_with_metadata.tflite"));
    o.max_results = 5;
    st = aisdk::audio::CreateAudioClassifier(o, &audio_cls_);
    if (!st.ok()) {
      AppendResult(Fmt(L"=== AudioClassifier ===\r\nFAILED: code=%d %s",
                       st.code, CString(st.message.c_str()).GetString()));
      return;
    }
  }
  std::vector<aisdk::ClassificationResult> results;
  st = audio_cls_->Classify(wav_clip_, &results);
  if (!st.ok()) {
    AppendResult(Fmt(L"=== AudioClassifier ===\r\nFAILED: code=%d %s",
                     st.code, CString(st.message.c_str()).GetString()));
    return;
  }
  CString report = Fmt(L"AudioClassifier: %zu chunk(s)", results.size());
  for (size_t i = 0; i < results.size() && i < 3; ++i) {
    report += Fmt(L"\r\n  chunk #%zu (t=%lld ms):", i + 1,
                  static_cast<long long>(results[i].timestamp_ms));
    if (!results[i].classifications.empty()) {
      for (size_t j = 0; j < results[i].classifications[0].size() && j < 5; ++j) {
        const auto& c = results[i].classifications[0][j];
        report += Fmt(L"\r\n    %s: %.3f",
                      CString(c.category_name.c_str()).GetString(), c.score);
      }
    }
  }
  AppendResult(L"=== AudioClassifier (" + wav_name_ + L") ===\r\n" + report);
  SetStatus(L"Done: AudioClassifier");
}

void CMainFrame::OnRunText() {
  CString text;
  edit_input_text_.GetWindowTextW(text);
  if (text.IsEmpty()) {
    AfxMessageBox(L"Type some text first.", MB_ICONINFORMATION);
    return;
  }
  const int module = combo_text_.GetCurSel();
  if (module < 0) return;
  if (models_dir_.IsEmpty()) {
    AfxMessageBox(L"Models directory not found. Pass --models=<dir>.", MB_ICONERROR);
    return;
  }
  std::string input = ToAnsi(text);
  aisdk::Status st;
  CString report;
  CString item;
  combo_text_.GetLBText(module, item);

  if (module == 0) {  // Language Detector
    if (!lang_det_) {
      aisdk::text::LanguageDetectorOptions o;
      o.model_path =
          ToAnsi(ModelPath(L"language_detector.tflite"));
      st = aisdk::text::CreateLanguageDetector(o, &lang_det_);
    }
    if (st.ok() || lang_det_) {
      std::vector<aisdk::text::LanguagePrediction> res;
      st = lang_det_->Detect(input, &res);
      if (st.ok()) {
        report = Fmt(L"LanguageDetector: %zu prediction(s)", res.size());
        for (size_t i = 0; i < res.size() && i < 5; ++i) {
          report += Fmt(L"\r\n  %s: %.3f",
                        CString(res[i].language_code.c_str()).GetString(),
                        res[i].probability);
        }
      }
    }
  } else if (module == 1) {  // Text Classifier
    if (!text_cls_) {
      aisdk::text::TextClassifierOptions o;
      o.model_path =
          ToAnsi(ModelPath(L"bert_text_classifier.tflite"));
      st = aisdk::text::CreateTextClassifier(o, &text_cls_);
    }
    if (st.ok() || text_cls_) {
      aisdk::ClassificationResult res;
      st = text_cls_->Classify(input, &res);
      if (st.ok()) {
        report = L"TextClassifier:";
        for (size_t h = 0; h < res.classifications.size(); ++h) {
          for (size_t i = 0; i < res.classifications[h].size(); ++i) {
            const auto& c = res.classifications[h][i];
            report += Fmt(L"\r\n  %s: %.3f",
                          CString(c.category_name.empty()
                                      ? c.display_name.c_str()
                                      : c.category_name.c_str())
                              .GetString(),
                          c.score);
          }
        }
      }
    }
  } else if (module == 2) {  // Text Embedder
    if (!text_emb_) {
      aisdk::text::TextEmbedderOptions o;
      o.model_path = ToAnsi(ModelPath(L"mobilebert_embedding_with_metadata.tflite"));
      o.l2_normalize = true;
      st = aisdk::text::CreateTextEmbedder(o, &text_emb_);
    }
    if (st.ok() || text_emb_) {
      aisdk::EmbeddingResult res;
      st = text_emb_->Embed(input, &res);
      if (st.ok() && !res.embeddings.empty()) {
        const auto& v = res.embeddings[0].float_embedding;
        report = Fmt(L"TextEmbedder: dim=%zu", v.size());
        CString first;
        const size_t n = v.size() < 8 ? v.size() : 8;
        for (size_t i = 0; i < n; ++i) first += Fmt(L" %.4f", v[i]);
        report += L"\r\n  first values:" + first;
      }
    }
  } else {
    st = aisdk::Status::Error(3, "unknown text module");
  }

  if (!st.ok()) {
    AppendResult(L"=== " + item + L" ===\r\nFAILED: code=" +
                 Fmt(L"%d ", st.code) +
                 CString(st.message.c_str()));
    return;
  }
  AppendResult(L"=== " + item + L" ===\r\n" + report);
  SetStatus(L"Done: " + item);
}

// ===========================================================================
// App
// ===========================================================================
class CAiSdkDemoApp : public CWinApp {
 public:
  BOOL InitInstance() override {
    CWinApp::InitInstance();
    auto* frame = new CMainFrame();
    m_pMainWnd = frame;
    if (!frame->Create(nullptr, L"AI SDK MFC Demo", WS_OVERLAPPEDWINDOW,
                       CRect(0, 0, 1220, 820))) {
      return FALSE;
    }
    frame->ShowWindow(SW_SHOW);
    frame->UpdateWindow();
    CString cmd(GetCommandLineW());
    int stpos = cmd.Find(L"--selftest=");
    if (stpos >= 0) {
      CString rest = cmd.Mid(stpos + 11);
      if (!rest.IsEmpty() && rest[0] == L'"') {
        int end = rest.Find(L'"', 1);
        if (end > 0) rest = rest.Mid(1, end - 1);
      } else {
        int sp = rest.Find(L' ');
        if (sp > 0) rest = rest.Left(sp);
      }
      frame->RunSelfTest(rest);
    }
    int ctpos = cmd.Find(L"--camtest=");
    if (ctpos >= 0) {
      CString rest = cmd.Mid(ctpos + 10);
      if (!rest.IsEmpty() && rest[0] == L'"') {
        int end = rest.Find(L'"', 1);
        if (end > 0) rest = rest.Mid(1, end - 1);
      } else {
        int sp = rest.Find(L' ');
        if (sp > 0) rest = rest.Left(sp);
      }
      frame->RunCameraSelfTest(rest);
    }
    return TRUE;
  }
};

CAiSdkDemoApp theApp;
