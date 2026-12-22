load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

# Public headers. Consumers outside this repo use `include/ai_sdk/*.h` directly;
# in-repo targets get the include path through this library.
cc_library(
    name = "ai_sdk_headers",
    hdrs = glob(["include/ai_sdk/*.h"]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)

# AI SDK: unified C++ interface DLLs (Windows).
#
#   aisdk_vision.dll    - FaceDetector/FaceLandmarker/HandLandmarker/PoseLandmarker/
#                         HolisticLandmarker/GestureRecognizer/ObjectDetector/
#                         ImageClassifier/ImageEmbedder/ImageSegmenter
#   aisdk_audio.dll     - AudioClassifier/AudioEmbedder
#   aisdk_text.dll      - LanguageDetector/TextClassifier/TextEmbedder/
#                         TextSummarizer/TextProofreader
#   aisdk_retrieval.dll - UniversalEmbedder/SemanticRetriever
#
# Exported symbols: only symbols marked AISDK_API (dllexport) are exported.
# The DLLs are self-contained (statically link the MediaPipe Tasks libraries).

_VISION_DEPS = [
    "//mediapipe/tasks/cc/vision/face_detector:face_detector",
    "//mediapipe/tasks/cc/vision/face_landmarker:face_landmarker",
    "//mediapipe/tasks/cc/vision/face_landmarker:face_landmarks_connections",
    "//mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarker",
    "//mediapipe/tasks/cc/vision/hand_landmarker:hand_landmarks_connections",
    "//mediapipe/tasks/cc/vision/pose_landmarker:pose_landmarker",
    "//mediapipe/tasks/cc/vision/pose_landmarker:pose_landmarks_connections",
    "//mediapipe/tasks/cc/vision/holistic_landmarker:holistic_landmarker",
    "//mediapipe/tasks/cc/vision/gesture_recognizer:gesture_recognizer",
    "//mediapipe/tasks/cc/vision/object_detector:object_detector",
    "//mediapipe/tasks/cc/vision/image_classifier:image_classifier",
    "//mediapipe/tasks/cc/vision/image_embedder:image_embedder",
    "//mediapipe/tasks/cc/vision/image_segmenter:image_segmenter",
]

_AUDIO_DEPS = [
    "//mediapipe/tasks/cc/audio/audio_classifier:audio_classifier",
    "//mediapipe/tasks/cc/audio/audio_embedder:audio_embedder",
]

_TEXT_DEPS = [
    "//mediapipe/tasks/cc/text/language_detector:language_detector",
    "//mediapipe/tasks/cc/text/text_classifier:text_classifier",
    "//mediapipe/tasks/cc/text/text_embedder:text_embedder",
    "//mediapipe/tasks/cc/text/text_summarizer:text_summarizer",
    "//mediapipe/tasks/cc/text/text_proofreader:text_proofreader",
]

_RETRIEVAL_DEPS = [
    "//mediapipe/tasks/cc/retrieval/universal_embedder:universal_embedder",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever:memory_store",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever:semantic_retriever",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever:text_chunker",
]

_COMMON_DEPS = [
    "//mediapipe/framework/formats:image",
    "//mediapipe/framework/formats:image_format_cc_proto",
    "//mediapipe/framework/formats:image_frame",
    "//mediapipe/tasks/cc/components/containers:category",
    "//mediapipe/tasks/cc/components/containers:classification_result",
    "//mediapipe/tasks/cc/components/containers:detection_result",
    "//mediapipe/tasks/cc/components/containers:embedding_result",
    "//mediapipe/tasks/cc/components/containers:landmark",
    "//mediapipe/tasks/cc/core:base_options",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:statusor",
]

cc_binary(
    name = "aisdk_vision.dll",
    srcs = [
        "src/sdk_internal.h",
        "src/vision.cc",
    ],
    defines = ["AISDK_BUILDING_DLL"],
    includes = ["include"],
    linkshared = True,
    deps = _COMMON_DEPS + _VISION_DEPS + [":ai_sdk_headers"],
)

cc_binary(
    name = "aisdk_audio.dll",
    srcs = [
        "src/sdk_internal.h",
        "src/audio.cc",
    ],
    defines = ["AISDK_BUILDING_DLL"],
    includes = ["include"],
    linkshared = True,
    deps = _COMMON_DEPS + _AUDIO_DEPS + [
        ":ai_sdk_headers",
        "//mediapipe/framework/formats:matrix",
        "//mediapipe/tasks/cc/audio/core:running_mode",
    ],
)

cc_binary(
    name = "aisdk_text.dll",
    srcs = [
        "src/sdk_internal.h",
        "src/text.cc",
    ],
    defines = ["AISDK_BUILDING_DLL"],
    includes = ["include"],
    linkshared = True,
    deps = _COMMON_DEPS + _TEXT_DEPS + [":ai_sdk_headers"],
)

cc_binary(
    name = "aisdk_retrieval.dll",
    srcs = [
        "src/in_memory_store.h",
        "src/sdk_internal.h",
        "src/retrieval.cc",
    ],
    defines = ["AISDK_BUILDING_DLL"],
    includes = ["include"],
    linkshared = True,
    deps = _COMMON_DEPS + _RETRIEVAL_DEPS + [
        ":ai_sdk_headers",
        "@com_google_absl//absl/container:flat_hash_map",
    ],
)

# Manual verification harness for the C++ prompt template fallback in
# litert_lm (prompt_template_noop.cc). Usage:
#   tpl_test.exe <template.jinja> <generic|plain>
cc_binary(
    name = "tpl_test.exe",
    srcs = ["tools/tpl_test.cc"],
    includes = ["include"],
    deps = [
        ":ai_sdk_headers",
        "@litert_lm//runtime/components:prompt_template",
        "@com_google_absl//absl/time",
        "@com_github_nlohmann_json//:json",
    ],
)
