"""全局模型配置：各引擎的模型仓库、权重目录与构建参数。

配置源仍是 `runtime/config/apps/<id>.json` 与 `runtime/config/engine.json`，
由 `src/config.py` 读取；本模块只把与模型 / 引擎定位相关的常量集中导出，
同名环境变量在导入时覆盖。推理与生成参数留在 `src/config.py`。
"""

from __future__ import annotations

import os

from .config import (
    APP,
    CONFIG_DIR,
    ENGINE,
    RUNTIME_DIR,
    _PROJECT_ROOT,
    _engine,
    _env,
    _env_bool,
    _env_int,
    _param,
)

# ── 当前应用模型：各应用只用自己的模型 ─────────────────────
TTS_MODEL = str(APP.get("model", {}).get("family", "omnivoice") or "omnivoice")
_MODEL = APP.get("model", {}) if isinstance(APP.get("model"), dict) else {}
MODEL_FAMILY = str(_MODEL.get("family", TTS_MODEL) or TTS_MODEL)
MODEL_LABEL = str(_MODEL.get("label", MODEL_FAMILY))
MODEL_REPO = str(_MODEL.get("repo", "") or "")
MODEL_FILE = str(_MODEL.get("file", "") or "")
MODEL_LOCAL = str(_MODEL.get("local", "") or "")
if MODEL_LOCAL and not os.path.isabs(MODEL_LOCAL):
    MODEL_LOCAL = os.path.join(_PROJECT_ROOT, MODEL_LOCAL)

# ── 参考音频转写：SenseVoice-Small（官方 funasr）───────────
ASR_REPO = _env("ASR_REPO", str(_engine("asr", "repo", "iic/SenseVoiceSmall")))
ASR_LOCAL = _env("ASR_LOCAL", str(_engine("asr", "local", "")))
if ASR_LOCAL and not os.path.isabs(ASR_LOCAL):
    ASR_LOCAL = os.path.join(_PROJECT_ROOT, ASR_LOCAL)

# ── Qwen-Audio-4-TTS（千问AI平台云端 API，无本地权重）────────
QWEN4TTS_MODEL = _env("QWEN4TTS_MODEL", "qwen-audio-4-tts")
CLOUD_TTS_MODELS = ("qwen_audio_4_tts", "qwenaudio4", "qwen4tts")
QWEN4TTS_REGION = _env("QWEN4TTS_REGION", str(_param("region", "cn-beijing")))
QWEN4TTS_API_BASE = _env("QWEN4TTS_API_BASE", "")
QWEN4TTS_SECRET_FILE = _env(
    "QWEN4TTS_SECRET_FILE", os.path.join(RUNTIME_DIR, ".local", "qwenaudio4.json"))
QWEN4TTS_VOICE_CACHE = os.path.join(
    RUNTIME_DIR, ".local", "qwen4tts_voices.json")

# ── 翻译模型：Hy-MT2-1.8B（llama.cpp 子进程）───────────────
HYMT2_REPO = _env("HYMT2_REPO", MODEL_REPO or "tencent/Hy-MT2-1.8B-GGUF")
HYMT2_FILE = _env("HYMT2_FILE", MODEL_FILE or "Hy-MT2-1.8B-Q8_0.gguf")
HYMT2_LOCAL = _env("HYMT2_LOCAL", MODEL_LOCAL)
HYMT2_PROMPT_FILE = _env(
    "HYMT2_PROMPT_FILE", os.path.join(CONFIG_DIR, "hymt2_prompt.txt"))

# ── llama.cpp（翻译引擎）──────────────────────────────────
LLAMA_CLI = _env("LLAMA_CLI", str(_engine("llama", "cli", "")))
LLAMA_REPO = _env("LLAMA_REPO",
                  str(_engine("llama", "repo",
                              "https://github.com/ggml-org/llama.cpp.git")))
LLAMA_REF = _env("LLAMA_REF", str(_engine("llama", "ref", "master")))
LLAMA_BUILD_ARGS = _env("LLAMA_BUILD_ARGS",
                        str(_engine("llama", "build_args", "")))
LLAMA_DEBUG = _env_bool("LLAMA_DEBUG", bool(_engine("llama", "debug", False)))

# ── audio.cpp 引擎（现已无应用使用，仅保留兼容）─────────────
AUDIOCPP_REPO = _env("AUDIOCPP_REPO",
                     str(_engine("audiocpp", "repo",
                                 "https://github.com/0xShug0/audio.cpp.git")))
AUDIOCPP_REF = _env("AUDIOCPP_REF", str(_engine("audiocpp", "ref", "main")))
AUDIOCPP_BIN = _env("AUDIOCPP_BIN", str(_engine("audiocpp", "bin", "")))
AUDIOCPP_SRC = _env("AUDIOCPP_SRC", str(_engine("audiocpp", "src", "")))
AUDIOCPP_BUILD_ARGS = _env("AUDIOCPP_BUILD_ARGS",
                           str(_engine("audiocpp", "build_args", "")))
AUDIOCPP_DEBUG = _env_bool("AUDIOCPP_DEBUG",
                           bool(_engine("audiocpp", "debug", False)))
TEXT_CHUNK_SIZE = _env_int("TEXT_CHUNK_SIZE",
                           int(_engine("chunk", "size", 160)))
TEXT_CHUNK_MODE = _env("TEXT_CHUNK_MODE", str(_engine("chunk", "mode", "")))
