"""
audio-tools 核心配置加载器。

推理配置全部放在 `runtime/config/`：

- `runtime/config/apps/<id>.json`：每个应用的显示信息、模型、语言/设备列表、生成参数；
- `runtime/config/engine.json`：推理引擎、ASR、翻译引擎与长文本分块等共享设置；
- `runtime/config/hymt2_prompt.txt`：粤语翻译默认提示词。

本模块把这些 JSON 读成生成参数常量，同名环境变量在运行时覆盖（桌面后端会在
导入模型模块前把界面上的本次参数写成环境变量，因此仍然只有这一个设置源）。
模型与引擎的仓库/权重目录常量在 `src/models.py`；本文件只保留路径、设备探测与
日志压噪等基础逻辑。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    """环境变量取值：未设置或为空时用配置默认值。"""
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _to_bool(v: str) -> bool:
    """把字符串解析为布尔（1/true/yes/on → True，其余 → False）。"""
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return _to_bool(v)


def _load_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@dataclass
class Config:
    """一次任务运行期配置。"""

    tts_model: str = ""       # 当前应用的模型族；留空用 APP 配置
    device: str = ""          # 留空 = 引擎自动选择（cuda > mps > cpu）
    language: str = ""        # 语言提示；留空 = 自动判断
    ref_audio: str = ""
    ref_text: str = ""        # 参考音频转写文本；留空则用 SenseVoice 转写
    asr_model: str = ""       # 手工放置的 SenseVoice 模型目录（含 config.yaml）


# ── 项目内固定路径 ────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNTIME_DIR = os.path.join(_PROJECT_ROOT, "runtime")
CONFIG_DIR = os.path.join(RUNTIME_DIR, "config")
APPS_DIR = os.path.join(CONFIG_DIR, "apps")
VENDOR_DIR = os.path.join(RUNTIME_DIR, "vendor")
MODELS_DIR = os.path.join(RUNTIME_DIR, "models")     # 本地模型目录（gitignore）
TMP_DIR = os.path.join(RUNTIME_DIR, ".tmp")          # 运行期临时目录（gitignore）

# ── 当前应用与推理配置 ────────────────────────────────────
APP_ID = _env("AUDIOTOOLS_APP", "omnivoice")
APP = _load_json(os.path.join(APPS_DIR, f"{APP_ID}.json"))
ENGINE = _load_json(os.path.join(CONFIG_DIR, "engine.json"))


def _engine(section: str, key: str, default):
    value = ENGINE.get(section, {})
    if isinstance(value, dict):
        value = value.get(key, default)
    else:
        value = default
    return default if value is None else value


def _param(key: str, default):
    """当前应用参数默认值（界面参数优先由 backend 以环境变量覆盖）。"""
    for item in APP.get("parameters", []):
        if isinstance(item, dict) and item.get("key") == key:
            return item.get("default", default)
    return default


# ── 生成参数：读取当前应用 runtime/config/apps/<id>.json 的 parameters ──
# 桌面后端会先把界面本次值写成同名环境变量，再导入模型模块。
# 数值参数经 _env / _env_int / _env_float；开关（kind=bool）经 _env_bool；
# 文本参数（kind=text）经 _env。
OMNI_NUM_STEP = _env_int("OMNI_NUM_STEP", int(_param("num_step", 32)))
OMNI_GUIDANCE_SCALE = _env("OMNI_GUIDANCE_SCALE",
                           str(_param("guidance_scale", "2.0")))
OMNI_SENTENCE_GAP = _env("OMNI_SENTENCE_GAP",
                         str(_param("sentence_gap", "0.5")))
OMNI_SPEED = _env("OMNI_SPEED", str(_param("speed", "1.0")))
OMNI_T_SHIFT = _env("OMNI_T_SHIFT", str(_param("t_shift", "0.1")))
OMNI_LAYER_PENALTY_FACTOR = _env("OMNI_LAYER_PENALTY_FACTOR",
                                 str(_param("layer_penalty_factor", "5.0")))
OMNI_POSITION_TEMPERATURE = _env("OMNI_POSITION_TEMPERATURE",
                                 str(_param("position_temperature", "5.0")))
OMNI_CLASS_TEMPERATURE = _env("OMNI_CLASS_TEMPERATURE",
                              str(_param("class_temperature", "0.0")))
OMNI_DENOISE = _env_bool("OMNI_DENOISE", bool(_param("denoise", True)))
# 分段生成：官方长文本分块（audio_chunk_duration / audio_chunk_threshold）。
# chunk 关闭时整段文本单次生成，不再按时长分块。
OMNI_CHUNK = _env_bool("OMNI_CHUNK", bool(_param("chunk", True)))
OMNI_CHUNK_DURATION = _env("OMNI_CHUNK_DURATION",
                           str(_param("chunk_duration", "15.0")))
OMNI_CHUNK_THRESHOLD = _env("OMNI_CHUNK_THRESHOLD",
                            str(_param("chunk_threshold", "30.0")))
INDEXTTS_TOP_K = _env_int("INDEXTTS_TOP_K", int(_param("top_k", 30)))
INDEXTTS_TOP_P = _env("INDEXTTS_TOP_P", str(_param("top_p", "0.8")))
INDEXTTS_TEMPERATURE = _env("INDEXTTS_TEMPERATURE",
                            str(_param("temperature", "0.8")))
INDEXTTS_DO_SAMPLE = _env_bool("INDEXTTS_DO_SAMPLE",
                               bool(_param("do_sample", True)))
INDEXTTS_REPETITION_PENALTY = _env(
    "INDEXTTS_REPETITION_PENALTY", str(_param("repetition_penalty", "10.0")))
INDEXTTS_LENGTH_PENALTY = _env("INDEXTTS_LENGTH_PENALTY",
                               str(_param("length_penalty", "0.0")))
INDEXTTS_NUM_BEAMS = _env_int("INDEXTTS_NUM_BEAMS",
                              int(_param("num_beams", 3)))
INDEXTTS_MAX_MEL_TOKENS = _env_int("INDEXTTS_MAX_MEL_TOKENS",
                                   int(_param("max_mel_tokens", 1500)))
INDEXTTS_INTERVAL_SILENCE = _env_int(
    "INDEXTTS_INTERVAL_SILENCE", int(_param("interval_silence", 200)))
INDEXTTS_MAX_SEGMENT_TOKENS = _env_int(
    "INDEXTTS_MAX_SEGMENT_TOKENS",
    int(_param("max_text_tokens_per_segment", 120)))
INDEXTTS_DURATION_FACTOR = _env("INDEXTTS_DURATION_FACTOR",
                                str(_param("duration_factor", "1.0")))
INDEXTTS_MORE_SEGMENT_BEFORE = _env_int(
    "INDEXTTS_MORE_SEGMENT_BEFORE", int(_param("more_segment_before", 0)))
INDEXTTS_TEXT_NORMALIZATION = _env_bool(
    "INDEXTTS_TEXT_NORMALIZATION", bool(_param("text_normalization", True)))
INDEXTTS_USE_EMO_TEXT = _env_bool("INDEXTTS_USE_EMO_TEXT",
                                  bool(_param("use_emo_text", False)))
INDEXTTS_USE_RANDOM = _env_bool("INDEXTTS_USE_RANDOM",
                                bool(_param("use_random", False)))
INDEXTTS_EMO_TEXT = _env("INDEXTTS_EMO_TEXT", str(_param("emo_text", "")))
INDEXTTS_EMO_ALPHA = _env("INDEXTTS_EMO_ALPHA",
                          str(_param("emo_alpha", "1.0")))
QWEN3TTS_TEMPERATURE = _env("QWEN3TTS_TEMPERATURE",
                            str(_param("temperature", "0.9")))
QWEN3TTS_TOP_P = _env("QWEN3TTS_TOP_P", str(_param("top_p", "1.0")))
QWEN3TTS_TOP_K = _env_int("QWEN3TTS_TOP_K", int(_param("top_k", 50)))
QWEN3TTS_REPETITION_PENALTY = _env(
    "QWEN3TTS_REPETITION_PENALTY",
    str(_param("repetition_penalty", "1.05")))
QWEN3TTS_DO_SAMPLE = _env_bool("QWEN3TTS_DO_SAMPLE",
                               bool(_param("do_sample", True)))
QWEN3TTS_MAX_NEW_TOKENS = _env_int(
    "QWEN3TTS_MAX_NEW_TOKENS", int(_param("max_new_tokens", 8192)))
QWEN3TTS_SUBTALKER_DOSAMPLE = _env_bool(
    "QWEN3TTS_SUBTALKER_DOSAMPLE", bool(_param("subtalker_dosample", True)))
QWEN3TTS_SUBTALKER_TOP_K = _env_int("QWEN3TTS_SUBTALKER_TOP_K",
                                    int(_param("subtalker_top_k", 50)))
QWEN3TTS_SUBTALKER_TOP_P = _env("QWEN3TTS_SUBTALKER_TOP_P",
                                str(_param("subtalker_top_p", "1.0")))
QWEN3TTS_SUBTALKER_TEMPERATURE = _env(
    "QWEN3TTS_SUBTALKER_TEMPERATURE",
    str(_param("subtalker_temperature", "0.9")))
QWEN3TTS_X_VECTOR_ONLY = _env_bool("QWEN3TTS_X_VECTOR_ONLY",
                                   bool(_param("x_vector_only", False)))
# ── VoxCPM2（官方 voxcpm 包）：克隆参数对应官方 generate ─────
VOXCPM_CFG_VALUE = _env("VOXCPM_CFG_VALUE", str(_param("cfg_value", "2.0")))
VOXCPM_INFERENCE_TIMESTEPS = _env_int(
    "VOXCPM_INFERENCE_TIMESTEPS", int(_param("inference_timesteps", 10)))
VOXCPM_MAX_LEN = _env_int("VOXCPM_MAX_LEN", int(_param("max_len", 4096)))
VOXCPM_NORMALIZE = _env_bool("VOXCPM_NORMALIZE", bool(_param("normalize", False)))
VOXCPM_DENOISE = _env_bool("VOXCPM_DENOISE", bool(_param("denoise", False)))
GEN_SEED = _env_int("GEN_SEED", int(_param("seed", -1)))  # -1 = 随机

# ── Qwen3-ASR（转写应用）：官方 qwen-asr 包，应用专用 venv ───
QWEN3ASR_MAX_NEW_TOKENS = _env_int(
    "QWEN3ASR_MAX_NEW_TOKENS", int(_param("max_new_tokens", 1024)))
QWEN3ASR_CONTEXT = _env("QWEN3ASR_CONTEXT", str(_param("context", "")))
QWEN3ASR_MAX_BATCH = _env_int(
    "QWEN3ASR_MAX_BATCH", int(_param("max_inference_batch_size", 32)))

# ── Qwen-Audio-4-TTS（云端 API）：合成参数（模型定位见 models.py）──
QWEN4TTS_VOICE = _env("QWEN4TTS_VOICE", str(_param("voice", "longanhuan_v4")))
QWEN4TTS_SPEAKER_TIMBRE = _env("QWEN4TTS_SPEAKER_TIMBRE", str(_param("speaker_timbre", "")))
QWEN4TTS_SPEAKER_PROSODY = _env("QWEN4TTS_SPEAKER_PROSODY", str(_param("speaker_prosody", "")))
QWEN4TTS_SPEECH_MODE = _env("QWEN4TTS_SPEECH_MODE", str(_param("speech_mode", "prosody")))
QWEN4TTS_DURATION = _env_float("QWEN4TTS_DURATION", float(_param("duration", 0.0)))
QWEN4TTS_RATE = _env_float("QWEN4TTS_RATE", float(_param("rate", 1.0)))
QWEN4TTS_PITCH = _env_float("QWEN4TTS_PITCH", float(_param("pitch", 1.0)))
QWEN4TTS_VOLUME = _env_int("QWEN4TTS_VOLUME", int(_param("volume", 50)))
QWEN4TTS_SEED = _env_int("QWEN4TTS_SEED", int(_param("seed", 0)))
QWEN4TTS_FORMAT = _env("QWEN4TTS_FORMAT", str(_param("format", "wav")))
QWEN4TTS_SAMPLE_RATE = _env_int("QWEN4TTS_SAMPLE_RATE", int(_param("sample_rate", 24000)))
QWEN4TTS_ENABLE_SSML = _env_bool("QWEN4TTS_ENABLE_SSML", bool(_param("enable_ssml", False)))

# ── LLM 文案翻译：Hy-MT2 采样与输出参数（模型定位见 models.py）──
HYMT2_TEMPERATURE = _env("HYMT2_TEMPERATURE",
                         str(_param("temperature", "0.7")))
HYMT2_TOP_P = _env("HYMT2_TOP_P", str(_param("top_p", "0.6")))
HYMT2_TOP_K = _env_int("HYMT2_TOP_K", int(_param("top_k", 20)))
HYMT2_MIN_P = _env("HYMT2_MIN_P", str(_param("min_p", "0.05")))
HYMT2_REPETITION_PENALTY = _env(
    "HYMT2_REPETITION_PENALTY",
    str(_param("repetition_penalty", "1.05")))
HYMT2_MAX_TOKENS = _env_int("HYMT2_MAX_TOKENS",
                            int(_param("max_tokens", 4096)))
HYMT2_CHUNK_CHARS = _env_int("HYMT2_CHUNK_CHARS",
                             int(_param("chunk_chars", 1500)))
HYMT2_TIMEOUT = _env_int("HYMT2_TIMEOUT", 600)
HYMT2_DEVICE = _env("HYMT2_DEVICE", "")
HYMT2_SEED = _env_int("HYMT2_SEED", int(_param("seed", -1)))  # -1 = 随机
HYMT2_TRAD = _env_bool("HYMT2_TRAD", bool(_param("trad", True)))


# ── 设备检测（无 torch：纯平台探测 + 引擎能力）─────────────
def get_best_device() -> str:
    """自动检测最佳可用设备（cuda > xpu > mps > cpu）。

    audio.cpp 是独立 C++ 引擎，Python 侧不做 torch 探测；这里按平台给
    默认后端，用户可在界面或 config 显式覆盖（cuda / cpu）。
    - darwin + Apple Silicon → mps（audiocpp 映射 --backend metal）
    - 其余平台 → cpu（NVIDIA GPU 用户请显式设 DEVICE=cuda）
    """
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    if os.environ.get("DEVICE") in ("cuda", "xpu"):
        return os.environ["DEVICE"]
    return "cpu"


def _should_fallback_to_cpu(e: Exception, device: str) -> bool:
    """设备（GPU 后端）初始化失败是否应自动回退 CPU。"""
    if not device:
        return False
    if device in ("cuda", "mps", "xpu"):
        return isinstance(e, RuntimeError)
    return False


def _quiet_hf_logs() -> None:
    """把模型下载/加载相关第三方库的 INFO 日志压到 WARNING。"""
    for name in ("httpx", "httpcore", "huggingface_hub", "urllib3",
                 "filelock", "fsspec", "funasr", "modelscope", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)
