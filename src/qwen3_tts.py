"""
Qwen3-TTS 12Hz 1.7B Base 模型核心（官方引擎：qwen-tts 包，PyTorch）

Qwen3TTS 应用使用阿里千问官方 qwen-tts 包（Apache-2.0）。该包钉死
transformers==4.57.3，与主环境（omnivoice 需要 transformers>=5.3.0）冲突，
因此本应用使用应用专用虚拟环境 runtime/.venv-qwen3tts（见 AGENTS.md 的 venv 约定）。

模型权重为 ModelScope 官方仓库 Qwen/Qwen3-TTS-12Hz-1.7B-Base（自包含：
config.json + model.safetensors + speech_tokenizer/ + tokenizer 资源），
从 ModelScope 匿名下载（免认证，见 ms.py），落盘工程目录
runtime/models/Qwen3-TTS-12Hz-1.7B-Base；也支持手工放置（runtime/config/apps/qwen3tts.json
的 model.local）。

推理走官方 Qwen3TTSModel.generate_voice_clone：参考音频零样本语音克隆。
有 ref_text 时走 ICL 模式（参考音频编码 + 参考文本共同作提示）；ref_text
缺失时自动回退 x_vector_only_mode（仅音色嵌入）。语言用官方全名
（"Chinese" 等；Auto = 模型自动判断）。生成参数对应官方 generate_config：
temperature / top_p / top_k / repetition_penalty（top_k=0 = 不传 = 官方默认）；
seed 经 torch.manual_seed 生效（-1 = 随机）。

长文本由官方引擎单次生成（12 Hz 码率，max_new_tokens 8192 约对应 11 分钟
音频），不做逐句拆分。
"""

from __future__ import annotations

import logging
import os

from .audiocpp import AudioResult
from .config import (
    Config,
    GEN_SEED,
    MODELS_DIR,
    QWEN3TTS_DO_SAMPLE,
    QWEN3TTS_MAX_NEW_TOKENS,
    QWEN3TTS_REPETITION_PENALTY,
    QWEN3TTS_SUBTALKER_DOSAMPLE,
    QWEN3TTS_SUBTALKER_TEMPERATURE,
    QWEN3TTS_SUBTALKER_TOP_K,
    QWEN3TTS_SUBTALKER_TOP_P,
    QWEN3TTS_TEMPERATURE,
    QWEN3TTS_TOP_K,
    QWEN3TTS_TOP_P,
    QWEN3TTS_X_VECTOR_ONLY,
    _to_bool,
)
from .models import (
    MODEL_LOCAL,
    MODEL_REPO,
)

# 进程级模型单例（worker 每任务一进程，退出即卸载）
_STATE: dict = {}

# 界面语言代码 → qwen-tts 认可的官方语言全名（模型 config 的
# codec_language_id 键）；表外值原样交给包校验，Auto/空 = 自动判断
_LANGUAGE_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
}


def _model_dir(logger: logging.Logger) -> str:
    """定位 Qwen3-TTS 模型目录：手工放置优先，否则从 ModelScope 匿名下载。

    配置缺 model 段（repo/local 为空）时回退内置仓库与默认落盘目录。
    """
    repo = MODEL_REPO or "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    base = os.path.basename(repo.rstrip("/"))
    local = MODEL_LOCAL or os.path.join(MODELS_DIR, base)
    if os.path.isfile(os.path.join(local, "config.json")):
        return local
    from . import ms
    target = os.path.join(MODELS_DIR, base)
    return ms.snapshot_download(repo, target, logger=logger)


def _resolve_device(device: str) -> str:
    """设备解析：auto/空 → cuda > mps > cpu；显式值原样使用。"""
    name = (device or "").strip().lower()
    if name not in ("", "auto"):
        return name
    import torch
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _dtype_of(device: str):
    """CUDA/XPU 用 fp16；MPS/CPU 用 fp32（MPS 半精度部分算子不稳定）。"""
    import torch
    if device.startswith(("cuda", "xpu")):
        return torch.float16
    return torch.float32


def _load_model(logger: logging.Logger, device: str):
    """加载官方 Qwen3TTSModel（进程内单例，按设备缓存）。"""
    from qwen_tts import Qwen3TTSModel

    if "model" in _STATE and _STATE.get("device") == device:
        return _STATE["model"]

    model_dir = _model_dir(logger)
    logger.info("加载 Qwen3-TTS 官方模型: %s（device=%s）…", model_dir, device)
    model = Qwen3TTSModel.from_pretrained(
        model_dir,
        device_map=device,
        dtype=_dtype_of(device),
    )
    _STATE.clear()
    _STATE.update({"model": model, "device": device})
    return model


def _pick(kwargs: dict, key: str, default):
    """取生成参数值：调用方 kwargs 优先；空值回退 config 顶部常量。"""
    v = kwargs.pop(key, None)
    if v is None or v == "":
        v = default
    return v


def generate(cfg: Config, logger: logging.Logger, **kwargs) -> AudioResult:
    """Qwen3-TTS 12Hz 1.7B Base 零样本语音克隆：ref_audio（+ref_text 可选）→ 音频。

    kwargs 支持：text / language / ref_audio / ref_text（可选，缺失时仅用
    音色嵌入）/ 生成参数（temperature / top_p / top_k / repetition_penalty /
    do_sample / max_new_tokens / subtalker_dosample / subtalker_top_k /
    subtalker_top_p / subtalker_temperature / x_vector_only / seed；
    kwargs 优先，缺省用 config.py 顶部常量；top_k=0 与空值 = 官方默认）。
    x_vector_only 开关打开时强制仅用音色嵌入；关闭时 ref_text 缺失自动开启。
    输出为官方采样率（24 kHz）单声道 float32。
    """
    import numpy as np

    text = kwargs.pop("text", "")
    language = kwargs.pop("language", None)
    ref_audio = kwargs.pop("ref_audio", None)
    ref_text = kwargs.pop("ref_text", None)
    if not ref_audio:
        raise ValueError("Qwen3-TTS 语音克隆需要 ref_audio（参考音频）")
    ref_audio = os.path.abspath(ref_audio)

    temperature = _pick(kwargs, "temperature", QWEN3TTS_TEMPERATURE)
    top_p = _pick(kwargs, "top_p", QWEN3TTS_TOP_P)
    top_k = _pick(kwargs, "top_k", QWEN3TTS_TOP_K)
    repetition_penalty = _pick(kwargs, "repetition_penalty",
                               QWEN3TTS_REPETITION_PENALTY)
    do_sample = _pick(kwargs, "do_sample", QWEN3TTS_DO_SAMPLE)
    max_new_tokens = _pick(kwargs, "max_new_tokens", QWEN3TTS_MAX_NEW_TOKENS)
    subtalker_dosample = _pick(kwargs, "subtalker_dosample",
                               QWEN3TTS_SUBTALKER_DOSAMPLE)
    subtalker_top_k = _pick(kwargs, "subtalker_top_k",
                            QWEN3TTS_SUBTALKER_TOP_K)
    subtalker_top_p = _pick(kwargs, "subtalker_top_p",
                            QWEN3TTS_SUBTALKER_TOP_P)
    subtalker_temperature = _pick(kwargs, "subtalker_temperature",
                                  QWEN3TTS_SUBTALKER_TEMPERATURE)
    x_vector_only = _pick(kwargs, "x_vector_only", QWEN3TTS_X_VECTOR_ONLY)
    seed = kwargs.pop("seed", None)

    ignored = set(kwargs)
    if ignored:
        logger.info("Qwen3-TTS 不支持以下生成参数，已忽略: %s",
                    ", ".join(sorted(str(x) for x in ignored)))

    device = _resolve_device(cfg.device)
    model = _load_model(logger, device)

    # 语言：界面代码 → 官方全名；Auto/空 = None（包内默认 "Auto"）
    lang = None
    if language and str(language).strip().lower() not in ("", "auto"):
        lang = _LANGUAGE_NAMES.get(str(language).strip().lower(),
                                   str(language).strip())

    # 生成参数：空值 / top_k=0 = 不传 = 官方 generate_config 默认
    gen_kwargs: dict = {}
    if temperature not in (None, ""):
        gen_kwargs["temperature"] = float(temperature)
    if top_p not in (None, ""):
        gen_kwargs["top_p"] = float(top_p)
    try:
        if top_k is not None and int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)
    except (TypeError, ValueError):
        pass
    if repetition_penalty not in (None, ""):
        gen_kwargs["repetition_penalty"] = float(repetition_penalty)
    if do_sample not in (None, ""):
        gen_kwargs["do_sample"] = _to_bool(do_sample)
    try:
        if max_new_tokens is not None and int(max_new_tokens) > 0:
            gen_kwargs["max_new_tokens"] = int(max_new_tokens)
    except (TypeError, ValueError):
        pass
    if subtalker_dosample not in (None, ""):
        gen_kwargs["subtalker_dosample"] = _to_bool(subtalker_dosample)
    try:
        if subtalker_top_k is not None and int(subtalker_top_k) > 0:
            gen_kwargs["subtalker_top_k"] = int(subtalker_top_k)
    except (TypeError, ValueError):
        pass
    if subtalker_top_p not in (None, ""):
        gen_kwargs["subtalker_top_p"] = float(subtalker_top_p)
    if subtalker_temperature not in (None, ""):
        gen_kwargs["subtalker_temperature"] = float(subtalker_temperature)

    # 种子：kwargs 优先（上方已取出）→ config 顶部常量；-1 = 随机（不设种子）
    if seed is None or seed == "":
        seed = GEN_SEED
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = -1
    if seed >= 0:
        import torch
        torch.manual_seed(seed)

    # 仅音色嵌入模式：开关打开时强制；关闭时 ref_text 缺失自动回退
    # （官方 ICL 模式要求 ref_text）
    x_vector_only = _to_bool(x_vector_only) or not ref_text
    if x_vector_only:
        logger.info("Qwen3-TTS 使用 x_vector_only 模式（仅音色嵌入）…")
    logger.info("Qwen3-TTS 合成中（device=%s, language=%s）…",
                device, lang or "Auto")
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=lang,
        ref_audio=ref_audio,
        ref_text=ref_text or None,
        x_vector_only_mode=x_vector_only,
        **gen_kwargs,
    )
    if not wavs or wavs[0] is None or len(wavs[0]) == 0:
        raise RuntimeError("Qwen3-TTS 未产出音频")
    audio = np.asarray(wavs[0], dtype="float32").reshape(-1)
    return AudioResult(audio=audio, sampling_rate=int(sr))