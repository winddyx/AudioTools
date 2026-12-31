"""
Qwen3-ASR 语音转写核心（官方引擎：qwen-asr 包，PyTorch）

Qwen3ASR 应用使用阿里千问官方 qwen-asr 包（Apache-2.0）。该包钉死
transformers==4.57.6，与主环境（omnivoice 需要 transformers>=5.3.0）冲突，
因此本应用使用应用专用虚拟环境 runtime/.venv-qwen3asr（见 AGENTS.md 的 venv 约定）。

模型权重为 ModelScope 官方仓库 Qwen/Qwen3-ASR-1.7B，从 ModelScope 匿名下载
（免认证，见 ms.py），落盘工程目录 runtime/models/Qwen3-ASR-1.7B；也支持手工放置
（runtime/config/apps/qwen3asr.json 的 model.local）。

推理走官方 Qwen3ASRModel：transcribe() 接受本地音频路径，自动识别语种或按
语言名强制语种，返回语种 + 文本；长音频由包内自动分块（单块上限 20 分钟）
并拼接文本。界面参数 max_new_tokens 限制单次生成长度。
"""

from __future__ import annotations

import logging
import os

from .config import (
    Config,
    MODELS_DIR,
    QWEN3ASR_CONTEXT,
    QWEN3ASR_MAX_BATCH,
    QWEN3ASR_MAX_NEW_TOKENS,
)
from .models import (
    MODEL_LOCAL,
    MODEL_REPO,
)

# 进程级模型单例（worker 每任务一进程，退出即卸载）
_STATE: dict = {}

# 界面语言代码 → qwen-asr 认可的官方语言全名；表外值原样交给包做规范化校验
_LANGUAGE_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "ar": "Arabic",
    "id": "Indonesian",
    "it": "Italian",
    "th": "Thai",
    "vi": "Vietnamese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "hu": "Hungarian",
    "mk": "Macedonian",
    "ro": "Romanian",
}


def _import_qwen_asr():
    """导入官方 qwen-asr 包；缺包时给出专用 venv 的创建命令。"""
    try:
        from qwen_asr import Qwen3ASRModel
    except ImportError as exc:
        raise ImportError(
            "缺少 qwen-asr 包。Qwen3ASR 应用使用应用专用虚拟环境 "
            "runtime/.venv-qwen3asr；请在工程目录执行：\n"
            "  uv venv runtime/.venv-qwen3asr\n"
            "  uv pip install --python runtime/.venv-qwen3asr/bin/python qwen-asr torch"
        ) from exc
    return Qwen3ASRModel


def _model_dir(logger: logging.Logger) -> str:
    """定位 Qwen3-ASR 模型目录：手工放置优先，否则从 ModelScope 匿名下载。

    配置缺 model 段（repo/local 为空）时回退内置仓库与默认落盘目录。
    """
    repo = MODEL_REPO or "Qwen/Qwen3-ASR-1.7B"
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
    """CUDA/XPU 用 bf16（官方 dtype）；MPS/CPU 用 fp32。"""
    import torch
    if device.startswith(("cuda", "xpu")):
        return torch.bfloat16
    return torch.float32


def _load_model(logger: logging.Logger, device: str, max_new_tokens: int,
                max_batch: int):
    """加载官方 Qwen3-ASR（进程内单例，按设备缓存）。"""
    Qwen3ASRModel = _import_qwen_asr()
    if ("model" in _STATE and _STATE.get("device") == device
            and _STATE.get("max_batch") == max_batch):
        return _STATE["model"]

    model_dir = _model_dir(logger)
    logger.info("加载 Qwen3-ASR 官方模型: %s（device=%s）…", model_dir, device)
    model = Qwen3ASRModel.from_pretrained(
        model_dir,
        device_map=device,
        dtype=_dtype_of(device),
        max_new_tokens=max_new_tokens,
        max_inference_batch_size=max_batch,
    )
    _STATE.clear()
    _STATE.update({"model": model, "device": device, "max_batch": max_batch})
    return model


def _language_name(language) -> str | None:
    """界面语言（代码或全名）→ 官方全名；Auto/空 → None（自动识别）。"""
    text = str(language or "").strip()
    if not text or text.lower() == "auto":
        return None
    return _LANGUAGE_NAMES.get(text.lower(), text)


def transcribe(cfg: Config, logger: logging.Logger, **kwargs) -> tuple[str, str]:
    """Qwen3-ASR 转写：音频 → (识别语种, 文本)。

    kwargs 支持：language（代码或全名，空 = 自动识别）/ max_new_tokens /
    context（上下文偏置文本，提升专有名词与领域词识别）/
    max_inference_batch_size（推理批大小，小值可避免显存不足）。
    GPU 后端运行失败时自动回退 CPU 重试一次。
    """
    ref_audio = cfg.ref_audio
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("请提供有效的音频文件")

    language = _language_name(kwargs.pop("language", None))
    max_new_tokens = kwargs.pop("max_new_tokens", None)
    context = kwargs.pop("context", None)
    max_batch = kwargs.pop("max_inference_batch_size", None)
    if kwargs:
        logger.info("Qwen3-ASR 不支持以下参数，已忽略: %s",
                    ", ".join(sorted(str(x) for x in kwargs)))
    max_new_tokens = (QWEN3ASR_MAX_NEW_TOKENS if max_new_tokens is None
                      else int(max_new_tokens))
    if context is None or context == "":
        context = QWEN3ASR_CONTEXT
    context = str(context or "").strip()
    max_batch = (QWEN3ASR_MAX_BATCH if max_batch is None
                 else int(max_batch))

    device = _resolve_device(cfg.device)
    model = _load_model(logger, device, max_new_tokens, max_batch)

    logger.info("转写中（Qwen3-ASR-1.7B 官方 qwen-asr，language=%s）…",
                language or "auto")
    if context:
        logger.info("上下文偏置: %s", context[:60] + ("…" if len(context) > 60 else ""))
    try:
        results = model.transcribe(audio=ref_audio, language=language,
                                   context=context or "")
    except RuntimeError as exc:
        if device == "cpu":
            raise
        from .config import _should_fallback_to_cpu
        if not _should_fallback_to_cpu(exc, device):
            raise
        logger.warning("device=%s 转写失败（%s），回退 CPU 重试 …", device, exc)
        _STATE.clear()
        model = _load_model(logger, "cpu", max_new_tokens, max_batch)
        results = model.transcribe(audio=ref_audio, language=language,
                                   context=context or "")

    if not results:
        raise RuntimeError("Qwen3-ASR 未产出结果")
    result = results[0]
    text = (result.text or "").strip()
    detected = (result.language or "").strip()
    logger.info("识别语言: %s", detected or language or "未知")
    logger.info("转写结果: %s", text)
    return detected or (language or ""), text