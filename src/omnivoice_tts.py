"""
OmniVoice 模型核心（官方引擎：omnivoice 包，PyTorch）

v4 抛弃 audio.cpp 统一引擎，改用 k2-fsa 官方 OmniVoice 实现（pip 包
omnivoice，PyTorch + transformers）。模型权重为官方 PyTorch 仓库
k2-fsa/OmniVoice（config.json + model.safetensors + audio_tokenizer/ 等），
从 ModelScope 匿名下载（免认证，见 ms.py），落盘工程目录 runtime/models/OmniVoice；
也支持手工放置（runtime/config/apps/omnivoice.json 的 model.local）。

只做语音克隆（ref_audio + ref_text 必填）；声音设计（instruct）不在本版
范围。生成参数对应官方 OmniVoiceGenerationConfig 与 generate() 入参：
num_step（扩散步数）、guidance_scale（引导强度）、t_shift、
layer_penalty_factor、position_temperature、class_temperature、denoise
（去噪开关）、speed（语速因子）、sentence_gap（句间静音秒数）。
官方可选文本规范化 normalize_text 依赖 WeTextProcessing（pynini 无
Apple Silicon wheel），本版不暴露。

多句文本按句末标点（。！？!?；;）拆成单句逐句合成：每句单独走官方短文本
路径（不触发官方内部分块），参考音频只编码一次（voice_clone_prompt 复用），
去掉首尾静音后按 sentence_gap 拼接。句间停顿因此确定可控，避免长文本整体
合成时官方分块边界与模型断句不稳定造成的连读、错断。分段生成开关 chunk
关闭时改走整段单次生成，长文本由官方 audio_chunk_duration /
audio_chunk_threshold 自动分块（界面"分段生成"与"分块时长/阈值"参数）。
"""

from __future__ import annotations

import logging
import os

from .audiocpp import AudioResult
from .config import (
    Config,
    MODELS_DIR,
    OMNI_CHUNK,
    OMNI_CHUNK_DURATION,
    OMNI_CHUNK_THRESHOLD,
    OMNI_CLASS_TEMPERATURE,
    OMNI_DENOISE,
    OMNI_GUIDANCE_SCALE,
    OMNI_LAYER_PENALTY_FACTOR,
    OMNI_NUM_STEP,
    OMNI_POSITION_TEMPERATURE,
    OMNI_SENTENCE_GAP,
    OMNI_SPEED,
    OMNI_T_SHIFT,
    _to_bool,
)
from .models import (
    MODEL_LOCAL,
    MODEL_REPO,
)

# 句末标点：其后断句；标点保留在前句末尾
_SENTENCE_END = "。！？!?；;"

# 进程级模型单例（worker 每任务一进程，退出即卸载）
_STATE: dict = {}


def _model_dir(logger: logging.Logger) -> str:
    """定位 OmniVoice 模型目录：手工放置优先，否则从 ModelScope 匿名下载。

    配置缺 model 段（repo/local 为空）时回退内置仓库与默认落盘目录，
    保证手写最小配置也能运行。
    """
    repo = MODEL_REPO or "k2-fsa/OmniVoice"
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
    """加载官方 OmniVoice（进程内单例，按设备缓存）。"""
    from omnivoice import OmniVoice

    if "model" in _STATE and _STATE.get("device") == device:
        return _STATE["model"]

    model_dir = _model_dir(logger)
    logger.info("加载 OmniVoice 官方模型: %s（device=%s）…", model_dir, device)
    model = OmniVoice.from_pretrained(
        model_dir,
        device_map=device,
        dtype=_dtype_of(device),
    )
    _STATE.clear()
    _STATE.update({"model": model, "device": device})
    return model


def _split_sentences(text: str) -> list[str]:
    """按句末标点拆分文本；无句末标点的部分整体保留（交给官方内部处理）。"""
    parts: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in _SENTENCE_END:
            parts.append("".join(buf))
            buf = []
    if buf:
        parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def _trim_edges(audio, sr: int, margin_sec: float = 0.02):
    """按能量裁掉首尾静音，保留少量余量（相对峰值 -40 dB）。"""
    import numpy as np

    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 1e-6:
        return audio[:1]
    frame = max(1, int(0.01 * sr))
    n = audio.size // frame
    if n < 1:
        return audio
    rms = np.sqrt(np.mean(np.square(audio[: n * frame].reshape(n, frame)),
                          axis=1))
    voiced = np.flatnonzero(rms > peak * 0.01)
    if voiced.size == 0:
        return audio
    keep = int(margin_sec * sr)
    a = max(0, int(voiced[0]) * frame - keep)
    b = min(audio.size, (int(voiced[-1]) + 1) * frame + keep)
    return audio[a:b]


def _edge_fade(audio, sr: int, ms: float = 10.0):
    """句首句尾加极短淡入淡出，避免拼接处爆音。"""
    import numpy as np

    n = int(ms * 0.001 * sr)
    if n <= 0 or audio.size < 2 * n:
        return audio
    audio = audio.copy()
    audio[:n] *= np.linspace(0.0, 1.0, n, dtype=audio.dtype)
    audio[-n:] *= np.linspace(1.0, 0.0, n, dtype=audio.dtype)
    return audio


def _pick(kwargs: dict, key: str, default):
    """取生成参数值：调用方 kwargs 优先；空值回退 config 顶部常量。"""
    v = kwargs.pop(key, None)
    if v is None or v == "":
        v = default
    return v


def generate(cfg: Config, logger: logging.Logger, **kwargs) -> AudioResult:
    """OmniVoice 语音克隆：ref_audio + ref_text → 音频（官方 generate）。

    分段生成开关 chunk：打开（默认）时多句文本按句拆分逐句合成，句间插入
    sentence_gap 秒静音（见模块 docstring）；关闭时整段文本一次性交给官方
    generate，长文本由官方按 chunk_duration / chunk_threshold 自动分块。
    kwargs 支持：text / language / ref_audio / ref_text / 生成参数
    （num_step / guidance_scale / t_shift / layer_penalty_factor /
    position_temperature / class_temperature / denoise / speed /
    sentence_gap / chunk / chunk_duration / chunk_threshold，
    kwargs 优先，缺省用 config.py 顶部常量）。
    输出为官方采样率（24 kHz）单声道 float32。
    """
    import numpy as np

    text = kwargs.pop("text", "")
    language = kwargs.pop("language", None)
    ref_audio = kwargs.pop("ref_audio", None)
    ref_text = kwargs.pop("ref_text", None)
    if not ref_audio or not ref_text:
        raise ValueError(
            "OmniVoice 语音克隆需要 ref_audio 与 ref_text"
            "（参考音频转写文本；桌面应用会自动用 SenseVoice 转写）")

    num_step = _pick(kwargs, "num_step", OMNI_NUM_STEP)
    guidance = _pick(kwargs, "guidance_scale", OMNI_GUIDANCE_SCALE)
    t_shift = _pick(kwargs, "t_shift", OMNI_T_SHIFT)
    layer_penalty = _pick(kwargs, "layer_penalty_factor",
                          OMNI_LAYER_PENALTY_FACTOR)
    position_temperature = _pick(kwargs, "position_temperature",
                                 OMNI_POSITION_TEMPERATURE)
    class_temperature = _pick(kwargs, "class_temperature",
                              OMNI_CLASS_TEMPERATURE)
    denoise = _pick(kwargs, "denoise", OMNI_DENOISE)
    speed = _pick(kwargs, "speed", OMNI_SPEED)
    sentence_gap = _pick(kwargs, "sentence_gap", OMNI_SENTENCE_GAP)
    chunk = _pick(kwargs, "chunk", OMNI_CHUNK)
    chunk_duration = _pick(kwargs, "chunk_duration", OMNI_CHUNK_DURATION)
    chunk_threshold = _pick(kwargs, "chunk_threshold", OMNI_CHUNK_THRESHOLD)

    ignored = set(kwargs)
    if ignored:
        logger.info("OmniVoice 不支持以下生成参数，已忽略: %s",
                    ", ".join(sorted(str(x) for x in ignored)))

    device = _resolve_device(cfg.device)
    model = _load_model(logger, device)

    num_step = int(num_step)
    guidance = float(guidance)
    gap = max(0.0, float(sentence_gap))
    speed = float(speed)

    # 官方 GenerationConfig 扩展字段（generate 内部 from_dict 只认合法键）
    extra: dict = {
        "t_shift": float(t_shift),
        "layer_penalty_factor": float(layer_penalty),
        "position_temperature": float(position_temperature),
        "class_temperature": float(class_temperature),
        "denoise": _to_bool(denoise),
    }

    lang = None
    if language and str(language).strip().lower() not in ("", "auto"):
        lang = str(language).strip()

    # 分段生成：chunk 关闭时整段文本单次生成（长文本由官方分块参数处理）
    if not _to_bool(chunk):
        logger.info("OmniVoice 合成中（整段生成，num_step=%s, guidance_scale=%s, "
                    "speed=%s）…", num_step, guidance, speed)
        audios = model.generate(
            text=text,
            language=lang,
            ref_audio=os.path.abspath(ref_audio),
            ref_text=ref_text,
            num_step=num_step,
            guidance_scale=guidance,
            speed=speed,
            audio_chunk_duration=float(chunk_duration),
            audio_chunk_threshold=float(chunk_threshold),
            **extra,
        )
        if not audios or audios[0] is None or len(audios[0]) == 0:
            raise RuntimeError("OmniVoice 未产出音频")
        audio = np.asarray(audios[0], dtype="float32").reshape(-1)
        return AudioResult(audio=audio, sampling_rate=int(model.sampling_rate))

    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        # 单句（或无句末标点）：保持官方单次生成路径
        sentences = [text]

    if len(sentences) == 1:
        logger.info("OmniVoice 合成中（num_step=%s, guidance_scale=%s, "
                    "speed=%s）…", num_step, guidance, speed)
        audios = model.generate(
            text=text,
            language=lang,
            ref_audio=os.path.abspath(ref_audio),
            ref_text=ref_text,
            num_step=num_step,
            guidance_scale=guidance,
            speed=speed,
            audio_chunk_duration=float(chunk_duration),
            audio_chunk_threshold=float(chunk_threshold),
            **extra,
        )
        if not audios or audios[0] is None or len(audios[0]) == 0:
            raise RuntimeError("OmniVoice 未产出音频")
        audio = np.asarray(audios[0], dtype="float32").reshape(-1)
        return AudioResult(audio=audio, sampling_rate=int(model.sampling_rate))

    # 多句：参考音频只编码一次，逐句合成后按句间静音拼接
    logger.info("OmniVoice 按句合成（%d 句，num_step=%s, guidance_scale=%s, "
                "speed=%s，句间静音 %.2f 秒）…",
                len(sentences), num_step, guidance, speed, gap)
    prompt = model.create_voice_clone_prompt(
        ref_audio=os.path.abspath(ref_audio), ref_text=ref_text)
    sr = int(model.sampling_rate)
    gap_n = int(gap * sr)
    lead_n = int(0.1 * sr)
    pieces: list = [np.zeros(lead_n, dtype=np.float32)]
    for i, sent in enumerate(sentences, 1):
        logger.info("第 %d/%d 句合成中：%s", i, len(sentences),
                    sent[:20] + ("…" if len(sent) > 20 else ""))
        audios = model.generate(
            text=sent,
            language=lang,
            voice_clone_prompt=prompt,
            num_step=num_step,
            guidance_scale=guidance,
            speed=speed,
            postprocess_output=True,
            pad_duration=0.0,
            fade_duration=0.0,
            audio_chunk_duration=float(chunk_duration),
            audio_chunk_threshold=float(chunk_threshold),
            **extra,
        )
        if not audios or audios[0] is None or len(audios[0]) == 0:
            raise RuntimeError(f"OmniVoice 第 {i}/{len(sentences)} 句未产出音频")
        seg = np.asarray(audios[0], dtype="float32").reshape(-1)
        if len(pieces) > 1 and gap_n > 0:
            pieces.append(np.zeros(gap_n, dtype=np.float32))
        pieces.append(_edge_fade(_trim_edges(seg, sr), sr))
    pieces.append(np.zeros(lead_n, dtype=np.float32))
    audio = np.concatenate(pieces)
    return AudioResult(audio=audio, sampling_rate=sr)