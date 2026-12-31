"""
SenseVoice-Small ASR 核心（官方引擎：funasr，PyTorch）

v4 抛弃 audio.cpp sense_asr 族，改用 FunAudioLLM 官方实现（pip 包 funasr）。
模型权重为官方仓库 iic/SenseVoiceSmall（model.pt + am.mvn + tokens.json +
config.yaml 等），从 ModelScope 匿名下载（免认证，见 ms.py），落盘工程目录
runtime/models/SenseVoiceSmall；也支持手工放置（runtime/config/engine.json 的 asr.local 或
ASR_LOCAL 环境变量）。

供语音克隆参考音频转写与 transcribe op 共用。参考音频较短（<30 s），不挂
VAD；音频自动重采样为 16 kHz mono（funasr 前端要求）；输出经
rich_transcription_postprocess 去掉 <|lang|>/<|emotion|>/<|event|> 标签，
use_itn 保留标点与文本正则化。
"""

from __future__ import annotations

import logging
import os
import tempfile

from .config import (
    Config,
    MODELS_DIR,
    TMP_DIR,
)
from .models import (
    ASR_LOCAL,
    ASR_REPO,
)

# 进程级 ASR 模型单例（key: 已解析设备；worker 每任务一进程）
_STATE: dict = {}


def _model_dir(logger: logging.Logger) -> str:
    """定位 SenseVoice 模型目录：手工放置优先，否则从 ModelScope 匿名下载。"""
    candidates = []
    if ASR_LOCAL:
        candidates.append(ASR_LOCAL)
    candidates.append(os.path.join(MODELS_DIR, os.path.basename(ASR_REPO.rstrip("/"))))
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "config.yaml")):
            return cand
    from . import ms
    target = candidates[-1]
    return ms.snapshot_download(ASR_REPO, target, logger=logger)


def _resolve_device(device: str) -> str:
    """设备解析：auto/空 → cuda > cpu（SenseVoice 体量小，MPS 算子支持
    不完整，auto 不走 MPS）；显式值原样使用。"""
    name = (device or "").strip().lower()
    if name not in ("", "auto"):
        return name
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _to_16k_mono(src: str, dst: str) -> None:
    """把任意采样率/声道 WAV 转成 16 kHz mono（线性重采样，纯 numpy）。"""
    import numpy as np
    import soundfile as sf
    data, sr = sf.read(src, dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    data = data[:, 0]
    if sr != 16000 and len(data):
        # 线性插值重采样到 16 kHz（音频较短，成本可忽略）
        n_out = int(round(len(data) * 16000 / sr))
        x_old = np.linspace(0.0, 1.0, len(data))
        x_new = np.linspace(0.0, 1.0, n_out)
        data = np.interp(x_new, x_old, data).astype("float32")
    sf.write(dst, data, 16000)


def _get_model(logger: logging.Logger, device: str,
               model_dir: str | None = None):
    """加载官方 SenseVoice（funasr AutoModel，进程内按设备单例）。

    device 显式指定时 funasr 会自动处理不可用回退；disable_update 跳过
    版本检查，disable_pbar 关闭进度条（日志经 NDJSON 转发，不适合进度条）。
    """
    if "model" in _STATE and _STATE.get("device") == device:
        return _STATE["model"]

    from funasr import AutoModel

    model_dir = model_dir or _model_dir(logger)
    logger.info("加载 SenseVoice 官方模型: %s（device=%s）…", model_dir, device)
    model = AutoModel(model=model_dir, device=device,
                      disable_update=True, disable_pbar=True)
    _STATE.clear()
    _STATE.update({"model": model, "device": device})
    return model


def _transcribe_ref(cfg: Config, logger: logging.Logger) -> str:
    """用官方 SenseVoice（funasr）转写参考音频，返回纯文本。

    - 供 transcribe op 与 TTS 语音克隆路径共用；
    - 手工指定的 asr_model 目录（含 config.yaml）优先；
    - 音频自动重采样为 16 kHz mono；
    - GPU 后端运行失败时自动回退 CPU 重试一次。
    """
    if not cfg.ref_audio or not os.path.isfile(cfg.ref_audio):
        # 抛异常而非 sys.exit：桌面后端在 worker 进程内调用本函数，
        # 由 backend.main() 统一转成 error 事件。
        raise ValueError(
            "请提供有效的参考音频文件")

    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    # 手工指定的模型目录（含 config.yaml）优先于自动定位/下载
    if cfg.asr_model and os.path.isfile(os.path.join(cfg.asr_model, "config.yaml")):
        model_dir = os.path.abspath(cfg.asr_model)
    else:
        model_dir = _model_dir(logger)

    device = _resolve_device(cfg.device)
    model = _get_model(logger, device, model_dir)

    ensure_tmp_dir()
    fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="asr-16k-", dir=TMP_DIR)
    os.close(fd)
    try:
        logger.info("音频重采样 16 kHz mono …")
        _to_16k_mono(cfg.ref_audio, tmp_wav)
        logger.info("转写中（SenseVoice-Small 官方 funasr）…")
        try:
            res = model.generate(input=tmp_wav, cache={},
                                 language="auto", use_itn=True)
        except RuntimeError as exc:
            if device == "cpu":
                raise
            from .config import _should_fallback_to_cpu
            if not _should_fallback_to_cpu(exc, device):
                raise
            logger.warning("device=%s 转写失败（%s），回退 CPU 重试 …", device, exc)
            _STATE.clear()
            model = _get_model(logger, "cpu", model_dir)
            res = model.generate(input=tmp_wav, cache={},
                                 language="auto", use_itn=True)
        text = rich_transcription_postprocess(res[0]["text"]) if res else ""
        logger.info("参考文本: %s", text)
        return text
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass


def ensure_tmp_dir() -> None:
    os.makedirs(TMP_DIR, exist_ok=True)