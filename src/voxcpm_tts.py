"""
VoxCPM2 模型核心（官方引擎：voxcpm 包，PyTorch）

VoxCPM 应用使用 OpenBMB 官方 voxcpm 包（Apache-2.0）。该包依赖面较大
（gradio / datasets / librosa 等）且官方要求 Python >=3.10（<3.13），
因此本应用使用应用专用虚拟环境 runtime/.venv-voxcpm（见 AGENTS.md 的 venv 约定）。

模型权重为 ModelScope 官方仓库 OpenBMB/VoxCPM2（2B 参数、30 种语言 +
9 种中文方言、48kHz 输出），从 ModelScope 匿名下载（免认证，见 ms.py），
落盘工程目录 runtime/models/VoxCPM2；也支持手工放置（runtime/config/apps/voxcpm.json
的 model.local）。

推理走官方 VoxCPM.generate，两种克隆模式：
- 有 ref_text：参考续写 + 参考音色隔离同时启用（极致克隆，相似度最高，
  官方建议同一段音频同时作 prompt 与 reference）；
- 无 ref_text：仅参考音色隔离（可控克隆；待合成文本开头可用括号写风格
  指令，如 "(稍快一点，欢快的语气)…"）。
语言由模型按文本自动判断（30 种语言），界面不提供语言选择。生成参数对应
官方 generate：cfg_value / inference_timesteps / max_len / normalize /
denoise；官方包 2.0.3 的 generate 无 seed 参数，seed 在生成前经
torch.manual_seed 生效（-1 = 随机）。

不暴露的官方参数（流水线内部或官方演示默认关闭）：min_len 与
retry_badcase*（质量护栏）、streaming（一次性 worker 整段写盘）、
language（模型自动判断）、trim_silence_vad（模型内部）；optimize 为
torch.compile 开关（仅 CUDA 生效），核心按设备自动决定。denoise 打开时
按需加载 ZipEnhancer 去噪模型（ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base，
缓存收在工程 runtime/.tmp/modelscope），关闭时不加载。
"""

from __future__ import annotations

import logging
import os

from .audiocpp import AudioResult
from .config import (
    Config,
    GEN_SEED,
    MODELS_DIR,
    VOXCPM_CFG_VALUE,
    VOXCPM_DENOISE,
    VOXCPM_INFERENCE_TIMESTEPS,
    VOXCPM_MAX_LEN,
    VOXCPM_NORMALIZE,
    _to_bool,
)
from .models import (
    MODEL_LOCAL,
    MODEL_REPO,
)

# 进程级模型单例（worker 每任务一进程，退出即卸载）
_STATE: dict = {}

# 参考音频去噪模型（ModelScope 匿名下载；denoise 打开时才加载）
_DENOISE_REPO = "iic/speech_zipenhancer_ans_multiloss_16k_base"


def _model_dir(logger: logging.Logger) -> str:
    """定位 VoxCPM2 模型目录：手工放置优先，否则从 ModelScope 匿名下载。

    配置缺 model 段（repo/local 为空）时回退内置仓库与默认落盘目录。
    """
    repo = MODEL_REPO or "OpenBMB/VoxCPM2"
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


def _load_model(logger: logging.Logger, device: str):
    """加载官方 VoxCPM（进程内单例，按设备缓存）。

    optimize（torch.compile）仅 CUDA 生效；其余设备关闭以省去预热与告警。
    """
    from voxcpm import VoxCPM

    if "model" in _STATE and _STATE.get("device") == device:
        return _STATE["model"]

    model_dir = _model_dir(logger)
    logger.info("加载 VoxCPM2 官方模型: %s（device=%s）…", model_dir, device)
    model = VoxCPM.from_pretrained(
        model_dir,
        load_denoiser=False,
        optimize=device.startswith("cuda"),
        device=device,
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
    """VoxCPM2 语音克隆：ref_audio（+ref_text 可选）→ 48kHz 音频。

    kwargs 支持：text / language（忽略，模型自动判断）/ ref_audio /
    ref_text（可选，缺失时仅用参考音色隔离）/ 生成参数（cfg_value /
    inference_timesteps / max_len / normalize / denoise / seed；kwargs 优先，
    缺省用 config.py 顶部常量）。输出为官方采样率（48 kHz）单声道 float32。
    """
    import numpy as np

    text = kwargs.pop("text", "")
    language = kwargs.pop("language", None)
    ref_audio = kwargs.pop("ref_audio", None)
    ref_text = kwargs.pop("ref_text", None)
    if not ref_audio:
        raise ValueError("VoxCPM 语音克隆需要 ref_audio（参考音频）")
    ref_audio = os.path.abspath(ref_audio)

    cfg_value = _pick(kwargs, "cfg_value", VOXCPM_CFG_VALUE)
    inference_timesteps = _pick(kwargs, "inference_timesteps",
                                VOXCPM_INFERENCE_TIMESTEPS)
    max_len = _pick(kwargs, "max_len", VOXCPM_MAX_LEN)
    normalize = _pick(kwargs, "normalize", VOXCPM_NORMALIZE)
    denoise = _pick(kwargs, "denoise", VOXCPM_DENOISE)
    seed = kwargs.pop("seed", None)

    ignored = set(kwargs)
    if ignored:
        logger.info("VoxCPM2 不支持以下生成参数，已忽略: %s",
                    ", ".join(sorted(str(x) for x in ignored)))
    if language and str(language).strip().lower() not in ("", "auto"):
        logger.info("VoxCPM2 按文本自动判断语言，忽略语言参数: %s", language)

    device = _resolve_device(cfg.device)
    model = _load_model(logger, device)

    # 参考音频去噪：开关打开时才按需加载 ZipEnhancer
    denoise_on = _to_bool(denoise)
    if denoise_on and model.denoiser is None:
        logger.info("加载 ZipEnhancer 去噪模型（ModelScope）…")
        from voxcpm.zipenhancer import ZipEnhancer
        model.denoiser = ZipEnhancer(_DENOISE_REPO)

    # 生成参数：空值不传 = 官方默认
    gen_kwargs: dict = {"normalize": _to_bool(normalize), "denoise": denoise_on}
    if cfg_value not in (None, ""):
        gen_kwargs["cfg_value"] = float(cfg_value)
    try:
        if inference_timesteps is not None and int(inference_timesteps) > 0:
            gen_kwargs["inference_timesteps"] = int(inference_timesteps)
    except (TypeError, ValueError):
        pass
    try:
        if max_len is not None and int(max_len) > 0:
            gen_kwargs["max_len"] = int(max_len)
    except (TypeError, ValueError):
        pass

    # 种子：官方包 2.0.3 的 generate 没有 seed 参数（GitHub 主干以
    # torch.manual_seed 实现种子控制），这里同样在生成前设置全局 RNG；
    # -1 = 随机。
    if seed is None or seed == "":
        seed = GEN_SEED
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = -1
    if seed >= 0:
        import torch
        torch.manual_seed(seed)

    # 克隆模式：有转写文本走极致克隆（续写 + 音色隔离），否则仅音色隔离
    prompt_wav_path = prompt_text = None
    if ref_text:
        prompt_wav_path = ref_audio
        prompt_text = ref_text
        logger.info("VoxCPM2 极致克隆（参考续写 + 音色隔离，device=%s）…", device)
    else:
        logger.info("VoxCPM2 音色克隆（参考隔离，device=%s）…", device)

    wav = model.generate(
        text=text,
        prompt_wav_path=prompt_wav_path,
        prompt_text=prompt_text,
        reference_wav_path=ref_audio,
        **gen_kwargs,
    )
    if wav is None or len(wav) == 0:
        raise RuntimeError("VoxCPM2 未产出音频")
    audio = np.asarray(wav, dtype="float32").reshape(-1)
    return AudioResult(audio=audio,
                       sampling_rate=int(model.tts_model.sample_rate))