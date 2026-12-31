"""
IndexTTS-2.5 模型核心（官方引擎：index-tts 仓库代码，PyTorch）

IndexTTS2.5 应用使用 bilibili IndexTTS 官方仓库 index-tts 的推理代码
（indextts.infer_v2_5，bilibili Model Use License，见 NOTICE）。官方仓库
无 PyPI 包：源码 vendor 到 runtime/vendor/indextts（gitignore，setup.py 自动浅克
隆、跳过 LFS），依赖装入应用专用虚拟环境 runtime/.venv-indextts2（官方钉死
transformers==4.52.1 / torch==2.8.* / numpy==2.2.6 等，与主环境不兼容；
Python >=3.10,<3.12，见 AGENTS.md 的 venv 约定）。

模型权重为 ModelScope 官方仓库 IndexTeam/IndexTTS-2.5（gpt.pth + s2mel.pth
+ codec.pth + config.yaml + 情感模型 qwen0.6bemo4-merge 等，约 5.1 GB），
从 ModelScope 匿名下载（免认证，见 ms.py），落盘工程目录 runtime/models/IndexTTS-2.5；
也支持手工放置（runtime/config/apps/indextts2.json 的 model.local）。首次运行时
官方代码自动下载辅助模型（BigVGAN / CAMPPlus / w2v-bert-2.0）到
<model_dir>/hf_cache（按网络环境自动选 HF / ModelScope），仍在工程目录内。

推理走官方 IndexTTS2.infer：零样本语音克隆（CAMPPlus 音色嵌入，不需要参考
文本）；长文本由引擎自动分段合成再拼接（段间静音 interval_silence 默认
200 ms）。支持 zh / en / ja / es / ar（Auto 默认 ZH，同官方 webui）。
生成参数对应官方默认（top_k 30 / top_p 0.8 / temperature 0.8 /
do_sample True / repetition_penalty 10.0 / num_beams 3 / max_mel_tokens
1500），另支持分段与语速参数（interval_silence / max_text_tokens_per_segment
/ duration_factor / more_segment_before / text_normalization）。
情感控制：use_emo_text 开关加载 QwenEmotion 模型（model_dir 内
qwen0.6bemo4-merge，约 1.1 GB），从情感文本推断情感向量（emo_text，
emo_alpha 控制强度）；也可提供外部情感参考音频 emo_audio（前端选择）。
seed 经 torch.manual_seed 生效。输出 22.05 kHz。MPS 走 fp32（官方未启用
半精度），显式 device 传给官方 IndexTTS2。
"""

from __future__ import annotations

import logging
import os
import tempfile

from .audiocpp import AudioResult
from .config import (
    Config,
    GEN_SEED,
    INDEXTTS_DO_SAMPLE,
    INDEXTTS_DURATION_FACTOR,
    INDEXTTS_EMO_ALPHA,
    INDEXTTS_EMO_TEXT,
    INDEXTTS_INTERVAL_SILENCE,
    INDEXTTS_LENGTH_PENALTY,
    INDEXTTS_MAX_MEL_TOKENS,
    INDEXTTS_MAX_SEGMENT_TOKENS,
    INDEXTTS_MORE_SEGMENT_BEFORE,
    INDEXTTS_NUM_BEAMS,
    INDEXTTS_REPETITION_PENALTY,
    INDEXTTS_TEMPERATURE,
    INDEXTTS_TEXT_NORMALIZATION,
    INDEXTTS_TOP_K,
    INDEXTTS_TOP_P,
    INDEXTTS_USE_EMO_TEXT,
    INDEXTTS_USE_RANDOM,
    MODELS_DIR,
    TMP_DIR,
    _to_bool,
)
from .models import (
    MODEL_LOCAL,
    MODEL_REPO,
)

# 进程级模型单例（worker 每任务一进程，退出即卸载）
_STATE: dict = {}

# 界面语言代码 → 官方语言代码（官方 webui 下拉：ZH/EN/JA/AR/ES）；
# Auto/空 → ZH（同官方 webui 未选择时的默认）
_LANGUAGE_CODES = {
    "zh": "ZH",
    "en": "EN",
    "ja": "JA",
    "es": "ES",
    "ar": "AR",
}


def _model_dir(logger: logging.Logger) -> str:
    """定位 IndexTTS-2.5 模型目录：手工放置优先，否则从 ModelScope 匿名下载。

    配置缺 model 段（repo/local 为空）时回退内置仓库与默认落盘目录。
    """
    repo = MODEL_REPO or "IndexTeam/IndexTTS-2.5"
    base = os.path.basename(repo.rstrip("/"))
    local = MODEL_LOCAL or os.path.join(MODELS_DIR, base)
    if os.path.isfile(os.path.join(local, "config.yaml")):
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


def _load_model(logger: logging.Logger, device: str, use_qwen_emo: bool):
    """加载官方 IndexTTS2（infer_v2_5，进程内单例，按设备与情感开关缓存）。

    use_bf16=False：MPS/CPU 走 fp32（官方仅 CUDA 推荐半精度）；
    use_qwen_emo：情感文本控制开关，打开时加载 QwenEmotion 情感模型
    （model_dir/qwen0.6bemo4-merge，约 1.1 GB），供 infer(use_emo_text=True)
    从情感文本推断情感向量。
    """
    from indextts.infer_v2_5 import IndexTTS2

    if ("model" in _STATE and _STATE.get("device") == device
            and _STATE.get("use_qwen_emo") == use_qwen_emo):
        return _STATE["model"]

    model_dir = _model_dir(logger)
    cfg_path = os.path.join(model_dir, "config.yaml")
    if not os.path.isfile(cfg_path):
        raise ValueError(
            "IndexTTS-2.5 模型目录缺少 config.yaml: %s" % model_dir)
    if use_qwen_emo:
        logger.info("加载 QwenEmotion 情感模型（情感文本控制）…")
    logger.info("加载 IndexTTS-2.5 官方模型: %s（device=%s）…", model_dir, device)
    model = IndexTTS2(
        cfg_path=cfg_path,
        model_dir=model_dir,
        use_bf16=False,
        device=device,
        use_cuda_kernel=None,
        use_qwen_emo=use_qwen_emo,
    )
    _STATE.clear()
    _STATE.update({"model": model, "device": device,
                   "use_qwen_emo": use_qwen_emo})
    return model


def _pick(kwargs: dict, key: str, default):
    """取生成参数值：调用方 kwargs 优先；空值回退 config 顶部常量。"""
    v = kwargs.pop(key, None)
    if v is None or v == "":
        v = default
    return v


def generate(cfg: Config, logger: logging.Logger, **kwargs) -> AudioResult:
    """IndexTTS-2.5 语音克隆：ref_audio → 音频（官方 infer）。

    kwargs 支持：text / language（zh|en|ja|es|ar；Auto 默认 ZH）/ ref_audio /
    ref_text（本引擎不需要，忽略）/ emo_audio（情感参考音频，可选）/
    生成参数（top_k / top_p / temperature / do_sample / repetition_penalty /
    length_penalty / num_beams / max_mel_tokens / interval_silence /
    max_text_tokens_per_segment / duration_factor / more_segment_before /
    text_normalization / use_emo_text / emo_text / emo_alpha / seed；
    kwargs 优先，缺省用 config.py 顶部常量；top_k=0 与空值 = 官方默认）。
    use_emo_text 打开时加载 QwenEmotion 情感模型，从情感文本推断情感向量；
    emo_audio 提供外部情感参考音频（emo_alpha 控制混合强度）。
    输出 22.05 kHz 单声道 float32（以产出 wav 实际为准）。
    """
    import numpy as np

    text = kwargs.pop("text", "")
    language = kwargs.pop("language", None)
    ref_audio = kwargs.pop("ref_audio", None)
    ref_text = kwargs.pop("ref_text", None)  # 官方引擎只用音色嵌入，不用参考文本
    emo_audio = kwargs.pop("emo_audio", None)  # 情感参考音频（可选）
    if not ref_audio:
        raise ValueError("IndexTTS-2.5 语音克隆需要 ref_audio（参考音频）")
    ref_audio = os.path.abspath(ref_audio)
    if emo_audio:
        emo_audio = os.path.abspath(str(emo_audio))
        if not os.path.isfile(emo_audio):
            raise ValueError("情感参考音频不存在: %s" % emo_audio)
    else:
        emo_audio = None

    top_k = _pick(kwargs, "top_k", INDEXTTS_TOP_K)
    top_p = _pick(kwargs, "top_p", INDEXTTS_TOP_P)
    temperature = _pick(kwargs, "temperature", INDEXTTS_TEMPERATURE)
    do_sample = _pick(kwargs, "do_sample", INDEXTTS_DO_SAMPLE)
    repetition_penalty = _pick(kwargs, "repetition_penalty",
                               INDEXTTS_REPETITION_PENALTY)
    length_penalty = _pick(kwargs, "length_penalty", INDEXTTS_LENGTH_PENALTY)
    num_beams = _pick(kwargs, "num_beams", INDEXTTS_NUM_BEAMS)
    max_mel_tokens = _pick(kwargs, "max_mel_tokens", INDEXTTS_MAX_MEL_TOKENS)
    interval_silence = _pick(kwargs, "interval_silence",
                             INDEXTTS_INTERVAL_SILENCE)
    max_segment_tokens = _pick(kwargs, "max_text_tokens_per_segment",
                               INDEXTTS_MAX_SEGMENT_TOKENS)
    duration_factor = _pick(kwargs, "duration_factor", INDEXTTS_DURATION_FACTOR)
    more_segment_before = _pick(kwargs, "more_segment_before",
                                INDEXTTS_MORE_SEGMENT_BEFORE)
    text_normalization = _pick(kwargs, "text_normalization",
                               INDEXTTS_TEXT_NORMALIZATION)
    use_emo_text = _pick(kwargs, "use_emo_text", INDEXTTS_USE_EMO_TEXT)
    use_random = _pick(kwargs, "use_random", INDEXTTS_USE_RANDOM)
    emo_text = _pick(kwargs, "emo_text", INDEXTTS_EMO_TEXT)
    emo_alpha = _pick(kwargs, "emo_alpha", INDEXTTS_EMO_ALPHA)
    seed = kwargs.pop("seed", None)

    ignored = set(kwargs)
    if ignored:
        logger.info("IndexTTS-2.5 不支持以下生成参数，已忽略: %s",
                    ", ".join(sorted(str(x) for x in ignored)))

    # 语言：界面代码 → 官方语言代码；表外值记录后按 ZH 处理
    lang = "ZH"
    if language and str(language).strip().lower() not in ("", "auto"):
        code = _LANGUAGE_CODES.get(str(language).strip().lower())
        if code is None:
            logger.info("IndexTTS-2.5 不支持语言 %s，按 ZH 处理", language)
        else:
            lang = code

    # 生成参数：空值 / top_k=0 = 不传 = 官方默认（top_k 30 / top_p 0.8 /
    # temperature 0.8 / do_sample True / repetition_penalty 10.0）
    gen_kwargs: dict = {}
    try:
        if top_k is not None and int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)
    except (TypeError, ValueError):
        pass
    if top_p not in (None, ""):
        gen_kwargs["top_p"] = float(top_p)
    if temperature not in (None, ""):
        gen_kwargs["temperature"] = float(temperature)
    if do_sample not in (None, ""):
        gen_kwargs["do_sample"] = _to_bool(do_sample)
    if repetition_penalty not in (None, ""):
        gen_kwargs["repetition_penalty"] = float(repetition_penalty)
    if length_penalty not in (None, ""):
        gen_kwargs["length_penalty"] = float(length_penalty)
    try:
        if num_beams is not None and int(num_beams) > 0:
            gen_kwargs["num_beams"] = int(num_beams)
    except (TypeError, ValueError):
        pass
    try:
        if max_mel_tokens is not None and int(max_mel_tokens) > 0:
            gen_kwargs["max_mel_tokens"] = int(max_mel_tokens)
    except (TypeError, ValueError):
        pass

    # 分段与语速：官方默认 interval_silence 200 ms / 每段 120 token /
    # duration_factor 1.0 / more_segment_before 0 / 文本规范化开启
    use_emo_text = _to_bool(use_emo_text)
    emo_text = str(emo_text or "").strip() or None
    if emo_text is None and use_emo_text:
        logger.info("情感文本为空，QwenEmotion 将用待合成文本推断情感 …")
    infer_kwargs: dict = {
        "verbose": True,
        "text_normalization": _to_bool(text_normalization),
        **gen_kwargs,
    }
    try:
        if interval_silence is not None and int(interval_silence) >= 0:
            infer_kwargs["interval_silence"] = int(interval_silence)
    except (TypeError, ValueError):
        pass
    try:
        if max_segment_tokens is not None and int(max_segment_tokens) > 0:
            infer_kwargs["max_text_tokens_per_segment"] = int(max_segment_tokens)
    except (TypeError, ValueError):
        pass
    if duration_factor not in (None, ""):
        infer_kwargs["duration_factor"] = float(duration_factor)
    try:
        if more_segment_before is not None and int(more_segment_before) >= 0:
            infer_kwargs["more_segment_before"] = int(more_segment_before)
    except (TypeError, ValueError):
        pass

    # 情感控制：use_emo_text 需要 QwenEmotion 模型（按开关加载）；
    # emo_audio 是外部情感参考音频（与情感文本互斥时官方优先情感文本）
    if use_emo_text:
        infer_kwargs["use_emo_text"] = True
        if emo_text is not None:
            infer_kwargs["emo_text"] = emo_text
        # use_random 仅在情感向量模式下生效：随机选取风格参考段
        if _to_bool(use_random):
            infer_kwargs["use_random"] = True
    if emo_audio:
        infer_kwargs["emo_audio_prompt"] = emo_audio
    if emo_alpha not in (None, ""):
        infer_kwargs["emo_alpha"] = float(emo_alpha)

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

    device = _resolve_device(cfg.device)
    model = _load_model(logger, device, use_emo_text)

    os.makedirs(TMP_DIR, exist_ok=True)
    fd, out_wav = tempfile.mkstemp(suffix=".wav", prefix="indextts2-",
                                   dir=TMP_DIR)
    os.close(fd)
    try:
        logger.info("IndexTTS-2.5 合成中（device=%s, lang=%s）…", device, lang)
        model.infer(
            spk_audio_prompt=ref_audio,
            text=text,
            lang=lang,
            output_path=out_wav,
            **infer_kwargs,
        )
        if not os.path.isfile(out_wav) or os.path.getsize(out_wav) == 0:
            raise RuntimeError("IndexTTS-2.5 未产出 WAV 文件")
        import soundfile as sf
        data, sr = sf.read(out_wav, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.reshape(-1)
        return AudioResult(audio=np.asarray(data, dtype="float32"),
                           sampling_rate=int(sr))
    finally:
        if os.path.exists(out_wav):
            try:
                os.remove(out_wav)
            except OSError:
                pass