#!/usr/bin/env python3
"""AudioTools 桌面应用的一次性后端 worker。

启动方式（由 Rust 前端调用）：

    python src/backend.py --app omnivoice

协议：stdin 读一行 JSON 请求，stdout 逐行写 NDJSON 事件，任务结束后退出。

    {"protocol": 1, "op": "transcribe", "params": {"ref_audio": "...", "device": "auto"}}
    {"protocol": 1, "op": "clone", "params": {...}, "out_dir": "...", "out_name": "..."}
    {"protocol": 1, "op": "translate", "params": {"text": "...", "prompt": "..."}}

事件：

    {"event": "ready", ...}
    {"event": "log", "time": "HH:MM:SS", "level": "INFO", "message": "..."}
    {"event": "result", "kind": "audio" | "text", ...}
    {"event": "done", "elapsed_sec": 1.2}
    {"event": "error", "message": "...", "detail": "..."}

设计约定：
- stdout 只用于协议；Python 日志统一由 _NdjsonHandler 写 stdout。
- 每个任务一个进程，不常驻、不监听端口；父进程杀掉进程组即可连同引擎
  子进程一起结束。
- 界面上的推理参数在这里转成同名环境变量，再导入核心模块；核心配置仍只从
  config/ 读取默认值，环境变量只覆盖本次任务。
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from datetime import datetime

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_EMIT_LOCK = threading.Lock()

# 界面参数 → 核心配置环境变量。每个应用只映射自己模型支持的参数；
# 未映射的键（如 emo_audio 这类输入路径）不进环境变量，但会随
# inference 字典透传给模型核心（见 _apply_inference）。
_ENV_BY_APP = {
    "omnivoice": {
        "num_step": "OMNI_NUM_STEP",
        "guidance_scale": "OMNI_GUIDANCE_SCALE",
        "sentence_gap": "OMNI_SENTENCE_GAP",
        "speed": "OMNI_SPEED",
        "t_shift": "OMNI_T_SHIFT",
        "layer_penalty_factor": "OMNI_LAYER_PENALTY_FACTOR",
        "position_temperature": "OMNI_POSITION_TEMPERATURE",
        "class_temperature": "OMNI_CLASS_TEMPERATURE",
        "denoise": "OMNI_DENOISE",
        "chunk": "OMNI_CHUNK",
        "chunk_duration": "OMNI_CHUNK_DURATION",
        "chunk_threshold": "OMNI_CHUNK_THRESHOLD",
    },
    "qwen3tts": {
        "temperature": "QWEN3TTS_TEMPERATURE",
        "top_p": "QWEN3TTS_TOP_P",
        "top_k": "QWEN3TTS_TOP_K",
        "repetition_penalty": "QWEN3TTS_REPETITION_PENALTY",
        "do_sample": "QWEN3TTS_DO_SAMPLE",
        "max_new_tokens": "QWEN3TTS_MAX_NEW_TOKENS",
        "subtalker_dosample": "QWEN3TTS_SUBTALKER_DOSAMPLE",
        "subtalker_top_k": "QWEN3TTS_SUBTALKER_TOP_K",
        "subtalker_top_p": "QWEN3TTS_SUBTALKER_TOP_P",
        "subtalker_temperature": "QWEN3TTS_SUBTALKER_TEMPERATURE",
        "x_vector_only": "QWEN3TTS_X_VECTOR_ONLY",
        "seed": "GEN_SEED",
    },
    "indextts2": {
        "top_k": "INDEXTTS_TOP_K",
        "top_p": "INDEXTTS_TOP_P",
        "temperature": "INDEXTTS_TEMPERATURE",
        "do_sample": "INDEXTTS_DO_SAMPLE",
        "repetition_penalty": "INDEXTTS_REPETITION_PENALTY",
        "length_penalty": "INDEXTTS_LENGTH_PENALTY",
        "num_beams": "INDEXTTS_NUM_BEAMS",
        "max_mel_tokens": "INDEXTTS_MAX_MEL_TOKENS",
        "interval_silence": "INDEXTTS_INTERVAL_SILENCE",
        "max_text_tokens_per_segment": "INDEXTTS_MAX_SEGMENT_TOKENS",
        "duration_factor": "INDEXTTS_DURATION_FACTOR",
        "more_segment_before": "INDEXTTS_MORE_SEGMENT_BEFORE",
        "text_normalization": "INDEXTTS_TEXT_NORMALIZATION",
        "use_emo_text": "INDEXTTS_USE_EMO_TEXT",
        "emo_text": "INDEXTTS_EMO_TEXT",
        "emo_alpha": "INDEXTTS_EMO_ALPHA",
        "seed": "GEN_SEED",
    },
    "hymt": {
        "temperature": "HYMT2_TEMPERATURE",
        "top_p": "HYMT2_TOP_P",
        "top_k": "HYMT2_TOP_K",
        "min_p": "HYMT2_MIN_P",
        "repetition_penalty": "HYMT2_REPETITION_PENALTY",
        "max_tokens": "HYMT2_MAX_TOKENS",
        "chunk_chars": "HYMT2_CHUNK_CHARS",
        "seed": "HYMT2_SEED",
        "trad": "HYMT2_TRAD",
    },
    "qwen3asr": {
        "max_new_tokens": "QWEN3ASR_MAX_NEW_TOKENS",
        "context": "QWEN3ASR_CONTEXT",
        "max_inference_batch_size": "QWEN3ASR_MAX_BATCH",
    },
    "voxcpm": {
        "cfg_value": "VOXCPM_CFG_VALUE",
        "inference_timesteps": "VOXCPM_INFERENCE_TIMESTEPS",
        "max_len": "VOXCPM_MAX_LEN",
        "normalize": "VOXCPM_NORMALIZE",
        "denoise": "VOXCPM_DENOISE",
        "seed": "GEN_SEED",
    },
    "qwenaudio4": {
        "api_key": "QWEN4TTS_API_KEY",
        "region": "QWEN4TTS_REGION",
        "voice": "QWEN4TTS_VOICE",
        "speaker_timbre": "QWEN4TTS_SPEAKER_TIMBRE",
        "speaker_prosody": "QWEN4TTS_SPEAKER_PROSODY",
        "speech_mode": "QWEN4TTS_SPEECH_MODE",
        "duration": "QWEN4TTS_DURATION",
        "rate": "QWEN4TTS_RATE",
        "pitch": "QWEN4TTS_PITCH",
        "volume": "QWEN4TTS_VOLUME",
        "seed": "QWEN4TTS_SEED",
        "format": "QWEN4TTS_FORMAT",
        "sample_rate": "QWEN4TTS_SAMPLE_RATE",
        "enable_ssml": "QWEN4TTS_ENABLE_SSML",
    },
}


_SECRET_RE = re.compile(
    r'(?P<field>"api_key"\s*:\s*)"[^"]*"'
    r'|(?P<bearer>(?i:authorization["\']?\s*[:=]\s*["\']?bearer\s+))[A-Za-z0-9._-]+'
    r'|(?P<key>sk-[A-Za-z0-9._-]{8,})')


def _redact(text: str) -> str:
    """兜底清洗云端密钥，避免异常信息或第三方日志把密钥带进界面与日志。"""
    def repl(match: re.Match) -> str:
        if match.group("field") is not None:
            return match.group("field") + '"***"'
        if match.group("bearer") is not None:
            return match.group("bearer") + "***"
        return "sk-***"
    return _SECRET_RE.sub(repl, text)


def emit(payload: dict) -> None:
    """写一行 NDJSON 到 stdout；父进程已退出时静默结束。"""
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    line = _redact(line)
    try:
        with _EMIT_LOCK:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
    except (BrokenPipeError, OSError):
        os._exit(0)


class _NdjsonHandler(logging.Handler):
    """把 logging 记录变成协议 log 事件。"""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        emit({
            "event": "log",
            "time": datetime.now().strftime("%H:%M:%S"),
            "level": record.levelname,
            "message": message,
        })


def _setup_logging() -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(_NdjsonHandler())
    # 不在这里 import src：导入会加载 config 与模型模块，必须等界面参数
    # 写成环境变量之后再导入（见 _op_clone / _op_translate）。
    for name in ("httpx", "httpcore", "huggingface_hub", "urllib3",
                 "filelock", "fsspec", "funasr", "modelscope", "transformers"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _setup_project_tmp() -> None:
    """把运行期缓存与临时文件全部收进 runtime/.tmp/，不写工程目录以外。

    worker 启动时（导入核心模块之前）统一设置：
    - TMPDIR/TMP/TEMP：标准库与第三方库的 tempfile 默认目录；
    - HF_HOME：huggingface_hub / transformers 缓存（audiocpp 系模型下载）；
    - MODELSCOPE_CACHE：modelscope 包缓存；
    - TORCH_HOME：torch hub 缓存；
    - XDG_CACHE_HOME：遵循 XDG 的库的兜底缓存目录；
    - MPLCONFIGDIR / NUMBA_CACHE_DIR / TIKTOKEN_CACHE_DIR：易在用户目录
      落缓存的库（matplotlib / numba / tiktoken）。
    """
    tmp = os.path.join(_ROOT, "runtime", ".tmp")  # 与 src.config.TMP_DIR 一致
    os.makedirs(tmp, exist_ok=True)
    os.environ["TMPDIR"] = tmp
    os.environ["TMP"] = tmp
    os.environ["TEMP"] = tmp
    os.environ["HF_HOME"] = os.path.join(tmp, "hf")
    os.environ["MODELSCOPE_CACHE"] = os.path.join(tmp, "modelscope")
    os.environ["TORCH_HOME"] = os.path.join(tmp, "torch")
    os.environ["XDG_CACHE_HOME"] = os.path.join(tmp, "cache")
    os.environ["MPLCONFIGDIR"] = os.path.join(tmp, "matplotlib")
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(tmp, "numba")
    os.environ["TIKTOKEN_CACHE_DIR"] = os.path.join(tmp, "tiktoken")


def _app_id() -> str:
    """从 --app 或环境变量取应用 id；缺省 omnivoice。"""
    for index, arg in enumerate(sys.argv[1:]):
        if arg == "--app" and index + 2 <= len(sys.argv) - 1:
            return sys.argv[index + 2]
        if arg.startswith("--app="):
            return arg.split("=", 1)[1]
    return os.environ.get("AUDIOTOOLS_APP", "omnivoice")


def _device(value) -> str:
    """auto/空 → ""（由引擎自选后端），其余原样。"""
    text = str(value or "").strip().lower()
    return "" if text in ("", "auto") else text


def _language(value) -> str | None:
    text = str(value or "").strip()
    return None if text in ("", "Auto", "auto") else text


def _out_name(value) -> str:
    name = os.path.basename(str(value or "audio").strip()) or "audio"
    return name


def _apply_inference(app: str, params: dict) -> dict:
    """把界面推理参数写入环境变量（在导入核心模块之前调用），返回同样的值。

    环境变量是核心配置的覆盖入口，只覆盖 _ENV_BY_APP 里映射的键；
    返回值包含全部非空键（含未映射的输入键，如 emo_audio 这类路径），
    作为 gen_kwargs 传给 synthesize / transcribe，供模型核心逐次覆盖。
    数值统一转成字符串写环境变量，None/空值跳过。
    """
    mapping = _ENV_BY_APP.get(app, {})
    inference = params.get("inference")
    if not isinstance(inference, dict):
        return {}
    applied: dict = {}
    for key, value in inference.items():
        if value is None or value == "":
            continue
        applied[key] = value
        env_name = mapping.get(key)
        # 外部显式设置的云端 API Key 环境变量优先，不被界面保存的密钥覆盖
        if env_name and not (env_name == "QWEN4TTS_API_KEY" and env_name in os.environ):
            os.environ[env_name] = str(value)
    return applied


def _op_transcribe(app: str, params: dict) -> None:
    """音频转写：qwen3asr 应用走官方 qwen-asr 核心，其余应用走 SenseVoice。"""
    inference = _apply_inference(app, params)
    from src import Config

    ref_audio = str(params.get("ref_audio") or "")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("请提供有效的音频文件")
    cfg = Config(ref_audio=ref_audio, device=_device(params.get("device")))
    logger = logging.getLogger("audiotools")

    if app == "qwen3asr":
        from src.qwen3_asr import transcribe as _q3a_transcribe

        language = _language(params.get("language"))
        detected, text = _q3a_transcribe(cfg, logger,
                                         language=language,
                                         **(inference or {}))
        emit({"event": "result", "kind": "text", "text": text or "",
              "language": detected or ""})
        return

    from src.sensevoice import _transcribe_ref
    text = _transcribe_ref(cfg, logger)
    emit({"event": "result", "kind": "text", "text": text or ""})


def _op_clone(app: str, params: dict, out_dir: str, out_name: str) -> None:
    inference = _apply_inference(app, params)
    from src import Config
    from src.pipeline import synthesize

    text = str(params.get("text") or "").strip()
    if not text:
        raise ValueError("未输入待合成文本")
    ref_audio = str(params.get("ref_audio") or "").strip()
    cloud = app == "qwenaudio4"
    if ref_audio and not os.path.isfile(ref_audio):
        raise ValueError("请提供有效的参考音频文件")
    if not cloud and not ref_audio:
        raise ValueError("请提供有效的参考音频文件")

    try:
        draw = int(params.get("draw_count") or 1)
    except (TypeError, ValueError):
        draw = 1
    draw = max(1, min(draw, 8))

    cfg = Config(device=_device(params.get("device")))
    language = _language(params.get("language"))
    ref_text = str(params.get("ref_text") or "").strip() or None
    # 情感参考音频（可选输入；仅 IndexTTS-2.5 等支持情感克隆的引擎使用）
    emo_audio = str(params.get("emo_audio") or "").strip() or None
    logger = logging.getLogger("audiotools")
    os.makedirs(out_dir, exist_ok=True)

    gen_kwargs = dict(inference or {})
    if emo_audio:
        gen_kwargs["emo_audio"] = emo_audio

    for index in range(draw):
        if index:
            logger.info("第 %d/%d 次抽卡 …", index + 1, draw)
        result = synthesize(
            cfg, logger,
            text=text,
            language=language,
            ref_audio=ref_audio or None,
            ref_text=ref_text,
            out_dir=out_dir,
            out_name=out_name,
            gen_kwargs=gen_kwargs,
        )
        logger.info("第 %d/%d 个结果完成: %s（%.1f 秒）",
                    index + 1, draw, os.path.basename(result.out_path),
                    result.duration_sec)
        emit({
            "event": "result",
            "kind": "audio",
            "index": index,
            "path": result.out_path,
            "duration_sec": round(float(result.duration_sec), 3),
        })


def _op_translate(app: str, params: dict) -> None:
    _apply_inference(app, params)
    device = _device(params.get("device"))
    if device:
        os.environ["HYMT2_DEVICE"] = device
    from src.hymt2 import translate

    text = str(params.get("text") or "").strip()
    if not text:
        raise ValueError("未输入待翻译文案")
    prompt = str(params.get("prompt") or "").strip() or None
    logger = logging.getLogger("audiotools")
    out = translate(text=text, prompt=prompt, logger=logger)
    emit({"event": "result", "kind": "text", "text": out})


def _dispatch(app: str, req: dict) -> None:
    op = str(req.get("op") or "").strip().lower()
    params = req.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("params 必须是对象")
    out_dir = str(req.get("out_dir") or "").strip()
    out_name = _out_name(req.get("out_name"))

    if op == "transcribe":
        _op_transcribe(app, params)
    elif op == "clone":
        if not out_dir:
            raise ValueError("clone 缺少 out_dir")
        _op_clone(app, params, out_dir, out_name)
    elif op == "translate":
        _op_translate(app, params)
    else:
        raise ValueError("未知 op: %s" % (op or "<空>"))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
        sys.stderr.reconfigure(encoding="utf-8", newline="\n")
    except Exception:
        pass

    app = _app_id()
    os.environ["AUDIOTOOLS_APP"] = app
    _setup_project_tmp()
    _setup_logging()
    emit({
        "event": "ready",
        "protocol": 1,
        "app": app,
        "pid": os.getpid(),
        "python": sys.executable,
        "cwd": os.getcwd(),
    })

    started = time.time()
    try:
        raw = sys.stdin.readline()
        if not raw.strip():
            raise ValueError("缺少请求 JSON")
        req = json.loads(raw)
        if not isinstance(req, dict):
            raise ValueError("请求必须是 JSON 对象")
        _dispatch(app, req)
        emit({"event": "done", "elapsed_sec": round(time.time() - started, 2)})
        return 0
    except Exception as exc:
        emit({
            "event": "error",
            "message": "%s: %s" % (type(exc).__name__, exc),
            "detail": traceback.format_exc()[-6000:],
        })
        return 1
    finally:
        try:
            from src.pipeline import release
            release()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
