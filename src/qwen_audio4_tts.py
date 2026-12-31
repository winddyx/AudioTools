"""Qwen-Audio-4-TTS 云端语音合成核心（千问AI平台 HTTP API）。

模型 `qwen-audio-4-tts` 无本地权重：参考音频以 Base64 Data URI 上传创建复刻
音色，文本经 SpeechSynthesizer 接口合成并返回音频 URL。API Key 来自应用内
本地密钥配置或环境变量，不写入日志、不进入仓库。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import mimetypes
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

import numpy as np
import soundfile as sf

from .audiocpp import AudioResult
from .config import (
    Config,
    QWEN4TTS_DURATION,
    QWEN4TTS_ENABLE_SSML,
    QWEN4TTS_FORMAT,
    QWEN4TTS_PITCH,
    QWEN4TTS_RATE,
    QWEN4TTS_SAMPLE_RATE,
    QWEN4TTS_SEED,
    QWEN4TTS_SPEAKER_PROSODY,
    QWEN4TTS_SPEAKER_TIMBRE,
    QWEN4TTS_SPEECH_MODE,
    QWEN4TTS_VOICE,
    QWEN4TTS_VOLUME,
    _env,
)
from .models import (
    QWEN4TTS_API_BASE,
    QWEN4TTS_MODEL,
    QWEN4TTS_REGION,
    QWEN4TTS_SECRET_FILE,
    QWEN4TTS_VOICE_CACHE,
)

_SYNTHESIZE_PATH = "/services/audio/tts/SpeechSynthesizer"
_CUSTOMIZATION_PATH = "/services/audio/tts/customization"
_MAX_REF_BYTES = 10 * 1024 * 1024
_MAX_TEXT_CHARS = 2000
_VOICE_PREFIX = "at4"
_REGION_RE = re.compile(r"^[a-z0-9-]+$")
_SECRET_RE = re.compile(
    r'"api_key"\s*:\s*"[^"]*"|(?i:authorization["\']?\s*[:=]\s*["\']?bearer\s+)[A-Za-z0-9._-]+'
    r'|sk-[A-Za-z0-9._-]{8,}')
_PASSTHROUGH_KEYS = (
    "volume", "rate", "pitch", "seed", "enable_ssml",
    "speaker_timbre", "speaker_prosody", "speech_mode", "duration",
    "language_hints", "bit_rate",
)


def _redact(text: str) -> str:
    """清洗云端响应里的疑似密钥，避免原始数据进入任务日志。"""
    def repl(match: re.Match) -> str:
        value = match.group(0)
        if value.lower().startswith('"api_key"'):
            return value.split(':', 1)[0] + ': "***"'
        return 'Bearer ***' if 'bearer' in value.lower() else 'sk-***'
    return _SECRET_RE.sub(repl, text)


def _api_base(region: str) -> str:
    if QWEN4TTS_API_BASE:
        return QWEN4TTS_API_BASE.rstrip("/")
    cleaned = str(region or "cn-beijing").strip().lower()
    if not _REGION_RE.match(cleaned):
        raise ValueError(f"无效的服务地域: {cleaned}")
    return f"https://{cleaned}.maas.qianwenaiapi.com/api/v1"


def _api_key(explicit: Optional[str] = None) -> str:
    """密钥来源优先级：环境变量覆盖 → 本次任务参数 → 应用内本地配置。"""
    for candidate in (os.environ.get("QWEN4TTS_API_KEY"),
                      os.environ.get("DASHSCOPE_API_KEY"), explicit):
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    try:
        with open(QWEN4TTS_SECRET_FILE, encoding="utf-8") as f:
            data = json.load(f)
        key = str(data.get("api_key", "") if isinstance(data, dict) else "").strip()
        if key:
            return key
    except (OSError, ValueError):
        pass
    raise ValueError(
        "未配置千问AI平台 API Key：请在 QwenAudio4TTS「模型配置 / 云端鉴权」"
        "中填写并保存，或设置环境变量 DASHSCOPE_API_KEY")


def _post_json(url: str, payload: dict, api_key: str, timeout: int = 120) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = _redact(exc.read().decode("utf-8", errors="replace")[:500])
        raise RuntimeError(
            f"云端请求失败（HTTP {exc.code}）: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"云端连接失败: {exc.reason}") from None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("云端响应解析失败") from exc
    if not isinstance(doc, dict):
        raise RuntimeError("云端响应格式异常")
    return doc


def _download(audio_url: str, timeout: int = 120) -> bytes:
    """只接受 HTTPS 音频地址；本地测试基址允许 http://127.0.0.1[:port]。"""
    parsed = urllib.parse.urlsplit(audio_url)
    local_test = bool(QWEN4TTS_API_BASE) and parsed.scheme == "http" \
        and parsed.hostname in ("127.0.0.1", "localhost")
    if parsed.scheme != "https" and not local_test:
        raise RuntimeError("云端返回了不受支持的音频地址协议")
    try:
        with urllib.request.urlopen(audio_url, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"音频下载失败（HTTP {exc.code}）") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"音频下载失败: {exc.reason}") from None


def _read_cache() -> dict:
    try:
        with open(QWEN4TTS_VOICE_CACHE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_cache(cache: dict) -> None:
    try:
        directory = os.path.dirname(QWEN4TTS_VOICE_CACHE)
        os.makedirs(directory, exist_ok=True)
        os.chmod(directory, 0o700)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        fd = os.open(QWEN4TTS_VOICE_CACHE, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.chmod(QWEN4TTS_VOICE_CACHE, 0o600)
    except OSError:
        pass


def _create_cloned_voice(
    ref_audio: str,
    api_key: str,
    base: str,
    logger: logging.Logger,
) -> str:
    """把本地参考音频上传为复刻音色，返回可用的 voice_id（按地域/账号/内容哈希缓存）。"""
    with open(ref_audio, "rb") as f:
        data = f.read()
    if not data:
        raise ValueError("参考音频为空")
    if len(data) > _MAX_REF_BYTES:
        raise ValueError("参考音频超过 10 MB，请裁剪后重试")
    digest = hashlib.sha256(data).hexdigest()
    # 音色绑定地域与账号；缓存键同时纳入 API 基址与密钥指纹，避免跨地域/账号误用
    account = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    cache_key = f"{base}|{account}|{digest}"
    cache = _read_cache()
    cached = cache.get(cache_key)
    if isinstance(cached, str) and cached:
        logger.info("复用已缓存的复刻音色: %s", cached)
        return cached

    mime = mimetypes.guess_type(ref_audio)[0] or "audio/wav"
    if mime not in ("audio/wav", "audio/mpeg", "audio/mp4", "audio/x-m4a"):
        mime = "audio/wav"
    uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    url = base + _CUSTOMIZATION_PATH
    logger.info("上传参考音频创建复刻音色（%s，%.1f KB）…",
                os.path.basename(ref_audio), len(data) / 1024.0)
    created = _post_json(url, {
        "model": "voice-enrollment",
        "input": {
            "action": "create_voice",
            "target_model": QWEN4TTS_MODEL,
            "prefix": _VOICE_PREFIX,
            "audio": uri,
        },
    }, api_key)
    voice_id = str((created.get("output") or {}).get("voice_id") or "").strip()
    if not voice_id:
        raise RuntimeError("云端未返回复刻音色 ID")
    logger.info("复刻音色已创建，等待部署: %s", voice_id)

    deadline = time.time() + 120
    while time.time() < deadline:
        status_doc = _post_json(url, {
            "model": "voice-enrollment",
            "input": {"action": "query_voice", "voice_id": voice_id},
        }, api_key)
        status = str((status_doc.get("output") or {}).get("status") or "").upper()
        if status == "OK":
            cache[cache_key] = voice_id
            _write_cache(cache)
            logger.info("复刻音色就绪: %s", voice_id)
            return voice_id
        if status and status != "DEPLOYING":
            raise RuntimeError(f"复刻音色部署失败（状态：{status}）")
        time.sleep(2)
    raise TimeoutError("复刻音色部署超时（120 秒）")


def _split_text(text: str, ssml: bool) -> list[str]:
    """长文本按句拆分，避免单次请求过长；SSML 文本整段发送。"""
    if ssml or len(text) <= _MAX_TEXT_CHARS:
        return [text]
    parts: list[str] = []
    buf = ""
    for char in text:
        buf += char
        if char in "。！？!?\n" and len(buf) >= 40:
            parts.append(buf)
            buf = ""
        elif len(buf) >= _MAX_TEXT_CHARS:
            parts.append(buf)
            buf = ""
    if buf.strip():
        parts.append(buf)
    return parts


def _decode_audio(raw: bytes, fmt: str, sample_rate: int,
                  logger: logging.Logger) -> tuple[np.ndarray, int]:
    try:
        if fmt == "pcm":
            audio, sr = sf.read(
                io.BytesIO(raw), dtype="float32", always_2d=False,
                format="RAW", subtype="PCM_16", channels=1,
                samplerate=int(sample_rate),
            )
        else:
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(f"云端音频解码失败（格式 {fmt}）: {exc}") from None
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    logger.info("云端返回音频：%d Hz，%.2f 秒", sr, len(audio) / sr if sr else 0.0)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def _synthesize_chunk(
    text: str,
    voice: str,
    api_key: str,
    base: str,
    extra: dict,
    logger: logging.Logger,
) -> tuple[np.ndarray, int]:
    payload = {"model": QWEN4TTS_MODEL, "input": {"text": text, "voice": voice}}
    for key in _PASSTHROUGH_KEYS:
        if key not in extra:
            continue
        value = extra[key]
        if value is None or value == "":
            continue
        if key in ("duration", "seed") and float(value) <= 0:
            continue
        payload["input"][key] = value
    doc = _post_json(base + _SYNTHESIZE_PATH, payload, api_key)
    audio_url = str(((doc.get("output") or {}).get("audio") or {}).get("url") or "")
    if not audio_url:
        raise RuntimeError("云端未返回音频地址")
    return _decode_audio(_download(audio_url), str(extra.get("format", "wav")),
                         int(extra.get("sample_rate", 24000)), logger)


def generate(cfg: Config, logger: logging.Logger, **kwargs) -> AudioResult:
    """调用 qwen-audio-4-tts 云端合成，返回统一 AudioResult。

    kwargs 支持：text / language / ref_audio / ref_text / api_key / region
    以及模型配置页的合成参数（kwargs 优先，缺省用 config.py 常量）。
    """
    params = dict(kwargs)
    text = str(params.pop("text", "") or "")
    language = params.pop("language", None)
    ref_audio = params.pop("ref_audio", None)
    params.pop("ref_text", None)
    params.pop("out_dir", None)
    params.pop("out_name", None)
    if not text.strip():
        raise ValueError("未输入待合成文本")
    api_key = _api_key(params.pop("api_key", None))
    region = str(params.pop("region", "") or QWEN4TTS_REGION)
    base = _api_base(region)

    voice = str(params.pop("voice", "") or QWEN4TTS_VOICE).strip()
    if ref_audio:
        if not os.path.isfile(ref_audio):
            raise ValueError("请提供有效的参考音频文件")
        voice = _create_cloned_voice(ref_audio, api_key, base, logger)
        logger.info("本次使用复刻音色合成: %s", voice)
    else:
        logger.info("本次使用系统音色合成: %s", voice)

    defaults = {
        "format": QWEN4TTS_FORMAT,
        "sample_rate": QWEN4TTS_SAMPLE_RATE,
        "volume": QWEN4TTS_VOLUME,
        "rate": QWEN4TTS_RATE,
        "pitch": QWEN4TTS_PITCH,
        "seed": QWEN4TTS_SEED,
        "enable_ssml": QWEN4TTS_ENABLE_SSML,
        "speaker_timbre": QWEN4TTS_SPEAKER_TIMBRE,
        "speaker_prosody": QWEN4TTS_SPEAKER_PROSODY,
        "speech_mode": QWEN4TTS_SPEECH_MODE,
        "duration": float(QWEN4TTS_DURATION or 0),
    }
    extra: dict = dict(defaults)
    for key in _PASSTHROUGH_KEYS + ("format", "sample_rate"):
        if key in params and params[key] not in (None, ""):
            extra[key] = params[key]
    if ref_audio and not extra.get("speaker_timbre"):
        extra["speaker_timbre"] = voice
    if language and str(language).strip().lower() not in ("auto", ""):
        extra["language_hints"] = [str(language).strip()]

    ssml = bool(extra.get("enable_ssml"))
    duration = float(extra.get("duration") or 0)
    chunks = _split_text(text.strip(), ssml)
    logger.info("云端合成 %d 段文本（地域：%s）…", len(chunks), region)
    pieces: list[np.ndarray] = []
    sr = int(extra["sample_rate"])
    total_chars = sum(len(part) for part in chunks) or 1
    char_cursor = 0
    duration_used = 0.0
    for index, chunk in enumerate(chunks):
        chunk_extra = dict(extra)
        if duration > 0 and len(chunks) > 1:
            char_cursor += len(chunk)
            target = duration if index + 1 == len(chunks) \
                else duration * char_cursor / total_chars
            chunk_extra["duration"] = round(target - duration_used, 2)
            duration_used += chunk_extra["duration"]
        audio, chunk_sr = _synthesize_chunk(chunk, voice, api_key, base,
                                            chunk_extra, logger)
        if index and chunk_sr != sr:
            raise RuntimeError("分段音频采样率不一致")
        sr = chunk_sr
        pieces.append(audio)
        if index + 1 < len(chunks):
            pieces.append(np.zeros(int(sr * 0.2), dtype=np.float32))
    combined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    return AudioResult(audio=combined, sampling_rate=sr, chunks=[])
