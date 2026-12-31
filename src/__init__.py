"""
audio-tools 核心包（src/）。

v4：各应用使用官方引擎与官方模型，抛弃 audio.cpp 统一引擎（omnivoice /
qwen3_tts / indextts2 / qwen3_asr 均已切换；audio.cpp 不再被任何应用使用）。

- config：从 runtime/config/ 读取推理生成参数（唯一设置源）
- models：全局模型与引擎配置（仓库、权重目录、llama.cpp / audio.cpp 构建参数）
- ms：ModelScope 匿名下载（免认证，模型落工程 runtime/models/）
- omnivoice_tts：TTS 模型核心（官方 omnivoice 包，PyTorch；模块名避开
  与官方包 omnivoice 的重名）
- qwen3_tts：TTS 模型核心（官方 qwen-tts 包，应用专用 venv runtime/.venv-qwen3tts）
- indextts2：TTS 模型核心（官方 index-tts 仓库代码，runtime/vendor/indextts，
  应用专用 venv runtime/.venv-indextts2）
- voxcpm_tts：TTS 模型核心（官方 voxcpm 包，应用专用 venv runtime/.venv-voxcpm；
  模块名避开与官方包 voxcpm 的重名）
- sensevoice：ASR 核心（官方 funasr，iic/SenseVoiceSmall）
- qwen3_asr：ASR 核心（官方 qwen-asr 包，应用专用 venv runtime/.venv-qwen3asr）
- audiocpp：共享类型 AudioResult / ChunkInfo 与引擎运行器（现无应用使用
  引擎运行器，仅保留类型与 release 钩子）
- hf：HuggingFace 下载与缓存管理（供 llamarun 的 GGUF 下载使用）
- hymt2 / llamarun：粤语翻译（Hy-MT2 + llama.cpp 子进程）
- pipeline：统一编排 synthesize()
- backend：桌面应用的一次性 Python worker（NDJSON 协议）
"""

from .audiocpp import AudioResult, ChunkInfo
from .config import (
    Config,
    _quiet_hf_logs,
    _to_bool,
    get_best_device,
)
from .hf import _HF_MIRROR, _hf_download, _switch_hf_endpoint, resolve_path
from .pipeline import SynthesisResult, synthesize
from .sensevoice import _transcribe_ref

__all__ = [
    "Config", "_to_bool", "_quiet_hf_logs", "get_best_device",
    "_transcribe_ref",
    "AudioResult", "ChunkInfo",
    "_HF_MIRROR", "_hf_download", "_switch_hf_endpoint", "resolve_path",
    "SynthesisResult", "synthesize",
]