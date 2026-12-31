# AudioTools

七个独立运行的 macOS 桌面应用，界面用 Rust [CPUI](https://github.com/DEEIX-AI/cpui)
编写，推理在本机 Python 子进程中完成：TTS / ASR 全部用官方引擎
（[omnivoice](https://github.com/k2-fsa/OmniVoice) /
[qwen-tts](https://github.com/QwenLM/Qwen3-TTS) /
[index-tts](https://github.com/index-tts/index-tts) /
[funasr](https://github.com/modelscope/FunAudioLLM) /
[qwen-asr](https://github.com/QwenLM/Qwen3-ASR) /
[voxcpm](https://github.com/OpenBMB/VoxCPM)，均 PyTorch），Hy-MT2 粤语
翻译用 llama.cpp。模型权重从 ModelScope 匿名下载。不使用 WebView，不上传
音频和文本。

| 应用 | 业务 | 模型 |
|---|---|---|
| `OmniVoice.app` | 多语言零样本语音克隆 | OmniVoice |
| `Qwen3TTS.app` | 零样本语音克隆 | Qwen3-TTS 12Hz 1.7B Base |
| `IndexTTS2.5.app` | 中/英/日/西/阿五语言零样本语音克隆，支持情感控制 | IndexTTS-2.5 |
| `HyMT.app` | 普通话到粤语文案翻译 | Hy-MT2-1.8B |
| `Qwen3ASR.app` | 语音转写（30 种语言与 22 种中文方言） | Qwen3-ASR-1.7B |
| `VoxCPM.app` | 零样本语音克隆（30 种语言与 9 种中文方言，48kHz） | VoxCPM2 |
| `QwenAudio4TTS.app` | 云端语音合成，支持系统音色与参考音频复刻、方言与重音标签 | [Qwen-Audio-4-TTS](https://www.qianwenai.com/models/qwen-audio-4-tts?region=cn-beijing&service-site=asia-pacific-china) |

前六个应用在本机推理；`QwenAudio4TTS.app` 调用千问AI平台 HTTP API，需在应用内
填写 API Key（保存在 `runtime/.local/qwenaudio4.json`，已 gitignore），
文本与参考音频会上传到所选地域。七个应用的 `.app` 由根目录 `setup.py` 生成到 `apps/` 下，不纳入 git。
界面采用「生成 / 模型配置 / 日志」三个顶部 Tab，窗口固定 864×700；
每个应用只加载自己的模型与配置。

## 目录

```
├── apps/                     # 构建产物（gitignore）
│   ├── OmniVoice.app
│   ├── Qwen3TTS.app
│   ├── IndexTTS2.5.app
│   ├── HyMT.app
│   ├── Qwen3ASR.app
│   ├── VoxCPM.app
│   └── QwenAudio4TTS.app
├── setup.py                  # 配置环境并构建 apps/
├── runtime/                  # 运行期目录（配置纳入 git，其余 gitignore）
│   ├── config/
│   │   ├── engine.json       # 引擎、ASR、翻译引擎、长文本分块
│   │   ├── hymt2_prompt.txt  # 粤语翻译默认提示词
│   │   └── apps/             # 每个应用的模型与生成参数
│   │       ├── omnivoice.json
│   │       ├── qwen3tts.json
│   │       ├── indextts2.json
│   │       ├── hymt.json
│   │       ├── qwen3asr.json
│   │       ├── voxcpm.json
│   │       └── qwenaudio4.json
│   │   └── .local/           # 云端 API Key（gitignore）
│   ├── models/               # 模型权重（ModelScope 下载或手工放置，gitignore）
│   ├── vendor/               # index-tts / llama.cpp 等第三方源码（gitignore）
│   └── .venv-<app_id>/       # 七个应用各自独立的 Python 环境（gitignore）
├── src/
│   ├── backend.py            # 唯一的 Python 入口：一次性 NDJSON worker
│   ├── config.py             # 读取 runtime/config/，环境变量覆盖
│   ├── ms.py                 # ModelScope 匿名下载（权重落 runtime/models/）
│   ├── audiocpp.py           # 共享类型 AudioResult / ChunkInfo（引擎运行器已不用）
│   ├── omnivoice_tts.py      # OmniVoice 模型核心（官方 omnivoice 包）
│   ├── qwen3_tts.py          # Qwen3-TTS 模型核心（官方 qwen-tts 包）
│   ├── indextts2.py          # IndexTTS-2.5 模型核心（官方 index-tts 仓库代码）
│   ├── voxcpm_tts.py         # VoxCPM2 模型核心（官方 voxcpm 包）
│   ├── qwen_audio4_tts.py    # Qwen-Audio-4-TTS 云端 HTTP API 核心
│   ├── sensevoice.py         # SenseVoice 参考音频转写（官方 funasr）
│   ├── qwen3_asr.py          # Qwen3-ASR 语音转写（官方 qwen-asr 包）
│   ├── hymt2.py              # Hy-MT2 粤语翻译
│   ├── llamarun.py           # llama.cpp 单次补全
│   ├── pipeline.py           # ASR → TTS → 写 WAV 编排
│   ├── hf.py                 # HuggingFace 下载（HyMT GGUF 用）
│   ├── ui/                   # Rust CPUI 前端（Cargo 工程）
│   └── docs/                 # 引擎说明
├── LICENSE                   # Apache License 2.0
└── NOTICE                    # 第三方组件与模型许可说明
```

## 运行逻辑

1. `.app` 启动的是 Rust 进程，窗口内容由 `App::ui()` 每帧重建。
2. 选择音频后，前端启动一次性 worker：

   ```bash
   runtime/.venv-omnivoice/bin/python src/backend.py --app omnivoice
   runtime/.venv-qwen3asr/bin/python src/backend.py --app qwen3asr
   ```

   解释器按应用选择 `runtime/.venv-<app_id>/bin/python`（七应用全部隔离，
   避免官方包钉死的 transformers / torch 版本互相冲突）。请求通过 stdin
   一行 JSON 传入，事件通过 stdout 逐行返回（`ready` / `log` / `result` /
   `done` / `error`）。任务结束后 worker 退出，不监听端口、不常驻。
3. 参考音频缺文本时，worker 先调用 SenseVoice 转写；克隆任务再按应用配置调用
   对应 TTS 模型；Qwen3ASR 应用直接调用 Qwen3-ASR 转写。输出与运行期缓存全部
   写在工程目录内（`runtime/.tmp/jobs`、`runtime/.tmp/` 缓存、`runtime/models/` 权重）。
4. 取消任务时前端向 worker 的进程组发送 `SIGTERM`，3 秒后 `SIGKILL`，同时结束
   引擎子进程。
5. 输入音频与生成结果展示 PCM WAV 波形包络，试听使用 macOS 自带 `afplay`。

## 配置

推理配置以 `runtime/config/` 为准：

- `runtime/config/apps/<id>.json` 定义应用标题、模型权重仓库、语言/设备列表、抽卡次数
  与生成参数。参数 `kind` 支持 `int` / `float`（数值输入）、`bool`（开关）、
  `text`（文本框）；各模型官方引擎的可配参数已全部暴露到「模型配置」页的分组表单
  （OmniVoice 的扩散与解码参数及分段生成开关、Qwen3-TTS 的采样与 Subtalker
  参数、IndexTTS-2.5 的采样/分段/语速与情感控制、Qwen3-ASR 的上下文偏置与
  推理批大小、VoxCPM2 的 CFG 引导/推理步数/长度/规范化/去噪、HyMT 的采样/
  Min-P 与种子）。IndexTTS-2.5 另有情感参考音频
  选择（`emo_audio` 标志），情感文本控制打开时按需加载 QwenEmotion 模型。
- `runtime/config/engine.json` 定义引擎仓库/分支、ASR 权重、翻译引擎、长文本分块等。
- `runtime/config/hymt2_prompt.txt` 是翻译提示词模板，含 `{text}` 占位。
- `QwenAudio4TTS.app` 的 API Key 在「生成 / 云端鉴权」或「模型配置 / 云端鉴权」
  填写后保存到 `runtime/.local/qwenaudio4.json`（不纳入版本管理，权限 0600），
  也可通过 `DASHSCOPE_API_KEY` / `QWEN4TTS_API_KEY` 覆盖；地域在 `qwenaudio4.json`
  的 `region` 参数中切换（`cn-beijing` / `ap-southeast-1`）。参考音频可选，
  选中后经 Base64 Data URI 创建复刻音色并按地域、账号与内容哈希缓存于 `runtime/.local/qwen4tts_voices.json`（权限 0600）。

界面上的修改自动保存：参数、设备、语言、抽卡次数任一变化即写回对应 JSON，
下次启动沿用；"恢复默认"按已保存默认值重置。配置文件不存在时应用按内置
模板自动生成，无需手工创建。同名环境变量仍可临时覆盖。流水线内部参数
（OmniVoice 的首尾静音处理、HyMT 的超时）不暴露，保留在代码与配置中。

## 构建与运行

```bash
python3 setup.py              # 配置七个应用 venv 并构建 .app 到 apps/
open apps/OmniVoice.app      # 或 apps/Qwen3TTS.app / apps/IndexTTS2.5.app /
                             # apps/HyMT.app / apps/Qwen3ASR.app / apps/VoxCPM.app /
                             # apps/QwenAudio4TTS.app
```

`setup.py` 仅用 Python 标准库，可直接 `python3 setup.py` 运行；它通过 `uv venv` /
`uv pip install` 在 `runtime/.venv-<app_id>` 创建并校验七个应用专用 venv
（index-tts 源码先浅克隆到 `runtime/vendor/indextts`），随后构建 Rust release
二进制并做 ad-hoc 签名。根目录不保留 `pyproject.toml` / `uv.lock`。
`apps/` 不纳入 git。七个应用分别使用
`src/ui/icons/<App>.icns`，图标为项目原创的模型配色标识，不使用模型官方 logo。

开发时也可以直接运行：

```bash
cargo run --release --manifest-path src/ui/Cargo.toml --bin omnivoice
```

首次执行转写、克隆或翻译时会下载模型权重（ModelScope 或 HF），耗时较长。
`runtime/vendor/`、`runtime/models/`、`runtime/.venv-*/` 已在 gitignore 中。

## 模型与缓存

- 模型权重从 ModelScope 匿名下载（`src/ms.py`），落工程目录 `runtime/models/<仓库名>`；
  手工放置同结构目录时优先使用。HyMT GGUF 仍走 HF 缓存。
- 运行期缓存与作业产物全部收在工程 `runtime/.tmp/`（backend 启动时设置 `TMPDIR` /
  `HF_HOME` / `MODELSCOPE_CACHE` / `TORCH_HOME` 等），不写工程目录以外。
- `runtime/config/apps/*.json` 中的 `model.repo` / `model.file` / `model.local` 是权重
  定位的唯一配置入口。
- IndexTTS-2.5 首次运行时，官方代码自动下载辅助模型（BigVGAN / CAMPPlus /
  w2v-bert-2.0）到 `runtime/models/IndexTTS-2.5/hf_cache`。

## 当前范围

- 只保留六个本地应用对应的模型、一个翻译模型与一个云端 TTS 模型；SRT 字幕、Web 页面、CLI 入口以及
  FireRedTTS-3 / CosyVoice-3 / MOSS / Fish Audio / AuK 已移除。
- 输入音频只接受 WAV；不支持麦克风录音、波形编辑与断点续跑。
- `.app` 通过可执行文件相对位置、`AUDIOTOOLS_ROOT`、当前目录及常见位置定位
  工程；当前只支持本机仓库模式，尚未内置自包含的 Python 运行时。前端不在工程
  目录以外创建或写入任何文件，工程定位不依赖外部持久化状态。

## 开源协议

本项目以 [Apache License 2.0](LICENSE) 发布，第三方组件与模型许可见
[NOTICE](NOTICE)。IndexTTS-2.5 的官方代码与权重为 bilibili Model Use
License（非 Apache），仅按原样调用。
