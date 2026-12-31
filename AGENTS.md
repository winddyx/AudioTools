# audio-tools

七个独立 macOS 桌面应用：共用 Rust CPUI 前端（`src/ui/`，`cpui = "=0.1.4"`）+ 一次性 Python 后端（`src/backend.py`）。前六个本地应用的 TTS / ASR 用官方 PyTorch 引擎，Hy-MT2 粤语翻译用 llama.cpp；模型权重经 ModelScope 匿名下载（`src/ms.py`），HyMT GGUF 走 HF（`src/hf.py`）。第七个 `QwenAudio4TTS` 走千问AI平台云端 HTTP API（`src/qwen_audio4_tts.py`，无本地权重，需 API Key）。每应用只加载自己的模型，不新增 Web/CLI 入口。

## 路径与版本管理

- `runtime/config`（`engine.json`、`hymt2_prompt.txt`、`apps/<id>.json`）纳入 git；`runtime/.local/`（云端 API Key）、`runtime/models`、`runtime/vendor`、`runtime/.venv-<app_id>`、`runtime/.tmp/`、`apps/`、`src/ui/target/` 均在 `.gitignore` 中。
- Python 路径常量唯一来源 `src/config.py` 的 `RUNTIME_DIR` / `CONFIG_DIR` / `MODELS_DIR` / `VENDOR_DIR` / `TMP_DIR`；Rust 侧读 `src/ui/src/config.rs`（`config_relative()`）与 `src/ui/src/paths.rs`（`detect_root()` / `detect_python()`）。
- 一切缓存、模型、作业产物只写工程内；不写系统或用户目录。`backend.py` 的 `_setup_project_tmp()` 在导入核心模块前把 `TMPDIR` / `HF_HOME` / `MODELSCOPE_CACHE` / `TORCH_HOME` 等收进 `runtime/.tmp/`；应用启动清理 `runtime/.tmp/jobs` 遗留。
- 个人 fork，push 走 `origin main`；绝不向上游（audio.cpp 等）提交 PR/issue。当前分支 `v5`。

## 命令

```bash
python3 setup.py                                   # 仅标准库；创建/校验七个 venv 并构建 apps/ 下七个 .app
cargo check --manifest-path src/ui/Cargo.toml
cargo test --manifest-path src/ui/Cargo.toml --lib  # 11 项单测（waveform / config / audio / app / backend）
runtime/.venv-omnivoice/bin/python -m compileall -q src
cargo run --release --manifest-path src/ui/Cargo.toml --bin omnivoice
```

真实素材验证（用真实 wav 跑一次对应 worker；`out_dir` 写 `runtime/.tmp/jobs`）：

```bash
printf '%s\n' '{"protocol":1,"op":"transcribe","params":{"ref_audio":"/abs/ref.wav","device":"cpu"}}' \
  | runtime/.venv-omnivoice/bin/python src/backend.py --app omnivoice
```

`setup.py` 的 `APP_VENVS` 是依赖清单唯一来源（根目录无 `pyproject.toml` / `uv.lock`）；`uv venv` + `uv pip install` 幂等创建/就地补装 `runtime/.venv-<app_id>`。改动后按 `compileall` → `cargo check` / `cargo test --lib` → 真实 wav 请求 → `python3 setup.py` 顺序验证，确认后才 commit/push。

## 环境与依赖坑

- 七应用全部独立 `runtime/.venv-<app_id>`：官方包钉死版本互不兼容（`qwen-asr` 钉 `transformers==4.57.6`，`qwen-tts` 钉 `4.57.3`，index-tts 钉 `4.52.1` / `torch==2.8.*` / `numpy==2.2.6` 且要求 Python >=3.10,<3.12，omnivoice 需 `transformers>=5.3.0`；voxcpm 依赖面大）。升级任一包先确认对应 venv 的钉死版本。
- `index-tts` 无 PyPI 包：`setup.py` 以 `GIT_LFS_SKIP_SMUDGE=1` 浅克隆到 `runtime/vendor/indextts` 后从本地安装。
- `src/backend.py` 必须延迟 `import src`：先把界面参数写成环境变量并跑 `_setup_project_tmp()`，再导入核心模块；勿把导入提到文件顶部。
- VoxCPM2 2.0.3 的 `generate` 无 seed 参数，`src/voxcpm_tts.py` 在生成前设 `torch.manual_seed`。IndexTTS-2.5 在 Apple Silicon 走 MPS（fp32），情感文本控制打开时才加载 QwenEmotion。
- `QwenAudio4TTS` 的配置 `cloud: true`：参考音频可选、不跑 SenseVoice 本地转写；API Key 由界面填写并落 `runtime/.local/qwenaudio4.json`（权限 0600，gitignore），随任务参数传给 worker 写成 `QWEN4TTS_API_KEY`，绝不进日志与 git；复刻音色按地域、账号与参考音频 sha256 缓存于 `runtime/.local/qwen4tts_voices.json`（权限 0600，gitignore）。`QWEN4TTS_API_BASE` 可覆盖 API 基址（测试用）。

## 前后端契约

- 协议：stdin 一行 JSON，stdout NDJSON（`ready` / `log` / `result` / `done` / `error`），任务结束 worker 退出。`--app <id>` 或 `AUDIOTOOLS_APP` 选应用；`op` 仅 `transcribe` / `clone` / `translate`。取消必须杀进程组。
- 参数只放 `runtime/config/apps/<id>.json` 的 `parameters`（`kind`: `int` / `float` / `bool` / `text`，`group` 决定配置页分组）；共享设置放 `runtime/config/engine.json`。`src/config.py` 负责读取生成参数与同名 env 覆盖，模型 / 引擎仓库与权重目录常量在 `src/models.py`，勿在其他文件散落默认值。
- 界面参数经 `backend.py` 的 `_ENV_BY_APP` 映射为环境变量；未映射键（如 `emo_audio`）随 `inference` 字典透传。界面修改自动写回 JSON；配置缺失时 Rust `config::ensure_config` 按内置模板生成。
- 输出命名 `<out_dir>/<out_name>.<unix秒>.wav`，同秒冲突递增；唯一事实来源 `pipeline._unique_out_path`。Qwen3ASR 是 `kind: "asr"` 转写应用，JSON 预览的 `op` 映射为 `transcribe`。

## UI 约束（方案 D）

- CPUI 即时模式、扁平布局，无嵌套卡片/折叠面板；全窗口统一 `PAGE_MARGIN_X = 40` / `PAGE_MARGIN_Y = 28`；三 Tab 左对齐、状态条同栏右对齐；三个页面正文嵌入同一滚动区，全局固定 864×700，页面不调用 `set_window_size`。
- 标题栏高度严格取 `title_bar_insets().height` 与 macOS 红绿灯对齐；`integrated_title_bar(true)` 下 cpui 会把 `mouseDownCanMoveWindow` 置 NO，必须显式 `.drag_window()`，根容器铺 `bg(theme.background)` 保证全出血，并用 `set_toast_insets` 避开顶栏。
- 生成页 640 px 单栏向导，配置页全宽分组参数 + 下方只读 JSON 预览（不左右分栏），日志页按级别筛选；运行日志不在生成页重复显示。cpui 0.1.4 的 `textarea` 只跟随光标滚动且滚动条默认悬停才显示，多行输入框统一经 `App::scrollable_textarea` 包一层固定高度 `ui.scroll()`，按 `App::textarea_rows` 撑高内容并在右侧常驻绘制独立滚动条。文案简体中文，不用 emoji。
- 详细设计与交互原型见 `src/ui/DESIGN.md` 与 `src/ui/DESIGN.html`，使用说明见 `README.md`。
- 本机专属记忆见 `memory/MEMORY.md`（`/memory/` 已 gitignore，不纳入版本管理）。
