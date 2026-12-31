# AudioTools CPUI 前端

七个二进制共用同一套 Rust 界面与状态机，由 `AppKind` 选择应用配置：

| 二进制 | 应用 | 业务 |
|---|---|---|
| `omnivoice` | apps/OmniVoice.app | 语音克隆 |
| `qwen3tts` | apps/Qwen3TTS.app | 语音克隆 |
| `indextts2` | apps/IndexTTS2.5.app | 语音克隆 |
| `hymt` | apps/HyMT.app | 粤语翻译 |
| `qwen3asr` | apps/Qwen3ASR.app | 语音转写 |
| `voxcpm` | apps/VoxCPM.app | 语音克隆 |
| `qwenaudio4` | apps/QwenAudio4TTS.app | 云端语音合成（千问AI平台 API） |

每个应用使用 `icons/<App>.icns`：OmniVoice 青色、Qwen3TTS 紫色、IndexTTS2.5
橙色、HyMT 蓝色、Qwen3ASR 绿色、VoxCPM 蓝青、QwenAudio4TTS 蓝色；图标为项目原创，不使用
模型官方 logo。

界面是 CPUI 即时模式：每个应用一个窗口，顶部「生成 / 模型配置 / 日志」三个
Tab。生成页为 640 px 单栏向导，正文按配置 `kind` 分三套：clone（参考音频 +
参考文本 + 待合成文本）、translate（文案 + 提示词）、asr（音频 + 转写文本），
下方为结果列表；运行日志只在日志页按级别筛选显示。模型配置页全宽排列
设备、语言、抽卡次数与按组排列的模型参数，只读推理参数预览放在最下方，修改自动
保存（上下布局，不左右分栏）。窗口默认 864×700，高度由全局统一控制；标题栏与 macOS 红绿灯对齐，
Tab 左对齐、状态条在同一栏右对齐，页面内容嵌入同一个滚动区，切换 Tab 不改变
窗口高度。详细设计与交互原型见 `DESIGN.md` 与 `DESIGN.html`。

## 代码

- `lib.rs`：`run(AppKind)`，统一窗口尺寸与标题。
- `config.rs`：应用身份、`runtime/config/apps/*.json` 读取、参数类型与默认值。
- `app.rs`：全部界面绘制、文件选择、拖放、任务生命周期与日志。
- `backend.rs`：启动 `src/backend.py`，读取 NDJSON，取消时杀进程组。
- `paths.rs`：工程根（只读探测，不写外部状态）、Python 解释器
  （`runtime/.venv-<app_id>` 专用 venv）。
- `audio.rs`：`afplay` 试听。

## 构建

```bash
# 只编译
cargo build --release --manifest-path src/ui/Cargo.toml

# 生成七个 apps/ 下的 .app
python3 setup.py

# 开发运行
cargo run --release --manifest-path src/ui/Cargo.toml --bin omnivoice
```

根目录 `setup.py` 把可执行文件、`icons/<App>.icns`、`Info.plist`、`LICENSE` 与
`NOTICE` 放进 `apps/<App>.app/Contents/`，然后做 ad-hoc 签名。`apps/` 是构建
产物，已被 gitignore。

## 前后端协议

前端每次任务启动一个 worker（使用 `runtime/.venv-<app_id>/bin/python`）：

```bash
runtime/.venv-omnivoice/bin/python src/backend.py --app <id>
runtime/.venv-qwen3asr/bin/python src/backend.py --app qwen3asr
```

请求是一行 JSON，事件是逐行 NDJSON。前端只处理 `log`、`result`、`done`、
`error`；任务结束或取消后 worker 退出，前端删除本次任务目录。
