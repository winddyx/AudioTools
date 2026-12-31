#!/usr/bin/env python3
"""audio-tools 构建入口：仅用标准库，可直接 `python3 setup.py` 运行。

在 runtime/.venv-<app_id> 配置七个应用的独立 Python 环境，并在 apps/ 下生成
七个 macOS 应用。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
UI = ROOT / "src" / "ui"
APPS = ROOT / "apps"
VERSION = "0.3.0"


@dataclass(frozen=True)
class AppSpec:
    name: str
    binary: str
    bundle_id: str
    icon: str


APP_SPECS = (
    AppSpec("OmniVoice", "omnivoice", "com.audiotools.omnivoice", "OmniVoice.icns"),
    AppSpec("Qwen3TTS", "qwen3tts", "com.audiotools.qwen3tts", "Qwen3TTS.icns"),
    AppSpec("IndexTTS2.5", "indextts2", "com.audiotools.indextts2", "IndexTTS2.5.icns"),
    AppSpec("HyMT", "hymt", "com.audiotools.hymt", "HyMT.icns"),
    AppSpec("Qwen3ASR", "qwen3asr", "com.audiotools.qwen3asr", "Qwen3ASR.icns"),
    AppSpec("VoxCPM", "voxcpm", "com.audiotools.voxcpm", "VoxCPM.icns"),
    AppSpec("QwenAudio4TTS", "qwenaudio4", "com.audiotools.qwenaudio4", "QwenAudio4TTS.icns"),
)

# 每个应用独立虚拟环境，统一放在 runtime/.venv-<app_id>。
# Qwen3-ASR 官方包钉死 transformers==4.57.6，Qwen3-TTS 官方包钉死
# transformers==4.57.3，IndexTTS 官方仓库钉死 transformers==4.52.1 /
# torch==2.8.*，VoxCPM 官方包依赖面大（gradio / datasets / librosa 等），
# 与 omnivoice 需要的 transformers>=5.3.0 不兼容，因此六应用全部隔离。
# QwenAudio4TTS 走千问AI平台云端 HTTP API，无本地权重，无需 torch / funasr。
# TTS 应用另装 funasr：设置参考音频时前端会调 transcribe（SenseVoice）。
BASE_PACKAGES = ("soundfile", "numpy", "huggingface_hub", "zhconv>=1.4.3",
                 "torch", "torchaudio", "funasr")
BASE_IMPORTS = ("soundfile", "numpy", "huggingface_hub", "zhconv",
                "torch", "funasr")

APP_VENVS: dict[str, dict[str, object]] = {
    "omnivoice": {
        "packages": (*BASE_PACKAGES, "omnivoice"),
        "imports": (*BASE_IMPORTS, "omnivoice"),
    },
    "hymt": {
        "packages": BASE_PACKAGES,
        "imports": BASE_IMPORTS,
    },
    "qwen3asr": {
        "packages": ("qwen-asr", "torch"),
        "imports": ("qwen_asr", "torch"),
    },
    "qwen3tts": {
        "packages": ("qwen-tts", "torch", "funasr"),
        "imports": ("qwen_tts", "torch", "funasr"),
    },
    "indextts2": {
        # index-tts 无 PyPI 包：vendor 官方仓库源码，从本地安装
        "vendor": ("https://github.com/index-tts/index-tts.git",
                   "runtime/vendor/indextts"),
        "packages": ("./runtime/vendor/indextts", "funasr"),
        "imports": ("indextts", "torch", "funasr"),
    },
    "voxcpm": {
        "packages": ("voxcpm", "torch", "funasr"),
        "imports": ("voxcpm", "torch", "funasr"),
    },
    "qwenaudio4": {
        "packages": ("soundfile", "numpy"),
        "imports": ("soundfile", "numpy"),
    },
}


def ensure_app_venvs(uv: str | None) -> None:
    """创建/校验 runtime/.venv-<app_id>（gitignore）。幂等：环境已存在且
    依赖可用时跳过；存在但依赖缺失时就地补装，不重建。"""
    RUNTIME.mkdir(exist_ok=True)
    for app_id, spec in APP_VENVS.items():
        packages = spec["packages"]
        venv = RUNTIME / f".venv-{app_id}"
        python = venv / "bin" / "python"
        if python.is_file():
            imports = "; ".join(f"import {name}" for name in spec["imports"])
            check = subprocess.run(
                [str(python), "-c", imports],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if check.returncode == 0:
                print(f"应用专用环境已就绪: {venv.relative_to(ROOT)}")
                continue
            print(f"应用专用环境 {venv.name} 依赖缺失，就地补装 …")
        else:
            print(f"创建应用专用环境 {venv.name}（{'、'.join(packages)}）…")
        if uv is None:
            fail(f"未找到 uv，无法创建 {venv.name}")
        vendor = spec.get("vendor")
        if vendor:
            url, rel = vendor
            if not (ROOT / rel / ".git").is_dir():
                print(f"获取 vendor 源码 {rel}（浅克隆，跳过 LFS）…")
                env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
                run(["git", "clone", "--depth", "1", url, rel],
                    env=env, cwd=ROOT)
        if not python.is_file():
            run([uv, "venv", str(venv)], cwd=ROOT)
        run([uv, "pip", "install", "--python", str(python), *packages], cwd=ROOT)


def fail(message: str) -> None:
    print(f"错误：{message}", file=sys.stderr)
    raise SystemExit(1)


def find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for directory in (
        Path.home() / ".cargo" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ):
        candidate = directory / name
        if candidate.is_file():
            return str(candidate)
    return None


def run(command: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print("  " + " ".join(command))
    subprocess.run(command, check=True, env=env, cwd=cwd)


def ensure_environment() -> None:
    if sys.version_info < (3, 10):
        fail("需要 Python 3.10 或更高版本")
    if not (ROOT / "src" / "backend.py").is_file() or not (UI / "Cargo.toml").is_file():
        fail(f"{ROOT} 不是 audio-tools 工程根目录")
    if find_tool("uv") is None:
        fail("未找到 uv，无法创建 runtime/.venv-<app_id>；请先安装 uv")
    if find_tool("cargo") is None:
        fail("未找到 cargo；请先安装 Rust 工具链（rustup）")
    for tool in ("codesign", "plutil"):
        if find_tool(tool) is None:
            fail(f"未找到 {tool}；请在 macOS 上运行")


def rust_env() -> dict[str, str]:
    env = os.environ.copy()
    remaps = []
    if " " not in str(ROOT) and " " not in str(Path.home()):
        remaps = [
            f"--remap-path-prefix={ROOT}=/build/audio-tools",
            f"--remap-path-prefix={Path.home()}=/build",
        ]
    if remaps:
        previous = env.get("RUSTFLAGS", "").strip()
        env["RUSTFLAGS"] = " ".join([previous, *remaps]).strip()
    return env


def build_binaries() -> Path:
    cargo = find_tool("cargo")
    assert cargo is not None
    raw_target = os.environ.get("CARGO_TARGET_DIR")
    target = Path(raw_target).expanduser() if raw_target else UI / "target"
    if not target.is_absolute():
        target = (ROOT / target).resolve()
    print("构建 Rust 前端…")
    run(
        [
            cargo,
            "build",
            "--release",
            "--manifest-path",
            str(UI / "Cargo.toml"),
            "--target-dir",
            str(target),
        ],
        env=rust_env(),
        cwd=ROOT,
    )
    return target / "release"


def info_plist(spec: AppSpec) -> str:
    name = escape(spec.name)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>{name}</string>
    <key>CFBundleExecutable</key>
    <string>{name}</string>
    <key>CFBundleIconFile</key>
    <string>{escape(spec.icon)}</string>
    <key>CFBundleIdentifier</key>
    <string>{escape(spec.bundle_id)}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>{name}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{VERSION}</string>
    <key>CFBundleVersion</key>
    <string>{VERSION}</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.utilities</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSHumanReadableCopyright</key>
    <string>audio-tools contributors</string>
</dict>
</plist>
"""


def package_app(spec: AppSpec, release: Path) -> Path:
    app = APPS / f"{spec.name}.app"
    contents = app / "Contents"
    macos = contents / "MacOS"
    resources = contents / "Resources"
    if app.exists():
        shutil.rmtree(app)
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)

    binary = release / spec.binary
    if not binary.is_file():
        fail(f"缺少构建产物 {binary}")
    shutil.copy2(binary, macos / spec.name)
    (macos / spec.name).chmod(0o755)
    (contents / "PkgInfo").write_text("APPL????", encoding="utf-8")
    (contents / "Info.plist").write_text(info_plist(spec), encoding="utf-8")

    icon = UI / "icons" / spec.icon
    if not icon.is_file():
        fail(f"缺少图标 {icon}")
    shutil.copy2(icon, resources / spec.icon)
    for name in ("LICENSE", "NOTICE"):
        source = ROOT / name
        if source.is_file():
            shutil.copy2(source, resources / name)

    plutil = find_tool("plutil")
    codesign = find_tool("codesign")
    assert plutil is not None and codesign is not None
    run([plutil, "-lint", str(contents / "Info.plist")])
    run([codesign, "--force", "--sign", "-", "--timestamp=none", str(app)])
    return app


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    print(f"audio-tools {VERSION}")
    try:
        ensure_environment()
        ensure_app_venvs(find_tool("uv"))
        APPS.mkdir(exist_ok=True)
        release = build_binaries()
        print("打包应用…")
        built = [package_app(spec, release) for spec in APP_SPECS]
    except subprocess.CalledProcessError as exc:
        fail(f"命令失败（退出码 {exc.returncode}）：{' '.join(map(str, exc.cmd))}")
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        raise SystemExit(130) from None
    for app in built:
        print(f"已生成 {app.relative_to(ROOT)}")
    print(f"完成，共 {len(built)} 个应用。打开：open apps/OmniVoice.app")


if __name__ == "__main__":
    main()
