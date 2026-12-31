//! 运行环境定位：audio-tools 工程根、Python 解释器。
//!
//! 工作区约定：本前端不在工程目录以外创建或写入任何文件（包括
//! `~/Library/Application Support`）；工程定位只读，运行期产物全部落
//! 工程 `runtime/.tmp/`。

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Python(PathBuf);

impl Python {
    pub fn command(&self, _root: &Path) -> (PathBuf, Vec<OsString>) {
        (self.0.clone(), Vec::new())
    }

    pub fn describe(&self) -> String {
        self.0.display().to_string()
    }
}

/// 工程运行期目录：缓存与作业产物统一放 runtime/.tmp/（不写工程目录以外）。
pub fn tmp_dir(root: &Path) -> PathBuf {
    root.join("runtime").join(".tmp")
}

pub fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn is_project_root(path: &Path) -> bool {
    // 只要求 src/backend.py；config/apps 可由应用启动时自动生成，
    // 不因配置缺失而判定工程目录无效。
    path.join("src/backend.py").is_file()
}

fn normalize(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// 依次尝试：环境变量、当前目录及父目录、可执行文件所在目录及父目录、
/// 常见位置。只读探测，不依赖也不写入任何外部状态；`.app` 位于工程
/// `apps/` 内，可执行文件相对探测始终可用。
pub fn detect_root() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(value) = env::var_os("AUDIOTOOLS_ROOT") {
        candidates.push(PathBuf::from(value));
    }
    if let Ok(cwd) = env::current_dir() {
        let mut cursor = Some(cwd.as_path());
        for _ in 0..4 {
            if let Some(dir) = cursor {
                candidates.push(dir.to_path_buf());
                cursor = dir.parent();
            }
        }
    }
    // 不写入编译期绝对路径：从可执行文件位置向上找，兼容 apps/<App>.app 与 src/ui/target。
    if let Ok(exe) = env::current_exe() {
        let mut cursor = exe.parent();
        for _ in 0..6 {
            let Some(dir) = cursor else { break };
            candidates.push(dir.to_path_buf());
            cursor = dir.parent();
        }
    }
    candidates.push(home_dir().join("workspace/audio-tools"));
    candidates.push(home_dir().join("audio-tools"));
    candidates.push(home_dir().join("Developer/audio-tools"));

    let mut seen = Vec::new();
    for candidate in candidates {
        let path = normalize(&candidate);
        if seen.contains(&path) {
            continue;
        }
        seen.push(path.clone());
        if is_project_root(&path) {
            return Some(path);
        }
    }
    None
}

fn executable(path: &Path) -> bool {
    path.is_file()
}

/// 应用解释器：每个应用独立使用 `runtime/.venv-<app_id>/bin/python`。
pub fn detect_python(root: &Path, app_id: &str) -> Option<Python> {
    let dedicated = root
        .join("runtime")
        .join(format!(".venv-{}", app_id))
        .join("bin/python");
    executable(&dedicated).then_some(Python(dedicated))
}

/// 给子进程用的 PATH：Finder 启动时继承不到 homebrew。
pub fn child_path() -> String {
    "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin".to_string()
}
