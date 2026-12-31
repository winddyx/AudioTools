//! 协议与界面共用的数据类型。

use std::path::PathBuf;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    Transcribe,
    Clone,
    Translate,
    Asr,
}

impl JobKind {
    pub fn label(self) -> &'static str {
        match self {
            JobKind::Transcribe => "参考音频转写",
            JobKind::Clone => "语音克隆",
            JobKind::Translate => "粤语翻译",
            JobKind::Asr => "语音转写",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LogLine {
    pub time: String,
    pub level: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct AudioOut {
    pub path: PathBuf,
    pub duration_sec: f64,
}

pub struct PendingSave {
    pub src: PathBuf,
}
