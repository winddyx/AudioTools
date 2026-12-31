//! 七个应用共用的方案 D 界面：顶部「生成 / 模型配置 / 日志」三个 Tab。

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cpui::{App as CpuiApp, FileDialog, Shortcut, Sizing, Ui};
use serde_json::{json, Value};

use crate::audio::Player;
use crate::backend::{self, RunningJob, WorkerEvent};
use crate::config::{self, AppConfig, AppKind, ParamSpec, ParamValue};
use crate::model::{AudioOut, JobKind, LogLine, PendingSave};
use crate::paths::{self, Python};
use crate::theme::{self, Accent};
use crate::waveform::{self, Waveform};

const DLG_ROOT: &str = "dlg_root";
const DLG_REF: &str = "dlg_ref";
const DLG_EMO_REF: &str = "dlg_emo_ref";
const DLG_TXT: &str = "dlg_txt";
const DLG_SAVE: &str = "dlg_save";
const DLG_ASR: &str = "dlg_asr";

pub(crate) const MAX_LOGS: usize = 500;

/// 全窗口统一的页边距，保证三页内容与窗边留出一致的呼吸空间。
const PAGE_MARGIN_X: f32 = 40.0;
const PAGE_MARGIN_Y: f32 = 28.0;

/// 主界面的三个页面：单栏生成、模型配置、运行日志。
#[derive(Clone, Copy, PartialEq, Debug)]
enum Page {
    Generate,
    Config,
    Log,
}

/// 日志页级别筛选。
#[derive(Clone, Copy, PartialEq, Debug)]
enum LogFilter {
    All,
    Info,
    Warn,
    Error,
}

pub struct CloneState {
    pub ref_audio: Option<PathBuf>,
    /// 情感参考音频（可选；仅配置声明 emo_audio 的应用显示，如 IndexTTS-2.5）
    pub emo_audio: Option<PathBuf>,
    pub ref_text: String,
    pub text: String,
    pub loaded_txt: Option<PathBuf>,
    pub device: String,
    pub language: String,
    pub draw_count: i32,
    pub values: BTreeMap<String, ParamValue>,
    pub results: Vec<AudioOut>,
}

impl CloneState {
    fn new(config: &AppConfig) -> Self {
        Self {
            ref_audio: None,
            emo_audio: None,
            ref_text: String::new(),
            text: String::new(),
            loaded_txt: None,
            device: config.default_device.clone().unwrap_or_else(|| "auto".to_string()),
            language: config.default_language.clone().unwrap_or_else(|| "Auto".to_string()),
            draw_count: config.draw_count.max(1),
            values: config.default_values(),
            results: Vec::new(),
        }
    }
}

pub struct TranslateState {
    pub src: String,
    pub out: String,
    pub prompt: String,
    pub loaded_txt: Option<PathBuf>,
    pub device: String,
    pub values: BTreeMap<String, ParamValue>,
}

pub struct AsrState {
    pub audio: Option<PathBuf>,
    pub text: String,
    pub device: String,
    pub language: String,
    pub values: BTreeMap<String, ParamValue>,
}

impl AsrState {
    fn new(config: &AppConfig) -> Self {
        Self {
            audio: None,
            text: String::new(),
            device: config.default_device.clone().unwrap_or_else(|| "auto".to_string()),
            language: config.default_language.clone().unwrap_or_else(|| "Auto".to_string()),
            values: config.default_values(),
        }
    }
}

impl TranslateState {
    fn new(config: &AppConfig, prompt: String) -> Self {
        Self {
            src: String::new(),
            out: String::new(),
            prompt,
            loaded_txt: None,
            device: config.default_device.clone().unwrap_or_else(|| "auto".to_string()),
            values: config.default_values(),
        }
    }
}

pub struct App {
    kind: AppKind,
    root: Option<PathBuf>,
    python: Option<Python>,
    config: Option<AppConfig>,
    config_error: Option<String>,
    root_error: Option<String>,
    clone: CloneState,
    translate: TranslateState,
    asr: AsrState,
    logs: VecDeque<LogLine>,
    job: Option<RunningJob>,
    job_dirs: Vec<PathBuf>,
    player: Player,
    pending_save: Option<PendingSave>,
    page: Page,
    log_filter: LogFilter,
    selected_result: Option<usize>,
    config_armed: bool,
    log_armed: bool,
    last_error: Option<String>,
    waveforms: HashMap<PathBuf, Option<Waveform>>,
    /// 云端应用的 API Key（从 runtime/.local/<app_id>.json 读取，不进仓库）
    api_key: String,
    api_key_draft: String,
    auth_editing: bool,
}

impl App {
    pub fn new(kind: AppKind) -> Self {
        let root = paths::detect_root();
        // 清理上次会话遗留在工程 runtime/.tmp/jobs 的作业产物
        if let Some(root) = &root {
            cleanup_jobs(root);
        }
        let python = root
            .as_deref()
            .and_then(|root| paths::detect_python(root, kind.id()));
        let mut app = Self {
            kind,
            root,
            python,
            config: None,
            config_error: None,
            root_error: None,
            clone: CloneState::new(&AppConfig::default()),
            translate: TranslateState::new(&AppConfig::default(), String::new()),
            asr: AsrState::new(&AppConfig::default()),
            logs: VecDeque::new(),
            job: None,
            job_dirs: Vec::new(),
            player: Player::default(),
            pending_save: None,
            page: Page::Generate,
            log_filter: LogFilter::All,
            selected_result: None,
            config_armed: false,
            log_armed: false,
            last_error: None,
            waveforms: HashMap::new(),
            api_key: String::new(),
            api_key_draft: String::new(),
            auth_editing: false,
        };

        app.push_log("INFO", format!("会话开始（{}）", now_hms()));
        app.load_config();
        match (&app.root, &app.python) {
            (Some(root), Some(python)) => app.push_log(
                "INFO",
                format!(
                    "工程目录：{}；解释器：{}",
                    root.display(),
                    python.describe()
                ),
            ),
            (Some(root), None) => app.push_log(
                "WARN",
                format!(
                    "工程目录：{}；未找到 runtime/.venv-{}/bin/python",
                    root.display(),
                    kind.id()
                ),
            ),
            _ => app.push_log("WARN", "未找到 audio-tools 工程目录，等待手动选择。"),
        }
        app
    }

    fn load_config(&mut self) {
        let Some(root) = self.root.clone() else {
            return;
        };
        let path = root.join(self.kind.config_relative());
        if !path.is_file() {
            self.push_log(
                "WARN",
                format!("{} 不存在，从内置模板生成", self.kind.config_relative()),
            );
        }
        match config::ensure_config(&root, self.kind) {
            Ok(config) => {
                let prompt = config::read_prompt(&root, &config);
                self.clone = CloneState::new(&config);
                self.translate = TranslateState::new(&config, prompt);
                self.asr = AsrState::new(&config);
                self.push_log(
                    "INFO",
                    format!(
                        "已加载 {}（{}）",
                        self.kind.config_relative(),
                        config.model.label
                    ),
                );
                self.config = Some(config);
                self.config_error = None;
            }
            Err(err) => {
                self.config = None;
                self.config_error = Some(err.clone());
                self.push_log("ERROR", err);
            }
        }
        self.api_key = load_cloud_secret(&root, self.kind.id());
        if std::env::var_os("QWEN4TTS_API_KEY").is_some()
            || std::env::var_os("DASHSCOPE_API_KEY").is_some()
        {
            self.api_key.clear();
            self.push_log("INFO", "检测到云端 API Key 环境变量，优先于本地密钥配置。");
        }
        self.api_key_draft.clear();
        self.auth_editing = false;
    }

    fn is_cloud(&self) -> bool {
        self.config.as_ref().is_some_and(|c| c.cloud)
    }

    fn save_cloud_auth(&mut self) {
        let Some(root) = self.root.clone() else {
            return;
        };
        let key = self.api_key_draft.trim().to_string();
        if key.is_empty() {
            self.push_log("WARN", "API Key 不能为空。");
            return;
        }
        match save_cloud_secret(&root, self.kind.id(), &key) {
            Ok(()) => {
                self.api_key = key;
                self.api_key_draft.clear();
                self.auth_editing = false;
                self.push_log("INFO", "云端 API Key 已保存到工程内本地配置（不纳入版本管理）。");
            }
            Err(err) => self.push_log("ERROR", err),
        }
    }

    fn is_translate(&self) -> bool {
        self.config.as_ref().is_some_and(AppConfig::is_translate)
    }

    fn is_asr(&self) -> bool {
        self.config.as_ref().is_some_and(AppConfig::is_asr)
    }

    fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn job_kind(&self) -> Option<JobKind> {
        self.job.as_ref().map(|job| job.kind)
    }

    fn is_running(&self, kind: JobKind) -> bool {
        self.job_kind() == Some(kind)
    }

    fn push_log(&mut self, level: &str, message: impl Into<String>) {
        if self.logs.len() >= MAX_LOGS {
            self.logs.pop_front();
        }
        self.logs.push_back(LogLine {
            time: now_hms(),
            level: level.to_string(),
            message: message.into(),
        });
    }

    fn show_error(&mut self, ui: &mut Ui<'_>, message: impl Into<String>) {
        let message = message.into();
        self.push_log("ERROR", message.clone());
        let short: String = message.chars().take(180).collect();
        self.last_error = Some(short.clone());
        ui.toast("任务失败").description(short).danger();
    }

    fn accent(&self) -> Accent {
        theme::accent_for(self.kind)
    }

    /// 按路径缓存波形包络；解析失败也缓存 None，避免重复读盘。
    fn waveform(&mut self, path: &Path) -> Option<&Waveform> {
        if !self.waveforms.contains_key(path) {
            let loaded = waveform::load(path);
            self.waveforms.insert(path.to_path_buf(), loaded);
        }
        self.waveforms.get(path).and_then(|item| item.as_ref())
    }

    // ── 事件 ───────────────────────────────────────────────

    fn pump_events(&mut self, ui: &mut Ui<'_>) {
        let mut events = Vec::new();
        if let Some(job) = &self.job {
            while let Ok(event) = job.rx.try_recv() {
                events.push(event);
            }
        }
        for event in events {
            self.apply_event(ui, event);
        }
    }

    fn apply_event(&mut self, ui: &mut Ui<'_>, event: WorkerEvent) {
        match event {
            WorkerEvent::Log {
                time,
                level,
                message,
            } => {
                if self.logs.len() >= MAX_LOGS {
                    self.logs.pop_front();
                }
                self.logs.push_back(LogLine {
                    time,
                    level,
                    message,
                });
            }
            WorkerEvent::Result(value) => self.apply_result(ui, value),
            WorkerEvent::Done { elapsed } => {
                if let Some(job) = &mut self.job {
                    job.got_done = true;
                }
                let label = self.job_kind().map(JobKind::label).unwrap_or("任务");
                self.push_log("INFO", format!("{label}完成（{elapsed:.1} 秒）"));
            }
            WorkerEvent::Error { message, detail } => {
                if let Some(job) = &mut self.job {
                    job.got_error = true;
                }
                self.push_log("ERROR", message.clone());
                if !detail.is_empty() {
                    for line in detail
                        .lines()
                        .rev()
                        .take(8)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                    {
                        self.push_log("ERROR", format!("  {line}"));
                    }
                }
                self.show_error(ui, message);
            }
            WorkerEvent::Exited { code, stderr_tail } => {
                self.finish_job(ui, code, stderr_tail);
            }
        }
    }

    fn apply_result(&mut self, ui: &mut Ui<'_>, value: Value) {
        let kind = value.get("kind").and_then(Value::as_str).unwrap_or("");
        match kind {
            "audio" => {
                let path = value.get("path").and_then(Value::as_str).map(PathBuf::from);
                let duration = value
                    .get("duration_sec")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                if let Some(path) = path {
                    self.clone.results.push(AudioOut {
                        path,
                        duration_sec: duration,
                    });
                }
            }
            "text" => {
                let text = value
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                match self.job_kind() {
                    Some(JobKind::Transcribe) => {
                        if text.trim().is_empty() {
                            self.push_log("WARN", "ASR 转写结果为空（参考音频可能为静音）。");
                        }
                        self.clone.ref_text = text;
                    }
                    Some(JobKind::Translate) => {
                        self.translate.out = text;
                    }
                    Some(JobKind::Asr) => {
                        if text.trim().is_empty() {
                            self.push_log("WARN", "转写结果为空（音频可能为静音）。");
                        }
                        self.asr.text = text;
                    }
                    _ => self.push_log("WARN", "收到未预期的文本结果。"),
                }
            }
            "" => self.show_error(ui, "收到缺少 kind 的结果事件"),
            other => self.push_log("WARN", format!("未知结果类型: {other}")),
        }
    }

    fn finish_job(&mut self, ui: &mut Ui<'_>, code: Option<i32>, stderr_tail: String) {
        let Some(job) = self.job.take() else { return };
        let canceled = job.cancel_requested;
        let kind = job.kind;
        let got_done = job.got_done;
        let got_error = job.got_error;

        if canceled {
            self.push_log("INFO", format!("{}已取消。", kind.label()));
        } else if !got_done && !got_error {
            let tail = stderr_tail
                .lines()
                .rev()
                .find(|line| !line.trim().is_empty())
                .unwrap_or("")
                .to_string();
            let mut message = format!(
                "{}异常退出（退出码 {}）。",
                kind.label(),
                code.map(|c| c.to_string())
                    .unwrap_or_else(|| "无".to_string())
            );
            if !tail.is_empty() {
                message.push_str(&format!(" {tail}"));
            }
            self.show_error(ui, message);
        } else if got_done {
            if let Some(code) = code {
                if code != 0 {
                    self.push_log("WARN", format!("{}结束时退出码为 {code}。", kind.label()));
                }
            }
        }
    }

    // ── 任务 ───────────────────────────────────────────────

    fn start_job(
        &mut self,
        ui: &mut Ui<'_>,
        kind: JobKind,
        request: Value,
        label: &str,
    ) -> Result<(), String> {
        if self.job.is_some() {
            return Err("已有任务在运行，请稍候。".to_string());
        }
        let root = self.root.clone().ok_or("未配置 audio-tools 工程目录")?;
        let python = self.python.clone().ok_or("未找到 Python 解释器")?;
        let dir = self.new_job_dir(&root);
        fs::create_dir_all(&dir)
            .map_err(|err| format!("创建任务目录失败（{}）: {err}", dir.display()))?;

        let mut request = request;
        if request.get("out_dir").is_some() {
            request["out_dir"] = json!(dir.to_string_lossy());
        }

        let waker = ui.waker();
        match backend::spawn(kind, self.kind.id(), &request, &root, &python, waker) {
            Ok(job) => {
                self.job = Some(job);
                self.job_dirs.push(dir);
                self.last_error = None;
                self.push_log("INFO", format!("任务开始：{label}"));
                Ok(())
            }
            Err(err) => {
                let _ = fs::remove_dir_all(&dir);
                Err(err)
            }
        }
    }

    fn start_transcribe(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let Some(ref_audio) = self.clone.ref_audio.clone() else {
            return Err("请先选择参考音频".to_string());
        };
        let request = json!({
            "protocol": 1,
            "op": "transcribe",
            "params": {
                "ref_audio": ref_audio.to_string_lossy(),
                "device": self.clone.device.clone(),
            }
        });
        self.start_job(ui, JobKind::Transcribe, request, "参考音频转写")
    }

    fn start_clone(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let ref_audio = self.clone.ref_audio.clone();
        let cloud = self.is_cloud();
        if !cloud && ref_audio.is_none() {
            return Err("请先选择参考音频".to_string());
        }
        if self.clone.text.trim().is_empty() {
            return Err("请先输入待合成文本".to_string());
        }
        let Some(config) = &self.config else {
            return Err("推理配置未加载".to_string());
        };
        let inference = config.inference_json(&self.clone.values);
        let out_name = ref_audio
            .as_deref()
            .and_then(|path| path.file_stem())
            .map(|stem| stem.to_string_lossy().to_string())
            .filter(|stem| !stem.is_empty())
            .unwrap_or_else(|| "audio".to_string());
        let mut params = json!({
            "text": self.clone.text.clone(),
            "ref_audio": ref_audio.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
            "ref_text": self.clone.ref_text.clone(),
            "device": self.clone.device.clone(),
            "language": self.clone.language.clone(),
            "draw_count": self.clone.draw_count,
            "inference": inference,
        });
        if cloud {
            params["api_key"] = json!(self.api_key.clone());
        }
        if let Some(emo_audio) = &self.clone.emo_audio {
            params["emo_audio"] = json!(emo_audio.to_string_lossy());
        }
        let request = json!({
            "protocol": 1,
            "op": "clone",
            "params": params,
            "out_dir": "",
            "out_name": out_name,
        });
        self.start_job(ui, JobKind::Clone, request,
                       if cloud { "云端合成" } else { "语音克隆" })
    }

    fn start_asr(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        let Some(audio) = self.asr.audio.clone() else {
            return Err("请先选择要转写的音频".to_string());
        };
        let Some(config) = &self.config else {
            return Err("推理配置未加载".to_string());
        };
        let inference = config.inference_json(&self.asr.values);
        let request = json!({
            "protocol": 1,
            "op": "transcribe",
            "params": {
                "ref_audio": audio.to_string_lossy(),
                "device": self.asr.device.clone(),
                "language": self.asr.language.clone(),
                "inference": inference,
            }
        });
        self.start_job(ui, JobKind::Asr, request, "语音转写")
    }

    fn start_translate(&mut self, ui: &mut Ui<'_>) -> Result<(), String> {
        if self.translate.src.trim().is_empty() {
            return Err("请先输入普通话文案".to_string());
        }
        let Some(config) = &self.config else {
            return Err("推理配置未加载".to_string());
        };
        let inference = config.inference_json(&self.translate.values);
        let request = json!({
            "protocol": 1,
            "op": "translate",
            "params": {
                "text": self.translate.src.clone(),
                "prompt": self.translate.prompt.clone(),
                "device": self.translate.device.clone(),
                "inference": inference,
            }
        });
        self.start_job(ui, JobKind::Translate, request, "粤语翻译")
    }

    /// 主按钮 / Cmd-Return 的统一入口。
    fn request_start(&mut self, ui: &mut Ui<'_>) {
        let result = if self.is_translate() {
            self.start_translate(ui)
        } else if self.is_asr() {
            self.start_asr(ui)
        } else {
            self.start_clone(ui)
        };
        if let Err(err) = result {
            self.show_error(ui, err);
        }
    }

    fn can_start(&self) -> bool {
        if self.busy() {
            return false;
        }
        if self.is_translate() {
            !self.translate.src.trim().is_empty()
        } else if self.is_asr() {
            self.asr.audio.is_some()
        } else if self.is_cloud() {
            !self.api_key.is_empty() && !self.clone.text.trim().is_empty()
        } else {
            self.clone.ref_audio.is_some() && !self.clone.text.trim().is_empty()
        }
    }

    fn cancel_job(&mut self) {
        let Some(job) = &mut self.job else { return };
        if job.cancel_requested {
            return;
        }
        job.cancel();
        let label = job.kind.label();
        self.push_log("WARN", format!("正在取消{label}…"));
    }

    fn new_job_dir(&self, root: &Path) -> PathBuf {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        // 作业产物只放工程 runtime/.tmp/jobs（调用方已确保工程目录存在）
        paths::tmp_dir(root)
            .join("jobs")
            .join(format!("{millis}-{}", process::id()))
    }

    // ── 文件对话框与拖放 ───────────────────────────────────

    fn handle_dialogs(&mut self, ui: &mut Ui<'_>) {
        if let Some(paths) = ui.file_dialog_result(DLG_ROOT) {
            if let Some(path) = paths.first().cloned() {
                self.try_set_root(path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_REF) {
            if let Some(path) = paths.first().cloned() {
                self.set_ref_audio(ui, path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_EMO_REF) {
            if let Some(path) = paths.first().cloned() {
                self.clone.emo_audio = Some(path.clone());
                self.clear_results();
                self.push_log("INFO", format!("情感参考音频：{}", path.display()));
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_ASR) {
            if let Some(path) = paths.first().cloned() {
                self.set_asr_audio(path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_TXT) {
            if let Some(path) = paths.first().cloned() {
                self.load_txt(path);
            }
        }
        if let Some(paths) = ui.file_dialog_result(DLG_SAVE) {
            if let Some(path) = paths.first().cloned() {
                self.finish_save(path);
            }
        }
    }

    fn handle_dropped(&mut self, ui: &mut Ui<'_>) {
        let dropped: Vec<PathBuf> = ui.dropped_files().to_vec();
        for path in dropped {
            let ext = path
                .extension()
                .map(|ext| ext.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if ext == "txt" {
                self.load_txt(path);
                continue;
            }
            if ext == "wav" && !self.is_translate() {
                if self.is_asr() {
                    self.set_asr_audio(path);
                } else {
                    self.set_ref_audio(ui, path);
                }
                break;
            }
        }
    }

    fn try_set_root(&mut self, path: PathBuf) {
        if !paths::is_project_root(&path) {
            self.root_error = Some(format!(
                "{} 不是 audio-tools 工程目录（缺少 src/backend.py）。",
                path.display()
            ));
            self.push_log("ERROR", self.root_error.clone().unwrap_or_default());
            return;
        }
        let python = paths::detect_python(&path, self.kind.id());
        if python.is_none() {
            self.root_error = Some(format!(
                "{} 下没有 runtime/.venv-{}/bin/python。请先在该目录执行 python3 setup.py。",
                path.display(),
                self.kind.id()
            ));
            self.push_log("ERROR", self.root_error.clone().unwrap_or_default());
        } else {
            self.root_error = None;
        }
        self.root = Some(path.clone());
        self.python = python;
        self.load_config();
    }

    fn set_asr_audio(&mut self, path: PathBuf) {
        self.asr.audio = Some(path.clone());
        self.asr.text.clear();
        self.push_log("INFO", format!("待转写音频：{}", path.display()));
        if self.busy() {
            self.push_log("WARN", "当前有任务在运行，转写需等待当前任务结束。");
        }
    }

    fn clear_results(&mut self) {
        self.clone.results.clear();
        self.selected_result = None;
        self.player.stop();
    }

    fn set_ref_audio(&mut self, ui: &mut Ui<'_>, path: PathBuf) {
        self.clone.ref_audio = Some(path.clone());
        self.clone.ref_text.clear();
        self.clear_results();
        self.push_log("INFO", format!("参考音频：{}", path.display()));
        if self.is_cloud() {
            self.push_log("INFO", "云端复刻将在合成时上传参考音频创建音色，无需本地转写。");
        } else if self.config.is_some() && !self.busy() {
            if let Err(err) = self.start_transcribe(ui) {
                self.show_error(ui, err);
            }
        } else if self.busy() {
            self.push_log("WARN", "当前有任务在运行，暂不自动转写；生成时会自动 ASR。");
        }
    }

    fn load_txt(&mut self, path: PathBuf) {
        match fs::metadata(&path) {
            Ok(meta) if meta.len() > 4 * 1024 * 1024 => {
                self.push_log("ERROR", "文本文件超过 4 MB，未读取。");
            }
            _ => match fs::read_to_string(&path) {
                Ok(content) => {
                    let chars = content.chars().count();
                    if self.is_translate() {
                        self.translate.src = content;
                        self.translate.loaded_txt = Some(path.clone());
                    } else {
                        self.clone.text = content;
                        self.clone.loaded_txt = Some(path.clone());
                    }
                    self.push_log("INFO", format!("已读入 {}（{chars} 字符）", path.display()));
                }
                Err(err) => self.push_log(
                    "ERROR",
                    format!("读取文本失败（{}）: {err}", path.display()),
                ),
            },
        }
    }

    pub(crate) fn open_save(&mut self, ui: &mut Ui<'_>, src: PathBuf, default_name: String) {
        self.pending_save = Some(PendingSave { src });
        let dialog = FileDialog::save_file().file_name(default_name);
        ui.show_file_dialog(DLG_SAVE, dialog);
    }

    fn finish_save(&mut self, mut dest: PathBuf) {
        let Some(save) = self.pending_save.take() else {
            return;
        };
        if dest.extension().is_none() {
            dest.set_extension("wav");
        }
        match fs::copy(&save.src, &dest) {
            Ok(bytes) => self.push_log(
                "INFO",
                format!("已保存 {}（{} 字节）", dest.display(), bytes),
            ),
            Err(err) => self.push_log("ERROR", format!("保存失败（{}）: {err}", dest.display())),
        }
    }

    fn open_ref_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_REF,
            FileDialog::open_file()
                .title("选择参考音频")
                .filter("WAV 音频", &["wav"]),
        );
    }

    fn open_emo_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_EMO_REF,
            FileDialog::open_file()
                .title("选择情感参考音频")
                .filter("WAV 音频", &["wav"]),
        );
    }

    fn open_asr_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_ASR,
            FileDialog::open_file()
                .title("选择待转写音频")
                .filter("WAV 音频", &["wav"]),
        );
    }

    fn open_txt_dialog(&self, ui: &mut Ui<'_>) {
        ui.show_file_dialog(
            DLG_TXT,
            FileDialog::open_file()
                .title("选择文本文件")
                .filter("文本", &["txt"]),
        );
    }

    // ── 绘制 ───────────────────────────────────────────────

    fn draw(&mut self, ui: &mut Ui<'_>) {
        let previous_page = self.page;
        let background = ui.theme().background;
        ui.column().fill().bg(background).children(|ui| {
            self.draw_titlebar(ui);
            let tabs = [
                (Page::Generate, "生成"),
                (Page::Config, "模型配置"),
                (Page::Log, "日志"),
            ];
            ui.row()
                .w_fill()
                .h(38)
                .items_center()
                .gap(10)
                .px(PAGE_MARGIN_X)
                .children(|ui| {
                    ui.tabs(&mut self.page, &tabs).line();
                    ui.spacer();
                    if self.config.is_some() && self.python.is_some() {
                        self.draw_status(ui);
                    }
                });
            ui.separator();
            if self.page != previous_page {
                self.config_armed = false;
                self.log_armed = false;
            }
            if self.config.is_none() || self.python.is_none() {
                ui.column()
                    .px(PAGE_MARGIN_X)
                    .py(PAGE_MARGIN_Y)
                    .fill()
                    .children(|ui| self.draw_setup(ui));
                return;
            }
            ui.scroll().fill().children(|ui| match self.page {
                Page::Generate => self.draw_generate(ui),
                Page::Config => self.draw_config(ui),
                Page::Log => self.draw_log(ui),
            });
        });
    }

    fn draw_titlebar(&mut self, ui: &mut Ui<'_>) {
        let title = self
            .config
            .as_ref()
            .map(|config| config.title.clone())
            .unwrap_or_else(|| self.kind.title().to_string());
        let subtitle = self
            .config
            .as_ref()
            .map(|config| config.subtitle.clone())
            .unwrap_or_default();
        let identity = self.accent().identity;
        let bar = ui.title_bar_insets();
        let height = bar.height;
        ui.set_toast_insets(cpui::Edges {
            top: height + 38.0,
            ..cpui::Edges::default()
        });
        ui.row()
            .w_fill()
            .h(height)
            .items_center()
            .gap(10)
            .pl(bar.left)
            .pr(bar.right.max(PAGE_MARGIN_X))
            .drag_window()
            .children(|ui| {
                ui.canvas(8, 8).paint(|p| {
                    p.rounded(cpui::Rect::new(0.0, 0.0, 8.0, 8.0), 4.0, identity);
                });
                ui.text(title).font_medium();
                ui.text(subtitle).text_sm().muted();
                ui.spacer();
                ui.text(if self.is_cloud() { "云端 API" } else { "本地运行" })
                    .text_sm()
                    .muted();
            });
    }

    fn draw_status(&mut self, ui: &mut Ui<'_>) {
        let busy = self.busy();
        let mut cancel = false;
        let mut open_log = false;
        if let Some(job) = &self.job {
            let label = job.kind.label();
            let elapsed = job.elapsed();
            let cancel_requested = job.cancel_requested;
            ui.spinner();
            ui.text(format!("{label}进行中（{elapsed:.0} 秒）"))
                .text_sm()
                .font_medium()
                .truncate();
            if cancel_requested {
                ui.text("取消中…").text_sm().muted().truncate();
            } else if ui.button("取消").small().clicked() {
                cancel = true;
            }
        } else if let Some(error) = &self.last_error {
            let danger = ui.theme().danger;
            ui.text("失败")
                .text_sm()
                .font_medium()
                .text_color(danger)
                .truncate();
            if ui.text(error.clone()).text_sm().truncate().clicked() {
                open_log = true;
            }
        } else {
            let accent = ui.theme().accent;
            ui.text("就绪")
                .text_sm()
                .font_medium()
                .text_color(accent)
                .truncate();
            ui.text(self.config_summary()).text_sm().muted().truncate();
        }
        if busy {
            ui.request_repaint_after(Duration::from_secs(1));
        }
        if cancel {
            self.cancel_job();
        }
        if open_log {
            self.log_filter = LogFilter::Error;
            self.page = Page::Log;
        }
    }

    fn config_summary(&self) -> String {
        let Some(config) = &self.config else {
            return String::new();
        };
        if config.cloud {
            let voice = self.clone.values.get("voice").and_then(|v| match v {
                ParamValue::Text(text) => Some(text.as_str()),
                _ => None,
            }).unwrap_or("");
            let region = self.clone.values.get("region").and_then(|v| match v {
                ParamValue::Text(text) => Some(text.as_str()),
                _ => None,
            }).unwrap_or("cn-beijing");
            return format!("{} · {region} · 音色 {voice} · 抽卡 {}", config.title, self.clone.draw_count);
        }
        let (device, language, draw_count) = if config.is_translate() {
            (self.translate.device.as_str(), None, config.draw_count)
        } else if config.is_asr() {
            (
                self.asr.device.as_str(),
                Some(self.asr.language.as_str()),
                config.draw_count,
            )
        } else {
            (
                self.clone.device.as_str(),
                Some(self.clone.language.as_str()),
                self.clone.draw_count,
            )
        };
        match language {
            Some(lang) if !lang.is_empty() => format!(
                "{} · {device} · {lang} · 抽卡 {draw_count}",
                config.title
            ),
            _ => format!("{} · {device} · 抽卡 {draw_count}", config.title),
        }
    }

    fn draw_generate(&mut self, ui: &mut Ui<'_>) {
        let translate = self.is_translate();
        let asr = self.is_asr();
        let cloud = self.is_cloud();
        let busy = self.busy();
        let running = self.job.is_some();
        let can_start = self.can_start();
        let mut choose_ref = false;
        let mut choose_emo = false;
        let mut choose_asr = false;
        let mut open_txt = false;
        let mut start = false;
        let mut save_auth = false;
        let mut edit_auth = false;
        let mut clear_ref = false;

        ui.row()
            .w_fill()
            .justify_center()
            .px(PAGE_MARGIN_X)
            .py(PAGE_MARGIN_Y)
            .children(|ui| {
                ui.column().w(640).gap(14).children(|ui| {
                if cloud {
                    Self::step_head(ui, "01", "云端鉴权", "千问AI平台 API Key");
                    if self.api_key.is_empty() || self.auth_editing {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.text_input(&mut self.api_key_draft)
                                .password()
                                .placeholder("输入 API Key（sk-…）")
                                .w_fill();
                            if ui.button("保存密钥").small().clicked() {
                                save_auth = true;
                            }
                        });
                        ui.text("密钥仅保存在 runtime/.local/qwenaudio4.json，不纳入版本管理。")
                            .text_sm()
                            .muted();
                    } else {
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            ui.text("已配置 API Key").text_sm();
                            ui.spacer();
                            if ui.button("更换").small().disabled(busy).clicked() {
                                edit_auth = true;
                            }
                        });
                    }
                    Self::step_head(ui, "02", "音色与参考音频（可选）", "留空则使用系统音色");
                    let voice = self.clone.values.get("voice").and_then(|v| match v {
                        ParamValue::Text(text) => Some(text.as_str()),
                        _ => None,
                    }).unwrap_or("longanhuan_v4");
                    ui.text(format!("当前系统音色：{voice}；语言与韵律参数在模型配置中调整。"))
                        .text_sm()
                        .muted();
                    let ref_label = self
                        .clone
                        .ref_audio
                        .as_ref()
                        .map(|path| path.display().to_string())
                        .unwrap_or_else(|| "未选择（使用系统音色）".to_string());
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        if ui.button("选择参考音频…").small().disabled(busy).clicked() {
                            choose_ref = true;
                        }
                        if self.clone.ref_audio.is_some()
                            && ui.button("清除").small().disabled(busy).clicked()
                        {
                            clear_ref = true;
                        }
                        ui.text(ref_label).truncate().w_fill().muted();
                    });
                    if let Some(path) = self.clone.ref_audio.clone() {
                        let duration = self
                            .waveforms
                            .get(&path)
                            .and_then(|item| item.as_ref())
                            .map(|w| w.duration_sec)
                            .unwrap_or(0.0);
                        let played = self.player.fraction(&path, duration);
                        let wave = self.waveform(&path);
                        waveform::paint(ui, wave, Sizing::FILL, 22.0, played);
                    } else {
                        waveform::paint(ui, None, Sizing::FILL, 22.0, 0.0);
                    }
                    Self::step_head(ui, "03", "待合成文本", "载入 txt 或直接拖入");
                    Self::scrollable_textarea(ui, &mut self.clone.text,
                        "输入需要合成的文本，或载入 txt…", 6);
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        if ui.button("载入文本文件…").small().disabled(busy).clicked() {
                            open_txt = true;
                        }
                        if let Some(name) = &self.clone.loaded_txt {
                            ui.text(file_name(name)).text_sm().muted().truncate();
                        }
                    });
                } else if translate {
                    Self::step_head(ui, "01", "普通话文案", "载入 txt 或直接拖入");
                    ui.row().w_fill().items_center().gap(8).children(|ui| {
                        if ui.button("载入文本文件…").small().disabled(busy).clicked() {
                            open_txt = true;
                        }
                        if let Some(name) = &self.translate.loaded_txt {
                            ui.text(file_name(name)).text_sm().muted().truncate();
                        }
                    });
                    Self::scrollable_textarea(ui, &mut self.translate.src,
                        "输入需要翻译成粤语的普通话或中文文案…", 6);
                    Self::step_head(ui, "02", "翻译提示词", "默认 runtime/config/hymt2_prompt.txt");
                    Self::scrollable_textarea(ui, &mut self.translate.prompt,
                        "提示词模板；{text} 会被源文案替换…", 4);
                } else if asr {
                    Self::step_head(ui, "01", "待转写音频", "选择或拖入 WAV");
                    let audio_label = self
                        .asr
                        .audio
                        .as_ref()
                        .map(|path| path.display().to_string())
                        .unwrap_or_else(|| "未选择".to_string());
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        if ui.button("选择 WAV…").small().disabled(busy).clicked() {
                            choose_asr = true;
                        }
                        ui.text(audio_label).truncate().w_fill().muted();
                    });
                    if let Some(path) = self.asr.audio.clone() {
                        let duration = self
                            .waveforms
                            .get(&path)
                            .and_then(|item| item.as_ref())
                            .map(|w| w.duration_sec)
                            .unwrap_or(0.0);
                        let played = self.player.fraction(&path, duration);
                        let wave = self.waveform(&path);
                        waveform::paint(ui, wave, Sizing::FILL, 22.0, played);
                    } else {
                        waveform::paint(ui, None, Sizing::FILL, 22.0, 0.0);
                    }
                    Self::step_head(ui, "02", "识别语言", "在模型配置中切换");
                    ui.text(self.asr.language.clone()).text_sm().muted();
                    Self::step_head(ui, "03", "上下文增强（可选）", "在模型配置中填写");
                    let context = self
                        .asr
                        .values
                        .get("context")
                        .and_then(|v| match v {
                            ParamValue::Text(text) => Some(text.clone()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    if context.is_empty() {
                        ui.text("输入专有名词或术语，提高识别准确率。")
                            .text_sm()
                            .muted();
                    } else {
                        ui.text(context).text_sm();
                    }
                } else {
                    Self::step_head(ui, "01", "参考音频", "选择或拖入 WAV");
                    let ref_label = self
                        .clone
                        .ref_audio
                        .as_ref()
                        .map(|path| path.display().to_string())
                        .unwrap_or_else(|| "未选择".to_string());
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        if ui.button("选择 WAV…").small().disabled(busy).clicked() {
                            choose_ref = true;
                        }
                        ui.text(ref_label).truncate().w_fill().muted();
                    });
                    if let Some(path) = self.clone.ref_audio.clone() {
                        let duration = self
                            .waveforms
                            .get(&path)
                            .and_then(|item| item.as_ref())
                            .map(|w| w.duration_sec)
                            .unwrap_or(0.0);
                        let played = self.player.fraction(&path, duration);
                        let wave = self.waveform(&path);
                        waveform::paint(ui, wave, Sizing::FILL, 22.0, played);
                    } else {
                        waveform::paint(ui, None, Sizing::FILL, 22.0, 0.0);
                    }
                    let mut index = 2;
                    let emo_audio_enabled = self.config.as_ref().is_some_and(|c| c.emo_audio);
                    if emo_audio_enabled {
                        Self::step_head(ui, "02", "情感参考音频（可选）", "默认用参考音频自身情感");
                        let emo_label = self
                            .clone
                            .emo_audio
                            .as_ref()
                            .map(|path| path.display().to_string())
                            .unwrap_or_else(|| "未选择".to_string());
                        ui.row().w_fill().gap(8).items_center().children(|ui| {
                            if ui.button("选择 WAV…").small().disabled(busy).clicked() {
                                choose_emo = true;
                            }
                            ui.text(emo_label).truncate().w_fill().muted();
                        });
                        index = 3;
                    }
                    Self::step_head(ui, &format!("{index:02}"), "参考文本", "留空则自动转写");
                    Self::scrollable_textarea(ui, &mut self.clone.ref_text,
                        "选择参考音频后自动转写，可在此校对…", 2);
                    if self.is_running(JobKind::Transcribe) {
                        ui.row().gap(8).items_center().children(|ui| {
                            ui.spinner();
                            ui.text("SenseVoice 转写中…").text_sm().muted();
                        });
                    }
                    index += 1;
                    Self::step_head(ui, &format!("{index:02}"), "待合成文本", "载入 txt 或直接拖入");
                    Self::scrollable_textarea(ui, &mut self.clone.text,
                        "输入需要合成的文本，或载入 txt…", 6);
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        if ui.button("载入文本文件…").small().disabled(busy).clicked() {
                            open_txt = true;
                        }
                        if let Some(name) = &self.clone.loaded_txt {
                            ui.text(file_name(name)).text_sm().muted().truncate();
                        }
                    });
                }

                let cta = if translate {
                    "翻译"
                } else if asr {
                    "转写"
                } else {
                    "生成"
                };
                ui.row().w_fill().items_center().gap(14).children(|ui| {
                    if ui
                        .button(if running { format!("{cta}中…") } else { cta.to_string() })
                        .primary()
                        .loading(running)
                        .disabled(!can_start)
                        .clicked()
                    {
                        start = true;
                    }
                    ui.text(self.config_summary()).text_sm().muted();
                });

                self.draw_generate_results(ui, translate, asr, busy);
            });
        });

        if choose_ref {
            self.open_ref_dialog(ui);
        }
        if choose_emo {
            self.open_emo_dialog(ui);
        }
        if choose_asr {
            self.open_asr_dialog(ui);
        }
        if open_txt {
            self.open_txt_dialog(ui);
        }
        if save_auth {
            self.save_cloud_auth();
        }
        if edit_auth {
            self.auth_editing = true;
            self.api_key_draft.clear();
        }
        if clear_ref {
            self.clone.ref_audio = None;
            self.clear_results();
        }
        if start {
            self.request_start(ui);
        }
    }

    /// 多行输入框按内容估算视觉行数，配合固定高度的滚动容器形成独立滚动条。
    /// cpui 0.1.4 的 textarea 只跟随光标滚动，不支持滚轮浏览超出行数的文本。
    fn textarea_rows(text: &str, min_rows: u32) -> u32 {
        let mut rows = 0u32;
        for line in text.split('\n') {
            // 640 px 单栏约容纳 104 个半角单位（52 个全角字符）
            let width: usize = line
                .chars()
                .map(|c| if c.is_ascii() { 1 } else { 2 })
                .sum();
            rows += ((width + 103) / 104).max(1) as u32;
        }
        rows.clamp(min_rows, 300)
    }

    /// 固定可视高度的多行输入框：内容超出时提供独立滚动条与滚轮滚动。
    /// cpui 0.1.4 的滚动条默认悬停才显示，这里按滚动位置常驻绘制细滚动条。
    fn scrollable_textarea(
        ui: &mut Ui<'_>,
        value: &mut String,
        placeholder: &str,
        min_rows: u32,
    ) {
        let rows = Self::textarea_rows(value, min_rows);
        let view_h = min_rows as f32 * 21.0 + 16.0;
        let content_h = rows as f32 * 21.0 + 16.0;
        let overflow = (content_h - view_h).max(0.0);
        ui.stack().w_fill().h(view_h).children(|ui| {
            let (_, area) = ui.scroll().w_fill().h(view_h).children_with_response(|ui| {
                ui.textarea(value).placeholder(placeholder).multiline(rows);
            });
            if overflow <= 0.0 {
                return;
            }
            let thumb_h = (view_h * view_h / content_h).clamp(28.0, view_h - 8.0);
            let top = ui.scroll_offset(&area) / overflow * (view_h - thumb_h - 8.0) + 4.0;
            let muted = ui.theme().muted_foreground;
            ui.row().w_fill().h(view_h).children(|ui| {
                ui.spacer();
                ui.column().w(4).h(view_h - 8.0).offset(-6.0, 4.0).children(|ui| {
                    ui.canvas(4, view_h - 8.0).paint(|p| {
                        p.rounded(cpui::Rect::new(0.0, 0.0, 4.0, view_h - 8.0), 2.0,
                                  muted.alpha(0.14));
                        p.rounded(cpui::Rect::new(0.0, top - 4.0, 4.0, thumb_h), 2.0,
                                  muted.alpha(0.45));
                    });
                });
            });
        });
    }

    fn step_head(ui: &mut Ui<'_>, num: &str, title: &str, note: &str) {
        let accent = ui.theme().accent;
        ui.row().w_fill().items_baseline().gap(10).children(|ui| {
            ui.text(num).mono().text_sm().text_color(accent);
            ui.text(title).font_medium();
            ui.spacer();
            ui.text(note).text_sm().muted();
        });
    }

    fn draw_generate_results(&mut self, ui: &mut Ui<'_>, translate: bool, asr: bool, busy: bool) {
        let title = if translate {
            "粤语译文"
        } else if asr {
            "转写结果"
        } else {
            "生成结果"
        };
        let count = self.clone.results.len();
        ui.row().w_fill().items_baseline().children(|ui| {
            ui.text(title).font_medium();
            ui.spacer();
            ui.text(if busy {
                "任务进行中".to_string()
            } else if count > 0 {
                format!("{count} 个结果 · 修改自动保存")
            } else {
                "结果 · 修改自动保存".to_string()
            })
            .text_sm()
            .muted();
        });
        if translate {
            let mut copy = false;
            ui.row().w_fill().items_center().gap(8).children(|ui| {
                Self::scrollable_textarea(ui, &mut self.translate.out,
                    "翻译结果会显示在这里…", 6);
            });
            if ui.button("复制译文").small().clicked() && !self.translate.out.is_empty() {
                copy = true;
            }
            if copy {
                ui.copy_text(self.translate.out.clone());
            }
            return;
        }
        if asr {
            if ui.button("复制结果").small().clicked() && !self.asr.text.is_empty() {
                ui.copy_text(self.asr.text.clone());
            }
            Self::scrollable_textarea(ui, &mut self.asr.text,
                "转写结果会显示在这里，可在此校对…", 8);
            return;
        }
        if self.clone.results.is_empty() {
            ui.text("生成结果会显示在这里，每抽一次出现一行。")
                .text_sm()
                .muted();
            return;
        }
        let results = self.clone.results.clone();
        let mut action: Option<(usize, ResultAction)> = None;
        ui.scroll().w_fill().h(250).children(|ui| {
            for (index, result) in results.iter().enumerate() {
                let playing = self.player.playing(&result.path);
                let path = result.path.clone();
                let name = file_name(&path);
                let selected = self.selected_result == Some(index);
                let selection = ui.theme().selection;
                let mut row = ui.column().w_fill().gap(5).p(8).rounded(6);
                if selected {
                    row = row.bg(selection);
                }
                let (_, _) = row.children_with_response(|ui| {
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        ui.text(format!("{:02}", index + 1))
                            .mono()
                            .text_sm()
                            .muted();
                        ui.text(name).truncate().w_fill();
                        ui.text(format!("{:.1} 秒", result.duration_sec))
                            .text_sm()
                            .muted();
                        if ui
                            .button(if playing { "停止" } else { "播放" })
                            .small()
                            .clicked()
                        {
                            action = Some((index, ResultAction::Play));
                        }
                        if ui.button("Finder").small().clicked() {
                            action = Some((index, ResultAction::Reveal));
                        }
                        if ui.button("另存为…").small().clicked() {
                            action = Some((index, ResultAction::Save));
                        }
                    });
                    let duration = self
                        .waveforms
                        .get(&path)
                        .and_then(|item| item.as_ref())
                        .map(|w| w.duration_sec)
                        .unwrap_or(0.0);
                    let played = self.player.fraction(&path, duration);
                    let wave = self.waveform(&path);
                    waveform::paint(ui, wave, Sizing::FILL, 18.0, played);
                });
                ui.separator();
            }
        });
        if let Some((index, act)) = action {
            let result = &results[index];
            self.selected_result = Some(index);
            match act {
                ResultAction::Play => {
                    if self.player.playing(&result.path) {
                        self.player.stop();
                    } else if let Err(err) = self.player.play(&result.path) {
                        self.show_error(ui, err);
                    }
                }
                ResultAction::Reveal => {
                    let _ = std::process::Command::new("open")
                        .arg("-R")
                        .arg(&result.path)
                        .spawn();
                }
                ResultAction::Save => {
                    self.open_save(ui, result.path.clone(), file_name(&result.path));
                }
            }
        }
    }

    fn draw_config(&mut self, ui: &mut Ui<'_>) {
        let Some(config) = self.config.clone() else {
            return;
        };
        let mut reset = false;
        let mut save_auth = false;
        ui.column()
            .w_fill()
            .gap(14)
            .px(PAGE_MARGIN_X)
            .py(PAGE_MARGIN_Y)
            .children(|ui| {
                ui.column().w_fill().gap(10).children(|ui| {
                if config.cloud {
                    ui.row().w_fill().items_baseline().gap(10).children(|ui| {
                        ui.text("云端鉴权").font_medium();
                        ui.text(if self.api_key.is_empty() {
                            "未配置 API Key"
                        } else {
                            "已配置 API Key"
                        }).text_sm().muted();
                    });
                    ui.row().w_fill().gap(8).items_center().children(|ui| {
                        ui.text_input(&mut self.api_key_draft)
                            .password()
                            .placeholder("输入千问AI平台 API Key（sk-…）")
                            .w_fill();
                        if ui.button("保存密钥").small().clicked() {
                            save_auth = true;
                        }
                    });
                    ui.text(concat!(
                        "密钥保存在 runtime/.local/qwenaudio4.json（不纳入版本管理），",
                        "服务地域在下方「云端」分组修改。"))
                        .text_sm()
                        .muted();
                }
                ui.row().w_fill().items_baseline().gap(10).children(|ui| {
                    ui.text("推理配置").font_medium();
                    ui.text(if config.cloud {
                        format!("模型 {} · 修改自动保存", config.model.label)
                    } else {
                        format!("模型 {} · {} · 修改自动保存",
                                config.model.label, self.kind.config_relative())
                    })
                    .text_sm()
                    .muted()
                    .truncate();
                    ui.spacer();
                    let reset_label = if self.config_armed {
                        "确认恢复？"
                    } else {
                        "恢复默认"
                    };
                    if ui.button(reset_label).small().clicked() {
                        if self.config_armed {
                            reset = true;
                            self.config_armed = false;
                        } else {
                            self.config_armed = true;
                        }
                    }
                });

                let devices: Vec<(String, String)> = config
                    .devices
                    .iter()
                    .map(|v| (v.clone(), v.clone()))
                    .collect();
                let languages: Vec<(String, String)> = config
                    .languages
                    .iter()
                    .map(|v| (v.clone(), v.clone()))
                    .collect();
                ui.row().w_fill().gap(12).items_end().children(|ui| {
                    if config.is_translate() {
                        ui.field("设备").children(|ui| {
                            ui.select(&mut self.translate.device, &devices).w_fill();
                        });
                    } else if config.is_asr() {
                        ui.field("设备").children(|ui| {
                            ui.select(&mut self.asr.device, &devices).w_fill();
                        });
                        if !languages.is_empty() {
                            ui.field("语言").children(|ui| {
                                ui.select(&mut self.asr.language, &languages).w_fill();
                            });
                        }
                    } else {
                        if !config.cloud {
                            ui.field("设备").children(|ui| {
                                ui.select(&mut self.clone.device, &devices).w_fill();
                            });
                        }
                        if !languages.is_empty() {
                            ui.field("语言").children(|ui| {
                                ui.select(&mut self.clone.language, &languages).w_fill();
                            });
                        }
                        ui.field("抽卡次数").children(|ui| {
                            ui.number_input(&mut self.clone.draw_count, 1..=8).w_fill();
                        });
                    }
                });

                let mut groups: Vec<(String, Vec<&ParamSpec>)> = Vec::new();
                for spec in &config.parameters {
                    let label = spec.group_label().to_string();
                    if let Some(entry) = groups.iter_mut().find(|(name, _)| *name == label) {
                        entry.1.push(spec);
                    } else {
                        groups.push((label, vec![spec]));
                    }
                }
                ui.grid(220).w_fill().gap(12).children(|ui| {
                    for (name, specs) in &groups {
                        ui.column().gap(6).children(|ui| {
                            ui.text(name.clone()).text_sm().muted();
                            ui.form().children(|ui| {
                                for spec in specs {
                                    self.draw_param(ui, spec);
                                }
                            });
                        });
                    }
                });
            });

            let preview = if config.is_translate() {
                config.inference_json(&self.translate.values)
            } else if config.is_asr() {
                config.inference_json(&self.asr.values)
            } else {
                config.inference_json(&self.clone.values)
            };
            let op = if config.is_asr() { "transcribe" } else { config.kind.as_str() };
            let preview_text = serde_json::to_string_pretty(&json!({
                "op": op,
                "params": preview,
            }))
            .unwrap_or_default();
            ui.column().w_fill().gap(8).children(|ui| {
                ui.text("推理参数预览 / PARAMS PREVIEW").font_medium();
                ui.column()
                    .w_fill()
                    .h(220)
                    .p(12)
                    .rounded(8)
                    .bg(theme::json_surface())
                    .border(1, theme::json_border())
                    .children(|ui| {
                        ui.scroll().fill().children(|ui| {
                            ui.text(preview_text)
                                .mono()
                                .text_sm()
                                .text_color(theme::json_text());
                        });
                    });
                ui.text("仅参数段；运行期字段 ref_audio / text / out_dir / out_name 由任务构造。")
                    .text_sm()
                    .muted();
            });
        });
        if save_auth {
            self.save_cloud_auth();
        }
        if reset {
            self.reset_config();
        }
        self.auto_save_config(&config);
    }

    /// 界面配置（参数 / 设备 / 语言 / 抽卡次数）与配置文件不一致时自动
    /// 写回，并刷新内存中的配置结构（恢复默认按最新默认值）；不清空输入
    /// 与结果，不逐次写日志。
    fn auto_save_config(&mut self, config: &AppConfig) {
        let Some(root) = self.root.clone() else {
            return;
        };
        let (values, device, language, draw_count) = if self.is_translate() {
            (&self.translate.values, self.translate.device.clone(),
             None, config.draw_count)
        } else if self.is_asr() {
            (&self.asr.values, self.asr.device.clone(),
             Some(self.asr.language.clone()), config.draw_count)
        } else {
            (&self.clone.values, self.clone.device.clone(),
             Some(self.clone.language.clone()), self.clone.draw_count)
        };
        let saved_device = config.default_device.as_deref().unwrap_or("auto");
        let saved_language = config.default_language.as_deref().unwrap_or("Auto");
        let changed = values != &config.default_values()
            || device != saved_device
            || language.as_deref().unwrap_or("Auto") != saved_language
            || draw_count != config.draw_count;
        if !changed {
            return;
        }
        match config::save_config(&root, self.kind, values, &device,
                                  language.as_deref(), draw_count) {
            Ok(()) => {
                if let Ok(updated) = config::load(&root, self.kind) {
                    self.config = Some(updated);
                }
            }
            Err(err) => self.push_log("ERROR", err),
        }
    }

    fn draw_param(&mut self, ui: &mut Ui<'_>, spec: &ParamSpec) {
        let target = if self.is_translate() {
            self.translate.values.get_mut(&spec.key)
        } else if self.is_asr() {
            self.asr.values.get_mut(&spec.key)
        } else {
            self.clone.values.get_mut(&spec.key)
        };
        let Some(value) = target else {
            return;
        };
        ui.field(&spec.label)
            .description(if spec.hint.is_empty() {
                String::new()
            } else {
                spec.hint.clone()
            })
            .children(|ui| match value {
                ParamValue::Flag(flag) => {
                    ui.switch(flag, "");
                }
                ParamValue::Text(text) => {
                    ui.text_input(text).placeholder("留空使用引擎默认…");
                }
                ParamValue::Num(num) => {
                    let input = ui.number_input(num, spec.min..=spec.max).w_fill();
                    if spec.integer() {
                        input.step(spec.step).decimals(0);
                    } else {
                        input.step(spec.step).decimals(spec.decimals as usize);
                    }
                }
            });
    }

    fn reset_config(&mut self) {
        let Some(config) = self.config.clone() else {
            return;
        };
        if config.is_translate() {
            self.translate.values = config.default_values();
            self.translate.device = config
                .default_device
                .clone()
                .unwrap_or_else(|| "auto".to_string());
        } else if config.is_asr() {
            self.asr.values = config.default_values();
            self.asr.device = config
                .default_device
                .clone()
                .unwrap_or_else(|| "auto".to_string());
            self.asr.language = config
                .default_language
                .clone()
                .unwrap_or_else(|| "Auto".to_string());
        } else {
            self.clone.values = config.default_values();
            self.clone.device = config
                .default_device
                .clone()
                .unwrap_or_else(|| "auto".to_string());
            self.clone.language = config
                .default_language
                .clone()
                .unwrap_or_else(|| "Auto".to_string());
            self.clone.emo_audio = None;
            self.clone.draw_count = config.draw_count.max(1);
        }
    }

    fn draw_log(&mut self, ui: &mut Ui<'_>) {
        let mut clear = false;
        let mut copy = false;
        ui.column()
            .fill()
            .px(PAGE_MARGIN_X)
            .py(PAGE_MARGIN_Y)
            .gap(10)
            .children(|ui| {
                ui.row().w_fill().items_baseline().gap(10).children(|ui| {
                    ui.text("运行日志").font_medium();
                ui.text(format!("共 {} 条 · 最多保留 {MAX_LOGS} 条", self.logs.len()))
                    .text_sm()
                    .muted();
            });
            ui.row().w_fill().gap(6).items_center().children(|ui| {
                let filters = [
                    (LogFilter::All, "全部"),
                    (LogFilter::Info, "INFO"),
                    (LogFilter::Warn, "WARN"),
                    (LogFilter::Error, "ERROR"),
                ];
                for (filter, label) in filters {
                    let mut button = ui.button(label).small();
                    if self.log_filter == filter {
                        button = button.primary();
                    }
                    if button.clicked() {
                        self.log_filter = filter;
                    }
                }
                ui.spacer();
                if ui
                    .button(if self.log_armed { "确认清空？" } else { "清空" })
                    .small()
                    .clicked()
                {
                    if self.log_armed {
                        clear = true;
                        self.log_armed = false;
                    } else {
                        self.log_armed = true;
                    }
                }
                if ui.button("复制日志").small().clicked() {
                    copy = true;
                }
            });
            let logs: Vec<LogLine> = self
                .logs
                .iter()
                .filter(|line| match self.log_filter {
                    LogFilter::All => true,
                    LogFilter::Info => line.level == "INFO",
                    LogFilter::Warn => line.level == "WARN",
                    LogFilter::Error => line.level == "ERROR",
                })
                .cloned()
                .collect();
            ui.list(logs.len())
                .h_fill()
                .row_height(24)
                .stick_to_end()
                .show(|ui, row| {
                    let line = &logs[row];
                    let color = match line.level.as_str() {
                        "ERROR" => ui.theme().danger,
                        "WARN" => ui.theme().warning,
                        "INFO" => ui.theme().accent,
                        _ => ui.theme().muted_foreground,
                    };
                    ui.row().w_fill().gap(12).items_center().children(|ui| {
                        ui.text(line.level.clone())
                            .mono()
                            .text_sm()
                            .w(48)
                            .text_color(color);
                        ui.text(line.time.clone())
                            .mono()
                            .text_sm()
                            .w(74)
                            .muted();
                        ui.text(line.message.clone())
                            .mono()
                            .text_sm()
                            .truncate()
                            .w_fill();
                    });
                });
            if copy && !logs.is_empty() {
                let text = logs
                    .iter()
                    .map(|line| format!("{} {} {}", line.time, line.level, line.message))
                    .collect::<Vec<_>>()
                    .join("\n");
                ui.copy_text(text);
            }
        });
        if clear {
            self.logs.clear();
            self.last_error = None;
        }
    }

    fn draw_setup(&mut self, ui: &mut Ui<'_>) {
        let busy = self.busy();
        ui.column().gap(10).children(|ui| {
            if let Some(err) = &self.config_error {
                ui.alert(err).danger().title("推理配置不可用");
            }
            if let Some(err) = &self.root_error {
                ui.alert(err).danger().title("目录不可用");
            }
            ui.text(
                "应用需要 audio-tools 工程目录（包含 src/backend.py 与 runtime/.venv-<app_id>；runtime/config 缺失时自动生成）。",
            )
            .muted();
            match &self.root {
                Some(root) => ui.text(format!("工程目录：{}", root.display())),
                None => ui.text("工程目录：未选择").muted(),
            };
            match &self.python {
                Some(python) => ui.text(format!("解释器：{}", python.describe())),
                None => ui.text("解释器：未找到").muted(),
            };
            ui.row().gap(8).children(|ui| {
                if ui
                    .button("选择 audio-tools 目录…")
                    .primary()
                    .disabled(busy)
                    .clicked()
                {
                    ui.show_file_dialog(DLG_ROOT, FileDialog::open_folder());
                }
                if ui.button("重新检测").disabled(busy).clicked() {
                    self.root = paths::detect_root();
                    let kind = self.kind;
                    self.python = self
                        .root
                        .as_deref()
                        .and_then(|root| paths::detect_python(root, kind.id()));
                    self.root_error = None;
                    self.load_config();
                }
            });
        });
    }
}

#[derive(Clone, Copy)]
enum ResultAction {
    Play,
    Reveal,
    Save,
}

impl Drop for App {
    fn drop(&mut self) {
        if let Some(job) = &mut self.job {
            job.cancel();
        }
        self.player.stop();
        for dir in &self.job_dirs {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

impl CpuiApp for App {
    fn ui(&mut self, ui: &mut Ui<'_>) {
        self.pump_events(ui);
        self.handle_dialogs(ui);
        self.handle_dropped(ui);
        if self.player.is_playing() {
            if self.player.poll() {
                self.push_log("INFO", "播放结束。");
            }
            ui.request_repaint_after(Duration::from_millis(250));
        }
        if let Some(shortcut) = Shortcut::parse("Cmd-Return") {
            if ui.shortcut_pressed(shortcut) && self.can_start() {
                self.request_start(ui);
            }
        }
        if let Some(shortcut) = Shortcut::parse("Escape") {
            if ui.shortcut_pressed(shortcut) && self.busy() {
                self.cancel_job();
            }
        }
        self.draw(ui);
    }
}

// ── 小工具 ─────────────────────────────────────────────────

#[cfg(test)]
mod height_tests {
    use super::{load_cloud_secret, App};
    use std::fs;
    use std::path::Path;

    #[test]
    fn textarea_rows_grows_with_content_and_wraps() {
        assert_eq!(App::textarea_rows("", 6), 6);
        assert_eq!(App::textarea_rows("短文本", 6), 6);
        assert_eq!(App::textarea_rows("a\nb\nc", 2), 3);
        assert_eq!(App::textarea_rows(&"中".repeat(52), 2), 2);
        assert_eq!(App::textarea_rows(&"中".repeat(105), 2), 3);
        assert_eq!(App::textarea_rows(&"x\n".repeat(200), 6), 201);
    }

    #[cfg(unix)]
    #[test]
    fn save_cloud_secret_enforces_0600() {
        use super::save_cloud_secret;
        use std::os::unix::fs::PermissionsExt;

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../runtime/.tmp/ui-secret-test")
            .join(format!("{}", std::process::id()));
        let path = root.join("runtime/.local/qwenaudio4.json");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "{}").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        save_cloud_secret(&root, "qwenaudio4", "sk-test-secret").unwrap();
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(load_cloud_secret(&root, "qwenaudio4"), "sk-test-secret");
        let _ = fs::remove_dir_all(&root);
    }
}

fn cloud_secret_path(root: &Path, app_id: &str) -> PathBuf {
    root.join("runtime/.local").join(format!("{app_id}.json"))
}

fn load_cloud_secret(root: &Path, app_id: &str) -> String {
    let text = fs::read_to_string(cloud_secret_path(root, app_id)).unwrap_or_default();
    serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|doc| doc.get("api_key").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_default()
}

fn save_cloud_secret(root: &Path, app_id: &str, key: &str) -> Result<(), String> {
    let path = cloud_secret_path(root, app_id);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("创建 {} 失败: {err}", parent.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))
                .map_err(|err| format!("设置 {} 权限失败: {err}", parent.display()))?;
        }
    }
    let text = serde_json::to_string_pretty(&json!({ "api_key": key }))
        .map_err(|err| format!("序列化密钥失败: {err}"))?;
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    use std::io::Write;
    let mut file = options
        .open(&path)
        .map_err(|err| format!("写入 {} 失败: {err}", path.display()))?;
    file.write_all(format!("{text}\n").as_bytes())
        .map_err(|err| format!("写入 {} 失败: {err}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))
            .map_err(|err| format!("设置密钥文件权限失败: {err}"))?;
    }
    Ok(())
}

fn cleanup_jobs(root: &Path) {
    let jobs = paths::tmp_dir(root).join("jobs");
    let _ = fs::remove_dir_all(&jobs);
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string())
}

fn now_hms() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::localtime_r(&seconds, &mut tm);
    }
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}
