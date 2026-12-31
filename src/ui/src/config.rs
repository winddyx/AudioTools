//! 应用身份与 `runtime/config/apps/*.json` 的读取。

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::{json, Map, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AppKind {
    OmniVoice,
    Qwen3Tts,
    IndexTts2,
    HyMt,
    Qwen3Asr,
    VoxCpm,
    QwenAudio4,
}

impl AppKind {
    pub fn id(self) -> &'static str {
        match self {
            AppKind::OmniVoice => "omnivoice",
            AppKind::Qwen3Tts => "qwen3tts",
            AppKind::IndexTts2 => "indextts2",
            AppKind::HyMt => "hymt",
            AppKind::Qwen3Asr => "qwen3asr",
            AppKind::VoxCpm => "voxcpm",
            AppKind::QwenAudio4 => "qwenaudio4",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            AppKind::OmniVoice => "OmniVoice",
            AppKind::Qwen3Tts => "Qwen3TTS",
            AppKind::IndexTts2 => "IndexTTS2.5",
            AppKind::HyMt => "HyMT",
            AppKind::Qwen3Asr => "Qwen3ASR",
            AppKind::VoxCpm => "VoxCPM",
            AppKind::QwenAudio4 => "QwenAudio4TTS",
        }
    }

    pub fn config_relative(self) -> String {
        format!("runtime/config/apps/{}.json", self.id())
    }
}

#[derive(Clone, Debug, Deserialize, Default, serde::Serialize)]
pub struct ModelInfo {
    #[serde(default)]
    pub label: String,
    /// 模型族（pipeline 分发依据：omnivoice / indextts2 / qwen3_tts / voxcpm2 / hymt2）
    #[serde(default)]
    pub family: String,
    /// ModelScope / HF 仓库 id（本地缺失时的下载来源）
    #[serde(default)]
    pub repo: String,
    /// 单文件模型的文件路径（GGUF 等；目录快照模型留空）
    #[serde(default)]
    pub file: String,
    /// 本地模型目录（相对工程根；存在且含权重配置时优先使用）
    #[serde(default)]
    pub local: String,
}

/// 一次运行期参数值：数值 / 开关 / 文本。
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Num(f64),
    Flag(bool),
    Text(String),
}

#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct ParamSpec {
    pub key: String,
    pub label: String,
    /// "int" / "float" / "bool"（开关）/ "text"（单行文本）
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default)]
    pub min: f64,
    #[serde(default)]
    pub max: f64,
    #[serde(default = "default_step")]
    pub step: f64,
    #[serde(default)]
    pub decimals: u32,
    /// 默认值：数值参数为数字，bool 为布尔，text 为字符串
    #[serde(default, rename = "default")]
    pub default_value: Value,
    #[serde(default)]
    pub hint: String,
    /// 模型配置页的可选分组标签；缺省归入「推理」
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

fn default_kind() -> String {
    "float".to_string()
}

fn default_step() -> f64 {
    1.0
}

impl ParamSpec {
    pub fn integer(&self) -> bool {
        self.kind == "int"
    }

    pub fn boolean(&self) -> bool {
        self.kind == "bool"
    }

    pub fn text(&self) -> bool {
        self.kind == "text"
    }

    /// 默认值按 kind 解析为运行期参数值。
    pub fn default_param(&self) -> ParamValue {
        if self.boolean() {
            ParamValue::Flag(self.default_value.as_bool().unwrap_or(false))
        } else if self.text() {
            ParamValue::Text(self.default_value.as_str().unwrap_or("").to_string())
        } else {
            ParamValue::Num(self.default_value.as_f64().unwrap_or(0.0))
        }
    }

    /// 配置页分组标签：优先取 JSON 的 group 字段，缺省归入「推理」。
    pub fn group_label(&self) -> &str {
        self.group.as_deref().unwrap_or("推理")
    }
}

/// 内置模板补齐分组标签，与 `runtime/config/apps/*.json` 保持一致。
fn fill_default_groups(kind: AppKind, config: &mut AppConfig) {
    for spec in &mut config.parameters {
        spec.group = Some(default_group(kind, &spec.key).to_string());
    }
}

fn default_group(kind: AppKind, key: &str) -> &'static str {
    match (kind, key) {
        (AppKind::OmniVoice, "chunk" | "sentence_gap" | "chunk_duration" | "chunk_threshold") => "分段",
        (AppKind::OmniVoice, "t_shift" | "layer_penalty_factor" | "position_temperature" | "class_temperature") => "采样与温度",
        (AppKind::Qwen3Tts, "subtalker_dosample" | "subtalker_top_k" | "subtalker_top_p" | "subtalker_temperature") => "子说话人",
        (AppKind::Qwen3Tts, "x_vector_only" | "seed") => "其他",
        (AppKind::IndexTts2, "interval_silence" | "max_text_tokens_per_segment" | "duration_factor" | "more_segment_before" | "text_normalization") => "分段",
        (AppKind::IndexTts2, "use_emo_text" | "emo_text" | "emo_alpha") => "情感",
        (AppKind::IndexTts2, "seed") => "其他",
        (AppKind::HyMt, "chunk_chars" | "seed" | "trad") => "输出",
        (AppKind::Qwen3Asr, "max_new_tokens" | "max_inference_batch_size") => "推理",
        (AppKind::Qwen3Asr, "context") => "上下文",
        (AppKind::QwenAudio4, "voice" | "speaker_timbre" | "speaker_prosody" | "speech_mode") => "音色",
        (AppKind::QwenAudio4, "duration" | "rate" | "pitch" | "volume" | "seed") => "合成",
        (AppKind::QwenAudio4, "format" | "sample_rate" | "enable_ssml") => "输出",
        (AppKind::QwenAudio4, "region") => "云端",
        _ => "核心",
    }
}

#[derive(Clone, Debug, Deserialize, serde::Serialize)]
pub struct AppConfig {
    /// 应用 id（与文件名一致；加载时若缺省由调用方按 AppKind 回填）
    #[serde(default)]
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub model: ModelInfo,
    #[serde(default)]
    pub languages: Vec<String>,
    #[serde(default)]
    pub devices: Vec<String>,
    #[serde(default = "default_draw")]
    pub draw_count: i32,
    #[serde(default)]
    pub prompt_file: Option<String>,
    #[serde(default)]
    pub parameters: Vec<ParamSpec>,
    /// 克隆界面是否提供"情感参考音频"选择（IndexTTS-2.5 情感克隆用）
    #[serde(default)]
    pub emo_audio: bool,
    /// 云端 API 应用：参考音频可选、不跑本地 ASR、需要应用内填写 API Key
    #[serde(default)]
    pub cloud: bool,
    /// 默认设备选择（GUI 修改自动保存，启动时沿用）
    #[serde(default)]
    pub default_device: Option<String>,
    /// 默认语言选择（GUI 修改自动保存，启动时沿用）
    #[serde(default)]
    pub default_language: Option<String>,
}

fn default_draw() -> i32 {
    1
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            id: String::new(),
            title: String::new(),
            subtitle: String::new(),
            kind: String::new(),
            description: String::new(),
            model: ModelInfo::default(),
            languages: Vec::new(),
            devices: Vec::new(),
            draw_count: 1,
            prompt_file: None,
            parameters: Vec::new(),
            emo_audio: false,
            cloud: false,
            default_device: None,
            default_language: None,
        }
    }
}

impl AppConfig {
    pub fn is_translate(&self) -> bool {
        self.kind == "translate"
    }

    pub fn is_asr(&self) -> bool {
        self.kind == "asr"
    }

    pub fn default_values(&self) -> BTreeMap<String, ParamValue> {
        self.parameters
            .iter()
            .map(|spec| (spec.key.clone(), spec.default_param()))
            .collect()
    }

    pub fn inference_json(&self, values: &BTreeMap<String, ParamValue>) -> Value {
        let mut map = Map::new();
        for spec in &self.parameters {
            let Some(value) = values.get(&spec.key) else {
                continue;
            };
            match value {
                ParamValue::Num(value) => {
                    if spec.integer() {
                        map.insert(spec.key.clone(), json!(value.round() as i64));
                    } else {
                        map.insert(spec.key.clone(), json!(value));
                    }
                }
                ParamValue::Flag(flag) => {
                    map.insert(spec.key.clone(), json!(flag));
                }
                ParamValue::Text(text) => {
                    if !text.is_empty() {
                        map.insert(spec.key.clone(), json!(text));
                    }
                }
            }
        }
        Value::Object(map)
    }
}

/// 从工程根读取当前应用的配置。
pub fn load(root: &Path, kind: AppKind) -> Result<AppConfig, String> {
    let path = root.join(kind.config_relative());
    let text =
        fs::read_to_string(&path).map_err(|err| format!("读取 {} 失败: {err}", path.display()))?;
    let mut config: AppConfig = serde_json::from_str(&text)
        .map_err(|err| format!("解析 {} 失败: {err}", path.display()))?;
    if config.id.trim().is_empty() {
        config.id = kind.id().to_string();
    }
    if config.title.trim().is_empty() {
        return Err(format!("{} 缺少 title", path.display()));
    }
    Ok(config)
}

/// 参数模板快捷构造：数值参数。
fn p_num(key: &str, label: &str, min: f64, max: f64, step: f64,
         decimals: u32, default: f64, hint: &str) -> ParamSpec {
    ParamSpec {
        key: key.to_string(),
        label: label.to_string(),
        kind: "float".to_string(),
        min,
        max,
        step,
        decimals,
        default_value: json!(default),
        hint: hint.to_string(),
        group: None,
    }
}

/// 参数模板快捷构造：整数参数。
fn p_int(key: &str, label: &str, min: i64, max: i64, step: i64,
         default: i64, hint: &str) -> ParamSpec {
    ParamSpec {
        key: key.to_string(),
        label: label.to_string(),
        kind: "int".to_string(),
        min: min as f64,
        max: max as f64,
        step: step as f64,
        decimals: 0,
        default_value: json!(default),
        hint: hint.to_string(),
        group: None,
    }
}

/// 参数模板快捷构造：开关。
fn p_bool(key: &str, label: &str, default: bool, hint: &str) -> ParamSpec {
    ParamSpec {
        key: key.to_string(),
        label: label.to_string(),
        kind: "bool".to_string(),
        min: 0.0,
        max: 0.0,
        step: 1.0,
        decimals: 0,
        default_value: json!(default),
        hint: hint.to_string(),
        group: None,
    }
}

/// 参数模板快捷构造：单行文本。
fn p_text(key: &str, label: &str, default: &str, hint: &str) -> ParamSpec {
    ParamSpec {
        key: key.to_string(),
        label: label.to_string(),
        kind: "text".to_string(),
        min: 0.0,
        max: 0.0,
        step: 1.0,
        decimals: 0,
        default_value: json!(default),
        hint: hint.to_string(),
        group: None,
    }
}

/// 配置缺失时的内置默认模板（按应用生成），用于配置文件不存在时
/// 自动创建，保证应用开箱可用。仅含界面渲染必需字段；模型权重路径等
/// 运行期字段由 Python 侧按内置规则解析（model.local 缺省即从
/// ModelScope 下载），不影响使用。
pub fn default_config(kind: AppKind) -> AppConfig {
    let all_devices: Vec<String> =
        ["auto", "cuda", "mps", "cpu", "xpu"].iter().map(|s| s.to_string()).collect();
    let mut config = match kind {
        AppKind::OmniVoice => AppConfig {
            id: "omnivoice".to_string(),
            title: "OmniVoice".to_string(),
            subtitle: "多语言零样本语音克隆".to_string(),
            kind: "clone".to_string(),
            description: "参考音频与文本交给 OmniVoice，用参考音色朗读目标文本，支持 600 多种语言。"
                .to_string(),
            model: ModelInfo {
                label: "OmniVoice".to_string(),
                family: "omnivoice".to_string(),
                repo: "k2-fsa/OmniVoice".to_string(),
                file: String::new(),
                local: "runtime/models/OmniVoice".to_string(),
            },
            languages: ["Auto", "zh", "en", "yue", "ja", "ko"]
                .iter().map(|s| s.to_string()).collect(),
            devices: all_devices,
            draw_count: 2,
            prompt_file: None,
            emo_audio: false,
            cloud: false,
            default_device: Some("auto".to_string()),
            default_language: Some("Auto".to_string()),
            parameters: vec![
                p_int("num_step", "去噪步数", 1, 128, 1, 32,
                      "官方基准 32，调高质量更好但更慢"),
                p_num("guidance_scale", "引导强度", 0.0, 10.0, 0.1, 1, 2.0, ""),
                p_num("sentence_gap", "句间静音", 0.0, 3.0, 0.1, 1, 0.5,
                      "多句文本句间插入的静音秒数"),
                p_num("speed", "语速", 0.5, 2.0, 0.05, 2, 1.0, ""),
                p_num("t_shift", "时间偏移", 0.0, 1.0, 0.05, 2, 0.1, ""),
                p_num("layer_penalty_factor", "层惩罚系数", 0.0, 20.0, 0.5, 1, 5.0, ""),
                p_num("position_temperature", "位置温度", 0.0, 10.0, 0.5, 1, 5.0, ""),
                p_num("class_temperature", "类别温度", 0.0, 2.0, 0.1, 1, 0.0, "0 表示关闭"),
                p_bool("denoise", "去噪", true, ""),
                p_bool("chunk", "分段生成", true,
                       "打开时多句按句拆分逐句合成；关闭时整段单次生成"),
                p_num("chunk_duration", "分块时长", 1.0, 60.0, 1.0, 1, 15.0,
                      "官方长文本分块的目标时长（秒），分段生成关闭时生效"),
                p_num("chunk_threshold", "分块阈值", 5.0, 300.0, 5.0, 1, 30.0,
                      "预估时长超过该阈值（秒）才分块，分段生成关闭时生效"),
            ],
        },
        AppKind::Qwen3Tts => AppConfig {
            id: "qwen3tts".to_string(),
            title: "Qwen3TTS".to_string(),
            subtitle: "Qwen3-TTS 零样本语音克隆".to_string(),
            kind: "clone".to_string(),
            description: "参考音频与文本交给 Qwen3-TTS 12Hz 1.7B Base，用参考音色朗读目标文本。"
                .to_string(),
            model: ModelInfo {
                label: "Qwen3-TTS 12Hz 1.7B Base".to_string(),
                family: "qwen3_tts".to_string(),
                repo: "Qwen/Qwen3-TTS-12Hz-1.7B-Base".to_string(),
                file: String::new(),
                local: "runtime/models/Qwen3-TTS-12Hz-1.7B-Base".to_string(),
            },
            languages: ["Auto", "zh", "en", "ja", "ko", "yue"]
                .iter().map(|s| s.to_string()).collect(),
            devices: all_devices,
            draw_count: 2,
            prompt_file: None,
            emo_audio: false,
            cloud: false,
            default_device: Some("auto".to_string()),
            default_language: Some("Auto".to_string()),
            parameters: vec![
                p_num("temperature", "温度", 0.0, 2.0, 0.05, 2, 0.9, ""),
                p_num("top_p", "Top-P", 0.0, 1.0, 0.05, 2, 1.0, ""),
                p_int("top_k", "Top-K", 0, 100, 1, 50, "0 表示交给引擎默认"),
                p_num("repetition_penalty", "重复惩罚", 0.0, 2.0, 0.01, 2, 1.05, ""),
                p_bool("do_sample", "采样", true, "关闭后按贪婪解码"),
                p_int("max_new_tokens", "最大输出 Token", 256, 8192, 256, 8192, ""),
                p_bool("subtalker_dosample", "子说话人采样", true, ""),
                p_int("subtalker_top_k", "子说话人 Top-K", 0, 100, 1, 50, ""),
                p_num("subtalker_top_p", "子说话人 Top-P", 0.0, 1.0, 0.05, 2, 1.0, ""),
                p_num("subtalker_temperature", "子说话人温度", 0.0, 2.0, 0.05, 2, 0.9, ""),
                p_bool("x_vector_only", "仅音色向量", false,
                       "只用参考音频的音色向量；缺参考转写文本时自动启用"),
                p_int("seed", "随机种子", -1, 2147483647, 1, -1, "-1 表示每次随机"),
            ],
        },
        AppKind::IndexTts2 => AppConfig {
            id: "indextts2".to_string(),
            title: "IndexTTS2.5".to_string(),
            subtitle: "IndexTTS-2.5 零样本语音克隆".to_string(),
            kind: "clone".to_string(),
            description: "参考音频交给 IndexTTS-2.5，用参考音色朗读目标文本，支持中文与英文，"
                .to_string() + "可用情感文本或情感参考音频控制情感。",
            model: ModelInfo {
                label: "IndexTTS-2.5".to_string(),
                family: "indextts2".to_string(),
                repo: "IndexTeam/IndexTTS-2.5".to_string(),
                file: String::new(),
                local: "runtime/models/IndexTTS-2.5".to_string(),
            },
            languages: ["Auto", "zh", "en"].iter().map(|s| s.to_string()).collect(),
            devices: all_devices,
            draw_count: 2,
            prompt_file: None,
            emo_audio: true,
            cloud: false,
            default_device: Some("auto".to_string()),
            default_language: Some("Auto".to_string()),
            parameters: vec![
                p_int("top_k", "Top-K", 0, 100, 1, 30, "0 表示交给引擎默认"),
                p_num("top_p", "Top-P", 0.0, 1.0, 0.05, 2, 0.8, ""),
                p_num("temperature", "温度", 0.0, 2.0, 0.05, 2, 0.8, ""),
                p_bool("do_sample", "采样", true, "关闭后按束搜索解码"),
                p_num("repetition_penalty", "重复惩罚", 0.0, 20.0, 0.5, 1, 10.0, ""),
                p_num("length_penalty", "长度惩罚", 0.0, 5.0, 0.1, 1, 0.0, ""),
                p_int("num_beams", "束宽", 1, 10, 1, 3, ""),
                p_int("max_mel_tokens", "最大 Mel Token", 100, 3000, 100, 1500, ""),
                p_int("interval_silence", "段间静音", 0, 1000, 50, 200,
                      "自动分段拼接时段间插入的静音毫秒数"),
                p_int("max_text_tokens_per_segment", "每段最大 Token", 20, 500, 10, 120, ""),
                p_num("duration_factor", "时长因子", 0.5, 2.0, 0.05, 2, 1.0,
                      "大于 1 放慢，小于 1 加快"),
                p_int("more_segment_before", "前置分段", 0, 10, 1, 0, ""),
                p_bool("text_normalization", "文本规范化", true, ""),
                p_bool("use_emo_text", "情感文本控制", false,
                       "打开后按需加载情感模型，用情感描述文本控制语气"),
                p_text("emo_text", "情感描述", "", "如 happy / sad / 开心地说"),
                p_num("emo_alpha", "情感强度", 0.0, 2.0, 0.05, 2, 1.0, ""),
                p_int("seed", "随机种子", -1, 2147483647, 1, -1, "-1 表示每次随机"),
            ],
        },
        AppKind::HyMt => AppConfig {
            id: "hymt".to_string(),
            title: "HyMT".to_string(),
            subtitle: "普通话到粤语文案翻译".to_string(),
            kind: "translate".to_string(),
            description: "Hy-MT2 将普通话文案翻译为粤语口播文案，可按提示词调整用词与语气。"
                .to_string(),
            model: ModelInfo {
                label: "Hy-MT2-1.8B".to_string(),
                family: "hymt2".to_string(),
                repo: "tencent/Hy-MT2-1.8B-GGUF".to_string(),
                file: "Hy-MT2-1.8B-Q8_0.gguf".to_string(),
                local: String::new(),
            },
            languages: Vec::new(),
            devices: ["auto", "cpu"].iter().map(|s| s.to_string()).collect(),
            draw_count: 1,
            prompt_file: Some("runtime/config/hymt2_prompt.txt".to_string()),
            emo_audio: false,
            cloud: false,
            default_device: Some("auto".to_string()),
            default_language: None,
            parameters: vec![
                p_num("temperature", "温度", 0.0, 2.0, 0.05, 2, 0.7, ""),
                p_num("top_p", "Top-P", 0.0, 1.0, 0.05, 2, 0.6, ""),
                p_int("top_k", "Top-K", 0, 100, 1, 20, "0 表示关闭 Top-K"),
                p_num("min_p", "Min-P", 0.0, 1.0, 0.01, 2, 0.05,
                      "最小概率采样阈值，0 表示关闭"),
                p_num("repetition_penalty", "重复惩罚", 0.0, 2.0, 0.01, 2, 1.05, ""),
                p_int("max_tokens", "最大输出 Token", 128, 8192, 128, 4096, ""),
                p_int("chunk_chars", "分块字数", 200, 4000, 100, 1500,
                      "长文案按此字数分段翻译，0 表示不分块"),
                p_int("seed", "随机种子", -1, 2147483647, 1, -1, "-1 表示每次随机"),
                p_bool("trad", "繁体输出", true, "译文转为繁体中文（zh-hant）"),
            ],
        },
        AppKind::Qwen3Asr => AppConfig {
            id: "qwen3asr".to_string(),
            title: "Qwen3ASR".to_string(),
            subtitle: "Qwen3-ASR 语音转写".to_string(),
            kind: "asr".to_string(),
            description: "用官方 Qwen3-ASR-1.7B 转写音频，支持自动语言识别、上下文增强与多语种。"
                .to_string(),
            model: ModelInfo {
                label: "Qwen3-ASR-1.7B".to_string(),
                family: "qwen3_asr".to_string(),
                repo: "Qwen/Qwen3-ASR-1.7B".to_string(),
                file: String::new(),
                local: "runtime/models/Qwen3-ASR-1.7B".to_string(),
            },
            languages: [
                "Auto", "zh", "en", "yue", "ja", "ko", "ru", "fr", "de", "es", "pt", "ar",
                "id", "it", "th", "vi", "tr", "hi", "ms", "nl", "sv", "da", "fi", "pl",
                "cs", "fil", "fa", "el", "hu", "mk", "ro"
            ].iter().map(|s| s.to_string()).collect(),
            devices: all_devices,
            draw_count: 1,
            prompt_file: None,
            emo_audio: false,
            cloud: false,
            default_device: Some("auto".to_string()),
            default_language: Some("Auto".to_string()),
            parameters: vec![
                p_int("max_new_tokens", "最大输出 Token", 128, 4096, 128, 1024, ""),
                p_text("context", "上下文增强", "", "输入专有名词或术语，提高识别准确率"),
                p_int("max_inference_batch_size", "推理批大小", 1, 64, 1, 32,
                      "长音频分块推理的批大小，调小可避免显存不足"),
            ],
        },
        AppKind::VoxCpm => AppConfig {
            id: "voxcpm".to_string(),
            title: "VoxCPM".to_string(),
            subtitle: "VoxCPM2 零样本语音克隆".to_string(),
            kind: "clone".to_string(),
            description: "参考音频与文本交给 VoxCPM2，用参考音色朗读目标文本，支持 30 种语言"
                .to_string() + "与 9 种中文方言，48kHz 输出；语言由模型自动判断，"
                + "可在待合成文本开头用括号写风格指令（如\"(稍快一点，欢快的语气)…\"）。",
            model: ModelInfo {
                label: "VoxCPM2".to_string(),
                family: "voxcpm2".to_string(),
                repo: "OpenBMB/VoxCPM2".to_string(),
                file: String::new(),
                local: "runtime/models/VoxCPM2".to_string(),
            },
            languages: Vec::new(),
            devices: all_devices,
            draw_count: 2,
            prompt_file: None,
            emo_audio: false,
            cloud: false,
            default_device: Some("auto".to_string()),
            default_language: None,
            parameters: vec![
                p_num("cfg_value", "CFG 引导强度", 0.0, 10.0, 0.1, 1, 2.0,
                      "越大越贴近文本描述，过大可能失真"),
                p_int("inference_timesteps", "推理步数", 1, 50, 1, 10,
                      "流匹配去噪步数，越大质量越好但更慢"),
                p_int("max_len", "最大生成长度", 128, 16384, 128, 4096,
                      "单次生成的 token 上限"),
                p_bool("normalize", "文本规范化", false,
                       "打开后对数字、符号等做朗读规范化"),
                p_bool("denoise", "参考音频去噪", false,
                       "打开后按需加载去噪模型，先对参考音频去噪"),
                p_int("seed", "随机种子", -1, 2147483647, 1, -1, "-1 表示每次随机"),
            ],
        },
        AppKind::QwenAudio4 => AppConfig {
            id: "qwenaudio4".to_string(),
            title: "QwenAudio4TTS".to_string(),
            subtitle: "Qwen-Audio-4-TTS 云端语音合成".to_string(),
            kind: "clone".to_string(),
            description: "调用千问AI平台 qwen-audio-4-tts 云端语音合成：可用系统音色直接合成，也可选择参考音频创建复刻音色；支持音色与韵律解耦、方言与重音标签。"
                .to_string(),
            model: ModelInfo {
                label: "Qwen-Audio-4-TTS".to_string(),
                family: "qwen_audio_4_tts".to_string(),
                repo: "qwen-audio-4-tts".to_string(),
                file: String::new(),
                local: String::new(),
            },
            languages: [
                "Auto", "zh", "zh-yue", "zh-sh", "zh-sc", "zh-ne", "zh-cmn-hk",
                "en", "ja", "ko", "ru", "fr", "de", "es", "th", "vi", "id", "ar",
            ].iter().map(|s| s.to_string()).collect(),
            devices: ["auto"].iter().map(|s| s.to_string()).collect(),
            draw_count: 1,
            prompt_file: None,
            emo_audio: false,
            cloud: true,
            default_device: Some("auto".to_string()),
            default_language: Some("Auto".to_string()),
            parameters: vec![
                p_text("voice", "系统音色", "longanhuan_v4",
                       "qwen-audio-4-tts 音色 ID，如 longanhuan_v4 / longanlingxin_v4；选择参考音频时改用复刻音色"),
                p_text("speaker_timbre", "音色控制 ID", "",
                       "复刻音色 ID，控制声音特征；留空沿用 voice"),
                p_text("speaker_prosody", "韵律控制 ID", "",
                       "复刻音色 ID，控制说话风格与节奏；留空沿用 voice"),
                p_text("speech_mode", "韵律模式", "prosody",
                       "prosody（默认）或 similarity（相似度优先，仅复刻音色）"),
                p_num("duration", "目标时长", 0.0, 60.0, 0.5, 1, 0.0,
                      "秒；0 表示不指定，建议设为自然朗读时长的 0.5～2 倍"),
                p_num("rate", "语速", 0.5, 2.0, 0.05, 2, 1.0, ""),
                p_num("pitch", "音调", 0.5, 2.0, 0.05, 2, 1.0, ""),
                p_int("volume", "音量", 0, 100, 1, 50, ""),
                p_int("seed", "随机种子", 0, 65535, 1, 0, "0 表示不指定"),
                p_text("format", "音频格式", "wav", "wav / mp3 / pcm / opus"),
                p_int("sample_rate", "采样率", 8000, 48000, 8000, 24000, ""),
                p_bool("enable_ssml", "SSML 标签", false,
                       "支持 <strong> 重音标签，打开后长文本不再分句发送"),
                p_text("region", "服务地域", "cn-beijing",
                       "cn-beijing（中国内地）或 ap-southeast-1（新加坡）；API Key 需匹配地域"),
            ],
        },
    };
    fill_default_groups(kind, &mut config);
    config
}

/// 配置文件不存在时从内置模板生成并落盘，存在时直接读取。
/// 用于应用启动自愈：配置丢失也不影响开箱可用。
pub fn ensure_config(root: &Path, kind: AppKind) -> Result<AppConfig, String> {
    let path = root.join(kind.config_relative());
    if path.is_file() {
        return load(root, kind);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("创建 {} 失败: {err}", parent.display()))?;
    }
    let config = default_config(kind);
    let text = serde_json::to_string_pretty(&config)
        .map_err(|err| format!("序列化默认配置失败: {err}"))?;
    fs::write(&path, format!("{text}\n"))
        .map_err(|err| format!("写入 {} 失败: {err}", path.display()))?;
    Ok(config)
}

/// 把界面当前状态写回配置文件：parameters 的 default 字段、draw_count、
/// default_device、default_language；其余字段原样保留。GUI 修改自动保存
/// 与"保存配置"共用此入口。配置文件不存在时以内置模板为底。
pub fn save_config(root: &Path, kind: AppKind,
                   values: &BTreeMap<String, ParamValue>,
                   device: &str, language: Option<&str>,
                   draw_count: i32) -> Result<(), String> {
    let path = root.join(kind.config_relative());
    let mut doc: Value = match fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text)
            .map_err(|err| format!("解析 {} 失败: {err}", path.display()))?,
        Err(_) => serde_json::to_value(default_config(kind))
            .map_err(|err| format!("序列化配置失败: {err}"))?,
    };
    if !doc.is_object() {
        doc = serde_json::to_value(default_config(kind))
            .map_err(|err| format!("序列化配置失败: {err}"))?;
    }
    let Some(params) = doc.get_mut("parameters").and_then(Value::as_array_mut) else {
        return Err(format!("{} 缺少 parameters 数组", path.display()));
    };
    for item in params.iter_mut() {
        let Some(key) = item.get("key").and_then(Value::as_str) else {
            continue;
        };
        let Some(value) = values.get(key) else {
            continue;
        };
        let is_int = item.get("kind").and_then(Value::as_str) == Some("int");
        let new_default = match value {
            ParamValue::Num(num) if is_int => json!(num.round() as i64),
            ParamValue::Num(num) => json!(num),
            ParamValue::Flag(flag) => json!(flag),
            ParamValue::Text(text) => json!(text),
        };
        item["default"] = new_default;
    }
    doc["draw_count"] = json!(draw_count);
    doc["default_device"] = json!(device);
    match language {
        Some(lang) => doc["default_language"] = json!(lang),
        None => {
            doc.as_object_mut()
                .map(|m| m.remove("default_language"));
        }
    }
    let text = serde_json::to_string_pretty(&doc)
        .map_err(|err| format!("序列化配置失败: {err}"))?;
    fs::write(&path, format!("{text}\n"))
        .map_err(|err| format!("写入 {} 失败: {err}", path.display()))?;
    Ok(())
}

/// 读取配置里声明的提示词文件；缺失时返回空串（由核心模块用内置兜底）。
pub fn read_prompt(root: &Path, config: &AppConfig) -> String {
    let Some(relative) = &config.prompt_file else {
        return String::new();
    };
    fs::read_to_string(root.join(relative)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_root(name: &str) -> std::path::PathBuf {
        // 工程 runtime/.tmp 下的独立测试目录（工程内，测试后只清理自身）
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../../runtime/.tmp/ui-config-test/{name}"));
        fs::create_dir_all(root.join("runtime/config/apps")).unwrap();
        root
    }

    #[test]
    fn ensure_config_creates_missing_file() {
        let root = test_root("ensure");
        let config = ensure_config(&root, AppKind::OmniVoice).unwrap();
        assert_eq!(config.title, "OmniVoice");
        assert_eq!(config.model.repo, "k2-fsa/OmniVoice");
        assert_eq!(config.model.local, "runtime/models/OmniVoice");
        assert!(root.join("runtime/config/apps/omnivoice.json").is_file());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn save_config_updates_defaults_and_preserves_model() {
        let root = test_root("save");
        ensure_config(&root, AppKind::Qwen3Asr).unwrap();
        let config = load(&root, AppKind::Qwen3Asr).unwrap();
        let mut values = config.default_values();
        values.insert("max_new_tokens".to_string(), ParamValue::Num(2048.0));
        values.insert("context".to_string(), ParamValue::Text("测试".to_string()));
        save_config(&root, AppKind::Qwen3Asr, &values, "mps", Some("zh"), 1)
            .unwrap();

        let config = load(&root, AppKind::Qwen3Asr).unwrap();
        assert_eq!(config.model.repo, "Qwen/Qwen3-ASR-1.7B");
        assert_eq!(config.default_device.as_deref(), Some("mps"));
        assert_eq!(config.default_language.as_deref(), Some("zh"));
        let by_key: std::collections::BTreeMap<_, _> = config
            .parameters
            .iter()
            .map(|p| (p.key.clone(), p))
            .collect();
        assert_eq!(by_key["max_new_tokens"].default_value, json!(2048));
        assert_eq!(by_key["context"].default_value, json!("测试"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn all_app_groups_match_design() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cases = [
            (AppKind::OmniVoice, 3),
            (AppKind::Qwen3Tts, 3),
            (AppKind::IndexTts2, 4),
            (AppKind::HyMt, 2),
            (AppKind::Qwen3Asr, 2),
            (AppKind::VoxCpm, 1),
            (AppKind::QwenAudio4, 4),
        ];
        for (kind, expected_groups) in cases {
            let from_disk = load(&root, kind).unwrap();
            let from_template = default_config(kind);
            let mut groups = std::collections::BTreeSet::new();
            for (disk, template) in from_disk.parameters.iter().zip(&from_template.parameters) {
                assert_eq!(disk.key, template.key);
                assert_eq!(disk.group_label(), template.group_label(), "{}", disk.key);
                assert!(disk.group.is_some(), "缺少分组: {}", disk.key);
                groups.insert(disk.group_label().to_string());
            }
            assert_eq!(groups.len(), expected_groups, "{}", kind.id());
        }
    }
}
