//! 明暗主题与六应用身份色令牌。

use cpui::{Color, Theme};

use crate::config::AppKind;

/// 应用身份色取自 `icons/<App>.png` 的高饱和主色，动作色为同色相加深版本，
/// 保证浅色主按钮上的白字达到 WCAG AA 正文对比度。
pub struct Accent {
    pub identity: Color,
    pub action: Color,
}

pub fn accent_for(kind: AppKind) -> Accent {
    match kind {
        AppKind::OmniVoice => Accent {
            identity: Color::hex(0x2CD4BF),
            action: Color::hex(0x0B7A70),
        },
        AppKind::Qwen3Tts => Accent {
            identity: Color::hex(0xA68BF9),
            action: Color::hex(0x6D4BD1),
        },
        AppKind::IndexTts2 => Accent {
            identity: Color::hex(0xFA913B),
            action: Color::hex(0xB45309),
        },
        AppKind::HyMt => Accent {
            identity: Color::hex(0x5FA4F9),
            action: Color::hex(0x2563C9),
        },
        AppKind::Qwen3Asr => Accent {
            identity: Color::hex(0x34D399),
            action: Color::hex(0x12805B),
        },
        AppKind::VoxCpm => Accent {
            identity: Color::hex(0x3B9FE0),
            action: Color::hex(0x1C6FB2),
        },
        AppKind::QwenAudio4 => Accent {
            identity: Color::hex(0x5A8DF6),
            action: Color::hex(0x2454C4),
        },
    }
}

/// 返回该应用的浅色与深色主题；深色主题用身份色作强调色，配深色文字。
pub fn themes_for(kind: AppKind) -> (Theme, Theme) {
    let accent = accent_for(kind);
    let light = Theme {
        background: Color::hex(0xFAFAFB),
        surface: Color::hex(0xFFFFFF),
        muted: Color::hex(0xF4F4F5),
        foreground: Color::hex(0x18181B),
        muted_foreground: Color::hex(0x71717A),
        border: Color::hex(0xE4E4E7),
        border_strong: Color::hex(0xC4C4CC),
        danger: Color::hex(0xDC2626),
        warning: Color::hex(0xD97706),
        success: Color::hex(0x16A34A),
        radius: 6.0,
        radius_lg: 10.0,
        spacing: 8.0,
        control_height: 32.0,
        ..Theme::light()
    }
    .with_accent(accent.action);

    let dark = Theme {
        background: Color::hex(0x141417),
        surface: Color::hex(0x1C1C20),
        muted: Color::hex(0x242429),
        foreground: Color::hex(0xF4F4F5),
        muted_foreground: Color::hex(0xA1A1AA),
        border: Color::hex(0x2E2E33),
        border_strong: Color::hex(0x46464E),
        danger: Color::hex(0xEF4444),
        warning: Color::hex(0xF59E0B),
        success: Color::hex(0x22C55E),
        radius: 6.0,
        radius_lg: 10.0,
        spacing: 8.0,
        control_height: 32.0,
        ..Theme::dark()
    }
    .with_accent(accent.identity);

    (light, dark)
}

/// 模型配置页右侧只读 JSON 面板的固定深色底（跟随应用身份色，不随系统明暗切换）。
pub fn json_surface() -> Color {
    Color::hex(0x15181F)
}

pub fn json_border() -> Color {
    Color::hex(0x272C36)
}

pub fn json_text() -> Color {
    Color::hex(0x9BA5B4)
}

