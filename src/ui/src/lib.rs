//! AudioTools 七个桌面应用共用的 CPUI 前端。

mod app;
mod audio;
mod backend;
mod config;
mod model;
mod paths;
mod theme;
mod waveform;

pub use app::App;
pub use config::AppKind;

/// 以指定应用身份启动窗口；标题在读取配置前先用静态名称。
pub fn run(kind: AppKind) -> Result<(), cpui::Error> {
    let app = App::new(kind);
    let (light, dark) = theme::themes_for(kind);
    cpui::run(
        cpui::Options::new(kind.title())
            .size(864, 700)
            .min_size(864, 700)
            .themes(light, dark)
            .integrated_title_bar(true),
        app,
    )
}
