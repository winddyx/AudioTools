//! 结果试听：macOS 自带 afplay 子进程，停止即 kill；不引入音频依赖。

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

#[derive(Default)]
pub struct Player {
    child: Option<Child>,
    path: Option<PathBuf>,
    started: Option<Instant>,
}

impl Player {
    pub fn playing(&self, path: &Path) -> bool {
        self.child.is_some() && self.path.as_deref() == Some(path)
    }

    pub fn is_playing(&self) -> bool {
        self.child.is_some()
    }

    pub fn play(&mut self, path: &Path) -> Result<(), String> {
        self.stop();
        let afplay = if Path::new("/usr/bin/afplay").is_file() {
            PathBuf::from("/usr/bin/afplay")
        } else {
            PathBuf::from("afplay")
        };
        let child = Command::new(&afplay)
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|err| format!("无法播放 {}: {err}", path.display()))?;
        self.child = Some(child);
        self.path = Some(path.to_path_buf());
        self.started = Some(Instant::now());
        Ok(())
    }

    /// 当前播放进度（0–1），供波形着色；无时长信息时返回 0。
    pub fn fraction(&self, path: &Path, duration_sec: f32) -> f32 {
        if !self.playing(path) || duration_sec <= 0.0 {
            return 0.0;
        }
        let Some(started) = self.started else { return 0.0 };
        (started.elapsed().as_secs_f32() / duration_sec).clamp(0.0, 1.0)
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.path = None;
        self.started = None;
    }

    /// 每帧轮询；返回播放状态是否变化（用于日志/重绘）。
    pub fn poll(&mut self) -> bool {
        let finished = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_))),
            None => false,
        };
        if finished {
            self.child = None;
            self.path = None;
            self.started = None;
        }
        finished
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn fraction_requires_playing_and_clamps() {
        let path = PathBuf::from("sample.wav");
        let mut player = Player::default();
        assert_eq!(player.fraction(&path, 1.0), 0.0);

        player.child = Some(
            Command::new("/bin/sleep")
                .arg("2")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        );
        player.path = Some(path.clone());
        player.started = Some(Instant::now() - Duration::from_millis(600));
        assert!((player.fraction(&path, 1.0) - 0.6).abs() < 0.1);
        assert_eq!(player.fraction(&path, 0.0), 0.0);
        assert_eq!(player.fraction(&path, 0.1), 1.0);
        assert_eq!(player.fraction(Path::new("other.wav"), 1.0), 0.0);
        player.stop();
        assert_eq!(player.fraction(&path, 1.0), 0.0);
    }
}
