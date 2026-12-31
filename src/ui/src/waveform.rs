//! 标准 PCM WAV 波形包络：不新增依赖，解析失败时降级为不显示波形。

use std::fs;
use std::path::Path;

use cpui::{Rect, Sizing, Ui};

const MAX_PEAKS: usize = 400;
const MAX_FILE_BYTES: u64 = 32 * 1024 * 1024;

pub struct Waveform {
    pub peaks: Vec<f32>,
    pub duration_sec: f32,
}

fn u16_le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn sample_abs(data: &[u8], format: u16, bits: u16) -> Option<f64> {
    match (format, bits) {
        (1, 16) => {
            if data.len() < 2 {
                return None;
            }
            let v = i16::from_le_bytes([data[0], data[1]]) as f64;
            Some((v / 32768.0).abs())
        }
        (1, 24) => {
            if data.len() < 3 {
                return None;
            }
            let raw = u32::from_le_bytes([data[0], data[1], data[2], 0]);
            let v = if raw & 0x800000 != 0 {
                (raw | 0xFF000000) as i32 as f64
            } else {
                raw as f64
            };
            Some((v / 8388608.0).abs())
        }
        (1, 32) => {
            if data.len() < 4 {
                return None;
            }
            let v = i32::from_le_bytes([data[0], data[1], data[2], data[3]]) as f64;
            Some((v / 2147483648.0).abs())
        }
        (3, 32) => {
            if data.len() < 4 {
                return None;
            }
            let v = f32::from_le_bytes([data[0], data[1], data[2], data[3]]) as f64;
            Some(v.abs().min(1.0))
        }
        (3, 64) => {
            if data.len() < 8 {
                return None;
            }
            let v = f64::from_le_bytes([
                data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
            ]);
            Some(v.abs().min(1.0))
        }
        _ => None,
    }
}

/// 读取 WAV 并计算振幅包络；仅支持标准 PCM 与 IEEE float，其余格式返回 None。
pub fn load(path: &Path) -> Option<Waveform> {
    if fs::metadata(path).ok()?.len() > MAX_FILE_BYTES {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    parse_wav(&bytes)
}

fn parse_wav(bytes: &[u8]) -> Option<Waveform> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut format: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<(usize, usize)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_le(&bytes[pos + 4..pos + 8]) as usize;
        let start = pos + 8;
        let end = start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && start + 16 <= bytes.len() {
            format = Some((
                u16_le(&bytes[start..start + 2]),
                u16_le(&bytes[start + 2..start + 4]),
                u32_le(&bytes[start + 4..start + 8]),
                u16_le(&bytes[start + 14..start + 16]),
            ));
        } else if id == b"data" {
            data = Some((start, end));
            break;
        }
        pos = start + size + (size & 1);
    }
    let (tag, channels, sample_rate, bits) = format?;
    let (data_start, data_end) = data?;
    if channels == 0 || sample_rate == 0 {
        return None;
    }
    let bytes_per_sample = (bits as usize) / 8;
    let frame_bytes = bytes_per_sample * channels as usize;
    if frame_bytes == 0 || sample_abs(&bytes[data_start..data_end], tag, bits).is_none() {
        return None;
    }
    let frames = (data_end - data_start) / frame_bytes;
    if frames == 0 {
        return None;
    }
    let buckets = frames.min(MAX_PEAKS);
    let mut peaks = Vec::with_capacity(buckets);
    for bucket in 0..buckets {
        let first = bucket * frames / buckets;
        let last = ((bucket + 1) * frames / buckets).max(first + 1).min(frames);
        let mut peak = 0.0f64;
        let mut count = 0usize;
        for frame in first..last {
            let base = data_start + frame * frame_bytes;
            let mut sum = 0.0f64;
            for ch in 0..channels as usize {
                let offset = base + ch * bytes_per_sample;
                if offset + bytes_per_sample > data_end {
                    return None;
                }
                sum += sample_abs(&bytes[offset..offset + bytes_per_sample], tag, bits)?;
            }
            peak = peak.max(sum / channels as f64);
            count += 1;
        }
        if count == 0 {
            return None;
        }
        peaks.push((peak as f32).min(1.0).max(0.02));
    }
    Some(Waveform {
        peaks,
        duration_sec: frames as f32 / sample_rate as f32,
    })
}

/// 用身份色画已播放区间，其余用边框色；空波形画一条基线。
pub fn paint(ui: &mut Ui<'_>, waveform: Option<&Waveform>, width: impl Into<Sizing>, height: f32, played: f32) {
    ui.canvas(width, height).paint(|p| {
        let (w, h) = p.size();
        let theme = *p.theme();
        let active = theme.accent;
        let idle = theme.border_strong;
        let Some(wave) = waveform else {
            p.rounded(Rect::new(0.0, h / 2.0 - 0.5, w, 1.0), 0.5, idle);
            return;
        };
        let n = wave.peaks.len().max(1);
        let step = w / n as f32;
        let bar_w = (step * 0.58).max(1.0);
        for (i, &v) in wave.peaks.iter().enumerate() {
            let bh = (v * h * 0.72).max(1.5);
            let x = i as f32 * step + (step - bar_w) / 2.0;
            let y = (h - bh) / 2.0;
            let color = if (i as f32 / n as f32) < played { active } else { idle };
            p.rounded(Rect::new(x, y, bar_w, bh), (bar_w * 0.4).min(2.0), color);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    struct TmpFile(PathBuf);

    impl TmpFile {
        fn new(name: &str, bytes: &[u8]) -> Self {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join("runtime")
                .join(".tmp")
                .join("waveform_tests");
            fs::create_dir_all(&root).unwrap();
            let path = root.join(name);
            let mut file = fs::File::create(&path).unwrap();
            file.write_all(bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TmpFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn wav(format: u16, channels: u16, sample_rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&format.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        wav.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        wav.extend_from_slice(&bits.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(data);
        wav
    }

    #[test]
    fn parses_pcm16_wav_in_workspace_tmp() {
        let mut data = Vec::new();
        for sample in [0i16, 16384, -16384, 32767] {
            data.extend_from_slice(&sample.to_le_bytes());
        }
        let file = TmpFile::new("pcm16.wav", &wav(1, 1, 16000, 16, &data));
        let wave = load(&file.0).expect("应解析出波形");
        assert_eq!(wave.peaks.len(), 4);
        assert!((wave.duration_sec - 0.00025).abs() < 0.00001);
        assert!((wave.peaks[3] - 1.0).abs() < 0.01);
    }

    #[test]
    fn parses_pcm24_32_and_float() {
        let mut d24 = Vec::new();
        for sample in [0i32, 8388607, -8388608] {
            d24.extend_from_slice(&sample.to_le_bytes()[..3]);
        }
        let wave = parse_wav(&wav(1, 1, 16000, 24, &d24)).unwrap();
        assert_eq!(wave.peaks.len(), 3);
        assert!((wave.peaks[1] - 1.0).abs() < 0.01);
        assert!((wave.peaks[2] - 1.0).abs() < 0.01);

        let mut d32 = Vec::new();
        for sample in [0i32, i32::MAX / 2, i32::MIN] {
            d32.extend_from_slice(&sample.to_le_bytes());
        }
        let wave = parse_wav(&wav(1, 1, 16000, 32, &d32)).unwrap();
        assert_eq!(wave.peaks.len(), 3);
        assert!((wave.peaks[2] - 1.0).abs() < 0.01);

        let mut df32 = Vec::new();
        for sample in [0.0f32, 0.5, f32::NAN, f32::INFINITY] {
            df32.extend_from_slice(&sample.to_le_bytes());
        }
        let wave = parse_wav(&wav(3, 1, 16000, 32, &df32)).unwrap();
        assert_eq!(wave.peaks.len(), 4);
        assert!((wave.peaks[1] - 0.5).abs() < 0.01);
        assert!((wave.peaks[2] - 1.0).abs() < 0.01);
    }

    #[test]
    fn averages_stereo_channels() {
        let mut data = Vec::new();
        for (left, right) in [(0i16, 0i16), (16000, -16000), (32767, 0)] {
            data.extend_from_slice(&left.to_le_bytes());
            data.extend_from_slice(&right.to_le_bytes());
        }
        let wave = parse_wav(&wav(1, 2, 16000, 16, &data)).unwrap();
        assert_eq!(wave.peaks.len(), 3);
        assert!((wave.peaks[1] - 16000.0 / 32768.0).abs() < 0.01);
        assert!((wave.peaks[2] - 0.5).abs() < 0.01);
    }

    #[test]
    fn rejects_invalid_and_truncated_data() {
        let file = TmpFile::new("invalid.wav", b"not a wav file");
        assert!(load(&file.0).is_none());
        assert!(parse_wav(&wav(1, 1, 16000, 16, &[1])).is_none());
        let truncated = wav(1, 1, 16000, 16, &[0, 0]);
        let mut broken = truncated.clone();
        broken.truncate(broken.len() - 1);
        assert!(parse_wav(&broken).is_none());
    }
}
