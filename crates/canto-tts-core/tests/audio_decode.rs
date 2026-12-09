//! Reference-audio decoding: symphonia (mp3/flac/ogg/m4a) vs the hound WAV path.
//! Needs `ffmpeg` on PATH (skips otherwise). The prompt-code comparison also needs
//! CANTO_MODEL_DIR + CANTO_G2P_DATA (and uses CANTO_REF_DIR/codec/ref_mono48.wav as source).

use std::path::{Path, PathBuf};
use std::process::Command;

use canto_tts_core::audio_in::read_audio;
use canto_tts_core::engine::*;

const FORMATS: &[(&str, &[&str])] = &[
    ("flac", &["-c:a", "flac"]),
    ("mp3", &["-c:a", "libmp3lame", "-b:a", "128k"]),
    ("ogg", &["-c:a", "libvorbis", "-q:a", "5"]),
    ("m4a", &["-c:a", "aac", "-b:a", "128k"]),
];

fn source_wav() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var("CANTO_REF_DIR").ok()?).join("codec/ref_mono48.wav");
    p.exists().then_some(p)
}

fn convert(src: &Path, dir: &Path, ext: &str, args: &[&str]) -> Option<PathBuf> {
    let out = dir.join(format!("ref_conv.{ext}"));
    let st = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(src)
        .args(args)
        .arg(&out)
        .status()
        .ok()?;
    st.success().then_some(out)
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("canto_audio_decode_{name}"));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn symphonia_samples_flac_exact_others_close() {
    let Some(src) = source_wav() else {
        eprintln!("SKIP audio_decode: CANTO_REF_DIR/codec/ref_mono48.wav missing");
        return;
    };
    let dir = tmpdir("samples");
    let (want, sr) = read_audio(&src, 30.0).unwrap();
    for (ext, args) in FORMATS {
        let Some(f) = convert(&src, &dir, ext, args) else {
            eprintln!("SKIP {ext}: ffmpeg missing or encoder unavailable");
            continue;
        };
        let (got, gsr) = read_audio(&f, 30.0).unwrap();
        assert_eq!((gsr, got.len()), (sr, want.len()), "{ext}");
        let n = got[0].len().min(want[0].len());
        let exact = got[0][..n] == want[0][..n];
        eprintln!(
            "{ext}: {} vs {} samples, exact={exact}",
            got[0].len(),
            want[0].len()
        );
        if *ext == "flac" {
            assert!(
                exact && got[0].len() == want[0].len(),
                "flac must be sample-exact"
            );
        }
    }
}

#[test]
fn symphonia_codes_vs_wav() {
    let Some(src) = source_wav() else { return };
    let (Ok(m), Ok(g)) = (
        std::env::var("CANTO_MODEL_DIR"),
        std::env::var("CANTO_G2P_DATA"),
    ) else {
        eprintln!("SKIP audio_decode codes: CANTO_MODEL_DIR / CANTO_G2P_DATA not set");
        return;
    };
    let tts = CantoTts::load(&EngineConfig::new(m, g)).unwrap();
    let want = tts.encode_reference(&src).unwrap();
    let dir = tmpdir("codes");
    for (ext, args) in FORMATS {
        let Some(f) = convert(&src, &dir, ext, args) else {
            continue;
        };
        let got = tts.encode_reference(&f).unwrap();
        let n = got.n_frames().min(want.n_frames());
        let eq = (0..n)
            .filter(|&i| got.codes()[i] == want.codes()[i])
            .count();
        let eq_tokens: usize = (0..n)
            .map(|i| {
                got.codes()[i]
                    .iter()
                    .zip(&want.codes()[i])
                    .filter(|(a, b)| a == b)
                    .count()
            })
            .sum();
        let total_tokens = n * want.codes()[0].len();
        eprintln!(
            "{ext}: frames {} vs {}; identical frames {:.1}%, identical tokens {:.1}%",
            got.n_frames(),
            want.n_frames(),
            100.0 * eq as f64 / n as f64,
            100.0 * eq_tokens as f64 / total_tokens as f64
        );
        if *ext == "flac" {
            assert_eq!(got.codes(), want.codes(), "flac codes must be exact");
        }
    }
}

#[test]
fn opus_is_rejected_by_name() {
    let Some(src) = source_wav() else { return };
    let dir = tmpdir("opus");
    let Some(f) = convert(&src, &dir, "opus", &["-c:a", "libopus"]) else {
        eprintln!("SKIP opus: ffmpeg missing or libopus unavailable");
        return;
    };
    match read_audio(&f, 30.0) {
        Err(EngineError::UnsupportedAudio(m)) => assert!(m.contains("Opus"), "{m}"),
        other => panic!("expected UnsupportedAudio, got {other:?}"),
    }
}
