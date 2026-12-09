//! Codec parity against Python (scripts/dev/dump_codec_reference.py).
//! Needs CANTO_MODEL_DIR and CANTO_REF_DIR (dir containing codec/*); skips otherwise.
//! Run with `--release` from crates/canto-tts-core.

use std::path::{Path, PathBuf};

use canto_tts_core::audio::Audio;
use canto_tts_core::codec::{decode_full_audio, encode_reference_audio};
use canto_tts_core::manifest::ModelBundle;
use canto_tts_core::session::Sessions;
use serde_json::Value;

fn env() -> Option<(PathBuf, PathBuf)> {
    let (Ok(m), Ok(r)) = (
        std::env::var("CANTO_MODEL_DIR"),
        std::env::var("CANTO_REF_DIR"),
    ) else {
        eprintln!("SKIP codec_parity: CANTO_MODEL_DIR / CANTO_REF_DIR not set");
        return None;
    };
    let dir = PathBuf::from(r).join("codec");
    if !dir.join("decode.json").exists() {
        eprintln!("SKIP codec_parity: no reference in {}", dir.display());
        return None;
    }
    Some((PathBuf::from(m), dir))
}

fn read_f32(p: &Path) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[test]
fn decode_matches_python() {
    let Some((model, dir)) = env() else { return };
    let bundle = ModelBundle::load(&model).unwrap();
    let mut sessions = Sessions::load(&bundle, 1).unwrap();
    let rec: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("decode.json")).unwrap()).unwrap();
    let frames: Vec<Vec<i32>> = rec["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| {
            f.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect()
        })
        .collect();
    let chans = decode_full_audio(&mut sessions, &frames).unwrap();
    assert_eq!(chans.len(), rec["channels"].as_u64().unwrap() as usize);
    let mut max_diff = 0f32;
    for (i, c) in chans.iter().enumerate() {
        let want = read_f32(&dir.join(format!("decode_ch{i}.f32")));
        assert_eq!(c.len(), want.len(), "channel {i} length");
        assert_eq!(c.len(), rec["samples"].as_u64().unwrap() as usize);
        for (a, b) in c.iter().zip(&want) {
            max_diff = max_diff.max((a - b).abs());
        }
    }
    eprintln!(
        "decode: {} samples/ch, max abs diff {max_diff:e}",
        chans[0].len()
    );
    assert!(max_diff < 1e-3);

    // WAV: compare 16-bit samples with the Python-written file.
    let audio = Audio::from_channels(rec["sample_rate"].as_u64().unwrap() as u32, &chans);
    let rust_pcm = audio.to_pcm16();
    let mut r = hound::WavReader::open(dir.join("decode.wav")).unwrap();
    let py_pcm: Vec<i16> = r.samples::<i16>().map(|s| s.unwrap()).collect();
    assert_eq!(rust_pcm.len(), py_pcm.len());
    let max_lsb = rust_pcm
        .iter()
        .zip(&py_pcm)
        .map(|(a, b)| (*a as i32 - *b as i32).abs())
        .max()
        .unwrap();
    eprintln!("wav: max sample diff {max_lsb} LSB");
    assert!(max_lsb <= 1);
    // And our WAV writer round-trips.
    let tmp = std::env::temp_dir().join("canto_codec_parity.wav");
    audio.write_wav(&tmp).unwrap();
    let mut r2 = hound::WavReader::open(&tmp).unwrap();
    assert_eq!(r2.spec().channels as usize, audio.channels);
    let back: Vec<i16> = r2.samples::<i16>().map(|s| s.unwrap()).collect();
    assert_eq!(back, rust_pcm);
}

#[test]
fn encode_matches_python() {
    let Some((model, dir)) = env() else { return };
    let bundle = ModelBundle::load(&model).unwrap();
    let mut sessions = Sessions::load(&bundle, 1).unwrap();
    let rec: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("encode.json")).unwrap()).unwrap();
    for (name, exact_required) in [
        ("stereo48", true),
        ("mono48", true),
        ("mono24", false),
        ("mono16", false),
    ] {
        let want: Vec<Vec<i32>> = rec[name]["codes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| {
                f.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap() as i32)
                    .collect()
            })
            .collect();
        let path = dir.join(format!("ref_{name}.wav"));
        let got = encode_reference_audio(&mut sessions, &bundle, &path).unwrap();
        let total: usize = want.iter().map(|f| f.len()).sum();
        let eq: usize = got
            .iter()
            .zip(&want)
            .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
            .sum();
        eprintln!(
            "encode {name}: rust {} frames vs python {} frames, {:.2}% codes equal ({eq}/{total})",
            got.len(),
            want.len(),
            100.0 * eq as f64 / total.max(1) as f64
        );
        if exact_required {
            assert_eq!(got, want, "{name} codes differ");
        }
    }
}
