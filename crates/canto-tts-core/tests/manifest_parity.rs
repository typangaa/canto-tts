//! Request-row parity and session loading against the real model bundle.
//! Needs CANTO_MODEL_DIR; skips otherwise.

use std::path::PathBuf;

use canto_tts_core::manifest::ModelBundle;
use canto_tts_core::session::Sessions;
use serde_json::Value;

fn model_dir() -> Option<PathBuf> {
    match std::env::var("CANTO_MODEL_DIR") {
        Ok(d) => Some(PathBuf::from(d)),
        Err(_) => {
            eprintln!("SKIP manifest_parity: CANTO_MODEL_DIR not set");
            None
        }
    }
}

#[test]
fn request_rows_match_python() {
    let Some(dir) = model_dir() else { return };
    let bundle = ModelBundle::load(&dir).unwrap();
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/request_rows_ref.json");
    let rows: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let codes = bundle.manifest.default_voice.prompt_audio_codes.clone();
    for r in &rows {
        let ids: Vec<i32> = r["text_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let want: Vec<Vec<i32>> = r["input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap() as i32)
                    .collect()
            })
            .collect();
        let got = bundle.build_voice_clone_request_rows(&codes, &ids).unwrap();
        assert_eq!(got.input_ids.shape(), &[1, want.len(), want[0].len()]);
        for (t, w) in want.iter().enumerate() {
            let g: Vec<i32> = got.input_ids.slice(ndarray::s![0, t, ..]).to_vec();
            assert_eq!(&g, w, "row {t} of {:?}", r["text"]);
        }
        assert_eq!(got.attention_mask.shape(), &[1, want.len()]);
        assert!(got.attention_mask.iter().all(|&v| v == 1));
    }
    eprintln!("request rows parity: {}/{} exact", rows.len(), rows.len());
}

#[test]
fn sessions_load() {
    let Some(dir) = model_dir() else { return };
    let bundle = ModelBundle::load(&dir).unwrap();
    let t = std::time::Instant::now();
    let s = Sessions::load(&bundle, 1).unwrap();
    eprintln!("loaded sessions {:?} in {:?}", s.names(), t.elapsed());
    assert!(s.names().len() >= 7);
}
