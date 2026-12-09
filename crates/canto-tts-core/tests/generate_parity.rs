//! Generation-loop parity against the Python OrtCpuRuntime (scripts/dev/dump_generate_reference.py).
//! Needs CANTO_MODEL_DIR and CANTO_REF_DIR (dir containing gen/*.json); skips otherwise.
//! Run with `--release` from crates/canto-tts-core.

use std::path::PathBuf;
use std::time::Instant;

use canto_tts_core::generate::{generate_frames_probed, GenerationParams, SampleMode};
use canto_tts_core::manifest::ModelBundle;
use canto_tts_core::rng::ReplayRng;
use canto_tts_core::session::Sessions;
use serde_json::Value;

fn i32s(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

fn top2_gap(scores: &[f32]) -> (f32, usize, usize) {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    (scores[idx[0]] - scores[idx[1]], idx[0], idx[1])
}

#[test]
fn generate_matches_python() {
    let (Ok(model_dir), Ok(ref_dir)) = (
        std::env::var("CANTO_MODEL_DIR"),
        std::env::var("CANTO_REF_DIR"),
    ) else {
        eprintln!("SKIP generate_parity: CANTO_MODEL_DIR / CANTO_REF_DIR not set");
        return;
    };
    let threads: usize = std::env::var("CANTO_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let gen_dir = PathBuf::from(ref_dir).join("gen");
    let Ok(read_dir) = std::fs::read_dir(&gen_dir) else {
        eprintln!("SKIP generate_parity: {} missing", gen_dir.display());
        return;
    };
    let mut files: Vec<PathBuf> = read_dir
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false))
        .collect();
    files.sort();
    if files.is_empty() {
        eprintln!(
            "SKIP generate_parity: no reference files in {}",
            gen_dir.display()
        );
        return;
    }
    let bundle = ModelBundle::load(&PathBuf::from(model_dir)).unwrap();
    let mut sessions = Sessions::load(&bundle, threads).unwrap();
    let codes = bundle.manifest.default_voice.prompt_audio_codes.clone();

    let mut exact = 0;
    let mut failures = Vec::new();
    for f in &files {
        let rec: Value = serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
        let case = rec["case"].as_str().unwrap();
        let ids = i32s(&rec["text_token_ids"]);
        let rows = bundle.build_voice_clone_request_rows(&codes, &ids).unwrap();
        let p = &rec["params"];
        let params = GenerationParams {
            sample_mode: SampleMode::parse(rec["sample_mode"].as_str().unwrap()).unwrap(),
            max_new_frames: p["max_new_frames"].as_u64().unwrap() as usize,
            text_temperature: p["text_temperature"].as_f64().unwrap(),
            text_top_p: p["text_top_p"].as_f64().unwrap(),
            text_top_k: p["text_top_k"].as_u64().unwrap() as usize,
            audio_temperature: p["audio_temperature"].as_f64().unwrap(),
            audio_top_p: p["audio_top_p"].as_f64().unwrap(),
            audio_top_k: p["audio_top_k"].as_u64().unwrap() as usize,
            audio_repetition_penalty: p["audio_repetition_penalty"].as_f64().unwrap(),
        };
        let uniforms: Vec<f64> = rec["uniforms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let want: Vec<Vec<i32>> = rec["frames"].as_array().unwrap().iter().map(i32s).collect();
        let mut rng = ReplayRng::new(uniforms.clone());
        let mut scores: Vec<(usize, Option<usize>, Vec<f32>)> = Vec::new();
        let mut probe =
            |step: usize, ch: Option<usize>, s: &[f32]| scores.push((step, ch, s.to_vec()));
        let t = Instant::now();
        let got = generate_frames_probed(
            &mut sessions,
            &bundle,
            &rows,
            &params,
            &mut rng,
            None,
            Some(&mut probe),
        )
        .unwrap();
        let dt = t.elapsed().as_secs_f64();
        let py = rec["py_seconds"].as_f64().unwrap_or(f64::NAN);
        eprintln!(
            "{case}: rust {} frames {dt:.2}s ({:.2} fps, threads={threads}) | python {} frames {py:.2}s ({:.2} fps)",
            got.len(), got.len() as f64 / dt, want.len(), want.len() as f64 / py
        );
        let consumed = rng.consumed();
        let mut diverged: Option<String> = None;
        'outer: for (fi, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            for (ch, (a, b)) in g.iter().zip(w.iter()).enumerate() {
                if a != b {
                    let gap = scores
                        .iter()
                        .find(|(s, c, _)| *s == fi && *c == Some(ch))
                        .map(|(_, _, sc)| top2_gap(sc));
                    diverged = Some(format!("first divergence frame {fi} channel {ch}: rust {a} vs python {b}; top-2 raw logit gap {gap:?}"));
                    break 'outer;
                }
            }
        }
        if diverged.is_none() && got.len() != want.len() {
            diverged = Some(format!(
                "length differs: rust {} vs python {}",
                got.len(),
                want.len()
            ));
        }
        if diverged.is_none() && consumed != uniforms.len() {
            diverged = Some(format!(
                "uniforms consumed {consumed} vs python {}",
                uniforms.len()
            ));
        }
        match diverged {
            None => {
                exact += 1;
                eprintln!("  EXACT ({} frames, {consumed} uniforms)", got.len());
            }
            Some(msg) => {
                eprintln!("  MISMATCH {case}: {msg}");
                failures.push(case.to_string());
            }
        }
    }
    eprintln!("generate parity: {exact}/{} exact", files.len());
    assert!(failures.is_empty(), "mismatching cases: {failures:?}");
}
