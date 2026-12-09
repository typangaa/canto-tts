//! Exact parity of the pure-Rust SentencePiece BPE against Python `sp.encode`
//! (fixtures/spm_ref.json from scripts/dev/dump_spm_reference.py). Needs CANTO_MODEL_DIR.

use std::path::PathBuf;

use canto_tts_core::spm::SentencePiece;
use serde_json::Value;

#[test]
fn spm_matches_python_reference() {
    let Ok(model_dir) = std::env::var("CANTO_MODEL_DIR") else {
        eprintln!("SKIP spm_parity: CANTO_MODEL_DIR not set");
        return;
    };
    let sp = SentencePiece::open(&PathBuf::from(model_dir).join("tokenizer.model")).unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spm_ref.json");
    let rows: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut bad = 0;
    for r in &rows {
        let text = r["text"].as_str().unwrap();
        let want: Vec<i32> = r["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let got = sp.encode(text);
        if got != want {
            bad += 1;
            if bad <= 15 {
                eprintln!("MISMATCH {text:?}\n  got  {got:?}\n  want {want:?}");
            }
        }
    }
    eprintln!("spm parity: {}/{} exact", rows.len() - bad, rows.len());
    assert_eq!(bad, 0, "{bad} mismatches");
}
