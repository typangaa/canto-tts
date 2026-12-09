//! Parity of the Rust frontend against Python reference dumped by
//! scripts/dev/dump_frontend_reference.py. Needs CANTO_MODEL_DIR and CANTO_G2P_DATA.

use std::path::PathBuf;

use canto_tts_core::frontend::Frontend;
use serde_json::Value;

#[test]
fn frontend_matches_python_reference() {
    let (Ok(model_dir), Ok(g2p_data)) = (
        std::env::var("CANTO_MODEL_DIR"),
        std::env::var("CANTO_G2P_DATA"),
    ) else {
        eprintln!("SKIP frontend_parity: CANTO_MODEL_DIR / CANTO_G2P_DATA not set");
        return;
    };
    let fe = Frontend::load(&PathBuf::from(model_dir), &PathBuf::from(g2p_data)).unwrap();
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/frontend_ref.json");
    let rows: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut bad = 0;
    for r in &rows {
        let text = r["text"].as_str().unwrap();
        let jy = fe.jyutping(text);
        let ph = fe.phonemize(text);
        let want_prep = r["prepared"].as_str();
        let got_prep = fe.prepare(text).ok();
        let want_ids: Option<Vec<i32>> = r["ids"]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_i64().unwrap() as i32).collect());
        let got_ids = fe.encode(text).ok();
        let ok = jy == r["jyutping"].as_str().unwrap()
            && ph == r["phoneme"].as_str().unwrap()
            && got_prep.as_deref() == want_prep
            && got_ids == want_ids;
        if !ok {
            bad += 1;
            eprintln!(
                "MISMATCH {text:?}\n  jy  {jy:?}\n  ph  {ph:?}\n  ids {got_ids:?}\n  ref {r}"
            );
        }
    }
    eprintln!("frontend parity: {}/{} exact", rows.len() - bad, rows.len());
    assert_eq!(bad, 0);
}
