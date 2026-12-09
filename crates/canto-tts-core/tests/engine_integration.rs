//! End-to-end engine tests on the real model. Need CANTO_MODEL_DIR and CANTO_G2P_DATA; skip
//! otherwise. Run with `--release`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use canto_tts_core::engine::*;
use canto_tts_core::generate::SampleMode;

fn engine() -> Option<&'static CantoTts> {
    static E: OnceLock<Option<CantoTts>> = OnceLock::new();
    E.get_or_init(|| {
        let (Ok(m), Ok(g)) = (
            std::env::var("CANTO_MODEL_DIR"),
            std::env::var("CANTO_G2P_DATA"),
        ) else {
            eprintln!("SKIP engine_integration: CANTO_MODEL_DIR / CANTO_G2P_DATA not set");
            return None;
        };
        Some(CantoTts::load(&EngineConfig::new(m, g)).expect("load engine"))
    })
    .as_ref()
}

/// ONNX Runtime allows one environment per process: reloading must reuse it, with either
/// pool mode.
#[test]
fn engine_can_be_loaded_again() {
    let Some(tts) = engine() else { return };
    let mut cfg = EngineConfig::new(
        std::env::var("CANTO_MODEL_DIR").unwrap(),
        std::env::var("CANTO_G2P_DATA").unwrap(),
    );
    cfg.shared_thread_pool = false;
    cfg.threads = 2;
    let second = CantoTts::load(&cfg).expect("second load");
    let mut req = SynthRequest::new("你好嗎");
    req.seed = Some(9);
    let a = second.synthesize(&req, &SynthControl::default()).unwrap();
    let b = tts.synthesize(&req, &SynthControl::default()).unwrap();
    assert!(a.audio.duration_seconds() > 0.2 && b.audio.duration_seconds() > 0.2);
}

#[test]
fn errors_are_typed() {
    let Some(tts) = engine() else { return };
    let ctl = SynthControl::default();
    assert!(matches!(
        tts.synthesize(&SynthRequest::new("  。！ "), &ctl),
        Err(EngineError::EmptyText)
    ));
    let mut req = SynthRequest::new("你好");
    req.params.sample_mode = SampleMode::Greedy;
    req.quality = Quality::duration_filter();
    assert!(matches!(
        tts.synthesize(&req, &ctl),
        Err(EngineError::InvalidOptions(_))
    ));
    let bad = std::env::temp_dir().join("canto_not_audio.bin");
    std::fs::write(&bad, vec![7u8; 4096]).unwrap();
    assert!(matches!(
        tts.encode_reference(&bad),
        Err(EngineError::UnsupportedAudio(_))
    ));
    assert!(matches!(
        tts.encode_reference(std::path::Path::new("/nonexistent/x.wav")),
        Err(EngineError::Io(_))
    ));
}

/// A single sentence must take exactly the pre-chunking path: the text is passed through
/// unchanged, so chunking on/off gives identical audio for the same seed. (The generation
/// loop itself is pinned to Python by tests/generate_parity.rs.)
#[test]
fn single_sentence_is_untouched_by_chunking() {
    let Some(tts) = engine() else { return };
    let text = "今日天氣好好，我哋去公園行下。";
    let mut req = SynthRequest::new(text);
    req.seed = Some(7);
    let on = tts.synthesize(&req, &SynthControl::default()).unwrap();
    req.chunking.enabled = false;
    let off = tts.synthesize(&req, &SynthControl::default()).unwrap();
    assert_eq!(on.chunks.len(), 1);
    assert_eq!(on.chunks[0].text, text);
    assert_eq!(on.seed, 7);
    assert_eq!(on.audio.interleaved, off.audio.interleaved);
    let ids = tts.frontend().encode(&on.chunks[0].phoneme).unwrap();
    assert!(!ids.is_empty());
}

#[test]
fn progress_is_monotonic_and_chunked() {
    let Some(tts) = engine() else { return };
    let log: Arc<Mutex<Vec<Progress>>> = Arc::default();
    let l2 = log.clone();
    let ctl = SynthControl {
        cancel: CancelToken::new(),
        progress: Some(Arc::new(move |p| l2.lock().unwrap().push(*p))),
    };
    let mut req = SynthRequest::new("今日天氣好好。我哋去公園行下。你覺得點樣呀？");
    req.seed = Some(1);
    req.quality = Quality::duration_filter();
    let out = tts.synthesize(&req, &ctl).unwrap();
    assert!(out.chunks.len() >= 2);
    let log = log.lock().unwrap();
    assert_eq!(log.last().unwrap().phase, Phase::Done);
    let mut prev: Option<Progress> = None;
    for p in log.iter() {
        assert!(p.chunk < p.n_chunks && p.draw < p.max_draws);
        if let Some(q) = prev {
            assert!((p.chunk, p.draw) >= (q.chunk, q.draw), "{q:?} -> {p:?}");
            if (p.chunk, p.draw) == (q.chunk, q.draw) {
                assert!(p.frame >= q.frame, "{q:?} -> {p:?}");
            }
        }
        prev = Some(*p);
    }
    assert!(log
        .iter()
        .any(|p| p.phase == Phase::Generating && p.frame > 1));
    assert!(log.iter().any(|p| p.phase == Phase::Decoding));
}

#[test]
fn cancel_is_prompt_and_engine_recovers_after_callback_panic() {
    let Some(tts) = engine() else { return };
    // cancel after 5 frames
    let cancel = CancelToken::new();
    let c2 = cancel.clone();
    let frames = Arc::new(AtomicUsize::new(0));
    let f2 = frames.clone();
    let ctl = SynthControl {
        cancel: cancel.clone(),
        progress: Some(Arc::new(move |p| {
            if p.phase == Phase::Generating && p.frame >= 5 {
                f2.store(p.frame, Ordering::SeqCst);
                c2.cancel();
            }
        })),
    };
    let mut req = SynthRequest::new(
        "今日天氣好好。我哋去公園行下。你覺得點樣呀？今日天氣好好。我哋去公園行下。",
    );
    req.seed = Some(3);
    let t = Instant::now();
    let r = tts.synthesize(&req, &ctl);
    let dt = t.elapsed().as_secs_f64();
    eprintln!(
        "cancel after frame {} returned in {dt:.2}s",
        frames.load(Ordering::SeqCst)
    );
    assert!(matches!(r, Err(EngineError::Cancelled)));
    assert!(
        frames.load(Ordering::SeqCst) < 10,
        "generation continued after cancel"
    );
    assert!(dt < 5.0, "cancel took {dt}s");

    // pre-cancelled token
    let pre = SynthControl::with_cancel({
        let t = CancelToken::new();
        t.cancel();
        t
    });
    assert!(matches!(
        tts.synthesize(&SynthRequest::new("你好嗎"), &pre),
        Err(EngineError::Cancelled)
    ));

    // a panicking progress callback must not break this call or later ones
    let calls = Arc::new(AtomicUsize::new(0));
    let c3 = calls.clone();
    let ctl = SynthControl {
        cancel: CancelToken::new(),
        progress: Some(Arc::new(move |_| {
            c3.fetch_add(1, Ordering::SeqCst);
            panic!("boom");
        })),
    };
    let mut req = SynthRequest::new("你好嗎");
    req.seed = Some(5);
    let out = tts
        .synthesize(&req, &ctl)
        .expect("panic in callback is contained");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "callback silenced after first panic"
    );
    assert!(out.audio.duration_seconds() > 0.2);

    // the engine still works, and the same seed reproduces the same audio
    let again = tts.synthesize(&req, &SynthControl::default()).unwrap();
    assert_eq!(again.audio.interleaved, out.audio.interleaved);
}

/// Calling `synthesize` / `encode_reference` from the progress callback must fail fast with
/// `InvalidOptions` instead of deadlocking on the sessions lock; `phonemize` stays allowed.
#[test]
fn reentrant_calls_from_progress_callback_are_rejected() {
    let Some(tts) = engine() else { return };
    let results: Arc<Mutex<Vec<(bool, bool, bool)>>> = Arc::default();
    let r2 = results.clone();
    let ctl = SynthControl {
        cancel: CancelToken::new(),
        progress: Some(Arc::new(move |_| {
            let synth = matches!(
                tts.synthesize(&SynthRequest::new("你好"), &SynthControl::default()),
                Err(EngineError::InvalidOptions(_))
            );
            let enc = matches!(
                tts.encode_reference(std::path::Path::new("/nonexistent.wav")),
                Err(EngineError::InvalidOptions(_))
            );
            let ph = tts.phonemize("你好").is_ok();
            r2.lock().unwrap().push((synth, enc, ph));
        })),
    };
    let mut req = SynthRequest::new("你好嗎");
    req.seed = Some(3);
    tts.synthesize(&req, &ctl).expect("outer call completes");
    let r = results.lock().unwrap();
    assert!(!r.is_empty());
    assert!(r.iter().all(|&(a, b, c)| a && b && c), "{r:?}");
    // flag is cleared afterwards
    assert!(tts.synthesize(&req, &SynthControl::default()).is_ok());
}
