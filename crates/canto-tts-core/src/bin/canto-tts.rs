//! `canto-tts` command line: Cantonese text -> WAV, native Rust ONNX engine.

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};

use canto_tts_core::engine::{
    CancelToken, CantoTts, Chunking, EngineConfig, EngineError, Phase, Quality, SynthControl,
    SynthRequest, Voice,
};
use canto_tts_core::generate::{GenerationParams, SampleMode};

#[derive(Copy, Clone, ValueEnum)]
enum Mode {
    Fixed,
    Full,
    Greedy,
}

#[derive(Copy, Clone, ValueEnum)]
enum QualityArg {
    None,
    DurationFilter,
}

#[derive(Parser)]
#[command(name = "canto-tts", version, about = "Cantonese (HK) text-to-speech")]
struct Cli {
    /// Directory with the ONNX bundle (browser_poc_manifest.json, tokenizer.model, ...)
    #[arg(long, env = "CANTO_MODEL_DIR")]
    model_dir: PathBuf,
    /// canto-hk-g2p data directory
    #[arg(long, env = "CANTO_G2P_DATA")]
    g2p_data: PathBuf,
    /// Output WAV path
    #[arg(short, long, default_value = "out.wav")]
    output: PathBuf,
    /// Reference clip for voice cloning (wav, mp3, flac, ogg, aac, m4a)
    #[arg(long = "ref")]
    ref_audio: Option<PathBuf>,
    /// Decoding mode
    #[arg(long, value_enum, default_value = "fixed")]
    mode: Mode,
    /// RNG seed (random when omitted)
    #[arg(long)]
    seed: Option<u64>,
    /// Quality mode
    #[arg(long, value_enum, default_value = "none")]
    quality: QualityArg,
    /// Draw budget per chunk for --quality duration-filter
    #[arg(long, default_value_t = 3)]
    attempts: usize,
    /// ONNX Runtime intra-op threads
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Let ONNX Runtime threads busy-wait between ops (faster, burns idle CPU)
    #[arg(long)]
    spin: bool,
    /// One ONNX thread pool per session instead of a shared pool
    #[arg(long)]
    per_session_pools: bool,
    /// Synthesize the text as one piece instead of sentence chunks
    #[arg(long)]
    no_chunk: bool,
    /// Silence between chunks, milliseconds
    #[arg(long, default_value_t = 150)]
    silence_ms: u32,
    /// Print the phoneme string and exit
    #[arg(long)]
    phonemize: bool,
    /// Write a JSON report (seed, per-chunk durations, draws, truncation) to this path
    #[arg(long)]
    report_json: Option<PathBuf>,
    /// Text to synthesize
    text: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut cfg = EngineConfig::new(&cli.model_dir, &cli.g2p_data);
    cfg.threads = cli.threads;
    cfg.spinning = cli.spin;
    cfg.shared_thread_pool = !cli.per_session_pools;

    let t_load = Instant::now();
    let tts = CantoTts::load(&cfg).context("loading engine")?;
    eprintln!("loaded in {:.2}s", t_load.elapsed().as_secs_f64());
    if cli.phonemize {
        println!("{}", tts.phonemize(&cli.text)?);
        return Ok(());
    }

    let cancel = CancelToken::new();
    {
        let cancel = cancel.clone();
        ctrlc::set_handler(move || {
            if cancel.is_cancelled() {
                std::process::exit(130); // second Ctrl-C: hard exit
            }
            eprintln!("\ninterrupt: cancelling (Ctrl-C again to force quit)");
            cancel.cancel();
        })
        .context("installing Ctrl-C handler")?;
    }

    let voice = match &cli.ref_audio {
        Some(p) => {
            let t = Instant::now();
            let v = tts
                .encode_reference(p)
                .with_context(|| format!("reference {}", p.display()))?;
            eprintln!(
                "reference encoded: {} frames in {:.2}s",
                v.n_frames(),
                t.elapsed().as_secs_f64()
            );
            Voice::Reference(v)
        }
        None => Voice::Default,
    };

    let mut req = SynthRequest::new(cli.text.clone());
    req.voice = voice;
    req.params = GenerationParams {
        sample_mode: match cli.mode {
            Mode::Fixed => SampleMode::Fixed,
            Mode::Full => SampleMode::Full,
            Mode::Greedy => SampleMode::Greedy,
        },
        ..GenerationParams::default()
    };
    req.seed = cli.seed;
    req.quality = match cli.quality {
        QualityArg::None => Quality::None,
        QualityArg::DurationFilter => Quality::DurationFilter {
            max_attempts: cli.attempts,
        },
    };
    req.chunking = Chunking {
        enabled: !cli.no_chunk,
        silence_ms: cli.silence_ms,
        ..Chunking::default()
    };

    // progress line on stderr, throttled to phase changes and every 10th frame
    let last = Arc::new(Mutex::new((usize::MAX, usize::MAX, 0usize)));
    let ctl = SynthControl {
        cancel: cancel.clone(),
        progress: Some(Arc::new(move |p| {
            let mut l = last.lock().unwrap_or_else(|e| e.into_inner());
            let show = p.phase != Phase::Generating
                || p.frame % 10 == 0
                || (l.0, l.1) != (p.chunk, p.draw);
            if show {
                *l = (p.chunk, p.draw, p.frame);
                eprint!(
                    "\r[chunk {}/{} draw {}/{} frame {}/{} {:?}]   ",
                    p.chunk + 1,
                    p.n_chunks,
                    p.draw + 1,
                    p.max_draws,
                    p.frame,
                    p.max_frames,
                    p.phase
                );
                let _ = std::io::stderr().flush();
            }
        })),
    };

    let res = tts.synthesize(&req, &ctl);
    eprintln!();
    let out = match res {
        Ok(o) => o,
        Err(EngineError::Cancelled) => {
            eprintln!("cancelled");
            std::process::exit(130);
        }
        Err(e) => return Err(e).context("synthesis failed"),
    };
    out.audio.write_wav(&cli.output)?;

    let dur = out.audio.duration_seconds();
    eprintln!(
        "wrote {} | seed {} | duration {dur:.2}s | wall {:.2}s | RTF {:.2} | {} chunk(s)",
        cli.output.display(),
        out.seed,
        out.wall_s,
        out.wall_s / dur,
        out.chunks.len()
    );
    for (i, c) in out.chunks.iter().enumerate() {
        eprintln!(
            "  chunk {}: {:.2}s (expected {:.2}s), {} draw(s){} | {}",
            i + 1,
            c.duration_s,
            c.expected_s,
            c.draws,
            if c.truncated { ", TRUNCATED" } else { "" },
            c.text.chars().take(30).collect::<String>()
        );
    }
    if out.truncated {
        let n = out.chunks.iter().filter(|c| c.truncated).count();
        eprintln!("warning: {n} chunk(s) hit max_new_frames and are probably cut off");
    }
    if let Some(p) = &cli.report_json {
        let chunks: Vec<_> = out
            .chunks
            .iter()
            .map(|c| {
                serde_json::json!({
                    "text": c.text, "phoneme": c.phoneme, "duration_s": c.duration_s,
                    "expected_s": c.expected_s, "draws": c.draws, "truncated": c.truncated,
                })
            })
            .collect();
        let report = serde_json::json!({
            "seed": out.seed, "duration_s": dur, "wall_s": out.wall_s,
            "rtf": out.wall_s / dur, "truncated": out.truncated, "chunks": chunks,
        });
        std::fs::write(p, serde_json::to_string_pretty(&report)?)?;
    }
    Ok(())
}
