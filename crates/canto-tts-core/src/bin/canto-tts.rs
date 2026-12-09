//! `canto-tts` command line: Cantonese text -> WAV, native Rust ONNX engine.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{anyhow, Result};
use clap::{Parser, ValueEnum};

use canto_tts_core::engine::{CantoTts, Quality, SynthOptions};
use canto_tts_core::frontend::Frontend;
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
    /// Reference clip for voice cloning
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
    /// Draw budget for --quality duration-filter
    #[arg(long, default_value_t = 3)]
    attempts: usize,
    /// ONNX Runtime intra-op threads
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Print the phoneme string and exit
    #[arg(long)]
    phonemize: bool,
    /// Text to synthesize
    text: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.phonemize {
        let fe = Frontend::load(&cli.model_dir, &cli.g2p_data)?;
        println!("{}", fe.phonemize(&cli.text));
        return Ok(());
    }
    let t_load = Instant::now();
    let tts = CantoTts::load(&cli.model_dir, &cli.g2p_data, cli.threads)?;
    eprintln!("loaded in {:.2}s", t_load.elapsed().as_secs_f64());

    let opts = SynthOptions {
        ref_audio: cli.ref_audio.clone(),
        params: GenerationParams {
            sample_mode: match cli.mode {
                Mode::Fixed => SampleMode::Fixed,
                Mode::Full => SampleMode::Full,
                Mode::Greedy => SampleMode::Greedy,
            },
            ..GenerationParams::default()
        },
        seed: cli.seed,
        quality: match cli.quality {
            QualityArg::None => Quality::None,
            QualityArg::DurationFilter => Quality::DurationFilter {
                max_attempts: cli.attempts,
            },
        },
        on_frame: None,
    };

    let t = Instant::now();
    let report = tts
        .synthesize_report(&cli.text, &opts)
        .map_err(|e| anyhow!("synthesis failed: {e:#}"))?;
    let wall = t.elapsed().as_secs_f64();
    report.audio.write_wav(&cli.output)?;

    let dur = report.audio.duration_seconds();
    eprintln!(
        "wrote {} | duration {dur:.2}s (expected {:.2}s) | wall {wall:.2}s | RTF {:.2} | draws {} (kept #{})",
        cli.output.display(),
        report.expected_duration,
        wall / dur,
        report.draws.len(),
        report.kept + 1
    );
    if report.draws.len() > 1 {
        for (i, d) in report.draws.iter().enumerate() {
            eprintln!("  draw {}: {} frames, {:.2}s", i + 1, d.frames, d.duration);
        }
    }
    Ok(())
}
