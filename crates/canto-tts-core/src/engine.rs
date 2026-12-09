//! High-level engine: text (+ optional reference voice) -> audio.
//! Mirrors `CantoTTS.synthesize` / `OnnxBackend.synthesize` / `quality.duration_filter_synthesize`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Result};

use crate::audio::Audio;
use crate::codec::{decode_to_audio, encode_reference_audio};
use crate::frontend::Frontend;
use crate::generate::{generate_frames, GenerationParams, SampleMode};
use crate::manifest::ModelBundle;
use crate::quality::{
    expected_duration_seconds, DurationSelector, DEFAULT_MAX_ATTEMPTS, DEFAULT_MAX_RATIO,
    DEFAULT_MIN_RATIO,
};
use crate::rng::{SeededRng, UniformSource};
use crate::session::Sessions;

/// Per-frame progress hook: `(frame_index, frame_tokens)`.
pub type FrameHook = Arc<dyn Fn(usize, &[i32]) + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quality {
    /// A single draw.
    #[default]
    None,
    /// Up to `max_attempts` draws, keep the one closest to the phoneme-length expectation.
    DurationFilter { max_attempts: usize },
}

impl Quality {
    pub fn duration_filter() -> Self {
        Quality::DurationFilter {
            max_attempts: DEFAULT_MAX_ATTEMPTS,
        }
    }
}

#[derive(Clone)]
pub struct SynthOptions {
    /// Reference clip for voice cloning (baked default voice when `None`).
    pub ref_audio: Option<PathBuf>,
    pub params: GenerationParams,
    /// RNG seed; a time-derived seed is used when `None`.
    pub seed: Option<u64>,
    pub quality: Quality,
    pub on_frame: Option<FrameHook>,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self {
            ref_audio: None,
            params: GenerationParams::default(),
            seed: None,
            quality: Quality::None,
            on_frame: None,
        }
    }
}

/// One generated draw (for reporting).
#[derive(Debug, Clone)]
pub struct DrawInfo {
    pub frames: usize,
    pub duration: f64,
}

/// Synthesis result with bookkeeping.
#[derive(Debug, Clone)]
pub struct SynthReport {
    pub audio: Audio,
    pub phoneme: String,
    pub expected_duration: f64,
    pub draws: Vec<DrawInfo>,
    /// Index into `draws` of the kept draw.
    pub kept: usize,
}

type RefKey = (PathBuf, u128, u64);

pub struct CantoTts {
    frontend: Frontend,
    bundle: ModelBundle,
    sessions: Mutex<Sessions>,
    ref_cache: Mutex<Option<(RefKey, Vec<Vec<i32>>)>>,
}

impl CantoTts {
    pub fn load(model_dir: &Path, g2p_data_dir: &Path, threads: usize) -> Result<Self> {
        let bundle = ModelBundle::load(model_dir)?;
        let frontend = Frontend::load(model_dir, g2p_data_dir)?;
        let sessions = Sessions::load(&bundle, threads)?;
        Ok(Self {
            frontend,
            bundle,
            sessions: Mutex::new(sessions),
            ref_cache: Mutex::new(None),
        })
    }

    pub fn bundle(&self) -> &ModelBundle {
        &self.bundle
    }

    pub fn frontend(&self) -> &Frontend {
        &self.frontend
    }

    /// Text -> space-joined phoneme tokens (the string used for duration expectations).
    pub fn to_phoneme(&self, text: &str) -> String {
        self.frontend.phonemize(text)
    }

    /// Synthesize `text` to audio at the codec sample rate.
    pub fn synthesize(&self, text: &str, opts: &SynthOptions) -> Result<Audio> {
        Ok(self.synthesize_report(text, opts)?.audio)
    }

    pub fn synthesize_report(&self, text: &str, opts: &SynthOptions) -> Result<SynthReport> {
        if opts.quality != Quality::None && opts.params.sample_mode == SampleMode::Greedy {
            bail!(
                "quality modes redraw and keep the best candidate, which cannot help with sample_mode='greedy' \
                 (deterministic, every redraw is identical). Use quality none with greedy, or pick another mode."
            );
        }
        let phoneme = self.frontend.phonemize(text);
        let expected = expected_duration_seconds(&phoneme);
        let token_ids = self
            .frontend
            .encoder()
            .encode(&crate::frontend::safe_prepare_text(&phoneme)?)?;

        let prompt_codes = match &opts.ref_audio {
            Some(p) => self.reference_codes(p)?,
            None => self
                .bundle
                .manifest
                .default_voice
                .prompt_audio_codes
                .clone(),
        };
        let rows = self
            .bundle
            .build_voice_clone_request_rows(&prompt_codes, &token_ids)?;

        let seed = opts.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x5eed)
        });
        let mut rng = SeededRng::new(seed);
        let attempts = match opts.quality {
            Quality::None => 1,
            Quality::DurationFilter { max_attempts } => max_attempts.max(1),
        };

        let mut selector = DurationSelector::new(expected, DEFAULT_MIN_RATIO, DEFAULT_MAX_RATIO);
        let mut draws: Vec<DrawInfo> = Vec::new();
        let mut best: Option<Audio> = None;
        for _ in 0..attempts {
            let (audio, frames) =
                self.draw(&rows, &opts.params, &mut rng, opts.on_frame.as_ref())?;
            let duration = audio.duration_seconds();
            draws.push(DrawInfo { frames, duration });
            let in_window = selector.push(duration);
            if selector.best_index() == Some(draws.len() - 1) {
                best = Some(audio);
            }
            if opts.quality != Quality::None && in_window {
                break;
            }
        }
        let kept = selector
            .best_index()
            .ok_or_else(|| anyhow!("no draw produced"))?;
        Ok(SynthReport {
            audio: best.expect("best draw kept"),
            phoneme,
            expected_duration: expected,
            draws,
            kept,
        })
    }

    fn draw(
        &self,
        rows: &crate::manifest::RequestRows,
        params: &GenerationParams,
        rng: &mut dyn UniformSource,
        hook: Option<&FrameHook>,
    ) -> Result<(Audio, usize)> {
        let mut sessions = self
            .sessions
            .lock()
            .map_err(|_| anyhow!("session lock poisoned"))?;
        let mut cb = |i: usize, f: &[i32]| {
            if let Some(h) = hook {
                h(i, f);
            }
        };
        let frames = generate_frames(
            &mut sessions,
            &self.bundle,
            rows,
            params,
            rng,
            Some(&mut cb),
        )?;
        if frames.is_empty() {
            bail!("generation produced no audio frames");
        }
        let audio = decode_to_audio(&mut sessions, &self.bundle, &frames)?;
        Ok((audio, frames.len()))
    }

    /// Encode a reference clip, with a one-entry cache keyed by (path, mtime, size).
    fn reference_codes(&self, path: &Path) -> Result<Vec<Vec<i32>>> {
        let key: Option<RefKey> = std::fs::metadata(path).ok().map(|m| {
            let mtime = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (path.to_path_buf(), mtime, m.len())
        });
        if let Some(k) = &key {
            if let Some((ck, codes)) = self
                .ref_cache
                .lock()
                .map_err(|_| anyhow!("cache lock poisoned"))?
                .as_ref()
            {
                if ck == k {
                    return Ok(codes.clone());
                }
            }
        }
        let codes = {
            let mut sessions = self
                .sessions
                .lock()
                .map_err(|_| anyhow!("session lock poisoned"))?;
            encode_reference_audio(&mut sessions, &self.bundle, path)?
        };
        if let Some(k) = key {
            *self
                .ref_cache
                .lock()
                .map_err(|_| anyhow!("cache lock poisoned"))? = Some((k, codes.clone()));
        }
        Ok(codes)
    }
}
