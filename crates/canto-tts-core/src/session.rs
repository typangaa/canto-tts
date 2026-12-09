//! ONNX session management for canto-tts.

use std::path::Path;
use std::sync::Mutex;

use anyhow::Context;
use ort::session::{builder::GraphOptimizationLevel, Session};

use crate::manifest::ModelBundle;

/// Threading behaviour of the ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionOptions {
    /// Intra-op threads (per session, or the size of the shared pool).
    pub intra_threads: usize,
    /// Let intra-op worker threads busy-wait between ops. Faster for back-to-back inference
    /// but burns CPU while the engine is idle.
    pub spinning: bool,
    /// One environment-wide thread pool shared by all sessions instead of one pool per session.
    pub shared_pool: bool,
}

impl SessionOptions {
    /// Legacy behaviour (per-session pools, ORT default spinning); used by the parity tests.
    pub fn legacy(intra_threads: usize) -> Self {
        Self {
            intra_threads,
            spinning: true,
            shared_pool: false,
        }
    }
}

pub struct Sessions {
    pub prefill: Session,
    pub decode: Session,
    pub local_decoder: Session,
    pub local_greedy_frame: Option<Session>,
    pub local_fixed_sampled_frame: Option<Session>,
    pub local_cached_step: Option<Session>,
    pub codec_encode: Session,
    pub codec_decode: Session,
    pub codec_decode_step: Session,
}

impl Sessions {
    pub fn load(bundle: &ModelBundle, intra_threads: usize) -> anyhow::Result<Self> {
        Self::load_with(bundle, &SessionOptions::legacy(intra_threads))
    }

    pub fn load_with(bundle: &ModelBundle, opts: &SessionOptions) -> anyhow::Result<Self> {
        let intra = opts.intra_threads.max(1);
        let env = process_environment(opts)?;
        let tts_dir = bundle.tts_dir();
        let codec_dir = bundle.codec_dir();
        let intra = if opts.shared_pool { 0 } else { intra };
        let spin = opts.spinning;

        let prefill = make_session(
            &env,
            &tts_dir.join(&bundle.tts_meta.files.prefill),
            intra,
            spin,
        )
        .with_context(|| {
            format!(
                "loading prefill session from {}",
                bundle.tts_meta.files.prefill
            )
        })?;

        let decode = make_session(
            &env,
            &tts_dir.join(&bundle.tts_meta.files.decode_step),
            intra,
            spin,
        )
        .with_context(|| {
            format!(
                "loading decode session from {}",
                bundle.tts_meta.files.decode_step
            )
        })?;

        let local_decoder = make_session(
            &env,
            &tts_dir.join(&bundle.tts_meta.files.local_decoder),
            intra,
            spin,
        )
        .with_context(|| {
            format!(
                "loading local_decoder session from {}",
                bundle.tts_meta.files.local_decoder
            )
        })?;

        let local_greedy_frame = match &bundle.tts_meta.files.local_greedy_frame {
            Some(name) if !name.is_empty() => Some(
                make_session(&env, &tts_dir.join(name), intra, spin)
                    .with_context(|| format!("loading local_greedy_frame session from {}", name))?,
            ),
            _ => None,
        };

        let local_fixed_sampled_frame = match &bundle.tts_meta.files.local_fixed_sampled_frame {
            Some(name) if !name.is_empty() => Some(
                make_session(&env, &tts_dir.join(name), intra, spin).with_context(|| {
                    format!("loading local_fixed_sampled_frame session from {}", name)
                })?,
            ),
            _ => None,
        };

        let local_cached_step = match &bundle.tts_meta.files.local_cached_step {
            Some(name) if !name.is_empty() => Some(
                make_session(&env, &tts_dir.join(name), intra, spin)
                    .with_context(|| format!("loading local_cached_step session from {}", name))?,
            ),
            _ => None,
        };

        let codec_encode = make_session(
            &env,
            &codec_dir.join(&bundle.codec_meta.files.encode),
            intra,
            spin,
        )
        .with_context(|| {
            format!(
                "loading codec_encode session from {}",
                bundle.codec_meta.files.encode
            )
        })?;

        let codec_decode = make_session(
            &env,
            &codec_dir.join(&bundle.codec_meta.files.decode_full),
            intra,
            spin,
        )
        .with_context(|| {
            format!(
                "loading codec_decode session from {}",
                bundle.codec_meta.files.decode_full
            )
        })?;

        let codec_decode_step = make_session(
            &env,
            &codec_dir.join(&bundle.codec_meta.files.decode_step),
            intra,
            spin,
        )
        .with_context(|| {
            format!(
                "loading codec_decode_step session from {}",
                bundle.codec_meta.files.decode_step
            )
        })?;

        Ok(Self {
            prefill,
            decode,
            local_decoder,
            local_greedy_frame,
            local_fixed_sampled_frame,
            local_cached_step,
            codec_encode,
            codec_decode,
            codec_decode_step,
        })
    }

    pub fn names(&self) -> Vec<&'static str> {
        let mut names = vec![
            "prefill",
            "decode",
            "local_decoder",
            "codec_encode",
            "codec_decode",
            "codec_decode_step",
        ];

        if self.local_greedy_frame.is_some() {
            names.push("local_greedy_frame");
        }
        if self.local_fixed_sampled_frame.is_some() {
            names.push("local_fixed_sampled_frame");
        }
        if self.local_cached_step.is_some() {
            names.push("local_cached_step");
        }

        names
    }
}

/// ONNX Runtime allows exactly one environment per process, for the whole process lifetime
/// (even after every session is dropped), so it is created once and shared by every load.
/// It is always built with a global thread pool configured from the *first* load's
/// `intra_threads` / `spinning`; a later load with `shared_pool` uses that pool as is, while
/// `shared_pool: false` loads give each session its own independent pool.
fn process_environment(opts: &SessionOptions) -> anyhow::Result<ort::environment::Environment> {
    static ENV: Mutex<Option<ort::environment::Environment>> = Mutex::new(None);
    let mut guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let pool = ort::environment::GlobalThreadPoolOptions::default()
        .with_intra_threads(opts.intra_threads.max(1))
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_spin_control(opts.spinning)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let env = ort::init().with_global_thread_pool(pool).build()?;
    *guard = Some(env.clone());
    Ok(env)
}

/// `intra_threads == 0` means "use the environment's shared pool" (no per-session threads set).
fn make_session(
    env: &ort::environment::Environment,
    path: &Path,
    intra_threads: usize,
    spinning: bool,
) -> anyhow::Result<Session> {
    let mut b = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if intra_threads > 0 {
        b = b
            .with_independent_thread_pool()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(intra_threads)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if !spinning {
            b = b
                .with_intra_op_spinning(false)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .with_inter_op_spinning(false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        }
    }
    b.commit_from_file(path)
        .map_err(|e| anyhow::anyhow!(e.to_string()))
}
