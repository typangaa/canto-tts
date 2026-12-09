//! ONNX session management for canto-tts.

use std::path::Path;

use anyhow::Context;
use ort::session::{builder::GraphOptimizationLevel, Session};

use crate::manifest::ModelBundle;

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
        let env = ort::init().build()?;
        let tts_dir = bundle.tts_dir();
        let codec_dir = bundle.codec_dir();
        let intra = intra_threads.max(1);

        let prefill = make_session(&env, &tts_dir.join(&bundle.tts_meta.files.prefill), intra)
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
        )
        .with_context(|| {
            format!(
                "loading local_decoder session from {}",
                bundle.tts_meta.files.local_decoder
            )
        })?;

        let local_greedy_frame = match &bundle.tts_meta.files.local_greedy_frame {
            Some(name) if !name.is_empty() => Some(
                make_session(&env, &tts_dir.join(name), intra)
                    .with_context(|| format!("loading local_greedy_frame session from {}", name))?,
            ),
            _ => None,
        };

        let local_fixed_sampled_frame = match &bundle.tts_meta.files.local_fixed_sampled_frame {
            Some(name) if !name.is_empty() => Some(
                make_session(&env, &tts_dir.join(name), intra).with_context(|| {
                    format!("loading local_fixed_sampled_frame session from {}", name)
                })?,
            ),
            _ => None,
        };

        let local_cached_step = match &bundle.tts_meta.files.local_cached_step {
            Some(name) if !name.is_empty() => Some(
                make_session(&env, &tts_dir.join(name), intra)
                    .with_context(|| format!("loading local_cached_step session from {}", name))?,
            ),
            _ => None,
        };

        let codec_encode = make_session(
            &env,
            &codec_dir.join(&bundle.codec_meta.files.encode),
            intra,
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

fn make_session(
    env: &ort::environment::Environment,
    path: &Path,
    intra_threads: usize,
) -> anyhow::Result<Session> {
    Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(intra_threads.max(1))
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!(e.to_string()))
}
