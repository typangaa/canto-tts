//! Audio codec wrappers: frame decoding (`decode_full_audio`) and reference-voice
//! encoding (`encode_reference_audio`), ported from the Python ONNX backend.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{anyhow, bail, Result};
use ndarray::{Array1, Array3, ArrayD};
use ort::session::SessionInputValue;
use ort::value::Tensor;

use crate::audio::{fold_channels, read_wav, resample_channels, Audio};
use crate::manifest::ModelBundle;
use crate::session::Sessions;

/// Decode generated frames (`[frames][n_vq]`) to channel-major float32 audio.
/// Returns an empty vector when there are no frames (like Python).
pub fn decode_full_audio(sessions: &mut Sessions, frames: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
    if frames.is_empty() {
        return Ok(Vec::new());
    }
    let n_vq = frames[0].len();
    let flat: Vec<i32> = frames.iter().flatten().copied().collect();
    let codes = Array3::from_shape_vec((1, frames.len(), n_vq), flat)?;
    let lengths = Array1::from_vec(vec![frames.len() as i32]);
    let feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
        (
            Cow::Borrowed("audio_codes"),
            Tensor::from_array(codes)?.into(),
        ),
        (
            Cow::Borrowed("audio_code_lengths"),
            Tensor::from_array(lengths)?.into(),
        ),
    ];
    let outs = sessions.codec_decode.run(feeds)?;
    let audio_len = outs["audio_lengths"]
        .try_extract_array::<i32>()?
        .iter()
        .next()
        .copied()
        .ok_or_else(|| anyhow!("codec_decode returned no audio_lengths"))?
        .max(0) as usize;
    let audio = outs["audio"].try_extract_array::<f32>()?;
    let shape = audio.shape();
    if shape.len() != 3 || shape[0] != 1 {
        bail!("unexpected audio tensor shape: {shape:?}");
    }
    let end = audio_len.min(shape[2]);
    Ok((0..shape[1])
        .map(|c| (0..end).map(|i| audio[[0, c, i]]).collect())
        .collect())
}

/// Decode frames into an [`Audio`] at the codec sample rate.
pub fn decode_to_audio(
    sessions: &mut Sessions,
    bundle: &ModelBundle,
    frames: &[Vec<i32>],
) -> Result<Audio> {
    let chans = decode_full_audio(sessions, frames)?;
    Ok(Audio::from_channels(
        bundle.codec_meta.codec_config.sample_rate,
        &chans,
    ))
}

/// Encode a reference clip to prompt audio codes (`[frames][num_quantizers]`).
pub fn encode_reference_audio(
    sessions: &mut Sessions,
    bundle: &ModelBundle,
    path: &Path,
) -> Result<Vec<Vec<i32>>> {
    let (chans, sr) = read_wav(path)?;
    encode_reference_samples(sessions, bundle, chans, sr)
}

/// Encode already-decoded reference audio (channel-major f32 at `sr` Hz) to prompt codes.
/// Same pipeline as [`encode_reference_audio`] after the WAV read: 30 s cap, resample, fold.
pub fn encode_reference_samples(
    sessions: &mut Sessions,
    bundle: &ModelBundle,
    mut chans: Vec<Vec<f32>>,
    sr: u32,
) -> Result<Vec<Vec<i32>>> {
    let cfg = &bundle.codec_meta.codec_config;
    let (target_sr, target_ch, num_q) = (
        cfg.sample_rate,
        cfg.channels as usize,
        cfg.num_quantizers as usize,
    );
    if sr == 0 {
        bail!("Invalid reference audio sample rate: {sr}");
    }
    if chans[0].is_empty() {
        bail!("Reference audio file contains no sample frames.");
    }
    let max_samples = sr as usize * 30;
    if chans[0].len() > max_samples {
        for c in &mut chans {
            c.truncate(max_samples);
        }
    }
    if sr != target_sr {
        chans = resample_channels(&chans, sr, target_sr);
    }
    let chans = fold_channels(chans, target_ch)?;
    let n = chans[0].len();
    let flat: Vec<f32> = chans.iter().flatten().copied().collect();
    let wav = ArrayD::from_shape_vec(vec![1, target_ch, n], flat)?;
    let lens = Array1::from_vec(vec![n as i32]);
    let feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
        (Cow::Borrowed("waveform"), Tensor::from_array(wav)?.into()),
        (
            Cow::Borrowed("input_lengths"),
            Tensor::from_array(lens)?.into(),
        ),
    ];
    let outs = sessions.codec_encode.run(feeds)?;
    let code_len = outs["audio_code_lengths"]
        .try_extract_array::<i32>()?
        .iter()
        .next()
        .copied()
        .ok_or_else(|| anyhow!("codec_encode returned no audio_code_lengths"))?;
    if code_len <= 0 {
        let min_seconds = cfg.downsample_rate as f64 / target_sr as f64;
        return Err(crate::error::ReferenceTooShort {
            secs: n as f64 / target_sr as f64,
            min_secs: min_seconds,
        }
        .into());
    }
    let codes = outs["audio_codes"].try_extract_array::<i32>()?;
    Ok((0..code_len as usize)
        .map(|f| (0..num_q).map(|q| codes[[0, f, q]]).collect())
        .collect())
}
