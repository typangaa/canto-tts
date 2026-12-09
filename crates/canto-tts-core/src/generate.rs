//! Autoregressive frame generation, ported from `OrtCpuRuntime.generate_audio_frames`.
//!
//! Branch order mirrors Python exactly (first match wins):
//! 1. `local_greedy_frame` graph exists and `do_sample == false`
//! 2. `local_fixed_sampled_frame` graph exists and mode == fixed
//! 3. `local_cached_step` graph exists (host-side sampling; greedy or full)
//! 4. `local_decoder` fallback (host-side sampling)

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::ops::ControlFlow;

use anyhow::{anyhow, bail, Context, Result};
use ndarray::{arr1, Array2, Array3, ArrayD, IxDyn};
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor};

use crate::manifest::{ModelBundle, RequestRows};
use crate::rng::UniformSource;
use crate::sampling;
use crate::session::Sessions;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleMode {
    /// Host-side argmax (`do_sample = false`).
    Greedy,
    /// Fused `local_fixed_sampled_frame` graph with host-provided uniforms (baked hyperparameters).
    Fixed,
    /// Host-side sampling honouring every parameter.
    Full,
}

impl SampleMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "greedy" => Ok(Self::Greedy),
            "fixed" => Ok(Self::Fixed),
            "full" => Ok(Self::Full),
            other => bail!("sample_mode must be one of 'fixed', 'full', 'greedy' - got {other:?}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::Fixed => "fixed",
            Self::Full => "full",
        }
    }
}

/// Generation hyperparameters. Defaults match `OnnxBackend.synthesize`.
#[derive(Debug, Clone)]
pub struct GenerationParams {
    pub sample_mode: SampleMode,
    pub max_new_frames: usize,
    pub text_temperature: f64,
    pub text_top_p: f64,
    pub text_top_k: usize,
    pub audio_temperature: f64,
    pub audio_top_p: f64,
    pub audio_top_k: usize,
    pub audio_repetition_penalty: f64,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            sample_mode: SampleMode::Fixed,
            max_new_frames: 375,
            text_temperature: 0.3,
            text_top_p: 1.0,
            text_top_k: 50,
            audio_temperature: 0.9,
            audio_top_p: 0.9,
            audio_top_k: 25,
            audio_repetition_penalty: 1.0,
        }
    }
}

impl GenerationParams {
    fn do_sample(&self) -> bool {
        self.sample_mode != SampleMode::Greedy
    }
}

/// Per-frame progress callback: `(frame_index, frame_tokens)`.
/// Returning `ControlFlow::Break(())` stops generation; the frames produced so far are
/// returned and the caller decides what to do with them (the engine reports cancellation).
pub type FrameCallback<'a> = &'a mut dyn FnMut(usize, &[i32]) -> ControlFlow<()>;

/// Debug probe over the host-side scores: `(frame_index, channel, raw_scores)`.
/// `channel` is `None` for the assistant/end text decision, otherwise the audio channel.
pub type ScoreProbe<'a> = &'a mut dyn FnMut(usize, Option<usize>, &[f32]);

/// Generate audio code frames (each `n_vq` tokens) for one request.
pub fn generate_frames(
    sessions: &mut Sessions,
    bundle: &ModelBundle,
    rows: &RequestRows,
    params: &GenerationParams,
    rng: &mut dyn UniformSource,
    on_frame: Option<FrameCallback<'_>>,
) -> Result<Vec<Vec<i32>>> {
    generate_frames_probed(sessions, bundle, rows, params, rng, on_frame, None)
}

pub fn generate_frames_probed(
    sessions: &mut Sessions,
    bundle: &ModelBundle,
    rows: &RequestRows,
    params: &GenerationParams,
    rng: &mut dyn UniformSource,
    mut on_frame: Option<FrameCallback<'_>>,
    mut probe: Option<ScoreProbe<'_>>,
) -> Result<Vec<Vec<i32>>> {
    let cfg = &bundle.manifest.tts_config;
    let n_vq = cfg.n_vq;
    let row_width = n_vq + 1;
    let slot = cfg.audio_assistant_slot_token_id;
    let onnx = &bundle.tts_meta.onnx;
    let prefill_out_names = names(onnx, "prefill_output_names")?;
    let decode_in_names = names(onnx, "decode_input_names")?;
    let decode_out_names = names(onnx, "decode_output_names")?;
    let cached_in_names = names(onnx, "local_cached_input_names").unwrap_or_default();
    let cached_out_names = names(onnx, "local_cached_output_names").unwrap_or_default();
    let codebook = bundle
        .tts_meta
        .model_config
        .get("audio_codebook_sizes")
        .and_then(|v| v.get(0))
        .and_then(|v| v.as_u64())
        .ok_or_else(|| anyhow!("model_config.audio_codebook_sizes[0] missing"))?
        as usize;

    // ---- prefill ----
    let prefill_feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
        (
            Cow::Borrowed("input_ids"),
            Tensor::from_array(rows.input_ids.clone())?.into(),
        ),
        (
            Cow::Borrowed("attention_mask"),
            Tensor::from_array(rows.attention_mask.clone())?.into(),
        ),
    ];
    let mut outs = sessions.prefill.run(prefill_feeds)?;
    let mut global_hidden =
        extract_last_hidden(&outs["global_hidden"].try_extract_array::<f32>()?)?;
    let mut past_valid_length: i32 = rows.attention_mask.row(0).iter().sum();
    let mut past: HashMap<String, DynValue> = HashMap::new();
    for name in &prefill_out_names[1..] {
        let v = outs
            .remove(name)
            .with_context(|| format!("prefill output {name} missing"))?;
        past.insert(name.replace("present_", "past_"), v);
    }
    drop(outs);

    let mut frames: Vec<Vec<i32>> = Vec::new();
    let mut prev_sets: Vec<BTreeSet<i32>> = vec![BTreeSet::new(); n_vq];

    for step in 0..params.max_new_frames {
        let mut frame: Vec<i32> = Vec::with_capacity(n_vq);
        let use_greedy_graph = sessions.local_greedy_frame.is_some() && !params.do_sample();
        let use_fixed_graph = !use_greedy_graph
            && sessions.local_fixed_sampled_frame.is_some()
            && params.sample_mode == SampleMode::Fixed;
        if use_greedy_graph {
            let mask = seen_mask(&prev_sets, n_vq, codebook);
            let session = sessions.local_greedy_frame.as_mut().unwrap();
            let feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
                (
                    Cow::Borrowed("global_hidden"),
                    Tensor::from_array(global_hidden.clone())?.into(),
                ),
                (
                    Cow::Borrowed("repetition_seen_mask"),
                    Tensor::from_array(mask)?.into(),
                ),
                (
                    Cow::Borrowed("repetition_penalty"),
                    Tensor::from_array(arr1(&[params.audio_repetition_penalty as f32]))?.into(),
                ),
            ];
            let outs = session.run(feeds)?;
            let cont = outs["should_continue"]
                .try_extract_array::<i32>()?
                .iter()
                .next()
                .copied()
                .unwrap_or(0)
                != 0;
            if !cont {
                break;
            }
            frame = outs["frame_token_ids"]
                .try_extract_array::<i32>()?
                .iter()
                .copied()
                .collect();
            record(&frame, &mut prev_sets);
        } else if use_fixed_graph {
            let mask = seen_mask(&prev_sets, n_vq, codebook);
            let clamp = |u: f64| -> f32 { (0.0f64.max(u)).min(0.99999994) as f32 };
            let assistant_u = clamp(rng.next_f64());
            let audio_u: Vec<f32> = (0..n_vq).map(|_| clamp(rng.next_f64())).collect();
            let session = sessions.local_fixed_sampled_frame.as_mut().unwrap();
            let feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
                (
                    Cow::Borrowed("global_hidden"),
                    Tensor::from_array(global_hidden.clone())?.into(),
                ),
                (
                    Cow::Borrowed("repetition_seen_mask"),
                    Tensor::from_array(mask)?.into(),
                ),
                (
                    Cow::Borrowed("assistant_random_u"),
                    Tensor::from_array(arr1(&[assistant_u]))?.into(),
                ),
                (
                    Cow::Borrowed("audio_random_u"),
                    Tensor::from_array(Array2::from_shape_vec((1, n_vq), audio_u)?)?.into(),
                ),
            ];
            let outs = session.run(feeds)?;
            frame = outs["frame_token_ids"]
                .try_extract_array::<i32>()?
                .iter()
                .copied()
                .collect();
            let cont = outs["should_continue"]
                .try_extract_array::<i32>()?
                .iter()
                .next()
                .copied()
                .unwrap_or(0)
                != 0;
            if !cont {
                break;
            }
            record(&frame, &mut prev_sets);
        } else if let Some(session) = sessions.local_cached_step.as_mut() {
            let mut local_past: Vec<(String, ArrayD<f32>)> = {
                let heads = model_cfg_usize(bundle, "local_heads")?;
                let dim = model_cfg_usize(bundle, "local_head_dim")?;
                cached_in_names
                    .iter()
                    .skip(6)
                    .map(|n| (n.clone(), ArrayD::<f32>::zeros(IxDyn(&[1, 0, heads, dim]))))
                    .collect()
            };
            let mut local_len: i32 = 0;

            // text decision
            let (text_logits, _, _, next) = cached_step(
                session,
                &cached_out_names,
                &global_hidden,
                0,
                0,
                0,
                0,
                local_len,
                local_past,
            )?;
            local_past = next;
            local_len += 1;
            let text_scores = [
                text_logits[slot as usize],
                text_logits[cfg.audio_end_token_id as usize],
            ];
            if let Some(p) = probe.as_mut() {
                p(step, None, &text_scores);
            }
            let text_token = sample_text(&text_scores, slot, cfg.audio_end_token_id, params, rng)?;
            if text_token != slot {
                break;
            }
            // first audio channel
            let (_, audio_logits, per_channel, next) = cached_step(
                session,
                &cached_out_names,
                &global_hidden,
                text_token,
                0,
                0,
                1,
                local_len,
                local_past,
            )?;
            local_past = next;
            local_len += 1;
            let mut token = sample_audio(
                &audio_logits[0..per_channel],
                &prev_sets[0],
                params,
                rng,
                step,
                0,
                &mut probe,
            )?;
            push_channel(&mut frame, &mut prev_sets, 0, token);
            for channel in 1..n_vq {
                let (_, audio_logits, per_channel, next) = cached_step(
                    session,
                    &cached_out_names,
                    &global_hidden,
                    0,
                    token,
                    (channel - 1) as i32,
                    2,
                    local_len,
                    local_past,
                )?;
                local_past = next;
                local_len += 1;
                let start = channel * per_channel;
                token = sample_audio(
                    &audio_logits[start..start + per_channel],
                    &prev_sets[channel],
                    params,
                    rng,
                    step,
                    channel,
                    &mut probe,
                )?;
                push_channel(&mut frame, &mut prev_sets, channel, token);
            }
        } else {
            // local_decoder fallback
            let (text_logits, _, _) =
                local_decoder_step(&mut sessions.local_decoder, bundle, &global_hidden, 0, &[])?;
            let text_scores = [
                text_logits[slot as usize],
                text_logits[cfg.audio_end_token_id as usize],
            ];
            if let Some(p) = probe.as_mut() {
                p(step, None, &text_scores);
            }
            let text_token = sample_text(&text_scores, slot, cfg.audio_end_token_id, params, rng)?;
            if text_token != slot {
                break;
            }
            for channel in 0..n_vq {
                let (_, audio_logits, per_channel) = local_decoder_step(
                    &mut sessions.local_decoder,
                    bundle,
                    &global_hidden,
                    text_token,
                    &frame,
                )?;
                let start = channel * per_channel;
                let token = sample_audio(
                    &audio_logits[start..start + per_channel],
                    &prev_sets[channel],
                    params,
                    rng,
                    step,
                    channel,
                    &mut probe,
                )?;
                push_channel(&mut frame, &mut prev_sets, channel, token);
            }
        }
        frames.push(frame.clone());

        // ---- global decode step ----
        let mut next_row = Array3::<i32>::from_elem((1, 1, row_width), cfg.audio_pad_token_id);
        next_row[[0, 0, 0]] = slot;
        for (i, &t) in frame.iter().enumerate() {
            next_row[[0, 0, i + 1]] = t;
        }
        let mut feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
            (
                Cow::Borrowed("input_ids"),
                Tensor::from_array(next_row)?.into(),
            ),
            (
                Cow::Borrowed("past_valid_lengths"),
                Tensor::from_array(arr1(&[past_valid_length]))?.into(),
            ),
        ];
        for name in &decode_in_names[2..] {
            let v = past
                .remove(name)
                .with_context(|| format!("missing past value {name}"))?;
            feeds.push((Cow::Owned(name.clone()), v.into()));
        }
        let mut outs = sessions.decode.run(feeds)?;
        global_hidden = extract_last_hidden(&outs["global_hidden"].try_extract_array::<f32>()?)?;
        past_valid_length += 1;
        for name in &decode_out_names[1..] {
            let v = outs
                .remove(name)
                .with_context(|| format!("decode output {name} missing"))?;
            past.insert(name.replace("present_", "past_"), v);
        }
        drop(outs);
        if let Some(cb) = on_frame.as_mut() {
            if cb(step, &frame).is_break() {
                break;
            }
        }
    }
    Ok(frames)
}

fn names(onnx: &serde_json::Value, key: &str) -> Result<Vec<String>> {
    onnx.get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("tts_meta.onnx.{key} missing"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| anyhow!("non-string in {key}"))
        })
        .collect()
}

fn model_cfg_usize(bundle: &ModelBundle, key: &str) -> Result<usize> {
    bundle
        .tts_meta
        .model_config
        .get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| anyhow!("model_config.{key} missing"))
}

/// `_extract_last_hidden`: returns a `(1, hidden)` f32 array.
fn extract_last_hidden(h: &ndarray::ArrayViewD<f32>) -> Result<ArrayD<f32>> {
    match h.ndim() {
        2 => Ok(h.to_owned()),
        3 if h.shape()[0] == 1 => {
            let last = h.shape()[1] - 1;
            Ok(h.index_axis(ndarray::Axis(1), last).to_owned())
        }
        _ => bail!("unexpected global_hidden shape {:?}", h.shape()),
    }
}

fn seen_mask(prev_sets: &[BTreeSet<i32>], n_vq: usize, codebook: usize) -> Array3<i32> {
    let mut mask = Array3::<i32>::zeros((1, n_vq, codebook));
    for (c, set) in prev_sets.iter().enumerate() {
        for &t in set {
            if t >= 0 && (t as usize) < codebook {
                mask[[0, c, t as usize]] = 1;
            }
        }
    }
    mask
}

fn record(frame: &[i32], prev_sets: &mut [BTreeSet<i32>]) {
    for (c, &t) in frame.iter().enumerate() {
        prev_sets[c].insert(t);
    }
}

fn push_channel(frame: &mut Vec<i32>, prev_sets: &mut [BTreeSet<i32>], channel: usize, token: i32) {
    frame.push(token);
    prev_sets[channel].insert(token);
}

/// `_sample_assistant_text_token`: choose between the assistant slot and the end token.
fn sample_text(
    scores: &[f32; 2],
    slot: i32,
    end: i32,
    params: &GenerationParams,
    rng: &mut dyn UniformSource,
) -> Result<i32> {
    let candidates = [slot, end];
    let idx = if !params.do_sample() {
        sampling::argmax_f32(scores)
    } else {
        sampling::sample_from_scores(
            scores,
            params.text_temperature,
            params.text_top_k.min(scores.len()),
            params.text_top_p,
            rng,
        )?
    };
    Ok(candidates[idx])
}

/// `_sample_audio_token`.
#[allow(clippy::too_many_arguments)]
fn sample_audio(
    logits: &[f32],
    prev_set: &BTreeSet<i32>,
    params: &GenerationParams,
    rng: &mut dyn UniformSource,
    step: usize,
    channel: usize,
    probe: &mut Option<ScoreProbe<'_>>,
) -> Result<i32> {
    if let Some(p) = probe.as_mut() {
        p(step, Some(channel), logits);
    }
    if !params.do_sample() {
        return Ok(sampling::argmax_with_repetition_penalty(
            logits,
            prev_set,
            params.audio_repetition_penalty,
        ) as i32);
    }
    let penalized =
        sampling::apply_repetition_penalty(logits, prev_set, params.audio_repetition_penalty);
    Ok(sampling::sample_from_scores(
        &penalized,
        params.audio_temperature,
        params.audio_top_k,
        params.audio_top_p,
        rng,
    )? as i32)
}

/// One `local_cached_step` call. Returns `(text_logits, audio_logits_flat, per_channel, next_past)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cached_step(
    session: &mut Session,
    out_names: &[String],
    global_hidden: &ArrayD<f32>,
    text_token: i32,
    audio_token: i32,
    channel_index: i32,
    step_type: i32,
    past_valid_length: i32,
    past: Vec<(String, ArrayD<f32>)>,
) -> Result<(Vec<f32>, Vec<f32>, usize, Vec<(String, ArrayD<f32>)>)> {
    let mut feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
        (
            Cow::Borrowed("global_hidden"),
            Tensor::from_array(global_hidden.clone())?.into(),
        ),
        (
            Cow::Borrowed("text_token_id"),
            Tensor::from_array(arr1(&[text_token]))?.into(),
        ),
        (
            Cow::Borrowed("audio_token_id"),
            Tensor::from_array(arr1(&[audio_token]))?.into(),
        ),
        (
            Cow::Borrowed("channel_index"),
            Tensor::from_array(arr1(&[channel_index]))?.into(),
        ),
        (
            Cow::Borrowed("step_type"),
            Tensor::from_array(arr1(&[step_type]))?.into(),
        ),
        (
            Cow::Borrowed("past_valid_lengths"),
            Tensor::from_array(arr1(&[past_valid_length]))?.into(),
        ),
    ];
    for (name, arr) in past {
        feeds.push((Cow::Owned(name), Tensor::from_array(arr)?.into()));
    }
    let outs = session.run(feeds)?;
    let text_logits: Vec<f32> = outs["text_logits"]
        .try_extract_array::<f32>()?
        .iter()
        .copied()
        .collect();
    let audio = outs["audio_logits"].try_extract_array::<f32>()?;
    let per_channel = *audio.shape().last().unwrap_or(&0);
    let audio_logits: Vec<f32> = audio.iter().copied().collect();
    let mut next = Vec::new();
    for name in out_names.iter().skip(2) {
        let arr = outs[name.as_str()].try_extract_array::<f32>()?.to_owned();
        next.push((name.replace("local_present_", "local_past_"), arr));
    }
    Ok((text_logits, audio_logits, per_channel, next))
}

/// `run_local_decoder` (fallback path). Returns `(text_logits, audio_logits_flat)`.
fn local_decoder_step(
    session: &mut Session,
    bundle: &ModelBundle,
    global_hidden: &ArrayD<f32>,
    text_token: i32,
    frame_prefix: &[i32],
) -> Result<(Vec<f32>, Vec<f32>, usize)> {
    let n_vq = bundle.manifest.tts_config.n_vq;
    let mut prefix =
        Array2::<i32>::from_elem((1, n_vq - 1), bundle.manifest.tts_config.audio_pad_token_id);
    for (i, &t) in frame_prefix.iter().take(n_vq - 1).enumerate() {
        prefix[[0, i]] = t;
    }
    let feeds: Vec<(Cow<str>, SessionInputValue)> = vec![
        (
            Cow::Borrowed("global_hidden"),
            Tensor::from_array(global_hidden.clone())?.into(),
        ),
        (
            Cow::Borrowed("text_token_id"),
            Tensor::from_array(arr1(&[text_token]))?.into(),
        ),
        (
            Cow::Borrowed("audio_prefix_token_ids"),
            Tensor::from_array(prefix)?.into(),
        ),
    ];
    let outs = session.run(feeds)?;
    let text: Vec<f32> = outs["text_logits"]
        .try_extract_array::<f32>()?
        .iter()
        .copied()
        .collect();
    let audio_arr = outs["audio_logits"].try_extract_array::<f32>()?;
    // Like Python slice_audio_channel_logits: the per-channel width is the last dim.
    let per_channel = audio_arr.shape().last().copied().unwrap_or(0);
    let audio: Vec<f32> = audio_arr.iter().copied().collect();
    Ok((text, audio, per_channel))
}
