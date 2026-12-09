//! Reference-audio decoding for any supported container.
//!
//! WAV goes through `hound` (bit-exact with the Python `soundfile` path that the parity tests
//! pin down). Everything else (MP3, FLAC, Ogg/Vorbis, AAC, M4A/MP4) goes through the pure-Rust
//! `symphonia` decoders. The container is detected by content (magic bytes), the file
//! extension is only a hint.

use std::fs::File;
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{
    DecoderOptions, CODEC_TYPE_AAC, CODEC_TYPE_MP3, CODEC_TYPE_NULL, CODEC_TYPE_OPUS,
};
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::audio::read_wav;
use crate::error::EngineError;

/// Decoded clip: channel-major f32 samples and the sample rate.
pub type Decoded = (Vec<Vec<f32>>, u32);

/// Encoder priming of AAC-LC (one frame). symphonia's MP4 demuxer does not report the delay
/// (no `iTunSMPB` / edit-list handling), so this is assumed when the codec params carry none.
/// Apple's encoder primes 2112 frames, so such clips stay a little offset.
const AAC_DEFAULT_PRIMING: u32 = 1024;

/// Decode `path` to channel-major f32. At most `max_seconds` of audio are decoded
/// (symphonia path only; WAV is read whole, the caller truncates).
pub fn read_audio(path: &Path, max_seconds: f64) -> Result<Decoded, EngineError> {
    let mut head = [0u8; 12];
    let n = {
        use std::io::Read;
        let mut f = File::open(path)?;
        f.read(&mut head)?
    };
    let is_riff_wave = n >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE";
    if is_riff_wave {
        match read_wav(path) {
            Ok(d) if !d.0.is_empty() => return Ok(d),
            // exotic WAV flavours hound rejects: let symphonia try
            _ => {}
        }
    }
    decode_symphonia(path, max_seconds)
}

fn unsupported(msg: impl std::fmt::Display) -> EngineError {
    EngineError::UnsupportedAudio(msg.to_string())
}

fn decode_symphonia(path: &Path, max_seconds: f64) -> Result<Decoded, EngineError> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions {
                enable_gapless: true,
                ..FormatOptions::default()
            },
            &MetadataOptions::default(),
        )
        .map_err(|e| {
            unsupported(format!(
                "{}: unrecognised audio format ({e}); supported: wav, mp3, flac, ogg/vorbis, aac, m4a/mp4 (Opus is not supported)",
                path.display()
            ))
        })?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| unsupported("no decodable audio track"))?;
    let track_id = track.id;
    if track.codec_params.codec == CODEC_TYPE_OPUS {
        return Err(unsupported(
            "Opus audio is not supported; convert to wav, mp3, flac, ogg/vorbis, aac or m4a",
        ));
    }
    // Encoder priming/padding frames to drop. MP3 is already trimmed by its decoder
    // (gapless), everything else is trimmed here when the demuxer reports the counts.
    let (mut skip_lead, trail_pad) = if track.codec_params.codec == CODEC_TYPE_MP3 {
        (0usize, 0usize)
    } else {
        (
            track
                .codec_params
                .delay
                .unwrap_or(if track.codec_params.codec == CODEC_TYPE_AAC {
                    AAC_DEFAULT_PRIMING
                } else {
                    0
                }) as usize,
            track.codec_params.padding.unwrap_or(0) as usize,
        )
    };
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| unsupported(format!("codec not supported: {e}")))?;

    let mut chans: Vec<Vec<f32>> = Vec::new();
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut sbuf: Option<SampleBuffer<f32>> = None;
    let mut first_format: Option<(u32, usize)> = None;
    let mut hit_limit = false;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => break,
            Err(e) => {
                if chans.first().map(|c| c.is_empty()).unwrap_or(true) {
                    return Err(unsupported(format!("read error: {e}")));
                }
                break;
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                sample_rate = spec.rate;
                let nch = spec.channels.count();
                if nch == 0 {
                    return Err(unsupported("audio has zero channels"));
                }
                match first_format {
                    None => first_format = Some((spec.rate, nch)),
                    Some((r, c)) if r != spec.rate || c != nch => {
                        return Err(unsupported(format!(
                            "channel count or sample rate changes mid-stream \
                             ({c} ch @ {r} Hz -> {nch} ch @ {} Hz)",
                            spec.rate
                        )));
                    }
                    Some(_) => {}
                }
                if chans.is_empty() {
                    chans = vec![Vec::new(); nch];
                }
                let frames_cap = decoded.capacity();
                if sbuf
                    .as_ref()
                    .is_none_or(|b| b.capacity() < frames_cap * nch)
                {
                    sbuf = Some(SampleBuffer::<f32>::new(frames_cap as u64, spec));
                }
                let buf = sbuf.as_mut().expect("sample buffer");
                buf.copy_interleaved_ref(decoded);
                let samples = buf.samples();
                let drop_frames = skip_lead.min(samples.len() / nch);
                skip_lead -= drop_frames;
                for (i, s) in samples[drop_frames * nch..].iter().enumerate() {
                    if let Some(ch) = chans.get_mut(i % nch) {
                        ch.push(*s);
                    }
                }
                if sample_rate > 0 && chans[0].len() as f64 >= max_seconds * sample_rate as f64 {
                    hit_limit = true;
                    break;
                }
            }
            // a corrupt packet is skipped, like most players do
            Err(SymError::DecodeError(_)) => continue,
            Err(SymError::IoError(_)) => continue,
            Err(e) => return Err(unsupported(format!("decode error: {e}"))),
        }
    }
    if !hit_limit && trail_pad > 0 {
        for ch in &mut chans {
            ch.truncate(ch.len().saturating_sub(trail_pad));
        }
    }
    if chans.is_empty() || chans[0].is_empty() {
        return Err(unsupported("file contains no audio samples"));
    }
    if sample_rate == 0 {
        return Err(unsupported("unknown sample rate"));
    }
    Ok((chans, sample_rate))
}
