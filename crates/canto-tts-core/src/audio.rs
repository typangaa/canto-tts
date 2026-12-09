//! Audio I/O helpers: WAV read/write matching the Python backend, channel folding
//! and a scipy-compatible `resample_poly`.

use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

/// Interleaved f32 audio.
#[derive(Debug, Clone)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: usize,
    pub interleaved: Vec<f32>,
}

impl Audio {
    /// Build from channel-major data (one `Vec` per channel).
    pub fn from_channels(sample_rate: u32, chans: &[Vec<f32>]) -> Self {
        let channels = chans.len().max(1);
        let n = chans.first().map(|c| c.len()).unwrap_or(0);
        let mut interleaved = Vec::with_capacity(n * channels);
        for i in 0..n {
            for c in chans {
                interleaved.push(c[i]);
            }
        }
        Self {
            sample_rate,
            channels,
            interleaved,
        }
    }

    pub fn frames(&self) -> usize {
        self.interleaved.len() / self.channels.max(1)
    }

    pub fn duration_seconds(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }

    /// 16-bit PCM exactly as the Python `_write_wav`: clip to [-1, 1], round half to even.
    pub fn to_pcm16(&self) -> Vec<i16> {
        self.interleaved
            .iter()
            .map(|&x| (x.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16)
            .collect()
    }

    /// Write a 16-bit PCM WAV file (parent directories are created).
    pub fn write_wav(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let spec = hound::WavSpec {
            channels: self.channels as u16,
            sample_rate: self.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(path, spec)
            .with_context(|| format!("create {}", path.display()))?;
        for s in self.to_pcm16() {
            w.write_sample(s)?;
        }
        w.finalize()?;
        Ok(())
    }
}

/// Read a WAV file as channel-major float32, scaled like `soundfile.read(dtype="float32")`.
pub fn read_wav(path: &Path) -> Result<(Vec<Vec<f32>>, u32)> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = reader.spec();
    let ch = spec.channels as usize;
    if ch == 0 {
        bail!("WAV has zero channels");
    }
    let interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<_, _>>()?,
        (hound::SampleFormat::Int, bits @ 1..=32) => {
            let scale = (2.0f64).powi(bits as i32 - 1);
            // Python/soundfile scales 16/24/32-bit by 2^(bits-1); same rule extended to 8-bit.
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v as f64 / scale) as f32))
                .collect::<std::result::Result<_, _>>()?
        }
        (f, b) => bail!("unsupported WAV format {f:?} {b}-bit"),
    };
    let n = interleaved.len() / ch;
    let mut out = vec![Vec::with_capacity(n); ch];
    for (i, s) in interleaved.iter().enumerate().take(n * ch) {
        out[i % ch].push(*s);
    }
    Ok((out, spec.sample_rate))
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// `scipy.signal.firwin(numtaps, cutoff, window=("kaiser", beta))` (cutoff relative to Nyquist, DC gain 1).
fn firwin_lowpass_kaiser(numtaps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = (numtaps as f64 - 1.0) / 2.0;
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        }
    };
    let i0b = bessel_i0(beta);
    let mut h: Vec<f64> = (0..numtaps)
        .map(|n| {
            let m = n as f64 - alpha;
            let r = 2.0 * n as f64 / (numtaps as f64 - 1.0) - 1.0;
            let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
            cutoff * sinc(cutoff * m) * w
        })
        .collect();
    let s: f64 = h.iter().sum();
    for v in &mut h {
        *v /= s;
    }
    h
}

/// Polyphase resampling equivalent to `scipy.signal.resample_poly(x, up, down)`
/// (default Kaiser beta=5 FIR, zero padding at the edges).
pub fn resample_poly(x: &[f32], up: usize, down: usize) -> Vec<f32> {
    if up == down {
        return x.to_vec();
    }
    let g = gcd(up as u64, down as u64) as usize;
    let (up, down) = (up / g, down / g);
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let f_c = 1.0 / max_rate as f64;
    let mut h = firwin_lowpass_kaiser(2 * half_len + 1, f_c, 5.0);
    for v in &mut h {
        *v *= up as f64;
    }
    let n_in = x.len();
    let n_out_full = n_in * up;
    let n_out = n_out_full / down + usize::from(!n_out_full.is_multiple_of(down));
    let mut out = Vec::with_capacity(n_out);
    for k in 0..n_out {
        // y_full[m] = sum_j x[j] * h[m - j*up]; output k = y_full[k*down + half_len].
        let m = k * down + half_len;
        let mut acc = 0.0f64;
        // j range: 0 <= m - j*up <= 2*half_len
        let j_hi = (m / up).min(n_in.saturating_sub(1));
        let j_lo = if m > 2 * half_len {
            (m - 2 * half_len).div_ceil(up)
        } else {
            0
        };
        if n_in > 0 {
            let mut j = j_lo;
            while j <= j_hi {
                acc += x[j] as f64 * h[m - j * up];
                j += 1;
            }
        }
        out.push(acc as f32);
    }
    out
}

/// Resample channel-major audio from `from_sr` to `to_sr` (no-op when equal).
pub fn resample_channels(chans: &[Vec<f32>], from_sr: u32, to_sr: u32) -> Vec<Vec<f32>> {
    if from_sr == to_sr {
        return chans.to_vec();
    }
    let g = gcd(to_sr as u64, from_sr as u64) as usize;
    let up = to_sr as usize / g;
    let down = from_sr as usize / g;
    chans.iter().map(|c| resample_poly(c, up, down)).collect()
}

/// Channel adaptation rules of `OnnxBackend.encode_reference_audio`.
pub fn fold_channels(chans: Vec<Vec<f32>>, target_ch: usize) -> Result<Vec<Vec<f32>>> {
    let cur = chans.len();
    if cur == target_ch {
        return Ok(chans);
    }
    let n = chans
        .first()
        .map(|c| c.len())
        .ok_or_else(|| anyhow!("no channels"))?;
    if cur == 1 {
        return Ok(vec![chans[0].clone(); target_ch]);
    }
    if target_ch == 1 {
        let mut m = vec![0f32; n];
        for (i, v) in m.iter_mut().enumerate() {
            let mut s = 0f32;
            for c in &chans {
                s += c[i];
            }
            *v = s / cur as f32;
        }
        return Ok(vec![m]);
    }
    if cur > target_ch {
        let extra_n = (cur - target_ch) as f32;
        let mut out: Vec<Vec<f32>> = chans[..target_ch].to_vec();
        for i in 0..n {
            let mut s = 0f32;
            for c in &chans[target_ch..] {
                s += c[i];
            }
            let extra = s / extra_n;
            for c in out.iter_mut() {
                c[i] += extra / target_ch as f32;
            }
        }
        return Ok(out);
    }
    let mut out = chans;
    out.resize(target_ch, vec![0f32; n]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_rounds_ties_even_and_clips() {
        let a = Audio {
            sample_rate: 24000,
            channels: 1,
            interleaved: vec![2.0, -2.0, 0.0, 1.0 / 32767.0 * 0.5],
        };
        assert_eq!(a.to_pcm16(), vec![32767, -32767, 0, 0]);
    }

    #[test]
    fn resample_dc_preserved() {
        let x = vec![0.5f32; 480];
        let y = resample_poly(&x, 3, 1);
        assert_eq!(y.len(), 1440);
        assert!((y[700] - 0.5).abs() < 1e-3);
        let z = resample_poly(&x, 1, 3);
        assert_eq!(z.len(), 160);
        assert!((z[80] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn fold_rules() {
        let st = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert_eq!(fold_channels(st, 1).unwrap(), vec![vec![2.0, 3.0]]);
        assert_eq!(
            fold_channels(vec![vec![1.0]], 2).unwrap(),
            vec![vec![1.0], vec![1.0]]
        );
    }
}
