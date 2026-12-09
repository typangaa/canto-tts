//! Host-side sampling helpers, ported 1:1 from `ort_cpu_runtime.py`.
//!
//! dtype notes (numpy 2 / NEP 50): the scores are float32; Python floats are "weak" scalars,
//! so `values / temperature` is an f32 division by `temperature as f32`. The softmax computes
//! `values - max` in f32, then casts to f64; `exp` and the sum run in f64 (numpy pairwise sum,
//! reproduced in [`np_sum_f64`]). Sampling subtracts f64 probabilities from the uniform.

use std::collections::BTreeSet;

use crate::rng::UniformSource;

/// `np.argmax` for floats without NaNs: index of the first maximum.
pub fn argmax_f32(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        // np.argmax picks the first max, including the first -inf when everything is -inf.
        if i == 0 || v > best_v {
            best = i;
            best_v = v;
        }
    }
    best
}

/// `_argmax_with_repetition_penalty`: f64 math, strict `>` so the first max wins, and starts
/// at index 0 with -inf.
pub fn argmax_with_repetition_penalty(
    values: &[f32],
    previous: &BTreeSet<i32>,
    repetition_penalty: f64,
) -> usize {
    let mut best_index = 0usize;
    let mut best_value = f64::NEG_INFINITY;
    let apply = !previous.is_empty() && repetition_penalty != 1.0;
    for (index, &value) in values.iter().enumerate() {
        let mut score = value as f64;
        if apply && previous.contains(&(index as i32)) {
            score = if score < 0.0 {
                score * repetition_penalty
            } else {
                score / repetition_penalty
            };
        }
        if score > best_value {
            best_value = score;
            best_index = index;
        }
    }
    best_index
}

/// `_apply_repetition_penalty` (f32 arithmetic with the penalty as a weak scalar).
pub fn apply_repetition_penalty(
    values: &[f32],
    previous: &BTreeSet<i32>,
    repetition_penalty: f64,
) -> Vec<f32> {
    let mut result = values.to_vec();
    if previous.is_empty() || repetition_penalty == 1.0 {
        return result;
    }
    let p = repetition_penalty as f32;
    for &token in previous {
        if token < 0 || token as usize >= result.len() {
            continue;
        }
        let r = &mut result[token as usize];
        *r = if *r < 0.0 { *r * p } else { *r / p };
    }
    result
}

/// numpy's pairwise summation for contiguous float64 (`np.sum(x, dtype=np.float64)`).
pub fn np_sum_f64(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        // numpy starts from -0.0 for n < 8 (res = 0.; adding first element) - value-equivalent.
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum_f64(&a[..n2]) + np_sum_f64(&a[n2..])
    }
}

/// `_softmax`: max in f32, `(values - max)` in f32 then cast to f64, exp/sum in f64.
pub fn softmax(values: &[f32]) -> Vec<f64> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = values.iter().map(|&v| ((v - max) as f64).exp()).collect();
    let sum = np_sum_f64(&exps);
    exps.into_iter().map(|e| e / sum).collect()
}

/// `_sample_from_scores` with `do_sample=True`. Draws exactly one uniform.
pub fn sample_from_scores(
    values: &[f32],
    temperature: f64,
    top_k: usize,
    top_p: f64,
    rng: &mut dyn UniformSource,
) -> anyhow::Result<usize> {
    anyhow::ensure!(
        temperature > 0.0,
        "temperature must be positive when do_sample=True"
    );
    let t = temperature as f32;
    let mut scores: Vec<f32> = values.iter().map(|&v| v / t).collect();
    let n = scores.len();
    if top_k > 0 && top_k < n {
        let mut sorted = scores.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let threshold = sorted[top_k - 1];
        for s in scores.iter_mut() {
            if *s < threshold {
                *s = f32::NEG_INFINITY;
            }
        }
    }
    if top_p > 0.0 && top_p < 1.0 {
        // Stable descending sort (Python list.sort(reverse=True) keeps the original order of ties).
        let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let sorted_scores: Vec<f32> = indexed.iter().map(|x| x.1).collect();
        let sorted_probs = softmax(&sorted_scores);
        let mut remove = vec![false; indexed.len()];
        let mut cumulative = 0.0f64;
        for (i, &p) in sorted_probs.iter().enumerate() {
            cumulative += p;
            if cumulative > top_p {
                remove[i] = true;
            }
        }
        for i in (1..remove.len()).rev() {
            remove[i] = remove[i - 1];
        }
        if let Some(first) = remove.first_mut() {
            *first = false;
        }
        for (i, &rm) in remove.iter().enumerate() {
            if rm {
                scores[indexed[i].0] = f32::NEG_INFINITY;
            }
        }
    }
    let probabilities = softmax(&scores);
    let mut random_value = rng.next_f64();
    for (index, &p) in probabilities.iter().enumerate() {
        random_value -= p;
        if random_value <= 0.0 {
            return Ok(index);
        }
    }
    Ok(argmax_f32(&scores))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::ReplayRng;

    #[test]
    fn argmax_first_max_wins() {
        assert_eq!(argmax_f32(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_f32(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        let prev = BTreeSet::new();
        assert_eq!(
            argmax_with_repetition_penalty(&[1.0, 3.0, 3.0], &prev, 1.0),
            1
        );
    }

    #[test]
    fn repetition_penalty_paths() {
        let prev: BTreeSet<i32> = [0, 1, 99].into_iter().collect();
        let r = apply_repetition_penalty(&[2.0, -2.0, 1.0], &prev, 2.0);
        assert_eq!(r, vec![1.0, -4.0, 1.0]);
        assert_eq!(apply_repetition_penalty(&[2.0], &prev, 1.0), vec![2.0]);
        let only0: BTreeSet<i32> = [0].into_iter().collect();
        assert_eq!(argmax_with_repetition_penalty(&[3.0, 2.0], &only0, 2.0), 1);
    }

    #[test]
    fn pairwise_sum_matches_small_cases() {
        let v: Vec<f64> = (0..1000).map(|i| (i as f64) * 0.001).collect();
        let s = np_sum_f64(&v);
        assert!((s - 499.5).abs() < 1e-9);
    }

    #[test]
    fn sampling_respects_top_k_and_uniform() {
        // Two dominant tokens; top_k=1 forces the argmax whatever the uniform is.
        let logits = [0.0f32, 5.0, 4.0, -1.0];
        let mut rng = ReplayRng::new(vec![0.99]);
        assert_eq!(
            sample_from_scores(&logits, 1.0, 1, 1.0, &mut rng).unwrap(),
            1
        );
        assert_eq!(rng.consumed(), 1);
        // u near 0 picks the first token with mass.
        let mut rng = ReplayRng::new(vec![0.0]);
        assert_eq!(
            sample_from_scores(&logits, 1.0, 0, 1.0, &mut rng).unwrap(),
            0
        );
    }

    #[test]
    fn top_p_keeps_at_least_the_first_token() {
        let logits = [10.0f32, 0.0, 0.0];
        let mut rng = ReplayRng::new(vec![0.9]);
        assert_eq!(
            sample_from_scores(&logits, 1.0, 0, 0.5, &mut rng).unwrap(),
            0
        );
    }
}
