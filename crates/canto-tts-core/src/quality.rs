//! Duration heuristics and the duration-filter selection rule, ported from
//! `canto_tts/backends/base.py` and `canto_tts/quality.py`.

pub const ADAPTIVE_SEC_PER_PHONCHAR: f64 = 0.0213;
pub const ADAPTIVE_SAFETY_MULT: f64 = 2.5;
pub const CODEC_FRAME_RATE_HZ: f64 = 12.5;
pub const ADAPTIVE_MIN_FRAMES: usize = 50;

/// Default draw budget / acceptance window of the Python `duration_filter_synthesize`.
pub const DEFAULT_MAX_ATTEMPTS: usize = 3;
pub const DEFAULT_MIN_RATIO: f64 = 0.5;
pub const DEFAULT_MAX_RATIO: f64 = 1.8;

/// Duration cap scaled to the phoneme string length (never above `hard_cap`).
pub fn adaptive_max_new_frames(phoneme: &str, hard_cap: usize) -> usize {
    let phon_len = phoneme.chars().count().max(1) as f64;
    let expected =
        ADAPTIVE_SAFETY_MULT * ADAPTIVE_SEC_PER_PHONCHAR * phon_len * CODEC_FRAME_RATE_HZ;
    ADAPTIVE_MIN_FRAMES.max(hard_cap.min(expected.ceil() as usize))
}

/// Central expected output duration (seconds) for a phoneme string.
pub fn expected_duration_seconds(phoneme: &str) -> f64 {
    ADAPTIVE_SEC_PER_PHONCHAR * phoneme.chars().count().max(1) as f64
}

/// Selection state for the duration filter: feed each draw's duration, keep the least-bad one.
#[derive(Debug, Clone)]
pub struct DurationSelector {
    expected: f64,
    min_ratio: f64,
    max_ratio: f64,
    best: Option<(usize, f64)>,
    seen: usize,
}

impl DurationSelector {
    pub fn new(expected: f64, min_ratio: f64, max_ratio: f64) -> Self {
        Self {
            expected,
            min_ratio,
            max_ratio,
            best: None,
            seen: 0,
        }
    }

    /// Record a draw; returns `true` when it lies inside the acceptance window (stop drawing).
    pub fn push(&mut self, duration: f64) -> bool {
        let ratio = if self.expected > 0.0 {
            duration / self.expected
        } else {
            1.0
        };
        // log-distance from ratio = 1: symmetric for too short / too long
        let score = if ratio > 0.0 {
            ratio.ln().abs()
        } else {
            f64::INFINITY
        };
        let idx = self.seen;
        self.seen += 1;
        let better = match self.best {
            None => true,
            Some((_, b)) => score < b,
        };
        if better {
            self.best = Some((idx, score));
        }
        self.min_ratio <= ratio && ratio <= self.max_ratio
    }

    /// Index (in draw order) of the draw to keep.
    pub fn best_index(&self) -> Option<usize> {
        self.best.map(|(i, _)| i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_and_adaptive() {
        assert!((expected_duration_seconds("") - 0.0213).abs() < 1e-12);
        assert!((expected_duration_seconds(&"a".repeat(100)) - 2.13).abs() < 1e-12);
        assert_eq!(adaptive_max_new_frames("a", 375), 50);
        assert_eq!(adaptive_max_new_frames(&"a".repeat(1000), 375), 375);
        // 2.5 * 0.0213 * 100 * 12.5 = 66.5625 -> 67
        assert_eq!(adaptive_max_new_frames(&"a".repeat(100), 375), 67);
    }

    #[test]
    fn selector_keeps_least_bad_and_stops_in_window() {
        let mut s = DurationSelector::new(4.0, 0.5, 1.8);
        assert!(!s.push(30.0)); // runaway
        assert!(!s.push(1.0)); // truncated, ratio 0.25, score ln4
        assert_eq!(s.best_index(), Some(1)); // |ln 7.5| > |ln 0.25|
        assert!(s.push(5.0)); // ratio 1.25, in window
        assert_eq!(s.best_index(), Some(2));
    }
}
