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
            // a non-finite score (NaN / zero-length draw) never becomes the kept draw
            None => score.is_finite(),
            Some((_, b)) => score < b,
        };
        if better {
            self.best = Some((idx, score));
        }
        self.min_ratio <= ratio && ratio <= self.max_ratio
    }

    /// Record a failed (empty) draw: infinite score, never better than anything seen.
    pub fn push_failed(&mut self) {
        self.seen += 1;
    }

    /// Index (in draw order) of the draw to keep.
    pub fn best_index(&self) -> Option<usize> {
        self.best.map(|(i, _)| i)
    }
}

/// Result of [`run_duration_filter`].
#[derive(Debug, Clone)]
pub struct Selection<T> {
    /// The kept draw's value.
    pub best: T,
    /// Index (in draw order) of the kept draw.
    pub best_index: usize,
    /// Duration (seconds) of every draw taken; 0.0 for an empty draw.
    pub durations: Vec<f64>,
}

/// Run the duration-filter loop of `quality.duration_filter_synthesize`.
///
/// `draw(i)` produces draw `i` as `Some((duration_s, value))`, or `None` when the draw
/// came out empty (0 frames) - that counts as a failed draw (infinite score) rather than an
/// error. With `early_stop` the loop ends at the first draw inside the acceptance window.
/// Ties keep the earliest draw. Returns `Ok(None)` only when every draw was empty.
pub fn run_duration_filter<T, E>(
    expected: f64,
    attempts: usize,
    early_stop: bool,
    mut draw: impl FnMut(usize) -> Result<Option<(f64, T)>, E>,
) -> Result<Option<Selection<T>>, E> {
    let mut selector = DurationSelector::new(expected, DEFAULT_MIN_RATIO, DEFAULT_MAX_RATIO);
    let mut durations = Vec::new();
    let mut best: Option<(usize, T)> = None;
    for i in 0..attempts.max(1) {
        let in_window = match draw(i)? {
            Some((duration, value)) => {
                durations.push(duration);
                let in_window = selector.push(duration);
                if selector.best_index() == Some(i) {
                    best = Some((i, value));
                }
                in_window
            }
            None => {
                durations.push(0.0);
                selector.push_failed();
                false
            }
        };
        if early_stop && in_window {
            break;
        }
    }
    Ok(best.map(|(best_index, best)| Selection {
        best,
        best_index,
        durations,
    }))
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

    #[test]
    fn non_finite_score_is_never_kept() {
        let mut s = DurationSelector::new(4.0, 0.5, 1.8);
        assert!(!s.push(f64::NAN));
        assert!(!s.push(0.0));
        assert_eq!(s.best_index(), None);
        assert!(!s.push(30.0));
        assert_eq!(s.best_index(), Some(2));
    }

    #[test]
    fn empty_draw_counts_as_failed_not_error() {
        let durs = [None, Some(30.0), Some(4.0)];
        let sel = run_duration_filter::<f64, ()>(4.0, 3, true, |i| Ok(durs[i].map(|d| (d, d))))
            .unwrap()
            .unwrap();
        assert_eq!(sel.best_index, 2);
        assert_eq!(sel.durations, vec![0.0, 30.0, 4.0]);
    }

    #[test]
    fn all_empty_is_none_and_early_stop_and_ties() {
        let r = run_duration_filter::<f64, ()>(4.0, 3, true, |_| Ok(None)).unwrap();
        assert!(r.is_none());
        // early stop: the first in-window draw ends the loop
        let mut calls = 0;
        let sel = run_duration_filter::<(), ()>(4.0, 5, true, |_| {
            calls += 1;
            Ok(Some((4.0, ())))
        })
        .unwrap()
        .unwrap();
        assert_eq!((calls, sel.best_index), (1, 0));
        // no early stop, equal scores keep the earliest
        let sel = run_duration_filter::<(), ()>(4.0, 3, false, |_| Ok(Some((30.0, ()))))
            .unwrap()
            .unwrap();
        assert_eq!((sel.best_index, sel.durations.len()), (0, 3));
        // errors propagate immediately
        let r = run_duration_filter::<(), &str>(4.0, 3, true, |i| {
            if i == 1 {
                Err("x")
            } else {
                Ok(Some((30.0, ())))
            }
        });
        assert_eq!(r.unwrap_err(), "x");
    }
}
