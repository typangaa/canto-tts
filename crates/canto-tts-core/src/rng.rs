//! Uniform random sources for the generation loop.
//!
//! The generation code only needs uniform draws in `[0, 1)`. Production code uses
//! [`SeededRng`]; parity tests use [`ReplayRng`] to replay the exact draws that the
//! Python reference consumed.

/// A source of uniform `f64` draws in `[0, 1)`.
pub trait UniformSource {
    fn next_f64(&mut self) -> f64;
}

/// xoshiro256** seeded through splitmix64. Fast, good statistical quality, no dependencies.
#[derive(Debug, Clone)]
pub struct SeededRng {
    s: [u64; 4],
}

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }
}

impl UniformSource for SeededRng {
    fn next_f64(&mut self) -> f64 {
        // 53 random mantissa bits -> [0, 1)
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Replays a recorded list of draws; panics when exhausted.
#[derive(Debug, Clone)]
pub struct ReplayRng {
    values: Vec<f64>,
    pos: usize,
}

impl ReplayRng {
    pub fn new(values: Vec<f64>) -> Self {
        Self { values, pos: 0 }
    }

    /// Number of draws consumed so far.
    pub fn consumed(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.values.len() - self.pos
    }
}

impl UniformSource for ReplayRng {
    fn next_f64(&mut self) -> f64 {
        let v = *self
            .values
            .get(self.pos)
            .unwrap_or_else(|| panic!("ReplayRng exhausted after {} draws", self.values.len()));
        self.pos += 1;
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_is_deterministic_and_in_range() {
        let mut a = SeededRng::new(1234);
        let mut b = SeededRng::new(1234);
        let mut sum = 0.0;
        for _ in 0..10_000 {
            let x = a.next_f64();
            assert_eq!(x, b.next_f64());
            assert!((0.0..1.0).contains(&x));
            sum += x;
        }
        let mean = sum / 10_000.0;
        assert!((mean - 0.5).abs() < 0.02, "mean {mean}");
        assert_ne!(SeededRng::new(1).next_f64(), SeededRng::new(2).next_f64());
    }

    #[test]
    fn replay_counts_and_panics() {
        let mut r = ReplayRng::new(vec![0.1, 0.2]);
        assert_eq!(r.next_f64(), 0.1);
        assert_eq!(r.consumed(), 1);
        assert_eq!(r.next_f64(), 0.2);
        assert_eq!(r.remaining(), 0);
        assert!(std::panic::catch_unwind(move || r.next_f64()).is_err());
    }
}
