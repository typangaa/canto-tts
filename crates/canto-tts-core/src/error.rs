//! Typed errors of the engine layer.

use std::fmt;

/// Reference clip is shorter than one codec frame. Raised by `codec` (wrapped in `anyhow`)
/// and surfaced by the engine as [`EngineError::ReferenceTooShort`].
#[derive(Debug, Clone, Copy)]
pub struct ReferenceTooShort {
    pub secs: f64,
    pub min_secs: f64,
}

impl fmt::Display for ReferenceTooShort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Reference audio is too short to encode ({:.3}s); need at least {:.2}s. Use a 3-15s clip for usable voice cloning.",
            self.secs, self.min_secs
        )
    }
}

impl std::error::Error for ReferenceTooShort {}

/// Errors returned by [`crate::engine::CantoTts`].
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// The [`crate::engine::CancelToken`] was triggered.
    #[error("synthesis cancelled")]
    Cancelled,
    /// The input text has nothing to speak.
    #[error("text is empty")]
    EmptyText,
    /// The request combines options that cannot work together (e.g. greedy + quality).
    #[error("invalid options: {0}")]
    InvalidOptions(String),
    /// Reference audio could not be decoded (unknown container/codec, or corrupt data).
    #[error("unsupported or unreadable audio: {0}")]
    UnsupportedAudio(String),
    /// Reference audio is shorter than one codec frame.
    #[error("reference audio too short ({secs:.3}s, need at least {min_secs:.2}s)")]
    ReferenceTooShort { secs: f64, min_secs: f64 },
    /// Every draw of a chunk produced zero audio frames.
    #[error("generation produced no audio frames (chunk {chunk})")]
    EmptyGeneration { chunk: usize },
    /// Model bundle / frontend / pipeline failure.
    #[error("model error: {0:#}")]
    Model(#[source] anyhow::Error),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// ONNX Runtime failure.
    #[error("onnx runtime error: {0}")]
    Ort(String),
}

impl From<anyhow::Error> for EngineError {
    fn from(e: anyhow::Error) -> Self {
        if let Some(r) = e.downcast_ref::<ReferenceTooShort>() {
            return EngineError::ReferenceTooShort {
                secs: r.secs,
                min_secs: r.min_secs,
            };
        }
        if let Some(o) = e.downcast_ref::<ort::Error>() {
            return EngineError::Ort(o.to_string());
        }
        if e.downcast_ref::<std::io::Error>().is_some() {
            match e.downcast::<std::io::Error>() {
                Ok(io) => return EngineError::Io(io),
                Err(e) => return EngineError::Model(e),
            }
        }
        EngineError::Model(e)
    }
}

impl From<ort::Error> for EngineError {
    fn from(e: ort::Error) -> Self {
        EngineError::Ort(e.to_string())
    }
}

pub type Result<T, E = EngineError> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    #[test]
    fn ort_errors_stay_classified_through_context() {
        let e = anyhow::Error::from(ort::Error::new("boom")).context("loading prefill session");
        assert!(matches!(EngineError::from(e), EngineError::Ort(_)));
        let e = anyhow::anyhow!("plain");
        assert!(matches!(EngineError::from(e), EngineError::Model(_)));
        let r: anyhow::Result<()> = Err(anyhow::Error::from(ort::Error::new("x"))).context("c");
        assert!(matches!(
            EngineError::from(r.unwrap_err()),
            EngineError::Ort(_)
        ));
    }
}
