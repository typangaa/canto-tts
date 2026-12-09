//! canto-tts-core: Rust-native engine for canto-tts (Cantonese text-to-speech on ONNX Runtime).
//!
//! Entry point: [`engine::CantoTts`]. The other modules are the parity-verified building blocks.

pub mod audio;
pub mod audio_in;
pub mod chunker;
pub mod codec;
pub mod engine;
pub mod error;
pub mod frontend;
pub mod generate;
pub mod manifest;
pub mod quality;
pub mod rng;
pub mod sampling;
pub mod session;
pub mod spm;
