use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub model_files: ModelFiles,
    pub tts_config: TtsConfig,
    pub prompt_templates: PromptTemplates,
    pub generation_defaults: GenerationDefaults,
    pub default_voice: DefaultVoice,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelFiles {
    pub tts_meta: String,
    pub codec_meta: String,
    pub tokenizer_model: String,
    pub added_tokens: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TtsConfig {
    pub n_vq: usize,
    pub audio_pad_token_id: i32,
    pub audio_start_token_id: i32,
    pub audio_end_token_id: i32,
    pub audio_user_slot_token_id: i32,
    pub audio_assistant_slot_token_id: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PromptTemplates {
    pub user_prompt_prefix_token_ids: Vec<i32>,
    pub user_prompt_after_reference_token_ids: Vec<i32>,
    pub assistant_prompt_prefix_token_ids: Vec<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenerationDefaults {
    pub max_new_frames: u32,
    pub do_sample: bool,
    pub sample_mode: String,
    pub text_temperature: f32,
    pub text_top_p: f32,
    pub text_top_k: u32,
    pub audio_temperature: f32,
    pub audio_top_p: f32,
    pub audio_top_k: u32,
    pub audio_repetition_penalty: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DefaultVoice {
    pub voice: String,
    pub prompt_audio_codes: Vec<Vec<i32>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TtsMeta {
    pub files: TtsFiles,
    pub model_config: serde_json::Value,
    #[serde(default)]
    pub onnx: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TtsFiles {
    pub prefill: String,
    pub decode_step: String,
    pub local_decoder: String,
    #[serde(default)]
    pub local_greedy_frame: Option<String>,
    #[serde(default)]
    pub local_fixed_sampled_frame: Option<String>,
    #[serde(default)]
    pub local_cached_step: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CodecMeta {
    pub files: CodecFiles,
    pub codec_config: CodecConfig,
    #[serde(default)]
    pub onnx: serde_json::Value,
    #[serde(default)]
    pub streaming_decode: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CodecFiles {
    pub encode: String,
    pub decode_full: String,
    pub decode_step: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CodecConfig {
    pub sample_rate: u32,
    pub channels: u32,
    pub downsample_rate: u32,
    pub num_quantizers: u32,
}

pub struct ModelBundle {
    pub model_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest_dir: PathBuf,
    pub manifest: Manifest,
    pub tts_meta_path: PathBuf,
    pub codec_meta_path: PathBuf,
    pub tts_meta: TtsMeta,
    pub codec_meta: CodecMeta,
}

pub struct RequestRows {
    pub input_ids: ndarray::Array3<i32>,
    pub attention_mask: ndarray::Array2<i32>,
}

impl ModelBundle {
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let model_dir =
            std::path::absolute(model_dir).context("failed to make model_dir absolute")?;

        let candidates = [
            "browser_poc_manifest.json",
            "MOSS-TTS-Nano-100M-ONNX/browser_poc_manifest.json",
            "MOSS-TTS-Nano-ONNX-CPU/browser_poc_manifest.json",
        ];

        let mut manifest_path = None;
        for candidate in &candidates {
            let path = model_dir.join(candidate);
            if path.is_file() {
                manifest_path = Some(path);
                break;
            }
        }

        let manifest_path = manifest_path.ok_or_else(|| {
            anyhow::anyhow!(
                "manifest not found, tried: {}",
                candidates
                    .iter()
                    .map(|c| model_dir.join(c).display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;

        let manifest_dir = manifest_path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("manifest has no parent"))?
            .to_path_buf();

        let manifest_text = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let manifest: Manifest = serde_json::from_str(&manifest_text)
            .with_context(|| format!("failed to parse {}", manifest_path.display()))?;

        let tts_meta_path =
            Self::resolve_relative_impl(&manifest_dir, &manifest.model_files.tts_meta);
        let codec_meta_path =
            Self::resolve_relative_impl(&manifest_dir, &manifest.model_files.codec_meta);

        let tts_meta_text = std::fs::read_to_string(&tts_meta_path)
            .with_context(|| format!("failed to read {}", tts_meta_path.display()))?;
        let tts_meta: TtsMeta = serde_json::from_str(&tts_meta_text)
            .with_context(|| format!("failed to parse {}", tts_meta_path.display()))?;

        let codec_meta_text = std::fs::read_to_string(&codec_meta_path)
            .with_context(|| format!("failed to read {}", codec_meta_path.display()))?;
        let codec_meta: CodecMeta = serde_json::from_str(&codec_meta_text)
            .with_context(|| format!("failed to parse {}", codec_meta_path.display()))?;

        Ok(Self {
            model_dir,
            manifest_path,
            manifest_dir,
            manifest,
            tts_meta_path,
            codec_meta_path,
            tts_meta,
            codec_meta,
        })
    }

    pub fn resolve_relative(&self, rel: &str) -> PathBuf {
        Self::resolve_relative_impl(&self.manifest_dir, rel)
    }

    fn resolve_relative_impl(manifest_dir: &Path, rel: &str) -> PathBuf {
        let p = manifest_dir.join(rel);
        if p.exists() {
            return p;
        }

        let normalized = rel.replace('\\', "/");
        for (legacy, canonical) in [
            ("MOSS-TTS-Nano-ONNX-CPU", "MOSS-TTS-Nano-100M-ONNX"),
            (
                "MOSS-Audio-Tokenizer-Nano-ONNX-CPU",
                "MOSS-Audio-Tokenizer-Nano-ONNX",
            ),
        ] {
            if format!("/{normalized}/").contains(&format!("/{legacy}/")) {
                let rewritten = manifest_dir.join(rel.replace(legacy, canonical));
                if rewritten.exists() {
                    return rewritten;
                }
            }
        }

        p
    }

    pub fn tts_dir(&self) -> &Path {
        self.tts_meta_path.parent().unwrap_or(Path::new(""))
    }

    pub fn codec_dir(&self) -> &Path {
        self.codec_meta_path.parent().unwrap_or(Path::new(""))
    }

    pub fn build_text_rows(&self, token_ids: &[i32]) -> Vec<Vec<i32>> {
        let row_width = self.manifest.tts_config.n_vq + 1;
        token_ids
            .iter()
            .map(|&token_id| {
                let mut row = vec![self.manifest.tts_config.audio_pad_token_id; row_width];
                row[0] = token_id;
                row
            })
            .collect()
    }

    pub fn build_audio_prefix_rows(
        &self,
        codes: &[Vec<i32>],
        slot_token_id: Option<i32>,
    ) -> Vec<Vec<i32>> {
        let row_width = self.manifest.tts_config.n_vq + 1;
        let slot = slot_token_id.unwrap_or(self.manifest.tts_config.audio_user_slot_token_id);

        codes
            .iter()
            .map(|code_row| {
                let mut row = vec![self.manifest.tts_config.audio_pad_token_id; row_width];
                row[0] = slot;
                for (index, &code) in code_row
                    .iter()
                    .enumerate()
                    .take(self.manifest.tts_config.n_vq)
                {
                    row[index + 1] = code;
                }
                row
            })
            .collect()
    }

    pub fn build_voice_clone_request_rows(
        &self,
        codes: &[Vec<i32>],
        text_token_ids: &[i32],
    ) -> anyhow::Result<RequestRows> {
        let prefix = [
            &self.manifest.prompt_templates.user_prompt_prefix_token_ids[..],
            &[self.manifest.tts_config.audio_start_token_id],
        ]
        .concat();

        let mut suffix = vec![self.manifest.tts_config.audio_end_token_id];
        suffix.extend_from_slice(
            &self
                .manifest
                .prompt_templates
                .user_prompt_after_reference_token_ids,
        );
        suffix.extend_from_slice(text_token_ids);
        suffix.extend_from_slice(
            &self
                .manifest
                .prompt_templates
                .assistant_prompt_prefix_token_ids,
        );
        suffix.push(self.manifest.tts_config.audio_start_token_id);

        let mut rows = self.build_text_rows(&prefix);
        rows.extend(self.build_audio_prefix_rows(codes, None));
        rows.extend(self.build_text_rows(&suffix));

        let t = rows.len();
        let w = self.manifest.tts_config.n_vq + 1;

        let flat: Vec<i32> = rows.into_iter().flatten().collect();
        let input_ids = ndarray::Array3::from_shape_vec((1, t, w), flat)
            .context("failed to create input_ids array")?;

        let attention_mask_flat = vec![1i32; t];
        let attention_mask = ndarray::Array2::from_shape_vec((1, t), attention_mask_flat)
            .context("failed to create attention_mask array")?;

        Ok(RequestRows {
            input_ids,
            attention_mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_manifest() -> Manifest {
        Manifest {
            format_version: 1,
            model_files: ModelFiles {
                tts_meta: "tts.json".to_string(),
                codec_meta: "codec.json".to_string(),
                tokenizer_model: "tokenizer.model".to_string(),
                added_tokens: "added_tokens.json".to_string(),
            },
            tts_config: TtsConfig {
                n_vq: 2,
                audio_pad_token_id: 1024,
                audio_start_token_id: 6,
                audio_end_token_id: 7,
                audio_user_slot_token_id: 8,
                audio_assistant_slot_token_id: 9,
            },
            prompt_templates: PromptTemplates {
                user_prompt_prefix_token_ids: vec![100, 101],
                user_prompt_after_reference_token_ids: vec![200, 201],
                assistant_prompt_prefix_token_ids: vec![300, 301],
            },
            generation_defaults: GenerationDefaults {
                max_new_frames: 375,
                do_sample: true,
                sample_mode: "fixed".to_string(),
                text_temperature: 0.9,
                text_top_p: 1.0,
                text_top_k: 50,
                audio_temperature: 0.9,
                audio_top_p: 0.9,
                audio_top_k: 25,
                audio_repetition_penalty: 1.0,
            },
            default_voice: DefaultVoice {
                voice: "default".to_string(),
                prompt_audio_codes: vec![],
            },
        }
    }

    fn make_test_bundle() -> ModelBundle {
        let manifest = make_test_manifest();
        ModelBundle {
            model_dir: PathBuf::from("/fake"),
            manifest_path: PathBuf::from("/fake/manifest.json"),
            manifest_dir: PathBuf::from("/fake"),
            tts_meta_path: PathBuf::from("/fake/tts.json"),
            codec_meta_path: PathBuf::from("/fake/codec.json"),
            manifest,
            tts_meta: TtsMeta {
                files: TtsFiles {
                    prefill: "prefill.onnx".to_string(),
                    decode_step: "decode.onnx".to_string(),
                    local_decoder: "decoder.onnx".to_string(),
                    local_greedy_frame: None,
                    local_fixed_sampled_frame: None,
                    local_cached_step: None,
                },
                model_config: serde_json::json!({}),
                onnx: serde_json::json!({}),
            },
            codec_meta: CodecMeta {
                files: CodecFiles {
                    encode: "encode.onnx".to_string(),
                    decode_full: "decode_full.onnx".to_string(),
                    decode_step: "decode_step.onnx".to_string(),
                },
                codec_config: CodecConfig {
                    sample_rate: 24000,
                    channels: 1,
                    downsample_rate: 1920,
                    num_quantizers: 16,
                },
                onnx: serde_json::json!({}),
                streaming_decode: serde_json::json!({}),
            },
        }
    }

    #[test]
    fn test_build_text_rows() {
        let bundle = make_test_bundle();
        let token_ids = vec![1, 2, 3];
        let rows = bundle.build_text_rows(&token_ids);

        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], vec![1, 1024, 1024]);
        assert_eq!(rows[1], vec![2, 1024, 1024]);
        assert_eq!(rows[2], vec![3, 1024, 1024]);
    }

    #[test]
    fn test_build_audio_prefix_rows() {
        let bundle = make_test_bundle();
        let codes = vec![vec![10, 20], vec![30, 40]];
        let rows = bundle.build_audio_prefix_rows(&codes, None);

        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec![8, 10, 20]);
        assert_eq!(rows[1], vec![8, 30, 40]);
    }

    #[test]
    fn test_build_audio_prefix_rows_custom_slot() {
        let bundle = make_test_bundle();
        let codes = vec![vec![10, 20]];
        let rows = bundle.build_audio_prefix_rows(&codes, Some(99));

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0], vec![99, 10, 20]);
    }

    #[test]
    fn test_build_voice_clone_request_rows() {
        let bundle = make_test_bundle();
        let codes = vec![vec![5, 6]];
        let text_token_ids = vec![77, 88];

        let result = bundle.build_voice_clone_request_rows(&codes, &text_token_ids);
        assert!(result.is_ok());

        let rows = result.unwrap();
        assert_eq!(rows.input_ids.shape(), &[1, 12, 3]);
        assert_eq!(rows.attention_mask.shape(), &[1, 12]);

        let prefix_rows = bundle.build_text_rows(&[100, 101, 6]);
        assert_eq!(prefix_rows.len(), 3);
    }

    #[test]
    fn test_resolve_relative_alias() {
        use std::env;
        use std::fs;

        let temp_base = env::temp_dir().join("canto_tts_test");
        let manifest_dir = temp_base.join("manifest");
        fs::create_dir_all(&manifest_dir).ok();

        let legacy_dir = manifest_dir.join("MOSS-TTS-Nano-ONNX-CPU");
        fs::create_dir_all(&legacy_dir).ok();

        let canonical_dir = manifest_dir.join("MOSS-TTS-Nano-100M-ONNX");
        fs::create_dir_all(&canonical_dir).ok();

        let canonical_file = canonical_dir.join("model.onnx");
        fs::write(&canonical_file, b"test").ok();

        let bundle = ModelBundle {
            model_dir: temp_base.clone(),
            manifest_path: manifest_dir.join("manifest.json"),
            manifest_dir: manifest_dir.clone(),
            tts_meta_path: PathBuf::new(),
            codec_meta_path: PathBuf::new(),
            manifest: make_test_manifest(),
            tts_meta: TtsMeta {
                files: TtsFiles {
                    prefill: String::new(),
                    decode_step: String::new(),
                    local_decoder: String::new(),
                    local_greedy_frame: None,
                    local_fixed_sampled_frame: None,
                    local_cached_step: None,
                },
                model_config: serde_json::json!({}),
                onnx: serde_json::json!({}),
            },
            codec_meta: CodecMeta {
                files: CodecFiles {
                    encode: String::new(),
                    decode_full: String::new(),
                    decode_step: String::new(),
                },
                codec_config: CodecConfig {
                    sample_rate: 24000,
                    channels: 1,
                    downsample_rate: 1920,
                    num_quantizers: 16,
                },
                onnx: serde_json::json!({}),
                streaming_decode: serde_json::json!({}),
            },
        };

        let rel = "MOSS-TTS-Nano-ONNX-CPU/model.onnx";
        let resolved = bundle.resolve_relative(rel);

        assert!(resolved.exists());
        assert!(resolved
            .to_string_lossy()
            .contains("MOSS-TTS-Nano-100M-ONNX"));

        fs::remove_dir_all(&temp_base).ok();
    }
}
