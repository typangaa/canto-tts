//! Spike: load ONNX graphs from a bundle with ort 2.0.0-rc.15 and replay captured
//! reference inputs, comparing outputs against .npy references.
//!
//! Usage: spike_ort <bundle_dir> <ref_dir>

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context};
use ndarray::ArrayD;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionInputValue};
use ort::value::Tensor;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: spike_ort <bundle_dir> <ref_dir>");
        std::process::exit(2);
    }
    let bundle_dir = PathBuf::from(&args[1]);
    let ref_dir = PathBuf::from(&args[2]);

    // ------------------------------------------------------------------
    // Step 1: load every .onnx graph found under bundle_dir.
    // ------------------------------------------------------------------
    let env = ort::init().build()?;

    let mut onnx_files = Vec::new();
    collect_onnx_files(&bundle_dir, &mut onnx_files)?;
    onnx_files.sort();

    let mut sessions: HashMap<String, Session> = HashMap::new();
    let mut loads_ok = 0usize;
    let mut load_fail = 0usize;

    let total_start = Instant::now();
    for path in &onnx_files {
        let file_name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let start = Instant::now();
        match Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(path)
        {
            Ok(session) => {
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                let inputs: Vec<_> = session.inputs().iter().collect();
                let outputs: Vec<_> = session.outputs().iter().collect();
                println!(
                    "LOAD {} {:.2} ms  inputs={} outputs={}",
                    file_name,
                    ms,
                    inputs.len(),
                    outputs.len()
                );
                for i in &inputs {
                    println!("  in  {} {:?}", i.name(), i.dtype());
                }
                for o in &outputs {
                    println!("  out {} {:?}", o.name(), o.dtype());
                }
                sessions.insert(file_name, session);
                loads_ok += 1;
            }
            Err(e) => {
                println!("LOAD-FAIL {}: {}", file_name, e);
                load_fail += 1;
            }
        }
    }
    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    println!("TOTAL LOAD {:.2} ms", total_ms);

    // ------------------------------------------------------------------
    // Step 2: replay captured references from ref_dir/meta.json.
    // ------------------------------------------------------------------
    let meta_path = ref_dir.join("meta.json");
    let meta_text = std::fs::read_to_string(&meta_path)
        .with_context(|| format!("reading {}", meta_path.display()))?;
    let meta: serde_json::Value = serde_json::from_str(&meta_text)?;
    let captures = meta
        .get("captures")
        .context("meta.json has no 'captures' object")?;

    let mut outputs_pass = 0usize;
    let mut outputs_fail = 0usize;

    for tag in ["prefill", "decode_step"] {
        let capture = match captures.get(tag) {
            Some(c) => c,
            None => {
                println!("SKIP {}: not present in meta.json", tag);
                continue;
            }
        };
        let session_file = capture["session_file"]
            .as_str()
            .with_context(|| format!("captures.{}.session_file missing", tag))?;
        let session = sessions
            .get_mut(session_file)
            .with_context(|| format!("no loaded session for '{}'", session_file))?;

        let mut feeds: Vec<(Cow<str>, SessionInputValue)> = Vec::new();
        for input in capture["inputs"]
            .as_array()
            .context("inputs must be an array")?
        {
            let name = input["name"]
                .as_str()
                .with_context(|| format!("{}.inputs[].name missing", tag))?;
            let dtype = input["dtype"].as_str().unwrap_or("");
            let file = ref_dir.join(input["file"].as_str().context("inputs[].file missing")?);
            match dtype {
                "int32" => {
                    let a: ArrayD<i32> = ndarray_npy::read_npy(&file)?;
                    feeds.push((name.into(), Tensor::from_array(a)?.into()));
                }
                "float32" => {
                    let a: ArrayD<f32> = ndarray_npy::read_npy(&file)?;
                    feeds.push((name.into(), Tensor::from_array(a)?.into()));
                }
                other => bail!("unsupported dtype '{}' for input '{}'", other, name),
            }
        }

        let start = Instant::now();
        let outs = session.run(feeds)?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        println!("RUN {} {:.2} ms", tag, ms);

        for output in capture["outputs"]
            .as_array()
            .context("outputs must be an array")?
        {
            let name = output["name"]
                .as_str()
                .with_context(|| format!("{}.outputs[].name missing", tag))?;
            let dtype = output["dtype"].as_str().unwrap_or("");
            let file = ref_dir.join(output["file"].as_str().context("outputs[].file missing")?);
            let got = outs[name].view();

            let (shape_ok, max_abs_diff, shape_dbg) = match dtype {
                "int32" => {
                    let want: ArrayD<i32> = ndarray_npy::read_npy(&file)?;
                    let got_a = got.try_extract_array::<i32>()?;
                    let (ok, d) = compare_i32(&want, &got_a);
                    (ok, d, format!("{:?}", want.shape()))
                }
                "float32" => {
                    let want: ArrayD<f32> = ndarray_npy::read_npy(&file)?;
                    let got_a = got.try_extract_array::<f32>()?;
                    let (ok, d) = compare_f32(&want, &got_a);
                    (ok, d, format!("{:?}", want.shape()))
                }
                other => bail!("unsupported dtype '{}' for output '{}'", other, name),
            };

            if !shape_ok {
                println!("SHAPE-MISMATCH {} {}", tag, name);
            }
            let pass = shape_ok && max_abs_diff < 1e-3;
            if pass {
                outputs_pass += 1;
            } else {
                outputs_fail += 1;
            }
            println!(
                "  {} {} shape={} max_abs_diff={:e} {}",
                tag,
                name,
                shape_dbg,
                max_abs_diff,
                if pass { "PASS" } else { "FAIL" }
            );
        }
    }

    println!(
        "SUMMARY loads_ok={} load_fail={} outputs_pass={} outputs_fail={}",
        loads_ok, load_fail, outputs_pass, outputs_fail
    );
    if load_fail > 0 || outputs_fail > 0 {
        std::process::exit(1);
    }
    Ok(())
}

/// Recursively collect every file ending in `.onnx` under `dir`.
fn collect_onnx_files(dir: &Path, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_onnx_files(&path, out)?;
        } else if path.extension().map(|e| e == "onnx").unwrap_or(false) {
            out.push(path);
        }
    }
    Ok(())
}

/// Compare reference and produced arrays. Returns (shapes_equal, max_abs_diff as f64).
/// If shapes differ, the diff is computed over the common prefix of elements.
fn compare_i32(want: &ArrayD<i32>, got: &ndarray::ArrayViewD<i32>) -> (bool, f64) {
    let shape_ok = want.shape() == got.shape();
    let mut max_abs_diff = 0.0f64;
    for (w, g) in want.iter().zip(got.iter()) {
        let d = (*w as f64 - *g as f64).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
    }
    (shape_ok, max_abs_diff)
}

fn compare_f32(want: &ArrayD<f32>, got: &ndarray::ArrayViewD<f32>) -> (bool, f64) {
    let shape_ok = want.shape() == got.shape();
    let mut max_abs_diff = 0.0f64;
    for (w, g) in want.iter().zip(got.iter()) {
        let d = (*w as f64 - *g as f64).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
    }
    (shape_ok, max_abs_diff)
}
