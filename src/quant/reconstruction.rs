//! Calibration-based projection reconstruction with explicit train/tune/test
//! splits. These affine corrections are not full transformer-layer retraining.
use super::{
    calibration,
    vector::{self, Frame},
    vector_archive::Archive,
};
use crate::{
    backend::{cuda::reference::ReferenceEngine, CudaDevice},
    loader::gguf::GgufModel,
    model::weights::{ModelWeights, QuantizedMatrix, Qwen35AttentionWeights},
};
use serde::Serialize;
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::Write,
    path::Path,
    sync::Arc,
};
#[derive(Debug, Serialize)]
pub struct FitReport {
    pub train_samples: usize,
    pub tune_samples: usize,
    pub held_out_samples: usize,
    pub corrected_rows: usize,
    pub held_out_raw_squared_error: f64,
    pub held_out_corrected_squared_error: f64,
    pub held_out_reference_energy: f64,
    pub held_out_raw_relative_error: f64,
    pub held_out_corrected_relative_error: f64,
}
pub fn fit_affine(
    predicted: &[Vec<f32>],
    expected: &[Vec<f32>],
) -> Result<(Vec<f32>, Vec<f32>, FitReport), String> {
    if predicted.len() != expected.len() || predicted.len() < 8 {
        return Err("reconstruction requires at least 8 matched samples".into());
    }
    let rows = expected[0].len();
    if rows == 0
        || predicted
            .iter()
            .chain(expected)
            .any(|v| v.len() != rows || v.iter().any(|x| !x.is_finite()))
    {
        return Err("invalid reconstruction sample shape/value".into());
    }
    let train = predicted.len() / 2;
    let tune = (predicted.len() - train) / 2;
    let test = train + tune;
    let mut gains = vec![1.0f32; rows];
    let mut biases = vec![0.0f32; rows];
    let mut selected = 0;
    let mut raw_error = 0.0;
    let mut corrected = 0.0;
    let mut energy = 0.0;
    for row in 0..rows {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for i in 0..train {
            let x = predicted[i][row] as f64;
            let y = expected[i][row] as f64;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        let variance = (sxx - sx * sx / train as f64).max(0.0);
        let covariance = sxy - sx * sy / train as f64;
        let ridge = variance * 0.01 + 1e-10;
        let gain = ((covariance + ridge) / (variance + ridge)).clamp(0.25, 4.0) as f32;
        let bias = (sy / train as f64 - gain as f64 * sx / train as f64) as f32;
        let mut before = 0.0;
        let mut after = 0.0;
        for i in train..test {
            let x = predicted[i][row];
            let y = expected[i][row];
            before += (x as f64 - y as f64).powi(2);
            after += (x.mul_add(gain, bias) as f64 - y as f64).powi(2);
        }
        if after < before * 0.99 {
            gains[row] = gain;
            biases[row] = bias;
            selected += 1;
        }
        for i in test..predicted.len() {
            let x = predicted[i][row];
            let y = expected[i][row];
            raw_error += (x as f64 - y as f64).powi(2);
            corrected += (x.mul_add(gains[row], biases[row]) as f64 - y as f64).powi(2);
            energy += (y as f64).powi(2);
        }
    }
    let report = FitReport {
        train_samples: train,
        tune_samples: tune,
        held_out_samples: predicted.len() - test,
        corrected_rows: selected,
        held_out_raw_squared_error: raw_error,
        held_out_corrected_squared_error: corrected,
        held_out_reference_energy: energy,
        held_out_raw_relative_error: raw_error / energy.max(1e-30),
        held_out_corrected_relative_error: corrected / energy.max(1e-30),
    };
    Ok((gains, biases, report))
}
pub fn matrices<'a>(weights: &ModelWeights<'a>) -> HashMap<&'a str, QuantizedMatrix<'a>> {
    let mut map = HashMap::new();
    let mut add = |m: QuantizedMatrix<'a>| {
        if let QuantizedMatrix::PTQ1(p) = m {
            map.insert(p.name, m);
        }
    };
    add(weights.output);
    add(weights.token_embedding);
    for l in &weights.qwen35_layers {
        add(l.gate);
        add(l.up);
        add(l.down);
        match l.attention {
            Qwen35AttentionWeights::Full {
                q, k, v, output, ..
            } => {
                add(q);
                add(k);
                add(v);
                add(output)
            }
            Qwen35AttentionWeights::Recurrent { qkv, z, output, .. } => {
                add(qkv);
                add(z);
                add(output)
            }
        }
    }
    map
}
fn align(n: u64) -> Result<u64, String> {
    n.checked_add(255)
        .map(|v| v & !255)
        .ok_or_else(|| "archive alignment overflow".into())
}
fn zeros(file: &mut File, n: u64) -> std::io::Result<()> {
    let mut left = n;
    let zero = [0u8; 256];
    while left > 0 {
        let k = left.min(256) as usize;
        file.write_all(&zero[..k])?;
        left -= k as u64;
    }
    Ok(())
}
pub fn reconstruct(
    source_path: &Path,
    archive_path: &Path,
    calibration_dir: &Path,
    output: &Path,
    budget: u64,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    super::validate_model_budget(budget)?;
    let source = File::open(source_path)?;
    // SAFETY: immutable source remains mapped for all tensor/metadata borrows.
    let mmap = unsafe { memmap2::Mmap::map(&source)? };
    let model = GgufModel::parse(&mmap)?;
    let archive = Archive::load(archive_path, &model)?;
    if output.exists() {
        return Err("reconstruction output already exists".into());
    }
    let layers = model
        .metadata_value("qwen35.block_count")
        .and_then(|v| v.as_u64())
        .ok_or("missing block count")? as usize;
    let weights = ModelWeights::from_gguf(&model, layers)?;
    let matrices = matrices(&weights);
    let header = model.tensor_data_offset() as u64;
    let directory = 64 + header;
    let start = align(directory + model.tensors().len() as u64 * 32)?;
    let mut total = start;
    let mut entries = Vec::new();
    for (i, t) in model.tensors().iter().enumerate() {
        let (data, encoded) = archive.tensor_payload(i);
        let len = if encoded {
            vector::affine_frame_size(data)? as u64
        } else {
            data.len() as u64
        };
        total = align(total)?;
        entries.push((total, len, encoded));
        total = total
            .checked_add(len)
            .ok_or("reconstruction size overflow")?;
        if encoded && !calibration_dir.join(format!("{}.cal", t.name)).exists() {
            return Err(format!("missing original activation calibration for {}", t.name).into());
        }
    }
    if total > budget {
        return Err(format!(
            "complete reconstructed archive needs {total} bytes, above budget {budget}"
        )
        .into());
    }
    let device = Arc::new(CudaDevice::init().ok_or("reconstruction requires native CUDA")?);
    let engine = ReferenceEngine::upload(device, &weights, None, Some(&archive))?;
    if engine.resident_layers != layers {
        return Err("reconstruction requires all compressed layer projections resident".into());
    }
    let temporary = output.with_extension("svq.partial");
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        out.write_all(b"SPARKVQM")?;
        out.write_all(&1u32.to_le_bytes())?;
        out.write_all(&(entries.len() as u32).to_le_bytes())?;
        for n in [header, directory, start, total, 0, 0] {
            out.write_all(&n.to_le_bytes())?
        }
        out.write_all(&mmap[..header as usize])?;
        for (i, &(at, len, encoded)) in entries.iter().enumerate() {
            for n in [i as u64, at, len, u64::from(encoded)] {
                out.write_all(&n.to_le_bytes())?
            }
        }
        let mut cursor = directory + entries.len() as u64 * 32;
        let mut reports = Vec::new();
        for (i, (t, &(at, len, encoded))) in model.tensors().iter().zip(&entries).enumerate() {
            zeros(&mut out, at - cursor)?;
            let (data, _) = archive.tensor_payload(i);
            if encoded {
                eprintln!("reconstructing {}", t.name);
                let samples = calibration::load(&calibration_dir.join(format!("{}.cal", t.name)))?;
                let matrix = matrices
                    .get(t.name)
                    .ok_or("missing native projection binding")?;
                if samples.cols != matrix.cols() || samples.rows != matrix.rows() {
                    return Err("calibration matrix identity/shape mismatch".into());
                }
                let mut predictions = Vec::new();
                let mut targets = Vec::new();
                for (input, target) in samples.records {
                    let mut prediction = vec![0.0; samples.rows];
                    engine
                        .gemv(matrix, &input, &mut prediction)
                        .ok_or("calibration projection not resident")??;
                    predictions.push(prediction);
                    targets.push(target);
                }
                let (gains, biases, report) = fit_affine(&predictions, &targets)?;
                let bytes = vector::affine_frame(data, &gains, &biases)?;
                if bytes.len() as u64 != len {
                    return Err("reconstructed frame size mismatch".into());
                }
                out.write_all(&bytes)?;
                reports.push(serde_json::json!({"name":t.name,"fit":report}));
            } else {
                out.write_all(data)?
            }
            cursor = at + len;
        }
        out.sync_all()?;
        fs::hard_link(&temporary, output)?;
        Ok(
            serde_json::json!({"file":output,"complete_bytes":total,"fits_3GB":total<=3_000_000_000,"method":"per-projection affine reconstruction from original native activations; ridge gain/bias with train/tune/held-out split; not full nonlinear layer retraining","tensors":reports,"quality_status":"full-model held-out logits must be evaluated separately"}),
        )
    })();
    drop(out);
    let _ = fs::remove_file(&temporary);
    result
}
/// Spend a strict complete-file budget on measured higher-precision candidates.
/// Sensitivity here is a projection-output proxy measured on original native
/// activations; full-model validation remains separate and mandatory.
pub fn refine(
    source_path: &Path,
    archive_path: &Path,
    calibration_dir: &Path,
    fit_report: &Path,
    output: &Path,
    budget: u64,
    probe_count: usize,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    super::validate_model_budget(budget)?;
    if output.exists() {
        return Err("output already exists".into());
    }
    if probe_count == 0 {
        return Err("probe count must be positive".into());
    }
    let file = File::open(source_path)?;
    // SAFETY: original source is immutable and outlives all tensor borrows.
    let mmap = unsafe { memmap2::Mmap::map(&file)? };
    let model = GgufModel::parse(&mmap)?;
    let archive = Archive::load(archive_path, &model)?;
    let layers = model
        .metadata_value("qwen35.block_count")
        .and_then(|v| v.as_u64())
        .ok_or("missing block count")? as usize;
    let weights = ModelWeights::from_gguf(&model, layers)?;
    let matrices = matrices(&weights);
    let report: serde_json::Value = serde_json::from_reader(File::open(fit_report)?)?;
    if report["file"].as_str() != archive_path.to_str() {
        return Err("reconstruction report belongs to another archive".into());
    }
    let mut rows: Vec<_> = report["tensors"]
        .as_array()
        .ok_or("missing tensor reconstruction scores")?
        .iter()
        .collect();
    rows.sort_by(|a, b| {
        b["fit"]["held_out_corrected_relative_error"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(
                &a["fit"]["held_out_corrected_relative_error"]
                    .as_f64()
                    .unwrap_or(0.0),
            )
    });
    let device = Arc::new(CudaDevice::init().ok_or("mixed precision probing requires CUDA")?);
    let kernel = crate::backend::cuda::vector::VectorKernel::new(device)?;
    // Keep only one candidate on the heap. A full 400-projection sweep would
    // otherwise retain several GB of candidate frames alongside model mappings.
    let spool = CandidateSpool::new(output)?;
    let mut trained = Vec::new();
    let mut choices = Vec::new();
    let mut reports = Vec::new();
    for row in rows.into_iter().take(probe_count) {
        let name = row["name"].as_str().ok_or("missing tensor name")?;
        let matrix = matrices.get(name).ok_or("missing native matrix")?;
        let old = archive.frame_bytes(name).ok_or("missing vector frame")?;
        if Frame::parse(old)?.bits >= 6 {
            continue;
        }
        eprintln!("probing larger codebook for {name}");
        let samples = calibration::load(&calibration_dir.join(format!("{name}.cal")))?;
        let (raw, training) =
            vector::train(matrix.raw_bytes(), matrix.rows(), matrix.cols(), 6, 10)?;
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        for (mut input, target) in samples.records {
            if let QuantizedMatrix::PTQ1(m) = matrix {
                if let Some(rotation) = m.rotation.filter(|r| !r.inverse) {
                    rotation.apply(&mut input)?
                }
            }
            inputs.push(input);
            targets.push(target);
        }
        let predictions = kernel.project_samples(&raw, &inputs)?;
        let (gains, biases, fit) = fit_affine(&predictions, &targets)?;
        let candidate = vector::affine_frame(&raw, &gains, &biases)?;
        let cost = align(candidate.len() as u64)?
            .checked_sub(align(old.len() as u64)?)
            .ok_or("higher precision candidate unexpectedly shrank")?;
        let old_error = row["fit"]["held_out_corrected_relative_error"]
            .as_f64()
            .ok_or("missing measured distortion")?;
        choices.push(super::budget::TensorChoices {
            sensitivity: 1.0,
            protect_lossless: false,
            candidates: vec![
                super::budget::Candidate {
                    bytes: 0,
                    distortion: old_error,
                    lossless: false,
                },
                super::budget::Candidate {
                    bytes: cost,
                    distortion: fit.held_out_corrected_relative_error,
                    lossless: false,
                },
            ],
        });
        reports.push(serde_json::json!({"name":name,"extra_aligned_bytes":cost,"old_measured_projection_relative_error":old_error,"candidate_training":training,"candidate_fit":fit}));
        let path = spool.0.join(format!("{}.vq", trained.len()));
        fs::write(&path, &candidate)?;
        trained.push((name.to_owned(), path));
    }
    let base = fs::metadata(archive_path)?.len();
    let allocation = super::budget::allocate(&choices, budget, base, 200_000)?;
    let mut replacements = HashMap::new();
    let mut selected = Vec::new();
    for (i, choice) in allocation.choices.iter().enumerate() {
        if *choice == 1 {
            selected.push(trained[i].0.clone());
            let file = File::open(&trained[i].1)?;
            // SAFETY: owned spool files are immutable and kept alive through
            // archive publication. Mappings avoid holding all frames on heap.
            let mmap = unsafe { memmap2::Mmap::map(&file)? };
            replacements.insert(trained[i].0.clone(), mmap);
        }
    }
    let size = super::vector_archive::rewrite(
        &model,
        &mmap[..model.tensor_data_offset()],
        &archive,
        &replacements,
        output,
        budget,
    )?;
    Ok(
        serde_json::json!({"file":output,"complete_bytes":size,"fits_3GB":size<=super::PREFERRED_MODEL_BYTES,"budget_bytes":budget,"fits_budget":size<=budget,"base_bytes":base,"planned_upper_bound_bytes":allocation.bytes,"selected_higher_precision_tensors":selected,"measured_projection_distortion_objective":allocation.distortion,"allocation":"exact discrete Pareto search over measured 5/6-bit candidate projection distortions; all other tensors and protected originals remain fixed","probes":reports,"quality_status":"allocation calibration scores are not full-model quality; evaluate held-out model logits separately"}),
    )
}

struct CandidateSpool(std::path::PathBuf);
impl CandidateSpool {
    fn new(output: &Path) -> Result<Self, std::io::Error> {
        let path = output.with_extension(format!("candidates.{}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for CandidateSpool {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_fit_recovers_measured_operator_on_unseen_samples() {
        let x: Vec<Vec<f32>> = (0..20)
            .map(|i| vec![i as f32 - 10.0, (i % 7) as f32])
            .collect();
        let y: Vec<Vec<f32>> = x
            .iter()
            .map(|v| vec![v[0] * 1.5 + 0.4, v[1] * 0.75 - 2.0])
            .collect();
        let (g, b, r) = fit_affine(&x, &y).unwrap();
        assert!((g[0] - 1.5).abs() < 0.01);
        assert!((b[1] + 2.0).abs() < 0.02);
        assert!(r.held_out_corrected_squared_error < r.held_out_raw_squared_error * 0.001);
        assert_eq!(r.held_out_samples, 5);
    }
}
