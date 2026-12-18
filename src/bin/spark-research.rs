//! Offline model audit/conversion. Never initializes a CUDA context or tokenizer.
use memmap2::Mmap;
use serde_json::{json, Value};
use spark::{
    loader::gguf::GgufModel,
    quant::{analysis::analyze_ptq1, sq0_8},
};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    path::Path,
};

fn mapped(file: &File) -> io::Result<Mmap> {
    // SAFETY: read-only mapping; caller must not mutate the model file during
    // this command. The File and mapping outlive all borrowed tensor views.
    unsafe { Mmap::map(file) }
}
fn metadata(model: &GgufModel<'_>) -> Value {
    let mut out = serde_json::Map::new();
    for entry in model.metadata() {
        let v = entry.value;
        let value = if let Some(s) = v.as_str() {
            json!(s)
        } else if let Some(n) = v.as_u64() {
            json!(n)
        } else if let Some(n) = v.as_f32() {
            json!(n)
        } else if let Some(b) = v.as_bool() {
            json!(b)
        } else if v.type_code() == 9 && v.raw_bytes().len() >= 12 {
            let b = v.raw_bytes();
            let count = u64::from_le_bytes(b[4..12].try_into().unwrap());
            json!({"elements":count,"element_type":u32::from_le_bytes(b[..4].try_into().unwrap()),"metadata_bytes":b.len()})
        } else {
            json!({"type":v.type_name(),"metadata_bytes":v.raw_bytes().len()})
        };
        out.insert(entry.key.into(), value);
    }
    Value::Object(out)
}
fn meta_u64(m: &GgufModel<'_>, key: &str) -> Result<u64, Box<dyn std::error::Error>> {
    m.metadata_value(key)
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("missing {key}").into())
}
fn context_costs(model: &GgufModel<'_>) -> Result<Value, Box<dyn std::error::Error>> {
    if model
        .metadata_value("general.architecture")
        .and_then(|v| v.as_str())
        != Some("qwen35")
    {
        return Ok(Value::Null);
    }
    let layers = meta_u64(model, "qwen35.block_count")?;
    let full = (0..layers)
        .filter(|i| model.tensor(&format!("blk.{i}.attn_k.weight")).is_some())
        .count() as u64;
    let recurrent = (0..layers)
        .filter(|i| model.tensor(&format!("blk.{i}.ssm_out.weight")).is_some())
        .count() as u64;
    if full + recurrent != layers {
        return Err("cannot derive attention layout from tensor names".into());
    }
    let get = |s: &str| meta_u64(model, &format!("qwen35.{s}"));
    let width = get("attention.head_count_kv")?
        .checked_mul(get("attention.key_length")?)
        .ok_or("KV overflow")?;
    let inner = get("ssm.inner_size")?;
    let heads = get("ssm.time_step_rank")?;
    if heads == 0 || !inner.is_multiple_of(heads) {
        return Err("invalid recurrent value dimensions".into());
    }
    let state = recurrent
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(inner / heads))
        .and_then(|v| v.checked_mul(get("ssm.state_size").ok()?))
        .and_then(|v| v.checked_mul(4))
        .ok_or("state overflow")?;
    let channels = get("ssm.group_count")?
        .checked_mul(get("ssm.state_size")?)
        .and_then(|v| v.checked_mul(2))
        .and_then(|v| v.checked_add(inner))
        .ok_or("convolution overflow")?;
    let conv = get("ssm.conv_kernel")?
        .checked_sub(1)
        .and_then(|v| v.checked_mul(channels))
        .and_then(|v| v.checked_mul(recurrent))
        .and_then(|v| v.checked_mul(4))
        .ok_or("convolution overflow")?;
    let mut contexts = Vec::new();
    for n in [512u64, 2048, 8192, 32768, 65536, 131072, 262144] {
        let elements = full
            .checked_mul(n)
            .and_then(|v| v.checked_mul(width))
            .and_then(|v| v.checked_mul(2))
            .ok_or("KV overflow")?;
        let f32_bytes = elements.checked_mul(4).ok_or("KV overflow")?;
        let f16_bytes = elements.checked_mul(2).ok_or("KV overflow")?;
        let q4_bytes = elements
            .checked_div(32)
            .and_then(|v| v.checked_mul(18))
            .ok_or("KV overflow")?;
        contexts.push(json!({"tokens":n,"f32_kv_bytes":f32_bytes,"f16_kv_bytes":f16_bytes,"q4_0_kv_bytes":q4_bytes}));
    }
    Ok(
        json!({"full_attention_layers":full,"recurrent_layers":recurrent,"f32_recurrent_state_bytes":state,"f32_convolution_state_bytes":conv,"contexts":contexts,"note":"KV costs are layouts, not quality or performance measurements. Allocator, page tables, staging buffers and activations are additional."}),
    )
}
fn audit(path: &str, options: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut object_size = None;
    let mut scan = false;
    let mut args = options.iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--object-bytes" => {
                object_size = Some(args.next().ok_or("missing object length")?.parse::<u64>()?)
            }
            "--scan" => scan = true,
            _ => return Err(format!("unknown audit option {a}").into()),
        }
    }
    let file = File::open(path)?;
    let mmap = mapped(&file)?;
    let model = GgufModel::parse(&mmap)?;
    let size = object_size.unwrap_or(mmap.len() as u64);
    if size < mmap.len() as u64 {
        return Err("object length is shorter than mapped file".into());
    }
    if scan && size != mmap.len() as u64 {
        return Err("distribution scan requires the complete model".into());
    }
    let payload = model.validate_tensor_layout(size)?;
    let mut tensors = Vec::new();
    let mut sq_payload = 0u64;
    let mut ternary = 0u64;
    for t in model.tensors() {
        let elements = t.elements()?;
        let bytes = t.storage_bytes()?;
        let mut row = json!({"name":t.name,"dimensions":t.dimensions,"ggml_type":t.ggml_type,"elements":elements,"payload_bytes":bytes,"relative_offset":t.offset});
        if scan && t.ggml_type == 143 {
            eprintln!("scanning {} ({bytes} bytes)", t.name);
            let raw = model.tensor_bytes(t, usize::try_from(bytes)?)?;
            row["distribution"] = serde_json::to_value(analyze_ptq1(raw)?)?;
            let sq = sq0_8::encoded_size(
                raw,
                usize::try_from(*t.dimensions.get(1).ok_or("PTQ tensor is not rank 2")?)?,
                usize::try_from(t.dimensions[0])?,
            )?;
            row["sq0_8_lossless_frame_bytes"] = json!(sq);
            sq_payload = sq_payload.checked_add(sq).ok_or("SQ payload overflow")?;
        } else {
            sq_payload = sq_payload.checked_add(bytes).ok_or("SQ payload overflow")?;
        }
        if t.ggml_type == 143 {
            ternary += elements;
        }
        tensors.push(row);
    }
    let n = model.tensors().len() as u64;
    // The model container keeps the original GGUF header and a 32-byte entry
    // per tensor. Frame and copy payloads are individually 256-byte aligned.
    let container_start = align(64 + model.tensor_data_offset() as u64 + n * 32, 256)?;
    let mut complete_sq = container_start;
    for t in &tensors {
        let bytes = t
            .get("sq0_8_lossless_frame_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(t["payload_bytes"].as_u64().unwrap());
        complete_sq = align(complete_sq, 256)?
            .checked_add(bytes)
            .ok_or("SQ size overflow")?;
    }
    let report = json!({"schema_version":1,"file":path,"mapped_bytes":mmap.len(),"object_bytes":size,
        "metadata_only":size != mmap.len() as u64,"tensor_count":n,"tensor_payload_bytes":payload,
        "gguf_header_bytes":model.tensor_data_offset(),"padding_and_trailing_bytes":size - model.tensor_data_offset() as u64 - payload,
        "ternary_weights":ternary,"target_weight_budget_bytes":3_000_000_000u64,
        "target_bits_per_ternary_weight_before_other_tensors":if ternary > 0 { Some(24e9 / ternary as f64) } else {None},
        "sq0_8_lossless_complete_bytes":if scan {Some(complete_sq)}else{None},
        "metadata":metadata(&model),"cache_layout_costs":context_costs(&model)?,"tensors":tensors,
        "entropy_interpretation":"Empirical marginal and adjacent conditional entropies describe the measured source, not a universal lossless lower bound. Scale, format, metadata and alignment bytes must be added. No model quality or throughput is implied."});
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}
fn align(n: u64, a: u64) -> Result<u64, Box<dyn std::error::Error>> {
    n.checked_add(a - 1)
        .map(|v| v & !(a - 1))
        .ok_or_else(|| "alignment overflow".into())
}
fn zeros(out: &mut impl Write, n: u64) -> io::Result<()> {
    let zero = [0u8; 256];
    let mut n = n;
    while n != 0 {
        let k = n.min(256) as usize;
        out.write_all(&zero[..k])?;
        n -= k as u64;
    }
    Ok(())
}
fn pack(input: &str, output: &str, budget: Option<u64>) -> Result<(), Box<dyn std::error::Error>> {
    let source = File::open(input)?;
    let mmap = mapped(&source)?;
    let model = GgufModel::parse(&mmap)?;
    model.validate_tensor_layout(mmap.len() as u64)?;
    if Path::new(output).exists() {
        return Err("output already exists".into());
    }
    let header_size = model.tensor_data_offset() as u64;
    let directory = 64 + header_size;
    let start = align(directory + model.tensors().len() as u64 * 32, 256)?;
    let mut cursor = start;
    let mut entries = Vec::new();
    for t in model.tensors() {
        let raw = model.tensor_bytes(t, usize::try_from(t.storage_bytes()?)?)?;
        let size = if t.ggml_type == 143 {
            if t.dimensions.len() != 2 {
                return Err("PTQ1 packing requires rank 2".into());
            }
            sq0_8::encoded_size(
                raw,
                usize::try_from(t.dimensions[1])?,
                usize::try_from(t.dimensions[0])?,
            )?
        } else {
            raw.len() as u64
        };
        cursor = align(cursor, 256)?;
        entries.push((cursor, size, t.ggml_type == 143));
        cursor = cursor.checked_add(size).ok_or("container overflow")?;
    }
    if budget.is_some_and(|b| cursor > b) {
        return Err(format!(
            "lossless SQ0_8 needs {cursor} complete bytes, above budget {}; no file written",
            budget.unwrap()
        )
        .into());
    }
    let temp = format!("{output}.partial");
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        let mut out = BufWriter::new(file);
        out.write_all(b"SPARKSQM")?;
        out.write_all(&1u32.to_le_bytes())?;
        out.write_all(&u32::try_from(entries.len())?.to_le_bytes())?;
        for n in [header_size, directory, start, cursor, 0, 0] {
            out.write_all(&n.to_le_bytes())?;
        }
        out.write_all(&mmap[..header_size as usize])?;
        for (i, &(offset, bytes, encoded)) in entries.iter().enumerate() {
            for n in [i as u64, offset, bytes, u64::from(encoded)] {
                out.write_all(&n.to_le_bytes())?;
            }
        }
        let mut position = directory + entries.len() as u64 * 32;
        for (t, &(offset, bytes, encoded)) in model.tensors().iter().zip(&entries) {
            zeros(&mut out, offset - position)?;
            let raw = model.tensor_bytes(t, usize::try_from(t.storage_bytes()?)?)?;
            if encoded {
                let actual = sq0_8::write_frame(
                    &mut out,
                    raw,
                    usize::try_from(t.dimensions[1])?,
                    usize::try_from(t.dimensions[0])?,
                )?;
                if actual != bytes {
                    return Err("source changed during conversion".into());
                }
            } else {
                out.write_all(raw)?;
            }
            position = offset + bytes;
        }
        out.flush()?;
        out.get_ref().sync_all()?;
        // Hard-link publication fails if destination appeared during conversion;
        // it never overwrites an existing model or the source.
        fs::hard_link(&temp, output)?;
        Ok(())
    })();
    let _ = fs::remove_file(&temp);
    result?;
    println!(
        "{}",
        json!({"output":output,"complete_bytes":cursor,"lossless":true,"inference_integrated":false})
    );
    Ok(())
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("check-gpu") if a.len() == 3 => {
            let file = File::open(&a[1])?; let mmap = mapped(&file)?;
            let model = GgufModel::parse(&mmap)?;
            model.validate_tensor_layout(mmap.len() as u64)?;
            let tensor = model.tensor(&a[2]).ok_or("tensor not found")?;
            if tensor.ggml_type != 143 || tensor.dimensions.len() != 2 { return Err("check-gpu requires a rank-2 PTQ1 tensor".into()); }
            let rows = usize::try_from(tensor.dimensions[1])?;
            let cols = usize::try_from(tensor.dimensions[0])?;
            let raw = model.tensor_bytes(tensor, usize::try_from(tensor.storage_bytes()?)?)?;
            let mut encoded = Vec::new(); sq0_8::write_frame(&mut encoded, raw, rows, cols)?;
            let frame = sq0_8::Frame::parse(&encoded)?; frame.verify_ptq1(raw)?;
            let input: Vec<f32> = (0..cols).map(|i| ((i % 97) as f32 - 48.0) / 49.0).collect();
            let blocks: Vec<_> = raw.as_chunks::<28>().0.iter().map(|b| spark::quant::analysis::block_from_bytes(b)).collect::<Result<_,_>>()?;
            let mut expected = vec![0.0; rows];
            spark::kernel::ternary::gemv_ptq1_0(&blocks, &input, &mut expected, cols / 128);
            let device = std::sync::Arc::new(spark::backend::CudaDevice::init().ok_or("CUDA unavailable")?);
            let name = device.name.clone();
            let mut gpu = spark::backend::cuda::sq0_8::CudaSqMatrix::upload(device, &encoded, 64 * 1024 * 1024)?;
            let mut actual = vec![0.0; rows]; gpu.gemv(&input, &mut actual)?;
            let mut max_absolute = 0.0f64; let mut max_normalized = 0.0f64;
            for (&got, &want) in actual.iter().zip(&expected) {
                if !got.is_finite() { return Err("GPU produced nonfinite output".into()); }
                let error = (got as f64 - want as f64).abs();
                max_absolute = max_absolute.max(error);
                max_normalized = max_normalized.max(error / (want as f64).abs().max(1.0));
            }
            if max_normalized > 5e-4 { return Err(format!("GPU tensor numerical mismatch: {max_normalized}").into()); }
            let start = std::time::Instant::now();
            for _ in 0..20 { gpu.gemv(&input, &mut actual)?; }
            println!("{}", json!({"device":name,"tensor":tensor.name,"rows":rows,"columns":cols,"source_payload_bytes":raw.len(),"complete_sq_frame_bytes":encoded.len(),"all_trits_and_scales_verified":true,"max_absolute_error":max_absolute,"max_error_div_max_abs_reference_or_one":max_normalized,"warm_host_gemv_mean_ms":start.elapsed().as_secs_f64() * 1000.0 / 20.0,"iterations":20,"scope":"isolated matrix validation with deterministic synthetic activations; includes H2D/D2H and synchronization, excludes one-time upload; not model inference or tokens/sec"}));
            Ok(())
        },
        Some("compare-logits") if a.len() == 3 => {
            use std::io::{BufRead, BufReader};
            #[derive(serde::Deserialize)]
            struct Record { position: u64, target: usize, logits: Vec<f32> }
            let mut reference = BufReader::new(File::open(&a[1])?).lines();
            let mut candidate = BufReader::new(File::open(&a[2])?).lines();
            let mut quality = spark::quant::validation::LogitComparison::default();
            let mut previous = None;
            loop {
                match (reference.next(), candidate.next()) {
                    (None, None) => break,
                    (Some(left), Some(right)) => {
                        let left: Record = serde_json::from_str(&left?)?;
                        let right: Record = serde_json::from_str(&right?)?;
                        if left.position != right.position || left.target != right.target
                            || previous.is_some_and(|p| left.position <= p) {
                            return Err("logit traces must have matching, strictly increasing positions and targets".into());
                        }
                        quality.push(&left.logits, &right.logits, left.target)?;
                        previous = Some(left.position);
                    },
                    _ => return Err("logit traces have different numbers of positions".into()),
                }
            }
            serde_json::to_writer_pretty(io::stdout().lock(), &quality.report()?)?;
            println!();
            Ok(())
        },
        Some("verify") if a.len() == 3 => {
            let source = File::open(&a[1])?; let source = mapped(&source)?;
            let encoded = File::open(&a[2])?; let encoded = mapped(&encoded)?;
            let original = GgufModel::parse(&source)?;
            original.validate_tensor_layout(source.len() as u64)?;
            let container = spark::quant::container::Container::parse(&encoded)?;
            // The complete metadata/tokenizer header must also be preserved.
            let end = 64 + original.tensor_data_offset();
            if encoded.get(64..end) != source.get(..original.tensor_data_offset()) {
                return Err("original metadata/tokenizer header differs".into());
            }
            container.verify_source(&original)?;
            println!("{}", json!({"verified":true,"tensors":original.tensors().len(),"complete_bytes":encoded.len(),"comparison":"every trit, FP16 scale bit, raw tensor byte and metadata byte"}));
            Ok(())
        },
        Some("audit") if a.len() >= 2 => audit(&a[1], &a[2..]),
        Some("pack") if a.len() == 3 => pack(&a[1], &a[2], None),
        Some("pack") if a.len() == 5 && a[3] == "--budget-bytes" => pack(&a[1], &a[2], Some(a[4].parse()?)),
        _ => Err("usage: spark-research audit MODEL [--object-bytes N] [--scan] | pack MODEL OUTPUT [--budget-bytes N] | verify MODEL ENCODED | compare-logits REFERENCE.jsonl CANDIDATE.jsonl | check-gpu MODEL TENSOR".into()),
    }
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
