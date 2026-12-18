//! Reproducible native tokenization, teacher-forced logits and generation.
use memmap2::Mmap;
use serde_json::json;
use spark::{
    cli::runtime::InferenceSession, loader::gguf::GgufModel, quant::validation::LogitComparison,
    sampler::Sampler, tokenizer::bpe::BpeTokenizer,
};
use std::{
    fs::File,
    io::{self, BufWriter, Write},
    time::Instant,
};
fn output_rate(latencies: &[f64], stopped: bool, seconds: f64) -> (usize, Option<f64>) {
    let emitted = latencies.len().saturating_sub(usize::from(stopped));
    // EOS is not emitted content. A cached first sample alone provides no
    // sustained decoding observation, so return no throughput measurement.
    let rate = if emitted >= 2 && seconds > 0.0 {
        Some(emitted as f64 / seconds)
    } else {
        None
    };
    (emitted, rate)
}
// Keep the bounded activation format while sampling every independent sequence.
fn capture_tail(value: Option<&str>, sequences: usize) -> Result<Option<usize>, String> {
    value
        .map(|text| {
            text.parse::<usize>()
                .ok()
                .filter(|&tail| tail > 0 && tail.checked_mul(sequences).is_some_and(|n| n <= 128))
                .ok_or_else(|| {
                    "SPARK_CAPTURE_TAIL_TOKENS must be positive and tail * sequence count <= 128"
                        .into()
                })
        })
        .transpose()
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        return Err("usage: spark-eval tokenize MODEL TEXT.json | trace MODEL TOKENS.json OUTPUT.jsonl [cpu|hybrid] | corpus MODEL TEXTS.json OUTPUT.jsonl [cpu|hybrid] | calibrate MODEL TEXTS.json REPORT.json [cpu|hybrid] | generate MODEL PROMPT.txt OUTPUT.json [cpu|hybrid] [TOKENS]".into());
    }
    let file = File::open(&a[1])?;
    // SAFETY: the source file is immutable throughout this command; mapping
    // outlives every metadata, tensor and session borrow.
    let mmap = unsafe { Mmap::map(&file)? };
    let model = GgufModel::parse(&mmap)?;
    if a[0] == "tokenize" {
        let texts: Vec<String> = serde_json::from_reader(File::open(&a[2])?)?;
        let tokenizer = BpeTokenizer::from_gguf(&model)?;
        let start = Instant::now();
        let records: Vec<_> = texts
            .iter()
            .map(|t| json!({"text":t,"tokens":tokenizer.encode(t,false)}))
            .collect();
        serde_json::to_writer(
            io::stdout().lock(),
            &json!({"records":records,"seconds":start.elapsed().as_secs_f64()}),
        )?;
        println!();
        return Ok(());
    }
    if a.len() < 4 {
        return Err("missing output path".into());
    }
    let backend = a.get(4).map(String::as_str).unwrap_or("cpu");
    if !matches!(backend, "cpu" | "hybrid") {
        return Err("backend must be cpu or hybrid".into());
    }
    if backend == "cpu" {
        std::env::set_var("SPARK_NO_CUDA", "1");
    }
    let eval_context = spark::model::config::ModelConfig::from_gguf(&model)?
        .context_len
        .min(512);
    let mut session = InferenceSession::from_model_with_context(
        &model,
        4,
        if backend == "cpu" { Some(0) } else { None },
        Some(eval_context),
    )?;
    let residency=session.transformer.reference_cuda.as_ref().map(|e|json!({"resident_layers":e.resident_layers,"resident_projection_weight_bytes":e.resident_bytes,"resident_weight_arena_bytes":e.arena_bytes,"total_layers":session.transformer.config.layers,"reserved_vram_headroom_bytes":e.reserved_headroom_bytes,"available_projection_weight_budget_bytes":e.available_weight_budget_bytes,"output_head_resident":e.resident_head,"memory_limited":e.memory_limited,"post_upload_free_vram_bytes":e.post_upload_free_bytes}));
    let execution = if session
        .transformer
        .reference_cuda
        .as_ref()
        .is_some_and(|e| e.resident_bytes > 0)
    {
        "native_cuda_with_cpu_auxiliary_ops"
    } else if session.transformer.cuda.is_some() || session.transformer.qwen35_cuda.is_some() {
        "native_cuda"
    } else {
        "cpu"
    };
    let profiling = std::env::var_os("SPARK_EVAL_PROFILE").is_some();
    if profiling {
        session.enable_profile();
    }
    if matches!(a[0].as_str(), "calibrate" | "corpus") {
        let texts: Vec<String> = serde_json::from_reader(File::open(&a[2])?)?;
        let sequences: Vec<_> = texts
            .iter()
            .map(|text| session.tokenizer.encode(text, false))
            .collect();
        if sequences.is_empty()
            || sequences
                .iter()
                .any(|tokens| tokens.len() < 2 || tokens.len() > session.context_len())
        {
            return Err(
                "corpus requires nonempty independent sequences of 2..=context tokens".into(),
            );
        }
        let capture = a[0] == "calibrate";
        if capture {
            if model.is_vector_archive() || std::env::var_os("SPARK_VQ_MODEL").is_some() {
                return Err("calibration teacher must be the original model".into());
            }
            let root = std::env::var_os("SPARK_CAPTURE_DIR")
                .ok_or("calibrate requires SPARK_CAPTURE_DIR")?;
            let path = std::path::Path::new(&root);
            if path.exists() && std::fs::read_dir(path)?.next().is_some() {
                return Err("calibration output directory must be empty; preserve prior datasets separately".into());
            }
        }
        let tail = if capture {
            capture_tail(
                std::env::var("SPARK_CAPTURE_TAIL_TOKENS").ok().as_deref(),
                sequences.len(),
            )?
        } else {
            None
        };
        let capture_root = std::env::var_os("SPARK_CAPTURE_DIR");
        let mut captured_total = 0usize;
        let mut out = if capture {
            None
        } else {
            Some(BufWriter::new(File::create(&a[3])?))
        };
        let mut quality = LogitComparison::default();
        let mut position = 0;
        let mut reports = Vec::new();
        for (i, tokens) in sequences.iter().enumerate() {
            session.reset();
            let start = Instant::now();
            if capture {
                if let Some(tail) = tail {
                    let split = tokens.len().saturating_sub(tail);
                    // Warm recurrent/KV state with the entire original prefix;
                    // only the tail contributes stored reconstruction records.
                    std::env::remove_var("SPARK_CAPTURE_DIR");
                    session.push_tokens(&tokens[..split])?;
                    std::env::set_var("SPARK_CAPTURE_DIR", capture_root.as_ref().unwrap());
                    captured_total += tokens.len() - split;
                    std::env::set_var("SPARK_CAPTURE_MAX_SAMPLES", captured_total.to_string());
                    session.push_tokens(&tokens[split..])?;
                } else {
                    session.push_tokens(tokens)?;
                }
            } else {
                for pair in tokens.windows(2) {
                    session.push_tokens(&pair[..1])?;
                    let logits = session.logits.as_ref().ok_or("missing native logits")?;
                    quality.push(logits, logits, pair[1] as usize)?;
                    serde_json::to_writer(
                        out.as_mut().unwrap(),
                        &json!({"position":position,"target":pair[1],"logits":logits}),
                    )?;
                    out.as_mut().unwrap().write_all(b"\n")?;
                    position += 1;
                }
            }
            let seconds = start.elapsed().as_secs_f64();
            eprintln!(
                "independent sequence {i}: {} tokens, {seconds:.3}s",
                tokens.len()
            );
            reports.push(json!({"sequence":i,"token_count":tokens.len(),"seconds":seconds}));
        }
        if let Some(out) = out.as_mut() {
            out.flush()?;
        }
        let report = json!({"capture_tail_tokens_per_sequence":tail,"selected_capture_token_count":if tail.is_some(){Some(captured_total)}else{None},"command":a[0],"source":a[1],"dataset":a[2],"backend":backend,"execution":execution,"residency":residency,"compressed_archive":std::env::var("SPARK_VQ_MODEL").ok(),"independent_sequences":reports,"scored_positions":position,"self_comparison":if capture {None}else{Some(quality.report()?)},"scope":"native teacher forcing with state reset per independent sequence; self-comparison is not evidence of candidate quality; compare original/candidate traces separately"});
        let path = if capture {
            a[3].clone()
        } else {
            format!("{}.summary.json", a[3])
        };
        serde_json::to_writer_pretty(File::create(path)?, &report)?;
        return Ok(());
    }
    if a[0] == "generate" {
        let prompt = std::fs::read_to_string(&a[2])?;
        let tokens = session.tokenizer.encode(&prompt, false);
        let count = a
            .get(5)
            .map(|n| n.parse::<usize>())
            .transpose()?
            .unwrap_or(32);
        if tokens.is_empty() || tokens.len() + count > session.context_len() {
            return Err("empty prompt or context budget exceeded".into());
        }
        let start = Instant::now();
        session.push_tokens(&tokens)?;
        let prefill = start.elapsed().as_secs_f64();
        let mut sampler = Sampler::new(0.0, 1.0, 0, 1.0);
        let mut output = Vec::new();
        let mut text = String::new();
        let mut pending = Vec::new();
        let mut latencies = Vec::new();
        let start = Instant::now();
        let mut stopped = false;
        for _ in 0..count {
            let t = Instant::now();
            let (token, stop, _) = session.sample_and_forward(&mut sampler)?;
            latencies.push(t.elapsed().as_secs_f64());
            output.push(token);
            if stop {
                stopped = true;
                break;
            }
            text.push_str(&session.tokenizer.decode_stream(token, &mut pending));
            eprintln!("accepted {} tokens", output.len());
        }
        let seconds = start.elapsed().as_secs_f64();
        let (emitted, rate) = output_rate(&latencies, stopped, seconds);
        let report = json!({"backend":backend,"execution":execution,"residency":residency,"compressed_archive":std::env::var("SPARK_VQ_MODEL").ok(),"prompt":prompt,"prompt_tokens":tokens,"output_tokens":output,"text":text,"stopped_on_eos":stopped,"prefill_seconds":prefill,"generation_seconds":seconds,"sampled_token_count":output.len(),"emitted_token_count":emitted,"accepted_tokens_per_second":rate,"time_to_first_emitted_token_seconds":if emitted>0 {Some(prefill+latencies[0])}else{None},"overall_output_tokens_per_second_including_prefill":emitted as f64/(prefill+seconds),"sample_latencies_seconds":latencies,"note":"greedy native-model run; first sample uses prefill logits; EOS is excluded from emitted-token throughput. Rate is null for fewer than two emitted tokens. Model loading and tokenization are excluded; prefill is reported separately."});
        if profiling {
            session.print_profile(tokens.len() + output.len().saturating_sub(1));
        }
        serde_json::to_writer_pretty(File::create(&a[3])?, &report)?;
        println!("{text}");
        return Ok(());
    }
    if a[0] != "trace" {
        return Err("unknown evaluation command".into());
    }
    let tokens: Vec<u32> = serde_json::from_reader(File::open(&a[2])?)?;
    if tokens.len() < 2 || tokens.len() > session.context_len() {
        return Err("trace needs 2..512 matched tokens".into());
    }
    let mut out = BufWriter::new(File::create(&a[3])?);
    let mut quality = LogitComparison::default();
    let mut latencies = Vec::new();
    for i in 0..tokens.len() - 1 {
        let start = Instant::now();
        session.push_tokens(&tokens[i..i + 1])?;
        let seconds = start.elapsed().as_secs_f64();
        latencies.push(seconds);
        let logits = session.logits.as_ref().ok_or("missing forward logits")?;
        quality.push(logits, logits, tokens[i + 1] as usize)?;
        serde_json::to_writer(
            &mut out,
            &json!({"position":i,"target":tokens[i+1],"logits":logits}),
        )?;
        writeln!(out)?;
        out.flush()?;
        eprintln!("position {i}: {seconds:.3}s");
    }
    let sum = latencies.iter().sum::<f64>();
    let report = json!({"backend":backend,"execution":execution,"residency":residency,"compressed_archive":std::env::var("SPARK_VQ_MODEL").ok(),"tokens":tokens,"quality":quality.report()?,"teacher_forced_seconds":sum,"teacher_forced_tokens_per_second":latencies.len()as f64/sum,"latencies_seconds":latencies,"scope":"teacher-forced native-model trace, not accepted generation throughput; self-comparison KL is zero by construction"});
    if profiling {
        session.print_profile(latencies.len());
    }
    serde_json::to_writer_pretty(File::create(format!("{}.summary.json", a[3]))?, &report)?;
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1)
    }
}

#[cfg(test)]
mod tests {
    use super::output_rate;
    #[test]
    fn tail_capture_is_bounded_across_all_sequences() {
        assert_eq!(super::capture_tail(None, 8).unwrap(), None);
        assert_eq!(super::capture_tail(Some("16"), 8).unwrap(), Some(16));
        for value in ["0", "17", "-1", "bad", "18446744073709551616"] {
            assert!(super::capture_tail(Some(value), 8).is_err());
        }
    }
    #[test]
    fn eos_and_cached_single_sample_cannot_be_reported_as_generation_throughput() {
        assert_eq!(output_rate(&[0.0001], true, 0.0001), (0, None));
        assert_eq!(output_rate(&[0.0001], false, 0.0001), (1, None));
        assert_eq!(output_rate(&[0.0001, 0.02], true, 0.0201), (1, None));
        assert_eq!(
            output_rate(&[0.001, 0.02, 0.02], true, 0.05),
            (2, Some(40.0))
        );
    }
}
