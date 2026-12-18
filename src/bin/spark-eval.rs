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
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        return Err("usage: spark-eval tokenize MODEL TEXT.json | trace MODEL TOKENS.json OUTPUT.jsonl [cpu|hybrid] | generate MODEL PROMPT.txt OUTPUT.json [cpu|hybrid] [TOKENS]".into());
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
    let mut session = InferenceSession::from_model(
        &model,
        4,
        if backend == "cpu" { Some(0) } else { None },
        Some(512),
    )?;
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
        let report = json!({"backend":backend,"prompt":prompt,"prompt_tokens":tokens,"output_tokens":output,"text":text,"stopped_on_eos":stopped,"prefill_seconds":prefill,"generation_seconds":seconds,"accepted_tokens_per_second":output.len()as f64/seconds,"sample_latencies_seconds":latencies,"note":"greedy original-model run; first output uses prefill logits; later outputs include committing the previous sampled token. EOS is included in accepted token count."});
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
    let report = json!({"backend":backend,"tokens":tokens,"quality":quality.report()?,"teacher_forced_seconds":sum,"teacher_forced_tokens_per_second":latencies.len()as f64/sum,"latencies_seconds":latencies,"scope":"teacher-forced original-model trace, not accepted generation throughput; self-comparison KL is zero by construction"});
    serde_json::to_writer_pretty(File::create(format!("{}.summary.json", a[3]))?, &report)?;
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1)
    }
}
