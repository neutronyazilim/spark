use spark::{
    cli::runtime::InferenceSession,
    kernel::pool::ThreadPool,
    loader::gguf::GgufModel,
    memory::arena::Arena,
    model::{
        config::ModelConfig, kv_cache::KvCache, transformer::Transformer, weights::ModelWeights,
    },
    sampler::Sampler,
    tokenizer::bpe::BpeTokenizer,
};
fn string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn fixture() -> Vec<u8> {
    let mut metadata = Vec::new();
    let numbers = [
        ("qwen2.embedding_length", 32u32),
        ("qwen2.block_count", 1),
        ("qwen2.feed_forward_length", 32),
        ("qwen2.attention.head_count", 1),
        ("qwen2.context_length", 16),
    ];
    string(&mut metadata, "general.architecture");
    metadata.extend_from_slice(&8u32.to_le_bytes());
    string(&mut metadata, "qwen2");
    for (k, v) in numbers {
        string(&mut metadata, k);
        metadata.extend_from_slice(&4u32.to_le_bytes());
        metadata.extend_from_slice(&v.to_le_bytes());
    }
    string(&mut metadata, "tokenizer.ggml.tokens");
    metadata.extend_from_slice(&9u32.to_le_bytes());
    metadata.extend_from_slice(&8u32.to_le_bytes());
    metadata.extend_from_slice(&4u64.to_le_bytes());
    for s in ["a", "b", "c", "d"] {
        string(&mut metadata, s)
    }
    string(&mut metadata, "tokenizer.ggml.merges");
    metadata.extend_from_slice(&9u32.to_le_bytes());
    metadata.extend_from_slice(&8u32.to_le_bytes());
    metadata.extend_from_slice(&0u64.to_le_bytes());
    let norm = || [1f32.to_le_bytes(); 32].concat();
    let matrix = |rows: usize, embedding: bool| {
        let mut b = Vec::new();
        for r in 0..rows {
            b.extend_from_slice(&0x3c00u16.to_le_bytes());
            for c in 0..32 {
                b.push(if embedding {
                    ((r + c) % 7) as u8
                } else if r % 32 == c {
                    1
                } else {
                    0
                });
            }
        }
        b
    };
    let mut tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
        ("token_embd.weight", vec![32, 4], 8, matrix(4, true)),
        ("output.weight", vec![32, 4], 8, matrix(4, true)),
        ("output_norm.weight", vec![32], 0, norm()),
        ("blk.0.attn_norm.weight", vec![32], 0, norm()),
        ("blk.0.ffn_norm.weight", vec![32], 0, norm()),
    ];
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ] {
        tensors.push((name, vec![32, 32], 8, matrix(32, false)));
    }
    let mut data = Vec::new();
    let mut table = Vec::new();
    for (name, dims, typ, payload) in &tensors {
        data.resize(data.len().div_ceil(32) * 32, 0);
        string(&mut table, name);
        table.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            table.extend_from_slice(&d.to_le_bytes())
        }
        table.extend_from_slice(&typ.to_le_bytes());
        table.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(payload);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&8u64.to_le_bytes());
    out.extend(metadata);
    out.extend(table);
    out.resize(out.len().div_ceil(32) * 32, 0);
    out.extend(data);
    out
}
fn session<'a>(model: &'a GgufModel<'a>) -> InferenceSession<'a> {
    let config = ModelConfig::from_gguf(model).unwrap();
    let weights = ModelWeights::from_gguf(model, 1).unwrap();
    InferenceSession {
        tokenizer: BpeTokenizer::from_gguf(model).unwrap(),
        transformer: Transformer {
            vector_quant: None,
            config,
            weights,
            pool: ThreadPool::new(1).unwrap(),
            cuda: None,
            qwen35_cuda: None,
            reference_cuda: None,
        },
        cache: KvCache::new(1, 16, 1, 32).unwrap(),
        arena: Arena::new(100_000),
        position: 0,
        logits: None,
        last_token: None,
        profile: None,
    }
}
#[test]
fn decode_and_next_turn_match_teacher_forced_cache_at_every_position() {
    let bytes = fixture();
    let model = GgufModel::parse(&bytes).unwrap();
    let mut actual = session(&model);
    let mut reference = session(&model);
    let mut sampler = Sampler::new(0.0, 1.0, 0, 1.0);
    actual.push_tokens(&[0]).unwrap();
    let (first, _, _) = actual.sample_and_forward(&mut sampler).unwrap();
    let (second, _, _) = actual.sample_and_forward(&mut sampler).unwrap();
    reference.push_tokens(&[0, first]).unwrap();
    assert_eq!(
        second,
        spark::sampler::argmax(reference.logits.as_ref().unwrap()) as u32
    );
    assert_eq!(actual.cache.key(0, 1, 0), reference.cache.key(0, 1, 0));
    assert!(actual.cache.key(0, 1, 0).iter().any(|&x| x != 0.0));
    let pos = actual.position;
    let pending = actual.last_token;
    actual.push_tokens(&[]).unwrap();
    assert_eq!(actual.position, pos);
    assert_eq!(actual.last_token, pending);
    actual.push_tokens(&[2]).unwrap();
    reference.push_tokens(&[second, 2]).unwrap();
    assert_eq!(actual.position, reference.position);
    for p in 0..4 {
        assert_eq!(actual.cache.key(0, p, 0), reference.cache.key(0, p, 0));
        assert_eq!(actual.cache.value(0, p, 0), reference.cache.value(0, p, 0));
    }
    assert_eq!(actual.logits, reference.logits);
}

#[test]
fn corpus_cli_resets_context_between_independent_sequences() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("spark-corpus-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let bytes = fixture();
    let model = GgufModel::parse(&bytes).unwrap();
    let source = dir.join("tiny.gguf");
    fs::write(&source, &bytes).unwrap();
    let dataset = dir.join("texts.json");
    fs::write(&dataset, r#"["abc","dc"]"#).unwrap();
    let trace = dir.join("logits.jsonl");
    let result = Command::new(env!("CARGO_BIN_EXE_spark-eval"))
        .args([
            "corpus",
            source.to_str().unwrap(),
            dataset.to_str().unwrap(),
            trace.to_str().unwrap(),
            "cpu",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let records: Vec<serde_json::Value> = fs::read_to_string(&trace)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(records.len(), 3);
    for (i, (prefix, target)) in [(vec![0], 1), (vec![0, 1], 2), (vec![3], 2)]
        .iter()
        .enumerate()
    {
        let mut fresh = session(&model);
        fresh.push_tokens(prefix).unwrap();
        let actual: Vec<f32> = serde_json::from_value(records[i]["logits"].clone()).unwrap();
        assert_eq!(actual, *fresh.logits.as_ref().unwrap());
        assert_eq!(records[i]["position"], i);
        assert_eq!(records[i]["target"], *target);
    }
    fs::remove_dir_all(dir).unwrap();
}
