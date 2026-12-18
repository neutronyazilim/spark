use spark::{loader::gguf::GgufModel, tokenizer::bpe::BpeTokenizer};
use std::{fs::File, path::Path};
#[test]
fn native_qwen35_matches_independent_official_tokenizer_golden() {
    let path = Path::new("research/upstream/PTQ1_0.header.gguf");
    if !path.exists() {
        eprintln!("official model header unavailable; run explicit model integration tests");
        return;
    }
    let file = File::open(path).unwrap();
    // SAFETY: immutable test fixture mapping outlives tokenizer construction.
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let model = GgufModel::parse(&mmap).unwrap();
    let tokenizer = BpeTokenizer::from_gguf(&model).unwrap();
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bonsai25-tokenizer-golden.json")).unwrap();
    for record in golden["records"].as_array().unwrap() {
        let text = record["text"].as_str().unwrap();
        let expected: Vec<u32> = serde_json::from_value(record["tokens"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text, false), expected, "{text:?}");
    }
}
