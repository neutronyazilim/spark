use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
fn fixture() -> Vec<u8> {
    let mut out = Vec::new();
    let text = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    text(&mut out, "sample.weight");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&4096u64.to_le_bytes());
    out.extend_from_slice(&4u64.to_le_bytes());
    out.extend_from_slice(&143u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    text(&mut out, "norm.weight");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&3584u64.to_le_bytes());
    out.resize(out.len().div_ceil(32) * 32, 0);
    out.extend_from_slice(include_bytes!("fixtures/bonsai25-PTQ1_0.bytes"));
    out.extend_from_slice(&1.0f32.to_le_bytes());
    out.extend_from_slice(&2.0f32.to_le_bytes());
    out
}
#[test]
fn complete_container_budget_and_roundtrip_with_corruption() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("spark-research-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("source.gguf");
    let dest = dir.join("packed.sqs");
    fs::write(&source, fixture()).unwrap();
    let run = |args: Vec<String>| {
        Command::new(env!("CARGO_BIN_EXE_spark-research"))
            .args(args)
            .output()
            .unwrap()
    };
    let bad = run(vec![
        "pack".into(),
        source.display().to_string(),
        dest.display().to_string(),
        "--budget-bytes".into(),
        "1".into(),
    ]);
    assert!(!bad.status.success());
    assert!(!dest.exists());
    assert!(!dir.join("packed.sqs.partial").exists());
    let packed = run(vec![
        "pack".into(),
        source.display().to_string(),
        dest.display().to_string(),
    ]);
    assert!(
        packed.status.success(),
        "{}",
        String::from_utf8_lossy(&packed.stderr)
    );
    let msg: serde_json::Value = serde_json::from_slice(&packed.stdout).unwrap();
    assert_eq!(
        msg["complete_bytes"].as_u64().unwrap(),
        fs::metadata(&dest).unwrap().len()
    );
    let verified = run(vec![
        "verify".into(),
        source.display().to_string(),
        dest.display().to_string(),
    ]);
    assert!(
        verified.status.success(),
        "{}",
        String::from_utf8_lossy(&verified.stderr)
    );
    let bytes = fs::read(&dest).unwrap();
    for end in [0, 63, 64, 100, bytes.len() - 1] {
        assert!(spark::quant::container::Container::parse(&bytes[..end]).is_err());
    }
    for offset in [0, 8, 12, 16, 24, 32, 40, 48, 56] {
        let mut b = bytes.clone();
        b[offset] = 255;
        assert!(
            spark::quant::container::Container::parse(&b).is_err(),
            "offset {offset}"
        );
    }
    // Changing a valid raw tensor byte remains structurally valid but fails
    // source verification; format validation is not a content checksum.
    let mut modified = bytes.clone();
    *modified.last_mut().unwrap() ^= 1;
    fs::write(&dest, modified).unwrap();
    let verified = run(vec![
        "verify".into(),
        source.display().to_string(),
        dest.display().to_string(),
    ]);
    assert!(!verified.status.success());
    let overwrite = run(vec![
        "pack".into(),
        source.display().to_string(),
        dest.display().to_string(),
    ]);
    assert!(!overwrite.status.success());
    fs::remove_dir_all(dir).unwrap();
}
