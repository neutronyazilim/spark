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

#[test]
fn vector_model_archive_rewrite_and_malformed_files_are_checked() {
    use spark::loader::gguf::GgufModel;
    use spark::quant::{
        vector,
        vector_archive::{self, Archive, Policy},
    };
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("spark-vq-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("source.gguf");
    let output = dir.join("quant.svq");
    let bytes = fixture();
    fs::write(&source, &bytes).unwrap();
    let model = GgufModel::parse(&bytes).unwrap();
    let policy = Policy {
        protected: Vec::new(),
        iterations: 3,
        budget_bytes: 100_000,
        ..Policy::default()
    };
    assert_eq!(Policy::default().budget_bytes, 3_300_000_000);
    assert!(spark::quant::validate_model_budget(3_000_000_000).is_ok());
    assert!(spark::quant::validate_model_budget(3_300_000_000).is_ok());
    let oversized_policy = Policy {
        budget_bytes: 3_300_000_001,
        ..policy.clone()
    };
    assert!(vector_archive::pack(&source, &output, &oversized_policy).is_err());
    assert!(!output.exists());
    let report = vector_archive::pack(&source, &output, &policy).unwrap();
    assert_eq!(
        report["complete_bytes"].as_u64().unwrap(),
        fs::metadata(&output).unwrap().len()
    );
    let archive = Archive::load(&output, &model).unwrap();
    // The model can bind every payload directly from the archive, including
    // protected tensors, without opening the source GGUF.
    let packed_bytes = fs::read(&output).unwrap();
    let standalone = GgufModel::parse(&packed_bytes).unwrap();
    assert!(standalone.is_vector_archive());
    standalone
        .validate_tensor_layout(packed_bytes.len() as u64)
        .unwrap();
    let raw_norm = standalone.tensor("norm.weight").unwrap();
    assert_eq!(
        standalone.tensor_bytes(raw_norm, 8).unwrap(),
        &[1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat()
    );
    assert!(standalone
        .tensor_bytes(standalone.tensor("sample.weight").unwrap(), 28)
        .is_err());
    let standalone_frame = standalone.vector_frame("sample.weight").unwrap();
    assert_eq!(
        standalone_frame,
        archive.frame_bytes("sample.weight").unwrap()
    );
    let matrix = spark::model::weights::PTQ1Matrix {
        name: "sample.weight",
        encoded: true,
        bytes: standalone_frame,
        rows: 4,
        cols: 4096,
        rotation: None,
    };
    let input: Vec<_> = (0..4096).map(|i| (i % 19) as f32 / 19.0).collect();
    let mut expected = [0.0; 4];
    let mut actual = [0.0; 4];
    vector::Frame::parse(standalone_frame)
        .unwrap()
        .gemv_scalar(&input, &mut expected)
        .unwrap();
    matrix.gemv(&input, &mut actual).unwrap();
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-3 * b.abs().max(1.0));
    }
    for offset in [8, 16, 24, 32, 40, 48, 56] {
        let mut corrupt = packed_bytes.clone();
        corrupt[offset] = 255;
        assert!(
            GgufModel::parse(&corrupt).is_err(),
            "standalone offset {offset}"
        );
    }
    let frame = archive.frame_bytes("sample.weight").unwrap();
    let corrected = vector::affine_frame(frame, &[1.25; 4], &[0.1; 4]).unwrap();
    let mut replacements = std::collections::HashMap::new();
    replacements.insert("sample.weight".into(), corrected);
    let revised = dir.join("affine.svq");
    assert!(vector_archive::rewrite(
        &model,
        &bytes[..model.tensor_data_offset()],
        &archive,
        &replacements,
        &revised,
        1
    )
    .is_err());
    assert!(!revised.exists());
    let len = vector_archive::rewrite(
        &model,
        &bytes[..model.tensor_data_offset()],
        &archive,
        &replacements,
        &revised,
        100_000,
    )
    .unwrap();
    assert_eq!(len, fs::metadata(&revised).unwrap().len());
    // Refinement spills candidate frames to disk and rewrites from mmap views.
    let candidate_path = dir.join("candidate.vq");
    fs::write(&candidate_path, &replacements["sample.weight"]).unwrap();
    let candidate_file = fs::File::open(&candidate_path).unwrap();
    // SAFETY: the fixture file remains immutable until the mapping is dropped.
    let mapping = unsafe { memmap2::Mmap::map(&candidate_file).unwrap() };
    let mapped = std::collections::HashMap::from([("sample.weight".into(), mapping)]);
    let mapped_output = dir.join("mapped.svq");
    assert!(vector_archive::rewrite(
        &model,
        &bytes[..model.tensor_data_offset()],
        &archive,
        &mapped,
        &mapped_output,
        3_300_000_001
    )
    .is_err());
    assert!(!mapped_output.exists());
    vector_archive::rewrite(
        &model,
        &bytes[..model.tensor_data_offset()],
        &archive,
        &mapped,
        &mapped_output,
        3_300_000_000,
    )
    .unwrap();
    assert_eq!(
        fs::read(&mapped_output).unwrap(),
        fs::read(&revised).unwrap()
    );
    drop(mapped);
    let loaded = Archive::load(&revised, &model).unwrap();
    let x = vec![0.125; 4096];
    let mut a = [0.0; 4];
    let mut b = [0.0; 4];
    archive
        .frame("sample.weight")
        .unwrap()
        .gemv_scalar(&x, &mut a)
        .unwrap();
    loaded
        .frame("sample.weight")
        .unwrap()
        .gemv_scalar(&x, &mut b)
        .unwrap();
    for (i, &expected) in a.iter().enumerate() {
        assert!((b[i] - expected.mul_add(1.25, 0.1)).abs() < 1e-6);
    }
    let restored = dir.join("restored.svq");
    let names = std::collections::HashSet::from(["sample.weight".to_owned()]);
    assert!(vector_archive::restore_original(
        &model,
        &bytes[..model.tensor_data_offset()],
        &archive,
        &names,
        &restored,
        1
    )
    .is_err());
    assert!(!restored.exists());
    let len = vector_archive::restore_original(
        &model,
        &bytes[..model.tensor_data_offset()],
        &archive,
        &names,
        &restored,
        3_300_000_000,
    )
    .unwrap();
    assert_eq!(len, fs::metadata(&restored).unwrap().len());
    let exact = Archive::load(&restored, &model).unwrap();
    assert!(exact.frame_bytes("sample.weight").is_none());
    for (i, t) in model.tensors().iter().enumerate() {
        let (payload, encoded) = exact.tensor_payload(i);
        assert!(!encoded);
        assert_eq!(
            payload,
            model
                .tensor_bytes(t, t.storage_bytes().unwrap() as usize)
                .unwrap()
        );
    }
    assert!(vector_archive::restore_original(
        &model,
        &bytes[..model.tensor_data_offset()],
        &archive,
        &names,
        &restored,
        3_300_000_000
    )
    .is_err());
    let good = fs::read(&revised).unwrap();
    let bad = dir.join("bad.svq");
    for at in [0, 8, 12, 16, 24, 32, 40, 48] {
        let mut b = good.clone();
        b[at] = 255;
        fs::write(&bad, b).unwrap();
        assert!(Archive::load(&bad, &model).is_err(), "header {at}");
    }
    for end in [0, 63, 64, good.len() - 1] {
        fs::write(&bad, &good[..end]).unwrap();
        assert!(Archive::load(&bad, &model).is_err());
    }
    let directory = u64::from_le_bytes(good[24..32].try_into().unwrap()) as usize;
    let frame_at =
        u64::from_le_bytes(good[directory + 8..directory + 16].try_into().unwrap()) as usize;
    let mut nan = good.clone();
    nan[frame_at + 64..frame_at + 68].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&bad, nan).unwrap();
    assert!(Archive::load(&bad, &model).is_err());
    assert!(vector_archive::pack(&source, &output, &policy).is_err());
    fs::remove_dir_all(dir).unwrap();
}
