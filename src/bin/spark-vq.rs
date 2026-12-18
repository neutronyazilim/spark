use std::path::Path;
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.first().map(String::as_str) == Some("restore") && (5..=6).contains(&a.len()) {
        let budget = a
            .get(5)
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(spark::quant::MAX_MODEL_BYTES);
        spark::quant::validate_model_budget(budget)?;
        let names: Vec<String> = serde_json::from_reader(std::fs::File::open(&a[3])?)?;
        let restored: std::collections::HashSet<_> = names.iter().cloned().collect();
        if restored.is_empty() || restored.len() != names.len() {
            return Err("restore names must be nonempty and unique".into());
        }
        let file = std::fs::File::open(&a[1])?;
        // SAFETY: original source stays immutable for all tensor borrows.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let model = spark::loader::gguf::GgufModel::parse(&mmap)?;
        let archive = spark::quant::vector_archive::Archive::load(Path::new(&a[2]), &model)?;
        let size = spark::quant::vector_archive::restore_original(
            &model,
            &mmap[..model.tensor_data_offset()],
            &archive,
            &restored,
            Path::new(&a[4]),
            budget,
        )?;
        serde_json::to_writer_pretty(
            std::io::stdout().lock(),
            &serde_json::json!({"file":a[4],"base_archive":a[2],"restored_original_tensors":names,"complete_bytes":size,"budget_bytes":budget,"fits_3GB":size<=spark::quant::PREFERRED_MODEL_BYTES,"fits_budget":size<=budget,"quality_status":"architectural precision ablation; full-model validation required"}),
        )?;
        println!();
        return Ok(());
    }
    if a.first().map(String::as_str) == Some("refine") && (6..=8).contains(&a.len()) {
        let report = spark::quant::reconstruction::refine(
            Path::new(&a[1]),
            Path::new(&a[2]),
            Path::new(&a[3]),
            Path::new(&a[4]),
            Path::new(&a[5]),
            a.get(6)
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(spark::quant::MAX_MODEL_BYTES),
            a.get(7).map(|v| v.parse()).transpose()?.unwrap_or(400),
        )?;
        serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
        println!();
        return Ok(());
    }
    if a.first().map(String::as_str) == Some("reconstruct") && (5..=6).contains(&a.len()) {
        let report = spark::quant::reconstruction::reconstruct(
            Path::new(&a[1]),
            Path::new(&a[2]),
            Path::new(&a[3]),
            Path::new(&a[4]),
            a.get(5)
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(spark::quant::MAX_MODEL_BYTES),
        )?;
        serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
        println!();
        return Ok(());
    }
    if !(3..=4).contains(&a.len()) || a[0] != "pack" {
        return Err("usage: spark-vq pack SOURCE.gguf OUTPUT.svq [POLICY.json] | reconstruct SOURCE ARCHIVE CALIBRATION OUTPUT [BUDGET_BYTES] | refine SOURCE ARCHIVE CALIBRATION FIT_REPORT OUTPUT [BUDGET_BYTES] [PROBES] | restore SOURCE ARCHIVE NAMES.json OUTPUT [BUDGET_BYTES]".into());
    }
    let policy = if let Some(p) = a.get(3) {
        serde_json::from_reader(std::fs::File::open(p)?)?
    } else {
        spark::quant::vector_archive::Policy::default()
    };
    let report = spark::quant::vector_archive::pack(Path::new(&a[1]), Path::new(&a[2]), &policy)?;
    serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
    println!();
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1)
    }
}
