use std::path::Path;
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.first().map(String::as_str) == Some("refine") && a.len() == 6 {
        let report = spark::quant::reconstruction::refine(
            Path::new(&a[1]),
            Path::new(&a[2]),
            Path::new(&a[3]),
            Path::new(&a[4]),
            Path::new(&a[5]),
            3_000_000_000,
            16,
        )?;
        serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
        println!();
        return Ok(());
    }
    if a.first().map(String::as_str) == Some("reconstruct") && a.len() == 5 {
        let report = spark::quant::reconstruction::reconstruct(
            Path::new(&a[1]),
            Path::new(&a[2]),
            Path::new(&a[3]),
            Path::new(&a[4]),
            3_000_000_000,
        )?;
        serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
        println!();
        return Ok(());
    }
    if a.len() < 3 || a[0] != "pack" {
        return Err("usage: spark-vq pack SOURCE.gguf OUTPUT.svq [POLICY.json]".into());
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
