//! Native activation records for projection reconstruction. These are measured
//! original-model inputs/outputs, not generated targets or quantized teachers.
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::Path,
};
#[derive(Debug)]
pub struct Samples {
    pub cols: usize,
    pub rows: usize,
    pub records: Vec<(Vec<f32>, Vec<f32>)>,
}
pub fn record(name: &str, input: &[f32], output: &[f32]) -> Result<(), String> {
    let Some(root) = std::env::var_os("SPARK_CAPTURE_DIR") else {
        return Ok(());
    };
    if name == "output.weight" {
        return Ok(());
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err("unsafe calibration tensor name".into());
    }
    let root = Path::new(&root);
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    let path = root.join(format!("{name}.cal"));
    let stride = input
        .len()
        .checked_add(output.len())
        .and_then(|v| v.checked_mul(4))
        .ok_or("calibration record overflow")?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    if len == 0 {
        file.write_all(b"SPKCAL1\0").map_err(|e| e.to_string())?;
        for v in [input.len() as u64, output.len() as u64, 0] {
            file.write_all(&v.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
    } else if len < 32 || (len - 32) % stride as u64 != 0 {
        return Err("inconsistent calibration record size".into());
    }
    let limit = std::env::var("SPARK_CAPTURE_MAX_SAMPLES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(32);
    if len >= 32 && (len - 32) / stride as u64 >= limit {
        return Ok(());
    }
    let bytes: Vec<u8> = input
        .iter()
        .chain(output)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    file.write_all(&bytes).map_err(|e| e.to_string())
}
pub fn load(path: &Path) -> Result<Samples, String> {
    use std::io::Read;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0u8; 32];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    if &header[..8] != b"SPKCAL1\0" || header[24..] != [0; 8] {
        return Err("invalid calibration header".into());
    }
    let cols = usize::try_from(u64::from_le_bytes(header[8..16].try_into().unwrap()))
        .map_err(|_| "calibration width overflow")?;
    let rows = usize::try_from(u64::from_le_bytes(header[16..24].try_into().unwrap()))
        .map_err(|_| "calibration rows overflow")?;
    let stride = cols
        .checked_add(rows)
        .and_then(|v| v.checked_mul(4))
        .filter(|&n| n > 0 && n < 64 * 1024 * 1024)
        .ok_or("invalid calibration shape")?;
    let remaining = file
        .metadata()
        .map_err(|e| e.to_string())?
        .len()
        .checked_sub(32)
        .ok_or("truncated calibration")?;
    if remaining % stride as u64 != 0 || remaining / stride as u64 > 128 {
        return Err("invalid calibration count".into());
    }
    let mut records = Vec::new();
    let mut bytes = vec![0u8; stride];
    for _ in 0..remaining / stride as u64 {
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let v: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if v.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite calibration activation".into());
        }
        records.push((v[..cols].to_vec(), v[cols..].to_vec()));
    }
    Ok(Samples {
        cols,
        rows,
        records,
    })
}
