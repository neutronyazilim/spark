//! Spark-native quantization research. Experimental formats are not implicitly
//! substituted for an existing inference format.
pub mod analysis;
pub mod budget;
pub mod calibration;
pub mod container;
pub mod reconstruction;
pub mod sq0_8;
pub mod validation;
pub mod vector;
pub mod vector_archive;

/// Preferred serialized model size; quality may justify exceeding this target.
pub const PREFERRED_MODEL_BYTES: u64 = 3_000_000_000;
/// Complete serialized model ceiling, including metadata and protected tensors.
pub const MAX_MODEL_BYTES: u64 = 3_300_000_000;

pub fn validate_model_budget(bytes: u64) -> Result<(), String> {
    if bytes == 0 || bytes > MAX_MODEL_BYTES {
        return Err(format!(
            "model budget must be in 1..={MAX_MODEL_BYTES} bytes"
        ));
    }
    Ok(())
}
