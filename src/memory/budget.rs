//! Preflight for the currently implemented exact FP32 host cache. Native model
//! context capacity is never substituted with a smaller allocation silently.
use crate::model::{
    config::ModelConfig,
    weights::{ModelWeights, Qwen35AttentionWeights},
};
pub fn exact_cache_bytes(config: &ModelConfig, weights: &ModelWeights<'_>) -> Result<u64, String> {
    let (full, recurrent) = if config.is_qwen35 {
        let f = weights
            .qwen35_layers
            .iter()
            .filter(|l| matches!(l.attention, Qwen35AttentionWeights::Full { .. }))
            .count() as u64;
        (f, weights.qwen35_layers.len() as u64 - f)
    } else {
        (config.layers as u64, 0)
    };
    let multiply = |a: u64, b: u64| {
        a.checked_mul(b)
            .ok_or_else(|| "cache memory size overflow".to_string())
    };
    let kv = multiply(
        multiply(
            multiply(
                multiply(full, config.context_len as u64)?,
                config.kv_heads as u64,
            )?,
            config.head_dim as u64,
        )?,
        8,
    )?;
    if recurrent == 0 {
        return Ok(kv);
    }
    let heads = config.ssm_time_step_rank as u64;
    if heads == 0
        || config.ssm_conv_kernel == 0
        || !(config.ssm_inner_size as u64).is_multiple_of(heads)
    {
        return Err("invalid recurrent cache dimensions".into());
    }
    let dim = config.ssm_inner_size as u64 / heads;
    if dim != config.ssm_state_size as u64 {
        return Err("current recurrent cache requires equal key/value head dimensions".into());
    }
    let state = multiply(
        multiply(multiply(multiply(recurrent, heads)?, dim)?, dim)?,
        4,
    )?;
    let channels = multiply(config.ssm_group_count as u64, config.ssm_state_size as u64)?
        .checked_mul(2)
        .and_then(|v| v.checked_add(config.ssm_inner_size as u64))
        .ok_or("convolution memory overflow")?;
    let conv = multiply(
        multiply(
            multiply(recurrent, (config.ssm_conv_kernel - 1) as u64)?,
            channels,
        )?,
        4,
    )?;
    kv.checked_add(state)
        .and_then(|v| v.checked_add(conv))
        .ok_or_else(|| "total cache memory overflow".into())
}
pub fn available_host_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    text.lines().find_map(|line| {
        let value = line
            .strip_prefix("MemAvailable:")?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?;
        value.checked_mul(1024)
    })
}
pub fn check_host_budget(required: u64, available: u64, reserve: u64) -> Result<(), String> {
    if required > available.saturating_sub(reserve) {
        return Err(format!("exact host cache needs {required} bytes, but {available} bytes are available with {reserve} reserved; requested context is retained and rejected, not truncated. Hierarchical quantized context is not yet integrated."));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_fp32_context_is_rejected_instead_of_overcommitting_16_gib() {
        let gib = 1024 * 1024 * 1024;
        assert!(check_host_budget(34_516_631_552, 16 * gib, gib).is_err());
        assert!(check_host_budget(225_000_000, 4 * gib, gib).is_ok());
        assert!(check_host_budget(1, 0, gib).is_err());
    }
}
