use crate::kernel::{f16::f16_to_f32, ternary::BlockPTQ1_0};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Distribution {
    pub weights: u64,
    /// Counts in signed value order: -1, 0, +1.
    pub counts: [u64; 3],
    pub adjacent_counts: [[u64; 3]; 3],
    pub zero_fraction: f64,
    /// Empirical IID entropy, not a proof of the best possible compression.
    pub entropy_bits_per_trit: f64,
    pub conditional_entropy_bits_per_trit: f64,
    pub distinct_scale_bit_patterns: usize,
    pub scale_entropy_bits_per_group: f64,
    pub scale_bytes_uncompressed: u64,
    pub empirical_iid_trit_bytes: f64,
}

pub fn block_from_bytes(bytes: &[u8]) -> Result<BlockPTQ1_0, String> {
    if bytes.len() != 28 {
        return Err("PTQ1 block must be 28 bytes".into());
    }
    let d = u16::from_le_bytes(bytes[26..28].try_into().unwrap());
    if !f16_to_f32(d).is_finite() || f16_to_f32(d) < 0.0 {
        return Err("PTQ1 scale must be finite and nonnegative".into());
    }
    Ok(BlockPTQ1_0 {
        qs: bytes[..24].try_into().unwrap(),
        qh: bytes[24..26].try_into().unwrap(),
        d,
    })
}

pub fn entropy(counts: &[u64]) -> f64 {
    let n = counts.iter().map(|&v| v as f64).sum::<f64>();
    if n == 0.0 {
        return 0.0;
    }
    counts
        .iter()
        .filter(|&&v| v != 0)
        .map(|&v| {
            let p = v as f64 / n;
            -p * p.log2()
        })
        .sum()
}

pub fn analyze_ptq1(bytes: &[u8]) -> Result<Distribution, String> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(28) {
        return Err("PTQ1 tensor must contain complete blocks".into());
    }
    let mut counts = [0u64; 3];
    let mut adjacent_counts = [[0u64; 3]; 3];
    let mut scales = vec![0u64; 65536];
    let mut previous: Option<usize> = None;
    for raw in bytes.as_chunks::<28>().0.iter() {
        let block = block_from_bytes(raw)?;
        scales[block.d as usize] += 1;
        for i in 0..128 {
            let code = (block.trit(i) + 1) as usize;
            counts[code] += 1;
            if let Some(p) = previous {
                adjacent_counts[p][code] += 1;
            }
            previous = Some(code);
        }
    }
    let weights = counts.iter().sum::<u64>();
    let entropy_bits_per_trit = entropy(&counts);
    let pairs = (weights - 1) as f64;
    let conditional_entropy_bits_per_trit = adjacent_counts
        .iter()
        .map(|row| row.iter().sum::<u64>() as f64 / pairs * entropy(row))
        .sum();
    Ok(Distribution {
        weights,
        counts,
        adjacent_counts,
        zero_fraction: counts[1] as f64 / weights as f64,
        entropy_bits_per_trit,
        conditional_entropy_bits_per_trit,
        distinct_scale_bit_patterns: scales.iter().filter(|&&v| v != 0).count(),
        scale_entropy_bits_per_group: entropy(&scales),
        scale_bytes_uncompressed: bytes.len() as u64 / 28 * 2,
        empirical_iid_trit_bytes: weights as f64 * entropy_bits_per_trit / 8.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_entropy_and_malformed_scales() {
        assert!((entropy(&[1, 1, 1]) - 3f64.log2()).abs() < 1e-12);
        assert_eq!(entropy(&[0, 100, 0]), 0.0);
        let mut raw = [0u8; 28];
        raw[26..].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(analyze_ptq1(&raw).is_err());
        assert!(analyze_ptq1(&[0; 27]).is_err());
    }
}
