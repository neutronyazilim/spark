//! Lossy learned vector quantization. Eight signed trits share a learned code;
//! original FP16 group scales remain exact. Costs include every stored byte.
use crate::quant::analysis::block_from_bytes;
use serde::Serialize;
const DIM: usize = 8;
const PATTERNS: usize = 6561;
#[derive(Debug, Serialize)]
pub struct TrainingReport {
    pub bits_per_vector: u32,
    pub vectors: u64,
    pub observed_patterns: usize,
    pub weighted_squared_error: f64,
    pub reference_squared_energy: f64,
    pub relative_squared_error: f64,
    pub iterations: usize,
    pub complete_frame_bytes: usize,
}
fn pattern(mut code: usize) -> [f32; DIM] {
    std::array::from_fn(|_| {
        let v = (code % 3) as f32 - 1.0;
        code /= 3;
        v
    })
}
fn code(block: &crate::kernel::ternary::BlockPTQ1_0, start: usize) -> usize {
    let mut p = 1;
    let mut code = 0;
    for j in 0..DIM {
        code += (block.trit(start + j) + 1) as usize * p;
        p *= 3;
    }
    code
}
fn distance(a: &[f32; DIM], b: &[f32; DIM]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum()
}
fn nearest(p: &[f32; DIM], book: &[[f32; DIM]]) -> (usize, f64) {
    book.iter()
        .enumerate()
        .map(|(i, b)| (i, distance(p, b)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}
fn align(n: usize, a: usize) -> Result<usize, String> {
    n.checked_add(a - 1)
        .map(|v| v & !(a - 1))
        .ok_or_else(|| "alignment overflow".into())
}
pub fn train(
    raw: &[u8],
    rows: usize,
    cols: usize,
    bits: u32,
    iterations: usize,
) -> Result<(Vec<u8>, TrainingReport), String> {
    if !(4..=6).contains(&bits) || iterations == 0 || iterations > 100 {
        return Err("vector bits must be 4..6, iterations 1..100".into());
    }
    let count = rows.checked_mul(cols).ok_or("matrix overflow")?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(128) || count / 128 * 28 != raw.len() {
        return Err("invalid PTQ source shape".into());
    }
    let mut weights = vec![0.0f64; PATTERNS];
    let mut counts = vec![0u64; PATTERNS];
    for raw in raw.as_chunks::<28>().0 {
        let block = block_from_bytes(raw)?;
        let scale = block.scale() as f64;
        for v in 0..16 {
            let c = code(&block, v * DIM);
            weights[c] += scale * scale;
            counts[c] += 1;
        }
    }
    let patterns: Vec<_> = (0..PATTERNS).map(pattern).collect();
    let k = 1usize << bits;
    let first = (0..PATTERNS)
        .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
        .unwrap();
    let mut book = vec![patterns[first]];
    let mut min_distance = vec![f64::INFINITY; PATTERNS];
    while book.len() < k {
        let center = book.last().unwrap();
        for i in 0..PATTERNS {
            min_distance[i] = min_distance[i].min(distance(&patterns[i], center));
        }
        let next = (0..PATTERNS)
            .max_by(|&a, &b| {
                (weights[a] * min_distance[a]).total_cmp(&(weights[b] * min_distance[b]))
            })
            .unwrap();
        if weights[next] * min_distance[next] == 0.0 {
            book.push(patterns[book.len() % PATTERNS]);
        } else {
            book.push(patterns[next]);
        }
    }
    let mut assignments = vec![0usize; PATTERNS];
    for _ in 0..iterations {
        let mut sums = vec![[0.0f64; DIM]; k];
        let mut masses = vec![0.0f64; k];
        for i in 0..PATTERNS {
            if weights[i] == 0.0 {
                continue;
            }
            let (c, _) = nearest(&patterns[i], &book);
            masses[c] += weights[i];
            for j in 0..DIM {
                sums[c][j] += weights[i] * patterns[i][j] as f64;
            }
        }
        for c in 0..k {
            if masses[c] > 0.0 {
                for j in 0..DIM {
                    book[c][j] = (sums[c][j] / masses[c]) as f32;
                }
            }
        }
    }
    let mut error = 0.0;
    let mut energy = 0.0;
    for i in 0..PATTERNS {
        let (c, d) = nearest(&patterns[i], &book);
        assignments[i] = c;
        error += weights[i] * d;
        energy += weights[i] * patterns[i].iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
    }
    let groups = count / 128;
    let scale_start = 64 + k * DIM * 4;
    let index_start = align(scale_start + groups * 2, 32)?;
    let index_bytes = (count / DIM)
        .checked_mul(bits as usize)
        .ok_or("index overflow")?
        .div_ceil(8);
    let mut out = vec![
        0u8;
        index_start
            .checked_add(index_bytes)
            .ok_or("frame overflow")?
    ];
    out[..8].copy_from_slice(b"SPKVQ01\0");
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&(DIM as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(k as u32).to_le_bytes());
    out[20..24].copy_from_slice(&bits.to_le_bytes());
    for (at, n) in [
        (24, rows),
        (32, cols),
        (40, groups),
        (48, scale_start),
        (56, index_start),
    ] {
        out[at..at + 8].copy_from_slice(&(n as u64).to_le_bytes());
    }
    for (c, center) in book.iter().enumerate() {
        for (j, v) in center.iter().enumerate() {
            out[64 + (c * DIM + j) * 4..68 + (c * DIM + j) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    for (g, raw) in raw.as_chunks::<28>().0.iter().enumerate() {
        let block = block_from_bytes(raw)?;
        out[scale_start + g * 2..scale_start + g * 2 + 2].copy_from_slice(&raw[26..28]);
        for v in 0..16 {
            let c = assignments[code(&block, v * DIM)];
            let bit = (g * 16 + v) * bits as usize;
            let byte = index_start + bit / 8;
            let packed = (c as u16) << (bit % 8);
            out[byte] |= packed as u8;
            if bit % 8 + bits as usize > 8 {
                out[byte + 1] |= (packed >> 8) as u8;
            }
        }
    }
    let report = TrainingReport {
        bits_per_vector: bits,
        vectors: (count / DIM) as u64,
        observed_patterns: counts.iter().filter(|&&n| n > 0).count(),
        weighted_squared_error: error,
        reference_squared_energy: energy,
        relative_squared_error: if energy > 0.0 { error / energy } else { 0.0 },
        iterations,
        complete_frame_bytes: out.len(),
    };
    Ok((out, report))
}
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    bytes: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    pub bits: usize,
    pub k: usize,
    scales: usize,
    indices: usize,
    affine: Option<usize>,
}
fn word(b: &[u8], at: usize) -> Result<usize, String> {
    usize::try_from(u64::from_le_bytes(
        b.get(at..at + 8)
            .ok_or("truncated VQ integer")?
            .try_into()
            .unwrap(),
    ))
    .map_err(|_| "VQ integer overflow".into())
}
fn small(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}
impl<'a> Frame<'a> {
    /// Header view into a previously validated immutable archive slice.
    pub(crate) fn validated(bytes: &'a [u8]) -> Self {
        let rows = word(bytes, 24).unwrap();
        let cols = word(bytes, 32).unwrap();
        let bits = small(bytes, 20);
        let indices = word(bytes, 56).unwrap();
        Self {
            bytes,
            rows,
            cols,
            bits,
            k: small(bytes, 16),
            scales: word(bytes, 48).unwrap(),
            indices,
            affine: if small(bytes, 8) == 2 {
                Some(align(indices + rows * cols / 8 * bits / 8, 16).unwrap())
            } else {
                None
            },
        }
    }

    pub fn parse(b: &'a [u8]) -> Result<Self, String> {
        if b.len() < 64
            || &b[..8] != b"SPKVQ01\0"
            || !matches!(small(b, 8), 1 | 2)
            || small(b, 12) != DIM
        {
            return Err("invalid vector frame header".into());
        }
        let k = small(b, 16);
        let bits = small(b, 20);
        if !(4..=6).contains(&bits) || k != 1usize << bits {
            return Err("invalid vector codebook size".into());
        }
        let rows = word(b, 24)?;
        let cols = word(b, 32)?;
        let n = rows.checked_mul(cols).ok_or("vector shape overflow")?;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(128) || word(b, 40)? != n / 128 {
            return Err("invalid vector matrix dimensions".into());
        }
        let scales = word(b, 48)?;
        let indices = word(b, 56)?;
        let expected = align(
            scales
                .checked_add(n / 128 * 2)
                .ok_or("scale range overflow")?,
            32,
        )?;
        let payload_end = indices
            .checked_add(
                (n / DIM)
                    .checked_mul(bits)
                    .ok_or("index range overflow")?
                    .div_ceil(8),
            )
            .ok_or("payload end overflow")?;
        let affine = if small(b, 8) == 2 {
            Some(align(payload_end, 16)?)
        } else {
            None
        };
        let length = if let Some(at) = affine {
            at.checked_add(rows.checked_mul(8).ok_or("affine shape overflow")?)
                .ok_or("affine length overflow")?
        } else {
            payload_end
        };
        if scales != 64 + k * DIM * 4
            || indices != expected
            || indices > b.len()
            || length != b.len()
            || b[scales + n / 128 * 2..indices].iter().any(|&v| v != 0)
        {
            return Err("invalid vector payload offsets or length".into());
        }
        if let Some(at) = affine {
            if b[payload_end..at].iter().any(|&v| v != 0) {
                return Err("invalid affine alignment padding".into());
            }
        }
        for bytes in b[64..scales].as_chunks::<4>().0 {
            if !f32::from_le_bytes(*bytes).is_finite() {
                return Err("nonfinite codebook entry".into());
            }
        }
        for bytes in b[scales..scales + n / 128 * 2].as_chunks::<2>().0 {
            let s = crate::kernel::f16::f16_to_f32(u16::from_le_bytes(*bytes));
            if !s.is_finite() || s < 0.0 {
                return Err("invalid vector scale".into());
            }
        }
        if let Some(at) = affine {
            for raw in b[at..].as_chunks::<4>().0 {
                if !f32::from_le_bytes(*raw).is_finite() {
                    return Err("nonfinite reconstruction affine parameter".into());
                }
            }
        }
        Ok(Self {
            affine,
            bytes: b,
            rows,
            cols,
            bits,
            k,
            scales,
            indices,
        })
    }
    pub fn index(&self, vector: usize) -> usize {
        let bit = vector * self.bits;
        let byte = self.indices + bit / 8;
        let mut code = self.bytes[byte] as u16;
        if bit % 8 + self.bits > 8 {
            code |= (self.bytes[byte + 1] as u16) << 8;
        }
        ((code >> (bit % 8)) & ((1 << self.bits) - 1)) as usize
    }
    pub fn value(&self, i: usize) -> f32 {
        let c = self.index(i / DIM);
        let at = 64 + (c * DIM + i % DIM) * 4;
        let center = f32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap());
        let scale = crate::kernel::f16::f16_to_f32(u16::from_le_bytes(
            self.bytes[self.scales + i / 128 * 2..self.scales + i / 128 * 2 + 2]
                .try_into()
                .unwrap(),
        ));
        center * scale
    }
    pub fn gemv(&self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if self.rows != word(self.bytes, 24)?
            || self.cols != word(self.bytes, 32)?
            || self.bits != small(self.bytes, 20)
        {
            return Err("mutated vector frame dimensions".into());
        }
        if x.len() != self.cols || y.len() != self.rows {
            return Err("vector GEMV shape mismatch".into());
        }
        if std::env::var_os("SPARK_SCALAR").is_none()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // SAFETY: feature detection, validated frame offsets, exact vector
            // lengths and widths divisible by 128 guarantee in-bounds loads.
            unsafe {
                self.gemv_avx2(x, y);
            }
            Ok(())
        } else {
            self.gemv_scalar(x, y)
        }
    }
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemv_avx2(&self, x: &[f32], y: &mut [f32]) {
        use std::arch::x86_64::*;
        for (row, out) in y.iter_mut().enumerate() {
            let mut sum = _mm256_setzero_ps();
            for col in (0..self.cols).step_by(8) {
                let i = row * self.cols + col;
                let code = self.index(i / 8);
                let center = _mm256_loadu_ps(self.bytes.as_ptr().add(64 + code * 32).cast::<f32>());
                let scale = crate::kernel::f16::f16_to_f32(u16::from_le_bytes([
                    self.bytes[self.scales + i / 128 * 2],
                    self.bytes[self.scales + i / 128 * 2 + 1],
                ]));
                sum = _mm256_fmadd_ps(
                    _mm256_mul_ps(center, _mm256_set1_ps(scale)),
                    _mm256_loadu_ps(x.as_ptr().add(col)),
                    sum,
                );
            }
            let mut lanes = [0.0; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sum);
            *out = lanes.iter().sum();
            if let Some(at) = self.affine {
                let gain = f32::from_le_bytes(
                    self.bytes[at + row * 4..at + row * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let bias = f32::from_le_bytes(
                    self.bytes[at + (self.rows + row) * 4..at + (self.rows + row) * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                *out = out.mul_add(gain, bias);
            }
        }
    }
    pub fn gemv_scalar(&self, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if x.len() != self.cols || y.len() != self.rows {
            return Err("vector GEMV shape mismatch".into());
        }
        for (row, y) in y.iter_mut().enumerate() {
            *y = (0..self.cols).fold(0.0, |sum, j| {
                self.value(row * self.cols + j).mul_add(x[j], sum)
            });
            if let Some(at) = self.affine {
                let gain = f32::from_le_bytes(
                    self.bytes[at + row * 4..at + row * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let bias = f32::from_le_bytes(
                    self.bytes[at + (self.rows + row) * 4..at + (self.rows + row) * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                *y = y.mul_add(gain, bias);
            }
        }
        Ok(())
    }
}
/// Serialized length after adding or composing a row-wise affine correction.
pub fn affine_frame_size(bytes: &[u8]) -> Result<usize, String> {
    let frame = Frame::parse(bytes)?;
    let end = frame.indices + frame.rows * frame.cols / DIM * frame.bits / 8;
    align(end, 16)?
        .checked_add(frame.rows.checked_mul(8).ok_or("affine row overflow")?)
        .ok_or_else(|| "affine frame length overflow".into())
}

/// Compose calibrated per-output gain/bias with an existing correction when
/// present. Indices and codebooks remain unchanged; v2 frames do not grow again.
pub fn affine_frame(bytes: &[u8], gains: &[f32], biases: &[f32]) -> Result<Vec<u8>, String> {
    let frame = Frame::parse(bytes)?;
    if gains.len() != frame.rows
        || biases.len() != frame.rows
        || gains.iter().chain(biases).any(|v| !v.is_finite())
    {
        return Err("invalid affine reconstruction shape or values".into());
    }
    let end = frame.indices + frame.rows * frame.cols / DIM * frame.bits / 8;
    let at = align(end, 16)?;
    let mut out = bytes[..end].to_vec();
    out[8..12].copy_from_slice(&2u32.to_le_bytes());
    out.resize(affine_frame_size(bytes)?, 0);
    for row in 0..frame.rows {
        let read = |offset| f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let (old_gain, old_bias) = frame
            .affine
            .map(|old| (read(old + row * 4), read(old + (frame.rows + row) * 4)))
            .unwrap_or((1.0, 0.0));
        let gain = old_gain * gains[row];
        let bias = old_bias.mul_add(gains[row], biases[row]);
        out[at + row * 4..at + row * 4 + 4].copy_from_slice(&gain.to_le_bytes());
        out[at + (frame.rows + row) * 4..at + (frame.rows + row) * 4 + 4]
            .copy_from_slice(&bias.to_le_bytes());
    }
    Frame::parse(&out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_affine_reconstruction_composes_without_growing_or_repacking() {
        let raw = &include_bytes!("../../tests/fixtures/bonsai25-PTQ1_0.bytes")[..55 * 28];
        let (base, _) = train(raw, 5, 1408, 5, 3).unwrap();
        let once = affine_frame(&base, &[1.5; 5], &[-0.25; 5]).unwrap();
        let twice = affine_frame(&once, &[0.75; 5], &[0.125; 5]).unwrap();
        assert_eq!(once.len(), twice.len());
        assert_eq!(twice.len(), affine_frame_size(&base).unwrap());
        let a = Frame::parse(&once).unwrap();
        let b = Frame::parse(&twice).unwrap();
        let x = vec![0.125; 1408];
        let mut y = [0.0; 5];
        let mut z = [0.0; 5];
        a.gemv_scalar(&x, &mut y).unwrap();
        b.gemv_scalar(&x, &mut z).unwrap();
        for (y, z) in y.iter().zip(z) {
            assert!((z - y.mul_add(0.75, 0.125)).abs() < 1e-5);
        }
        for i in 0..5 * 1408 {
            assert_eq!(a.value(i), b.value(i));
        }
    }
    #[test]
    fn trained_real_weights_match_reported_distortion_and_serialized_size() {
        let raw = include_bytes!("../../tests/fixtures/bonsai25-PTQ1_0.bytes");
        for bits in [4, 5, 6] {
            let (b, r) = train(raw, 4, 4096, bits, 4).unwrap();
            let f = Frame::parse(&b).unwrap();
            assert_eq!(b.len(), r.complete_frame_bytes);
            if bits < 6 {
                assert!(b.len() < raw.len());
            } else {
                assert!(
                    b.len() > raw.len(),
                    "small frames must account for codebook overhead"
                );
            }
            let mut actual = 0.0;
            for (g, bytes) in raw.as_chunks::<28>().0.iter().enumerate() {
                let block = block_from_bytes(bytes).unwrap();
                for j in 0..128 {
                    actual += (block.weight(j) as f64 - f.value(g * 128 + j) as f64).powi(2)
                }
            }
            assert!(
                (actual - r.weighted_squared_error).abs()
                    < 1e-5 * r.weighted_squared_error.max(1.0)
            );
            let x = vec![0.125; 4096];
            let mut y = [0.0; 4];
            f.gemv(&x, &mut y).unwrap();
            assert!(y.iter().all(|v| v.is_finite()));
            let mut reference = [0.0; 4];
            f.gemv_scalar(&x, &mut reference).unwrap();
            for (a, b) in y.iter().zip(reference) {
                assert!((a - b).abs() < 2e-4 * b.abs().max(0.01));
            }

            for n in [0, 63, 64, b.len() - 1] {
                assert!(Frame::parse(&b[..n]).is_err())
            }
        }
    }
}
