//! Signed orthogonal transforms specified by PrismML's GGUF metadata.
//! Forward R = H D, inverse R^-1 = D H, with normalized blockwise Sylvester H.
use crate::loader::gguf::{GgufError, GgufModel, MetadataValue, TensorInfo};
#[derive(Debug, Clone, Copy)]
pub struct Rotation<'a> {
    pub block: usize,
    signs: &'a [u8],
    pub inverse: bool,
}
fn error(s: impl Into<String>) -> GgufError {
    GgufError::InvalidFormat(s.into())
}
fn array_i32<'a>(model: &GgufModel<'a>, key: &str) -> Result<&'a [u8], GgufError> {
    let MetadataValue::Raw {
        type_code: 9,
        bytes,
    } = model
        .metadata_value(key)
        .ok_or_else(|| error(format!("missing {key}")))?
    else {
        return Err(error(format!("{key} must be an array")));
    };
    if bytes.len() < 12 || u32::from_le_bytes(bytes[..4].try_into().unwrap()) != 5 {
        return Err(error(format!("{key} must be int32 array")));
    }
    let count = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
    if count.checked_mul(4) != Some((bytes.len() - 12) as u64) {
        return Err(error("invalid sign array length"));
    }
    Ok(&bytes[12..])
}
impl<'a> Rotation<'a> {
    pub fn validate_manifest(model: &GgufModel<'a>) -> Result<(), GgufError> {
        if model.metadata_value("prism.hadamard.version").is_none() {
            return Ok(());
        }
        let mut seen = std::collections::HashSet::new();
        for key in [
            "prism.hadamard.weight_names",
            "prism.hadamard.inverse_weight_names",
        ] {
            let names = model
                .metadata_value(key)
                .and_then(|v| v.array_strings())
                .ok_or_else(|| error(format!("missing {key}")))?;
            for name in names {
                if !seen.insert(name) {
                    return Err(error("duplicate or overlapping Hadamard tensor"));
                }
                let tensor = model
                    .tensor(name)
                    .ok_or_else(|| error(format!("Hadamard manifest references missing {name}")))?;
                if tensor.ggml_type != 143 || tensor.dimensions.len() != 2 {
                    return Err(error("unsupported transformed tensor type or rank"));
                }
                let rotation = Self::for_tensor(model, tensor)?
                    .ok_or_else(|| error("missing tensor rotation"))?;
                if rotation.inverse && name != "token_embd.weight" {
                    return Err(error("unsupported inverse transform tensor"));
                }
            }
        }
        Ok(())
    }

    pub fn for_tensor(
        model: &GgufModel<'a>,
        tensor: &TensorInfo<'_>,
    ) -> Result<Option<Self>, GgufError> {
        if model.metadata_value("prism.hadamard.version").is_none() {
            return Ok(None);
        }
        if model
            .metadata_value("prism.hadamard.version")
            .and_then(|v| v.as_u64())
            != Some(1)
        {
            return Err(error("unsupported Hadamard metadata version"));
        }
        let text = |key: &str| model.metadata_value(key).and_then(|v| v.as_str());
        if text("prism.hadamard.transform") != Some("normalized-sylvester-walsh-hadamard")
            || text("prism.hadamard.axis") != Some("input-last-dimension")
            || text("prism.hadamard.sign_mode") != Some("explicit")
        {
            return Err(error("unsupported Hadamard convention"));
        }
        let names = |key: &str| {
            model
                .metadata_value(key)
                .and_then(|v| v.array_strings())
                .ok_or_else(|| error(format!("missing {key}")))
        };
        let forward = names("prism.hadamard.weight_names")?.contains(&tensor.name);
        let inverse = names("prism.hadamard.inverse_weight_names")?.contains(&tensor.name);
        if forward && inverse {
            return Err(error("overlapping transform manifests"));
        }
        if !forward && !inverse {
            return Ok(None);
        }
        let block = model
            .metadata_value("prism.hadamard.block_size")
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| error("invalid Hadamard block size"))?;
        let width = usize::try_from(
            *tensor
                .dimensions
                .first()
                .ok_or_else(|| error("missing tensor width"))?,
        )
        .map_err(|_| error("tensor width overflow"))?;
        if !matches!(block, 512 | 1024 | 2048 | 4096) || !width.is_multiple_of(block) {
            return Err(error("invalid Hadamard block/width"));
        }
        let widths = array_i32(model, "prism.hadamard.sign_widths")?;
        let values = array_i32(model, "prism.hadamard.sign_values")?;
        let mut offset = 0usize;
        let mut found = None;
        let mut seen = std::collections::HashSet::new();
        for raw in widths.as_chunks::<4>().0 {
            let n = usize::try_from(i32::from_le_bytes(*raw))
                .map_err(|_| error("negative sign width"))?;
            if n == 0 || !seen.insert(n) {
                return Err(error("zero or duplicate sign width"));
            }
            let end = offset
                .checked_add(
                    n.checked_mul(4)
                        .ok_or_else(|| error("sign length overflow"))?,
                )
                .ok_or_else(|| error("sign offset overflow"))?;
            let signs = values
                .get(offset..end)
                .ok_or_else(|| error("truncated signs"))?;
            if signs
                .as_chunks::<4>()
                .0
                .iter()
                .any(|s| !matches!(i32::from_le_bytes(*s), -1 | 1))
            {
                return Err(error("sign must be -1 or +1"));
            }
            if n == width {
                found = Some(signs)
            }
            offset = end;
        }
        if offset != values.len() {
            return Err(error("trailing signs"));
        }
        Ok(Some(Self {
            block,
            signs: found.ok_or_else(|| error("missing signs for tensor width"))?,
            inverse,
        }))
    }
    pub fn apply(&self, values: &mut [f32]) -> Result<(), String> {
        if values.len().checked_mul(4) != Some(self.signs.len())
            || !values.len().is_multiple_of(self.block)
        {
            return Err("Hadamard width mismatch".into());
        }
        let sign =
            |i: usize| i32::from_le_bytes(self.signs[i * 4..i * 4 + 4].try_into().unwrap()) as f32;
        if !self.inverse {
            for (i, x) in values.iter_mut().enumerate() {
                *x *= sign(i)
            }
        }
        for chunk in values.chunks_exact_mut(self.block) {
            let mut step = 1;
            while step < self.block {
                for group in chunk.chunks_exact_mut(step * 2) {
                    let (a, b) = group.split_at_mut(step);
                    for (x, y) in a.iter_mut().zip(b) {
                        let p = *x;
                        let q = *y;
                        *x = p + q;
                        *y = p - q;
                    }
                }
                step *= 2;
            }
            let scale = (self.block as f32).sqrt().recip();
            for x in chunk {
                *x *= scale;
            }
        }
        if self.inverse {
            for (i, x) in values.iter_mut().enumerate() {
                *x *= sign(i)
            }
        }
        Ok(())
    }
}
/// Native GDN state uses original interleaved heads (h % key_heads). The folded
/// output projection expects key-head groups, as explicitly declared by GGUF.
pub fn group_recurrent_values(
    values: &mut [f32],
    key_heads: usize,
    value_heads: usize,
    dim: usize,
) -> Result<(), String> {
    if key_heads == 0
        || !value_heads.is_multiple_of(key_heads)
        || values.len() != value_heads.checked_mul(dim).ok_or("head shape overflow")?
    {
        return Err("invalid grouped recurrent shape".into());
    }
    let original = values.to_vec();
    let repeats = value_heads / key_heads;
    for k in 0..key_heads {
        for r in 0..repeats {
            let src = (r * key_heads + k) * dim;
            let dst = (k * repeats + r) * dim;
            values[dst..dst + dim].copy_from_slice(&original[src..src + dim]);
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_transform_matches_dense_orthogonal_matrix() {
        let n = 1024;
        let signs: Vec<u8> = (0..n)
            .flat_map(|i| if i % 3 == 0 { -1i32 } else { 1 }.to_le_bytes())
            .collect();
        let rotation = Rotation {
            block: n,
            signs: &signs,
            inverse: false,
        };
        let input: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
        let mut actual = input.clone();
        rotation.apply(&mut actual).unwrap();
        for (row, &got) in actual.iter().enumerate() {
            let expected = (0..n)
                .map(|i| {
                    let h = if (row & i).count_ones() % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let d = if i % 3 == 0 { -1.0 } else { 1.0 };
                    h * d * input[i] as f64 / 32.0
                })
                .sum::<f64>();
            assert!((got as f64 - expected).abs() < 2e-6);
        }
        Rotation {
            inverse: true,
            ..rotation
        }
        .apply(&mut actual)
        .unwrap();
        for (a, b) in actual.iter().zip(input) {
            assert!((a - b).abs() < 1e-6);
        }
    }
    #[test]
    fn recurrent_grouping_preserves_each_value() {
        let mut values: Vec<f32> = (0..12).map(|v| v as f32).collect();
        group_recurrent_values(&mut values, 2, 6, 2).unwrap();
        assert_eq!(values, [0., 1., 4., 5., 8., 9., 2., 3., 6., 7., 10., 11.]);
    }
}
