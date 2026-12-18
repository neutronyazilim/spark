//! Validated Spark model container. Original GGUF metadata is retained for
//! tokenizer/architecture provenance; its offsets refer to the source GGUF.
use super::sq0_8::Frame;
use crate::loader::gguf::GgufModel;

pub struct Container<'a> {
    pub model: GgufModel<'a>,
    bytes: &'a [u8],
    entries: Vec<(usize, usize, bool)>,
}
fn word(bytes: &[u8], offset: usize) -> Result<usize, String> {
    let value = u64::from_le_bytes(
        bytes
            .get(offset..offset + 8)
            .ok_or("truncated container word")?
            .try_into()
            .unwrap(),
    );
    usize::try_from(value).map_err(|_| "container word exceeds address space".into())
}
impl<'a> Container<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < 64
            || &bytes[..8] != b"SPARKSQM"
            || bytes[8..12] != 1u32.to_le_bytes()
            || bytes[48..64].iter().any(|&v| v != 0)
            || word(bytes, 40)? != bytes.len()
        {
            return Err("invalid Spark SQ model container header".into());
        }
        let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let header_len = word(bytes, 16)?;
        let directory = word(bytes, 24)?;
        let start = word(bytes, 32)?;
        if directory != 64usize.checked_add(header_len).ok_or("header overflow")? {
            return Err("invalid metadata directory offset".into());
        }
        let table_end = directory
            .checked_add(count.checked_mul(32).ok_or("directory overflow")?)
            .ok_or("directory overflow")?;
        let aligned_end = table_end
            .checked_add(255)
            .ok_or("directory alignment overflow")?
            & !255;
        if start != aligned_end
            || start > bytes.len()
            || bytes[table_end..start].iter().any(|&v| v != 0)
        {
            return Err("invalid container data start".into());
        }
        let model = GgufModel::parse(bytes.get(64..directory).ok_or("truncated GGUF header")?)
            .map_err(|e| e.to_string())?;
        if model.tensor_data_offset() != header_len || model.tensors().len() != count {
            return Err("metadata tensor count or length mismatch".into());
        }
        // Validate the original layout as well; no untrusted offsets are used
        // to address container data.
        let mut original_end = header_len as u64;
        for t in model.tensors() {
            original_end = original_end.max(
                (header_len as u64)
                    .checked_add(t.offset)
                    .and_then(|v| v.checked_add(t.storage_bytes().ok()?))
                    .ok_or("original tensor overflow")?,
            );
        }
        model
            .validate_tensor_layout(original_end)
            .map_err(|e| e.to_string())?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|e| e.to_string())?;
        let mut previous = start;
        for (i, t) in model.tensors().iter().enumerate() {
            let at = directory + i * 32;
            let index = word(bytes, at)?;
            let offset = word(bytes, at + 8)?;
            let len = word(bytes, at + 16)?;
            let codec = word(bytes, at + 24)?;
            let aligned = previous
                .checked_add(255)
                .ok_or("payload alignment overflow")?
                & !255;
            let end = offset.checked_add(len).ok_or("payload overflow")?;
            if index != i
                || offset != aligned
                || codec > 1
                || end > bytes.len()
                || bytes[previous..offset].iter().any(|&v| v != 0)
            {
                return Err("invalid container entry".into());
            }
            let payload = &bytes[offset..end];
            if codec == 1 {
                if t.ggml_type != 143 || t.dimensions.len() != 2 {
                    return Err("frame on unsupported source tensor".into());
                }
                let f = Frame::parse(payload)?;
                if f.cols as u64 != t.dimensions[0] || f.rows as u64 != t.dimensions[1] {
                    return Err("frame dimensions differ from metadata".into());
                }
            } else if len as u64 != t.storage_bytes().map_err(|e| e.to_string())? {
                return Err("raw tensor length mismatch".into());
            }
            entries.push((offset, len, codec == 1));
            previous = end;
        }
        if previous != bytes.len() {
            return Err("unreferenced trailing container bytes".into());
        }
        Ok(Self {
            model,
            bytes,
            entries,
        })
    }
    pub fn tensor(&self, index: usize) -> Option<(&'a [u8], bool)> {
        self.entries
            .get(index)
            .map(|&(at, len, encoded)| (&self.bytes[at..at + len], encoded))
    }
    pub fn verify_source(&self, original: &GgufModel<'_>) -> Result<(), String> {
        if original.tensors().len() != self.entries.len() {
            return Err("source tensor count mismatch".into());
        }
        for (i, (a, b)) in self
            .model
            .tensors()
            .iter()
            .zip(original.tensors())
            .enumerate()
        {
            if a.name != b.name || a.dimensions != b.dimensions || a.ggml_type != b.ggml_type {
                return Err("source tensor identity mismatch".into());
            }
            let size = usize::try_from(b.storage_bytes().map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let raw = original.tensor_bytes(b, size).map_err(|e| e.to_string())?;
            let (payload, encoded) = self.tensor(i).unwrap();
            if encoded {
                Frame::parse(payload)?.verify_ptq1(raw)?;
            } else if raw != payload {
                return Err(format!("raw tensor {} differs", b.name));
            }
        }
        Ok(())
    }
}
