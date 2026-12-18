//! Streaming lossy model conversion. Original metadata and protected tensors
//! remain byte-exact; every learned frame is explicitly marked as lossy.
use super::vector::{self, Frame};
use crate::loader::gguf::GgufModel;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{Seek, Write},
    path::Path,
};
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Policy {
    pub default_bits: u32,
    pub tensor_bits: HashMap<String, u32>,
    pub protected: Vec<String>,
    pub iterations: usize,
    pub budget_bytes: u64,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            default_bits: 5,
            tensor_bits: HashMap::new(),
            protected: vec!["token_embd.weight".into(), "output.weight".into()],
            iterations: 10,
            budget_bytes: super::MAX_MODEL_BYTES,
        }
    }
}
fn align(n: u64, a: u64) -> Result<u64, String> {
    n.checked_add(a - 1)
        .map(|v| v & !(a - 1))
        .ok_or_else(|| "alignment overflow".into())
}
fn zeros(f: &mut File, n: u64) -> std::io::Result<()> {
    let zero = [0u8; 256];
    let mut left = n;
    while left != 0 {
        let k = left.min(256) as usize;
        f.write_all(&zero[..k])?;
        left -= k as u64;
    }
    Ok(())
}
fn frame_size(rows: u64, cols: u64, bits: u32) -> Result<u64, String> {
    if !(4..=6).contains(&bits) {
        return Err("vector bits must be 4..6".into());
    }
    let n = rows.checked_mul(cols).ok_or("matrix overflow")?;
    align(64 + (1u64 << bits) * 8 * 4 + n / 128 * 2, 32)?
        .checked_add(n / 8 * bits as u64 / 8)
        .ok_or_else(|| "frame size overflow".into())
}
pub fn pack(
    input: &Path,
    output: &Path,
    policy: &Policy,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    super::validate_model_budget(policy.budget_bytes)?;
    let file = File::open(input)?;
    // SAFETY: source file must remain immutable for conversion; mapping is held
    // until all borrowed tensors and metadata are no longer used.
    let mmap = unsafe { Mmap::map(&file)? };
    let model = GgufModel::parse(&mmap)?;
    model.validate_tensor_layout(mmap.len() as u64)?;
    if output.exists() {
        return Err("output already exists".into());
    }
    for name in policy.tensor_bits.keys().chain(policy.protected.iter()) {
        if model.tensor(name).is_none() {
            return Err(format!("policy references missing tensor {name}").into());
        }
    }
    let header = model.tensor_data_offset() as u64;
    let directory = 64 + header;
    let start = align(directory + model.tensors().len() as u64 * 32, 256)?;
    let mut entries = Vec::new();
    let mut total = start;
    for t in model.tensors() {
        let encoded = t.ggml_type == 143 && !policy.protected.iter().any(|n| n == t.name);
        let bits = *policy
            .tensor_bits
            .get(t.name)
            .unwrap_or(&policy.default_bits);
        let size = if encoded {
            if t.dimensions.len() != 2 {
                return Err("vector source must be rank 2".into());
            }
            frame_size(t.dimensions[1], t.dimensions[0], bits)?
        } else {
            t.storage_bytes()?
        };
        total = align(total, 256)?;
        entries.push((total, size, encoded, bits));
        total = total.checked_add(size).ok_or("archive size overflow")?;
    }
    if total > policy.budget_bytes {
        return Err(format!("complete vector archive requires {total} bytes, above policy budget {}; no output written",policy.budget_bytes).into());
    }
    let temporary = output.with_extension("svq.partial");
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let result = (|| -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        out.write_all(b"SPARKVQM")?;
        out.write_all(&1u32.to_le_bytes())?;
        out.write_all(&(model.tensors().len() as u32).to_le_bytes())?;
        for n in [header, directory, start, total, 0, 0] {
            out.write_all(&n.to_le_bytes())?
        }
        out.write_all(&mmap[..header as usize])?;
        for (i, &(at, len, encoded, _)) in entries.iter().enumerate() {
            for n in [i as u64, at, len, u64::from(encoded)] {
                out.write_all(&n.to_le_bytes())?
            }
        }
        let mut cursor = directory + entries.len() as u64 * 32;
        let mut reports = Vec::new();
        for (t, &(at, len, encoded, bits)) in model.tensors().iter().zip(&entries) {
            zeros(&mut out, at - cursor)?;
            let raw = model.tensor_bytes(t, usize::try_from(t.storage_bytes()?)?)?;
            if encoded {
                eprintln!("training {} at {bits} bits/vector", t.name);
                let (bytes, report) = vector::train(
                    raw,
                    usize::try_from(t.dimensions[1])?,
                    usize::try_from(t.dimensions[0])?,
                    bits,
                    policy.iterations,
                )?;
                if bytes.len() as u64 != len {
                    return Err("frame size differs from planning".into());
                }
                Frame::parse(&bytes)?;
                out.write_all(&bytes)?;
                reports.push(
                    serde_json::json!({"name":t.name,"source_bytes":raw.len(),"training":report}),
                );
            } else {
                out.write_all(raw)?;
            }
            cursor = at + len;
        }
        if out.stream_position()? != total {
            return Err("archive size mismatch".into());
        }
        out.sync_all()?;
        fs::hard_link(&temporary, output)?;
        Ok(
            serde_json::json!({"file":output,"complete_bytes":total,"source_bytes":mmap.len(),"fits_3GB":total<=super::PREFERRED_MODEL_BYTES,"budget_bytes":policy.budget_bytes,"fits_budget":total<=policy.budget_bytes,"lossless":false,"policy":policy,"tensors":reports,"quality_status":"not yet evaluated; weight MSE is not model quality"}),
        )
    })();
    drop(out);
    let _ = fs::remove_file(&temporary);
    result
}
pub struct Archive {
    mmap: Mmap,
    frames: HashMap<String, (usize, usize)>,
}
fn word(b: &[u8], at: usize) -> Result<usize, String> {
    usize::try_from(u64::from_le_bytes(
        b.get(at..at + 8)
            .ok_or("truncated archive integer")?
            .try_into()
            .unwrap(),
    ))
    .map_err(|_| "archive integer overflow".into())
}
impl Archive {
    pub fn load(path: &Path, source: &GgufModel<'_>) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        // SAFETY: archived weights are immutable for the lifetime of this mapping.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
        let frames = Self::validate_bytes(&mmap, source)?;
        Ok(Self { mmap, frames })
    }
    pub(crate) fn validate_bytes(
        b: &[u8],
        source: &GgufModel<'_>,
    ) -> Result<HashMap<String, (usize, usize)>, String> {
        if b.len() < 64
            || &b[..8] != b"SPARKVQM"
            || b[8..12] != 1u32.to_le_bytes()
            || b[48..64].iter().any(|&v| v != 0)
            || word(b, 40)? != b.len()
        {
            return Err("invalid vector archive header".into());
        }
        let count = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        let header = word(b, 16)?;
        let directory = word(b, 24)?;
        let start = word(b, 32)?;
        if count != source.tensors().len()
            || header != source.tensor_data_offset()
            || directory != 64usize.checked_add(header).ok_or("header overflow")?
        {
            return Err("vector archive identity mismatch".into());
        }
        let end = directory
            .checked_add(count.checked_mul(32).ok_or("directory overflow")?)
            .ok_or("directory overflow")?;
        if align(end as u64, 256)? as usize != start
            || start > b.len()
            || b[end..start].iter().any(|&v| v != 0)
        {
            return Err("invalid vector archive directory".into());
        }
        let original = GgufModel::parse(&b[64..directory]).map_err(|e| e.to_string())?;
        if original.tensors().len() != count {
            return Err("archived metadata tensor count differs".into());
        }
        for (a, c) in original.tensors().iter().zip(source.tensors()) {
            if a.name != c.name || a.ggml_type != c.ggml_type || a.dimensions != c.dimensions {
                return Err("vector source tensor mismatch".into());
            }
        }
        // Compare complete metadata values, including tokenizer and explicit signs.
        if original.metadata().len() != source.metadata().len()
            || original
                .metadata()
                .iter()
                .zip(source.metadata())
                .any(|(a, c)| {
                    a.key != c.key
                        || a.value.type_code() != c.value.type_code()
                        || a.value.raw_bytes() != c.value.raw_bytes()
                })
        {
            return Err("vector source metadata mismatch".into());
        }
        let mut frames = HashMap::new();
        let mut previous = start;
        for (i, t) in source.tensors().iter().enumerate() {
            let base = directory + i * 32;
            let index = word(b, base)?;
            let offset = word(b, base + 8)?;
            let len = word(b, base + 16)?;
            let codec = word(b, base + 24)?;
            let end = offset.checked_add(len).ok_or("payload overflow")?;
            if index != i
                || offset != align(previous as u64, 256)? as usize
                || end > b.len()
                || codec > 1
                || b[previous..offset].iter().any(|&v| v != 0)
            {
                return Err("invalid vector tensor entry".into());
            }
            if codec == 1 {
                if t.ggml_type != 143 || t.dimensions.len() != 2 {
                    return Err("vector frame on incompatible source".into());
                }
                let frame = Frame::parse(&b[offset..end])?;
                if frame.rows as u64 != t.dimensions[1] || frame.cols as u64 != t.dimensions[0] {
                    return Err("vector frame dimensions differ".into());
                }
                frames.insert(t.name.to_owned(), (offset, len));
            } else if len as u64 != t.storage_bytes().map_err(|e| e.to_string())? {
                return Err("protected tensor size mismatch".into());
            }
            previous = end;
        }
        if previous != b.len() {
            return Err("vector archive trailing bytes".into());
        }
        Ok(frames)
    }
    /// Borrow the serialized tensor payload; the flag identifies learned frames.
    /// Raw payloads retain the source tensor's original storage type.
    pub fn tensor_payload(&self, index: usize) -> (&[u8], bool) {
        let directory = word(&self.mmap, 24).unwrap();
        let base = directory + index * 32;
        let at = word(&self.mmap, base + 8).unwrap();
        let n = word(&self.mmap, base + 16).unwrap();
        (
            &self.mmap[at..at + n],
            word(&self.mmap, base + 24).unwrap() == 1,
        )
    }
    pub fn frame_bytes(&self, name: &str) -> Option<&[u8]> {
        self.frames.get(name).map(|&(at, n)| &self.mmap[at..at + n])
    }
    pub fn frame(&self, name: &str) -> Option<Frame<'_>> {
        self.frame_bytes(name).map(Frame::validated)
    }
}

/// Rewrite a few measured tensor candidates without materializing the model.
/// Existing protected tensors cannot be replaced through this operation.
pub fn rewrite<B: AsRef<[u8]>>(
    source: &GgufModel<'_>,
    header: &[u8],
    archive: &Archive,
    replacements: &HashMap<String, B>,
    output: &Path,
    budget: u64,
) -> Result<u64, Box<dyn std::error::Error>> {
    rewrite_selected(
        source,
        header,
        archive,
        replacements,
        &HashSet::new(),
        output,
        budget,
    )
}

/// Restore selected projections byte-for-byte from the original model. This
/// architecture ablation spends the complete-file budget on exact tensors.
pub fn restore_original(
    source: &GgufModel<'_>,
    header: &[u8],
    archive: &Archive,
    restored: &HashSet<String>,
    output: &Path,
    budget: u64,
) -> Result<u64, Box<dyn std::error::Error>> {
    rewrite_selected::<Vec<u8>>(
        source,
        header,
        archive,
        &HashMap::new(),
        restored,
        output,
        budget,
    )
}

fn rewrite_selected<B: AsRef<[u8]>>(
    source: &GgufModel<'_>,
    header: &[u8],
    archive: &Archive,
    replacements: &HashMap<String, B>,
    restored: &HashSet<String>,
    output: &Path,
    budget: u64,
) -> Result<u64, Box<dyn std::error::Error>> {
    super::validate_model_budget(budget)?;
    if output.exists() {
        return Err("output already exists".into());
    }
    let mut originals = HashMap::new();
    for name in restored {
        if archive.frame_bytes(name).is_none() || replacements.contains_key(name) {
            return Err("restore requires an encoded tensor without another replacement".into());
        }
        let tensor = source.tensor(name).ok_or("restore source tensor missing")?;
        let bytes = source.tensor_bytes(tensor, usize::try_from(tensor.storage_bytes()?)?)?;
        originals.insert(name.as_str(), bytes);
    }
    for (name, bytes) in replacements {
        if archive.frame_bytes(name).is_none() {
            return Err("attempt to replace protected or missing tensor".into());
        }
        let t = source.tensor(name).ok_or("missing source tensor")?;
        let f = Frame::parse(bytes.as_ref())?;
        if f.cols as u64 != t.dimensions[0] || f.rows as u64 != t.dimensions[1] {
            return Err("replacement shape mismatch".into());
        }
    }
    if header.len() != source.tensor_data_offset() {
        return Err("metadata header size mismatch".into());
    }
    let payload = |i: usize| {
        let t = &source.tensors()[i];
        let (old, encoded) = archive.tensor_payload(i);
        if let Some(bytes) = originals.get(t.name) {
            (*bytes, false)
        } else {
            (
                replacements.get(t.name).map(AsRef::as_ref).unwrap_or(old),
                encoded,
            )
        }
    };
    let directory = 64 + header.len() as u64;
    let start = align(directory + source.tensors().len() as u64 * 32, 256)?;
    let mut total = start;
    let mut entries = Vec::new();
    for i in 0..source.tensors().len() {
        let (bytes, encoded) = payload(i);
        total = align(total, 256)?;
        entries.push((total, bytes.len() as u64, encoded));
        total = total
            .checked_add(bytes.len() as u64)
            .ok_or("archive length overflow")?;
    }
    if total > budget {
        return Err(format!("mixed archive needs {total} bytes above budget {budget}").into());
    }
    let temporary = output.with_extension("svq.partial");
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| -> Result<(), Box<dyn std::error::Error>> {
        out.write_all(b"SPARKVQM")?;
        out.write_all(&1u32.to_le_bytes())?;
        out.write_all(&(entries.len() as u32).to_le_bytes())?;
        for n in [header.len() as u64, directory, start, total, 0, 0] {
            out.write_all(&n.to_le_bytes())?
        }
        out.write_all(header)?;
        for (i, &(at, n, encoded)) in entries.iter().enumerate() {
            for v in [i as u64, at, n, u64::from(encoded)] {
                out.write_all(&v.to_le_bytes())?
            }
        }
        let mut cursor = directory + entries.len() as u64 * 32;
        for (i, &(at, n, _)) in entries.iter().enumerate() {
            zeros(&mut out, at - cursor)?;
            out.write_all(payload(i).0)?;
            cursor = at + n;
        }
        out.sync_all()?;
        fs::hard_link(&temporary, output)?;
        Ok(())
    })();
    drop(out);
    let _ = fs::remove_file(&temporary);
    result?;
    Ok(total)
}
