//! Native PTQ baseline offload. Uploaded weights remain resident; tensors that
//! do not fit execute on the CPU. This is explicitly partial original-model
//! residency, never a claim that the 6 GB source fits into 4 GiB.
use super::CudaDevice;
use crate::model::weights::{ModelWeights, QuantizedMatrix, Qwen35AttentionWeights};
use std::{collections::HashMap, sync::Arc};
enum UploadError {
    Capacity,
    Driver(String),
}
impl UploadError {
    fn message(self) -> String {
        match self {
            Self::Capacity => "GPU allocation capacity exhausted".into(),
            Self::Driver(s) => s,
        }
    }
}
struct Buffer {
    device: Arc<CudaDevice>,
    ptr: usize,
}
impl Buffer {
    fn new(device: &Arc<CudaDevice>, size: usize) -> Result<Self, String> {
        Self::try_new(device, size).map_err(UploadError::message)
    }
    fn try_new(device: &Arc<CudaDevice>, size: usize) -> Result<Self, UploadError> {
        let mut ptr = 0;
        // SAFETY: the driver writes a live device pointer in the current context.
        let status = unsafe { (device.driver.cu_mem_alloc)(&mut ptr, size) };
        match status {
            0 => Ok(Self {
                ptr,
                device: Arc::clone(device),
            }),
            2 => Err(UploadError::Capacity),
            _ => Err(UploadError::Driver(format!(
                "cuMemAlloc failed with error code {status}"
            ))),
        }
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = self.device.synchronize();
        self.device.free(self.ptr);
    }
}
// This research backend keeps a separate bounded execution reserve. The
// serialized model allowance (up to 3.3 GB) is independent of this headroom.
fn reserve_slot(cursor: usize, bytes: usize) -> Result<(usize, usize), String> {
    let at = cursor
        .checked_add(255)
        .ok_or("weight arena alignment overflow")?
        & !255;
    let end = at.checked_add(bytes).ok_or("weight arena size overflow")?;
    Ok((at, end))
}
// Cloud calibration can keep the original packed model resident. Deployment
// keeps its 3 GB default; any explicit cap is still bounded by actual free VRAM.
fn weight_limit(value: Option<&str>) -> Result<usize, String> {
    match value {
        None => Ok(3_000_000_000),
        Some(text) => text
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| "SPARK_GPU_WEIGHT_BUDGET_BYTES must be a positive integer".into()),
    }
}
fn reserve_bytes(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.parse::<usize>().ok())
        .and_then(|v| v.checked_mul(1024 * 1024))
        .unwrap_or(256 * 1024 * 1024)
        .clamp(200_000_000, 300_000_000)
}
pub struct ReferenceEngine {
    _single_thread: std::marker::PhantomData<std::rc::Rc<()>>,
    device: Arc<CudaDevice>,
    matrices: HashMap<usize, (usize, bool)>,
    weight_arena: Option<Buffer>,
    vector_kernel: Option<super::vector::VectorKernel>,
    input: Buffer,
    output: Buffer,
    pub resident_bytes: usize,
    pub arena_bytes: usize,
    pub resident_layers: usize,
    pub reserved_headroom_bytes: usize,
    pub available_weight_budget_bytes: usize,
    pub resident_head: bool,
    pub memory_limited: bool,
    pub post_upload_free_bytes: usize,
}
impl ReferenceEngine {
    pub fn upload(
        device: Arc<CudaDevice>,
        weights: &ModelWeights<'_>,
        requested: Option<usize>,
        archive: Option<&crate::quant::vector_archive::Archive>,
    ) -> Result<Self, String> {
        let matrices = HashMap::new();
        // Standalone archives bind encoded matrices directly, without an overlay.
        let vector_kernel = Some(super::vector::VectorKernel::new(Arc::clone(&device))?);
        let max_cols = weights
            .qwen35_layers
            .iter()
            .map(|l| l.down.cols().max(l.gate.cols()))
            .max()
            .unwrap_or(0)
            .max(weights.output.cols());
        let max_rows = weights.output.rows().max(
            weights
                .qwen35_layers
                .iter()
                .map(|l| l.gate.rows())
                .max()
                .unwrap_or(0),
        );
        let input = Buffer::new(
            &device,
            max_cols.checked_mul(4).ok_or("input size overflow")?,
        )?;
        let output = Buffer::new(
            &device,
            max_rows.checked_mul(4).ok_or("output size overflow")?,
        )?;
        // Query after context, modules and execution buffers exist; reserve
        // covers later driver/desktop usage rather than already-paid overhead.
        let mut free = 0;
        let mut total = 0;
        let status = unsafe { (device.driver.cu_mem_get_info)(&mut free, &mut total) };
        if status != 0 {
            return Err(format!("cuMemGetInfo: {status}"));
        }
        let reserve = reserve_bytes(std::env::var("SPARK_GPU_RESERVE_MIB").ok().as_deref());
        let cap = weight_limit(
            std::env::var("SPARK_GPU_WEIGHT_BUDGET_BYTES")
                .ok()
                .as_deref(),
        )?;
        let budget = free.saturating_sub(reserve).min(cap);
        let mut engine = Self {
            _single_thread: std::marker::PhantomData,
            device,
            matrices,
            weight_arena: None,
            vector_kernel,
            input,
            output,
            resident_bytes: 0,
            arena_bytes: 0,
            resident_layers: 0,
            reserved_headroom_bytes: reserve,
            available_weight_budget_bytes: budget,
            resident_head: false,
            memory_limited: false,
            post_upload_free_bytes: free,
        };
        if requested == Some(0) {
            return Ok(engine);
        }
        // One aligned allocation avoids per-matrix allocation granularity and
        // fragmentation consuming the reserve despite a fitting payload sum.
        let mut plan = Vec::new();
        let (at, mut end) = reserve_slot(0, Self::payload(&weights.output, archive).0.len())?;
        if end > budget {
            engine.memory_limited = true;
            return Ok(engine);
        }
        plan.push((&weights.output, at));
        let mut boundaries = vec![(plan.len(), end)];
        for layer in weights
            .qwen35_layers
            .iter()
            .take(requested.unwrap_or(usize::MAX))
        {
            let mut set = vec![&layer.gate, &layer.up, &layer.down];
            match &layer.attention {
                Qwen35AttentionWeights::Full {
                    q, k, v, output, ..
                } => set.extend([q, k, v, output]),
                Qwen35AttentionWeights::Recurrent { qkv, z, output, .. } => {
                    set.extend([qkv, z, output])
                }
            }
            let old_len = plan.len();
            let old_end = end;
            for matrix in set {
                let (at, next) = reserve_slot(end, Self::payload(matrix, archive).0.len())?;
                plan.push((matrix, at));
                end = next;
            }
            if end > budget {
                plan.truncate(old_len);
                end = old_end;
                engine.memory_limited = true;
                break;
            }
            boundaries.push((plan.len(), end));
        }
        loop {
            let allocated = if end <= engine.free_bytes()?.saturating_sub(reserve) {
                match Buffer::try_new(&engine.device, end) {
                    Ok(buffer) => Some(buffer),
                    Err(UploadError::Capacity) => None,
                    Err(error) => return Err(error.message()),
                }
            } else {
                None
            };
            if let Some(buffer) = allocated {
                if engine.free_bytes()? >= reserve {
                    for &(matrix, offset) in &plan {
                        let (raw, is_vector) = Self::payload(matrix, archive);
                        let ptr = buffer.ptr + offset;
                        engine.device.copy_to_device(ptr, raw)?;
                        engine
                            .matrices
                            .insert(matrix.raw_bytes().as_ptr() as usize, (ptr, is_vector));
                        engine.resident_bytes += raw.len();
                    }
                    engine.resident_head = true;
                    engine.resident_layers = boundaries.len() - 1;
                    engine.arena_bytes = end;
                    engine.weight_arena = Some(buffer);
                    engine.post_upload_free_bytes = engine.free_bytes()?;
                    return Ok(engine);
                }
                drop(buffer);
            }
            // A changed memory budget or allocation failure backs off a whole
            // layer and retries; no partially uploaded layer can escape.
            engine.memory_limited = true;
            boundaries.pop();
            let Some(&(count, bytes)) = boundaries.last() else {
                engine.post_upload_free_bytes = engine.free_bytes()?;
                return Ok(engine);
            };
            plan.truncate(count);
            end = bytes;
        }
    }
    fn free_bytes(&self) -> Result<usize, String> {
        let mut free = 0;
        let mut total = 0;
        // SAFETY: both output values are live and the CUDA context is current.
        let status = unsafe { (self.device.driver.cu_mem_get_info)(&mut free, &mut total) };
        if status != 0 {
            return Err(format!("cuMemGetInfo: {status}"));
        }
        Ok(free)
    }
    fn payload<'a>(
        matrix: &'a QuantizedMatrix<'_>,
        archive: Option<&'a crate::quant::vector_archive::Archive>,
    ) -> (&'a [u8], bool) {
        if let (QuantizedMatrix::PTQ1(m), Some(archive)) = (matrix, archive) {
            if let Some(frame) = archive.frame_bytes(m.name) {
                return (frame, true);
            }
        }
        if let QuantizedMatrix::PTQ1(m) = matrix {
            if m.encoded {
                return (m.bytes, true);
            }
        }
        (matrix.raw_bytes(), false)
    }
    pub fn gemv(
        &self,
        matrix: &QuantizedMatrix<'_>,
        input: &[f32],
        output: &mut [f32],
    ) -> Option<Result<(), String>> {
        let (buffer, is_vector) = self.matrices.get(&(matrix.raw_bytes().as_ptr() as usize))?;
        Some((|| {
            if input.len() != matrix.cols() || output.len() != matrix.rows() {
                return Err("baseline GPU GEMV shape mismatch".into());
            }
            let transformed;
            let input = if let QuantizedMatrix::PTQ1(m) = matrix {
                if let Some(rotation) = m.rotation.filter(|r| !r.inverse) {
                    let mut x = input.to_vec();
                    rotation.apply(&mut x)?;
                    transformed = x;
                    &transformed
                } else {
                    input
                }
            } else {
                return Err("invalid baseline GPU matrix format".into());
            };
            // SAFETY: exact byte views of initialized f32 activation/output arrays.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    input.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(input),
                )
            };
            self.device.copy_to_device(self.input.ptr, bytes)?;
            if *is_vector {
                self.vector_kernel
                    .as_ref()
                    .ok_or("missing vector kernel")?
                    .launch(
                        *buffer,
                        self.input.ptr,
                        self.output.ptr,
                        matrix.cols(),
                        matrix.rows(),
                    )?;
            } else {
                self.device.launch_gemv_ternary(
                    *buffer,
                    self.input.ptr,
                    self.output.ptr,
                    matrix.cols(),
                    matrix.rows(),
                )?;
            }
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    output.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of_val(output),
                )
            };
            self.device.copy_from_device(bytes, self.output.ptr)
        })())
    }
}

#[cfg(test)]
mod budget_tests {
    use super::{reserve_bytes, reserve_slot, weight_limit};
    #[test]
    fn cloud_weight_cap_is_explicit_and_independent_of_serialized_limit() {
        assert_eq!(weight_limit(None).unwrap(), 3_000_000_000);
        assert_eq!(weight_limit(Some("8000000000")).unwrap(), 8_000_000_000);
        for invalid in ["0", "-1", "bad", "18446744073709551616"] {
            assert!(weight_limit(Some(invalid)).is_err());
        }
    }
    #[test]
    fn arena_accounts_for_alignment_between_mixed_payloads_and_overflow() {
        let (a, end) = reserve_slot(0, 28).unwrap();
        assert_eq!((a, end), (0, 28));
        let (b, end) = reserve_slot(end, 1088).unwrap();
        assert_eq!((b, end), (256, 1344));
        let (c, end) = reserve_slot(end, 4096).unwrap();
        assert_eq!((c, end), (1536, 5632));
        assert!(reserve_slot(usize::MAX, 1).is_err());
        assert!(reserve_slot(256, usize::MAX).is_err());
    }
    #[test]
    fn research_vram_headroom_remains_separate_from_model_budget() {
        assert_eq!(reserve_bytes(None), 268_435_456);
        assert_eq!(reserve_bytes(Some("1024")), 300_000_000);
        assert_eq!(reserve_bytes(Some("1")), 200_000_000);
        assert_eq!(reserve_bytes(Some("invalid")), 268_435_456);
    }
}
