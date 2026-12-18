//! Native PTQ baseline offload. Uploaded weights remain resident; tensors that
//! do not fit execute on the CPU. This is explicitly partial original-model
//! residency, never a claim that the 6 GB source fits into 4 GiB.
use super::CudaDevice;
use crate::model::weights::{ModelWeights, QuantizedMatrix, Qwen35AttentionWeights};
use std::{collections::HashMap, sync::Arc};
struct Buffer {
    device: Arc<CudaDevice>,
    ptr: usize,
}
impl Buffer {
    fn new(device: &Arc<CudaDevice>, size: usize) -> Result<Self, String> {
        Ok(Self {
            ptr: device.alloc(size)?,
            device: Arc::clone(device),
        })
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
    matrices: HashMap<usize, (Buffer, bool)>,
    vector_kernel: Option<super::vector::VectorKernel>,
    input: Buffer,
    output: Buffer,
    pub resident_bytes: usize,
    pub resident_layers: usize,
    pub reserved_headroom_bytes: usize,
    pub available_weight_budget_bytes: usize,
}
impl ReferenceEngine {
    pub fn upload(
        device: Arc<CudaDevice>,
        weights: &ModelWeights<'_>,
        requested: Option<usize>,
        archive: Option<&crate::quant::vector_archive::Archive>,
    ) -> Result<Self, String> {
        let matrices = HashMap::new();
        let vector_kernel = if archive.is_some() {
            Some(super::vector::VectorKernel::new(Arc::clone(&device))?)
        } else {
            None
        };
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
        let budget = free.saturating_sub(reserve).min(3_000_000_000);
        let mut engine = Self {
            _single_thread: std::marker::PhantomData,
            device,
            matrices,
            vector_kernel,
            input,
            output,
            resident_bytes: 0,
            resident_layers: 0,
            reserved_headroom_bytes: reserve,
            available_weight_budget_bytes: budget,
        };
        if requested == Some(0) {
            return Ok(engine);
        }
        engine.add(&weights.output, budget, archive)?;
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
            let cost = set
                .iter()
                .map(|m| Self::payload(m, archive).0.len())
                .sum::<usize>();
            if cost > budget.saturating_sub(engine.resident_bytes) {
                break;
            }
            for matrix in set {
                engine.add(matrix, budget, archive)?;
            }
            engine.resident_layers += 1;
        }
        Ok(engine)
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
        (matrix.raw_bytes(), false)
    }
    fn add(
        &mut self,
        matrix: &QuantizedMatrix<'_>,
        budget: usize,
        archive: Option<&crate::quant::vector_archive::Archive>,
    ) -> Result<(), String> {
        if !matches!(matrix, QuantizedMatrix::PTQ1(_)) {
            return Err("baseline offload requires PTQ1 matrices".into());
        }
        let (raw, is_vector) = Self::payload(matrix, archive);
        if raw.len() > budget.saturating_sub(self.resident_bytes) {
            return Ok(());
        }
        let buffer = Buffer::new(&self.device, raw.len())?;
        self.device.copy_to_device(buffer.ptr, raw)?;
        self.matrices
            .insert(matrix.raw_bytes().as_ptr() as usize, (buffer, is_vector));
        self.resident_bytes += raw.len();
        Ok(())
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
                        buffer.ptr,
                        self.input.ptr,
                        self.output.ptr,
                        matrix.cols(),
                        matrix.rows(),
                    )?;
            } else {
                self.device.launch_gemv_ternary(
                    buffer.ptr,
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
    use super::reserve_bytes;
    #[test]
    fn research_vram_headroom_remains_separate_from_model_budget() {
        assert_eq!(reserve_bytes(None), 268_435_456);
        assert_eq!(reserve_bytes(Some("1024")), 300_000_000);
        assert_eq!(reserve_bytes(Some("1")), 200_000_000);
        assert_eq!(reserve_bytes(Some("invalid")), 268_435_456);
    }
}
