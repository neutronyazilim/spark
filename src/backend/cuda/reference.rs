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
pub struct ReferenceEngine {
    _single_thread: std::marker::PhantomData<std::rc::Rc<()>>,
    device: Arc<CudaDevice>,
    matrices: HashMap<usize, Buffer>,
    input: Buffer,
    output: Buffer,
    pub resident_bytes: usize,
    pub resident_layers: usize,
}
impl ReferenceEngine {
    pub fn upload(
        device: Arc<CudaDevice>,
        weights: &ModelWeights<'_>,
        requested: Option<usize>,
    ) -> Result<Self, String> {
        let mut free = 0;
        let mut total = 0;
        // SAFETY: driver writes two live usize values in this current context.
        let status = unsafe { (device.driver.cu_mem_get_info)(&mut free, &mut total) };
        if status != 0 {
            return Err(format!("cuMemGetInfo: {status}"));
        }
        let budget = free.saturating_sub(512 * 1024 * 1024).min(3_000_000_000);
        let matrices = HashMap::new();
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
        let mut engine = Self {
            _single_thread: std::marker::PhantomData,
            device,
            matrices,
            input,
            output,
            resident_bytes: 0,
            resident_layers: 0,
        };
        if requested == Some(0) {
            return Ok(engine);
        }
        engine.add(&weights.output, budget)?;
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
            let cost = set.iter().map(|m| m.raw_bytes().len()).sum::<usize>();
            if cost > budget.saturating_sub(engine.resident_bytes) {
                break;
            }
            for matrix in set {
                engine.add(matrix, budget)?;
            }
            engine.resident_layers += 1;
        }
        Ok(engine)
    }
    fn add(&mut self, matrix: &QuantizedMatrix<'_>, budget: usize) -> Result<(), String> {
        if !matches!(matrix, QuantizedMatrix::PTQ1(_)) {
            return Err("baseline offload requires PTQ1 matrices".into());
        }
        let raw = matrix.raw_bytes();
        if raw.len() > budget.saturating_sub(self.resident_bytes) {
            return Ok(());
        }
        let buffer = Buffer::new(&self.device, raw.len())?;
        self.device.copy_to_device(buffer.ptr, raw)?;
        self.matrices.insert(raw.as_ptr() as usize, buffer);
        self.resident_bytes += raw.len();
        Ok(())
    }
    pub fn gemv(
        &self,
        matrix: &QuantizedMatrix<'_>,
        input: &[f32],
        output: &mut [f32],
    ) -> Option<Result<(), String>> {
        let buffer = self.matrices.get(&(matrix.raw_bytes().as_ptr() as usize))?;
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
            self.device.launch_gemv_ternary(
                buffer.ptr,
                self.input.ptr,
                self.output.ptr,
                matrix.cols(),
                matrix.rows(),
            )?;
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
