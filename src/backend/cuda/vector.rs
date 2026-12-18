//! Native fused learned-vector GPU execution. Frames are validated by callers
//! before upload; only compressed indices, codebooks and scales reside on device.
use super::CudaDevice;
use std::{
    ffi::{c_void, CString},
    sync::Arc,
};
struct Buffer {
    device: Arc<CudaDevice>,
    ptr: usize,
}
impl Buffer {
    fn new(device: &Arc<CudaDevice>, n: usize) -> Result<Self, String> {
        Ok(Self {
            device: Arc::clone(device),
            ptr: device.alloc(n)?,
        })
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = self.device.synchronize();
        self.device.free(self.ptr);
    }
}
pub struct VectorKernel {
    device: Arc<CudaDevice>,
    module: usize,
    function: usize,
}
impl VectorKernel {
    /// One bounded matrix upload followed by several calibration projections.
    pub fn project_samples(
        &self,
        bytes: &[u8],
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, String> {
        let frame = crate::quant::vector::Frame::parse(bytes)?;
        if inputs.iter().any(|x| x.len() != frame.cols) {
            return Err("calibration input width mismatch".into());
        }
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        // Bound workspace independently of calibration corpus size. One launch
        // evaluates up to 32 samples with the same immutable compressed weights.
        let batch = inputs.len().min(32);
        let input_bytes = frame
            .cols
            .checked_mul(4)
            .and_then(|n| n.checked_mul(batch))
            .ok_or("input size overflow")?;
        let row_bytes = frame.rows.checked_mul(4).ok_or("output size overflow")?;
        let output_bytes = row_bytes.checked_mul(batch).ok_or("output size overflow")?;
        let weights = Buffer::new(&self.device, bytes.len())?;
        let input = Buffer::new(&self.device, input_bytes)?;
        let output = Buffer::new(&self.device, output_bytes)?;
        self.device.copy_to_device(weights.ptr, bytes)?;
        let mut predictions = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(batch) {
            let packed: Vec<u8> = chunk
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            self.device.copy_to_device(input.ptr, &packed)?;
            // Pageable HtoD can return after staging while legacy-stream DMA
            // is still pending. Our nonblocking compute stream must not race
            // that upload. Synchronize only stream 0, never the whole context
            // (which could contain the persistent keepalive kernel).
            let status = unsafe { (self.device.driver.cu_stream_synchronize)(0) };
            if status != 0 {
                return Err(format!(
                    "calibration upload synchronization failed: {status}"
                ));
            }
            self.launch_batch(
                weights.ptr,
                input.ptr,
                output.ptr,
                frame.cols,
                frame.rows,
                chunk.len(),
            )?;
            let mut bytes = vec![0u8; row_bytes * chunk.len()];
            self.device.copy_from_device(&mut bytes, output.ptr)?;
            for row in bytes.chunks_exact(row_bytes) {
                predictions.push(
                    row.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect(),
                );
            }
        }
        Ok(predictions)
    }

    pub fn new(device: Arc<CudaDevice>) -> Result<Self, String> {
        let source = CString::new(include_str!("../../../kernels/vector.ptx")).unwrap();
        let mut module = 0;
        // SAFETY: driver receives a live NUL-terminated PTX module string.
        let status = unsafe { (device.driver.cu_module_load_data)(&mut module, source.as_ptr()) };
        if status != 0 {
            return Err(format!("vector PTX load failed: {status}"));
        }
        let mut kernel = Self {
            device,
            module,
            function: 0,
        };
        let name = CString::new("vector_gemv").unwrap();
        // SAFETY: module is live and function name is NUL terminated.
        let status = unsafe {
            (kernel.device.driver.cu_module_get_function)(
                &mut kernel.function,
                module,
                name.as_ptr(),
            )
        };
        if status != 0 {
            return Err(format!("vector kernel lookup failed: {status}"));
        }
        Ok(kernel)
    }
    /// Pointers must refer to a validated frame and activation/output allocations
    /// of the specified dimensions in this device's context, alive until sync.
    pub fn launch(
        &self,
        frame: usize,
        input: usize,
        output: usize,
        cols: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.launch_batch(frame, input, output, cols, rows, 1)
    }
    fn launch_batch(
        &self,
        frame: usize,
        input: usize,
        output: usize,
        cols: usize,
        rows: usize,
        samples: usize,
    ) -> Result<(), String> {
        let samples = u32::try_from(samples)
            .ok()
            .filter(|&n| n > 0 && n <= 32)
            .ok_or("invalid vector sample batch")?;
        let cols = u32::try_from(cols).map_err(|_| "vector columns exceed u32")?;
        let rows = u32::try_from(rows).map_err(|_| "vector rows exceed u32")?;
        let mut args = [
            (&frame as *const usize).cast_mut().cast::<c_void>(),
            (&input as *const usize).cast_mut().cast(),
            (&output as *const usize).cast_mut().cast(),
            (&cols as *const u32).cast_mut().cast(),
            (&rows as *const u32).cast_mut().cast(),
        ];
        // SAFETY: checked dimensions and caller-owned validated buffer ranges match
        // the PTX signature. Four complete warps own disjoint output rows.
        let status = unsafe {
            (self.device.driver.cu_launch_kernel)(
                self.function,
                rows.div_ceil(4),
                samples,
                1,
                32,
                4,
                1,
                0,
                self.device.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(format!("vector GEMV launch failed: {status}"));
        }
        Ok(())
    }
}
impl Drop for VectorKernel {
    fn drop(&mut self) {
        let _ = self.device.synchronize();
        unsafe {
            (self.device.driver.cu_module_unload)(self.module);
        }
    }
}
