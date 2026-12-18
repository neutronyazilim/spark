//! Experimental device-resident SQ0_8 matrix. This validation backend is
//! separate from the model scheduler; it does not imply Bonsai integration.
use super::driver::CudaDevice;
use crate::quant::sq0_8::Frame;
use std::{
    ffi::{c_void, CString},
    sync::Arc,
};

struct Buffer {
    device: Arc<CudaDevice>,
    ptr: usize,
}
impl Buffer {
    fn new(device: Arc<CudaDevice>, len: usize) -> Result<Self, String> {
        let ptr = device.alloc(len)?;
        Ok(Self { device, ptr })
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = self.device.synchronize();
        self.device.free(self.ptr);
    }
}
struct Module {
    device: Arc<CudaDevice>,
    handle: usize,
}
impl Drop for Module {
    fn drop(&mut self) {
        let _ = self.device.synchronize();
        // SAFETY: module belongs to this live CUDA context; owned buffers and
        // all launches retain the same device. The compute stream is idle.
        unsafe {
            (self.device.driver.cu_module_unload)(self.handle);
        }
    }
}
pub struct CudaSqMatrix {
    device: Arc<CudaDevice>,
    data: Buffer,
    input: Buffer,
    output: Buffer,
    _module: Module,
    function: usize,
    pub rows: usize,
    pub cols: usize,
    pub stored_bytes: usize,
}
impl CudaSqMatrix {
    pub fn upload(
        device: Arc<CudaDevice>,
        bytes: &[u8],
        reserve_bytes: usize,
    ) -> Result<Self, String> {
        let frame = Frame::parse(bytes)?;
        let rows = frame.rows;
        let cols = frame.cols;
        let _ = u32::try_from(rows).map_err(|_| "SQ GPU row count exceeds u32")?;
        let _ = u32::try_from(cols).map_err(|_| "SQ GPU column count exceeds u32")?;
        let input_bytes = cols.checked_mul(4).ok_or("input allocation overflow")?;
        let output_bytes = rows.checked_mul(4).ok_or("output allocation overflow")?;
        let required = bytes
            .len()
            .checked_add(input_bytes)
            .and_then(|v| v.checked_add(output_bytes))
            .and_then(|v| v.checked_add(reserve_bytes))
            .ok_or("device budget overflow")?;
        let mut free = 0;
        let mut total = 0;
        // SAFETY: CUDA writes two usize values in the current live context.
        let status = unsafe { (device.driver.cu_mem_get_info)(&mut free, &mut total) };
        if status != 0 {
            return Err(format!("cuMemGetInfo failed: {status}"));
        }
        if required > free {
            return Err(format!("SQ allocation needs {required} bytes including reserve; {free} currently free of {total}"));
        }
        let ptx =
            CString::new(include_str!("../../../kernels/sq0_8.ptx")).map_err(|e| e.to_string())?;
        let mut handle = 0;
        // SAFETY: NUL-terminated PTX remains live until the driver returns.
        let status = unsafe { (device.driver.cu_module_load_data)(&mut handle, ptx.as_ptr()) };
        if status != 0 {
            return Err(format!("SQ PTX load failed: {status}"));
        }
        let module = Module {
            device: Arc::clone(&device),
            handle,
        };
        let name = CString::new("sq0_8_gemv").unwrap();
        let mut function = 0;
        // SAFETY: module is loaded and function name is NUL terminated.
        let status =
            unsafe { (device.driver.cu_module_get_function)(&mut function, handle, name.as_ptr()) };
        if status != 0 {
            return Err(format!("SQ kernel lookup failed: {status}"));
        }
        // Each allocation is owned immediately; any later error frees it.
        let data = Buffer::new(Arc::clone(&device), bytes.len())?;
        device.copy_to_device(data.ptr, bytes)?;
        let input = Buffer::new(Arc::clone(&device), input_bytes)?;
        let output = Buffer::new(Arc::clone(&device), output_bytes)?;
        Ok(Self {
            device,
            data,
            input,
            output,
            _module: module,
            function,
            rows,
            cols,
            stored_bytes: bytes.len(),
        })
    }
    /// Weight transfer happens only in `upload`. Input/output copies and a
    /// synchronization are included in this host-facing validation operation.
    pub fn gemv(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        if input.len() != self.cols || output.len() != self.rows {
            return Err("SQ GPU GEMV shape mismatch".into());
        }
        // SAFETY: f32 is plain data, slices have exact checked buffer lengths.
        let input_bytes = unsafe {
            std::slice::from_raw_parts(input.as_ptr().cast::<u8>(), std::mem::size_of_val(input))
        };
        self.device.copy_to_device(self.input.ptr, input_bytes)?;
        let mut data = self.data.ptr;
        let mut x = self.input.ptr;
        let mut y = self.output.ptr;
        let mut rows = self.rows as u32;
        let mut cols = self.cols as u32;
        let mut args = [
            (&mut data as *mut usize).cast::<c_void>(),
            (&mut x as *mut usize).cast(),
            (&mut y as *mut usize).cast(),
            (&mut rows as *mut u32).cast(),
            (&mut cols as *mut u32).cast(),
        ];
        // SAFETY: arguments match the PTX signature, validated frames bound all
        // reads, 128 threads give four complete warps, output rows are disjoint.
        let status = unsafe {
            (self.device.driver.cu_launch_kernel)(
                self.function,
                (self.rows as u32).div_ceil(4),
                1,
                1,
                128,
                1,
                1,
                0,
                self.device.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(format!("SQ launch failed: {status}"));
        }
        let output_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(output),
            )
        };
        self.device.copy_from_device(output_bytes, self.output.ptr)
    }
}
