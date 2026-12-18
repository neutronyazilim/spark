use spark::{
    backend::{cuda::vector::VectorKernel, CudaDevice},
    quant::vector::{train, Frame},
};
use std::sync::Arc;
#[test]
#[ignore = "requires an accessible SM 7.5 or newer CUDA GPU"]
fn learned_vector_fused_gpu_matches_scalar_for_all_index_widths() {
    let device = Arc::new(CudaDevice::init().expect("CUDA required"));
    let kernel = VectorKernel::new(Arc::clone(&device)).unwrap();
    let raw = &include_bytes!("fixtures/bonsai25-PTQ1_0.bytes")[..55 * 28];
    for bits in [4, 5, 6] {
        let (bytes, _) = train(raw, 5, 1408, bits, 5).unwrap();
        let affine = spark::quant::vector::affine_frame(
            &bytes,
            &[1.0, 0.5, 1.5, 2.0, 0.25],
            &[0.1, -0.1, 0.0, 0.5, -0.25],
        )
        .unwrap();
        let composed =
            spark::quant::vector::affine_frame(&affine, &[0.75; 5], &[0.125; 5]).unwrap();
        for bytes in [bytes, affine, composed] {
            let frame = Frame::parse(&bytes).unwrap();
            let input: Vec<f32> = (0..1408).map(|i| ((i % 71) as f32 - 31.0) / 23.0).collect();
            let mut expected = [0.0; 5];
            frame.gemv_scalar(&input, &mut expected).unwrap();
            let w = device.alloc(bytes.len()).unwrap();
            let x = device.alloc(input.len() * 4).unwrap();
            let y = device.alloc(5 * 4).unwrap();
            device.copy_to_device(w, &bytes).unwrap();
            let ib: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
            device.copy_to_device(x, &ib).unwrap();
            kernel.launch(w, x, y, 1408, 5).unwrap();
            let mut actual = [0u8; 20];
            device.copy_from_device(&mut actual, y).unwrap();
            for (row, b) in actual.as_chunks::<4>().0.iter().enumerate() {
                let got = f32::from_le_bytes(*b);
                assert!(
                    (got - expected[row]).abs() < 2e-4 * expected[row].abs().max(1.0),
                    "bits {bits}, row {row}: {got} != {}",
                    expected[row]
                );
            }
            // Cross the 32-sample workspace boundary and vary every sample
            // to catch input/output stride aliasing in batched reconstruction.
            let inputs: Vec<Vec<f32>> = (0..33)
                .map(|sample| {
                    input
                        .iter()
                        .map(|&x| x * (sample as f32 + 1.0) / 33.0)
                        .collect()
                })
                .collect();
            let predictions = kernel.project_samples(&bytes, &inputs).unwrap();
            assert_eq!(predictions.len(), inputs.len());
            for (sample, (input, actual)) in inputs.iter().zip(predictions).enumerate() {
                let mut expected = [0.0; 5];
                frame.gemv_scalar(input, &mut expected).unwrap();
                for (got, want) in actual.iter().zip(expected) {
                    assert!(
                        (got - want).abs() < 2e-4 * want.abs().max(1.0),
                        "bits {bits}, version {}, sample {sample}: {got} != {want}",
                        bytes[8]
                    );
                }
            }
            assert!(kernel.project_samples(&bytes, &[]).unwrap().is_empty());
            assert!(kernel.project_samples(&bytes, &[vec![0.0; 8]]).is_err());
            device.free(w);
            device.free(x);
            device.free(y);
        }
    }
}
