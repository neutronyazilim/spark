use spark::{
    backend::{cuda::sq0_8::CudaSqMatrix, CudaDevice},
    quant::sq0_8::{write_frame, Frame},
};
use std::sync::Arc;

fn source(mode: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for g in 0..55 {
        let trits: Vec<i8> = (0..128)
            .map(|i| match mode {
                0 => 0,
                1 => {
                    if (i + g) % 2 == 0 {
                        -1
                    } else {
                        1
                    }
                }
                2 => ((i + g) % 3) as i8 - 1,
                _ => {
                    if i % 67 == 0 {
                        1
                    } else if i % 71 == 0 {
                        -1
                    } else {
                        0
                    }
                }
            })
            .collect();
        for byte in 0..26 {
            let (base, stride, digits) = if byte < 16 {
                (byte, 16, 5)
            } else if byte < 24 {
                (80 + byte - 16, 8, 5)
            } else {
                (120 + byte - 24, 2, 4)
            };
            let code = (0..digits).fold(0u32, |a, j| a * 3 + (trits[base + j * stride] + 1) as u32);
            out.push((code * 256).div_ceil(3u32.pow(digits as u32)) as u8);
        }
        out.extend_from_slice(&[0x3c00u16, 0x3800, 0][g % 3].to_le_bytes());
    }
    out
}
#[test]
#[ignore = "requires an accessible NVIDIA SM 8.6+ GPU; run with --ignored --nocapture"]
fn resident_sq0_8_all_codecs_and_real_weights_match_cpu() {
    let device =
        Arc::new(CudaDevice::init().expect("CUDA must be available for this explicit GPU test"));
    for mode in 0..5 {
        let raw = if mode == 4 {
            include_bytes!("fixtures/bonsai25-PTQ1_0.bytes").to_vec()
        } else {
            source(mode)
        };
        let (rows, cols) = if mode == 4 { (4, 4096) } else { (5, 1408) };
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &raw, rows, cols).unwrap();
        let cpu = Frame::parse(&bytes).unwrap();
        cpu.verify_ptq1(&raw).unwrap();
        let input: Vec<f32> = (0..cols).map(|i| ((i % 71) as f32 - 30.0) / 17.0).collect();
        let mut expected = vec![0.0; rows];
        cpu.gemv(&input, &mut expected).unwrap();
        let mut gpu = CudaSqMatrix::upload(Arc::clone(&device), &bytes, 16 * 1024 * 1024).unwrap();
        let mut actual = vec![0.0; rows];
        for _ in 0..2 {
            gpu.gemv(&input, &mut actual).unwrap();
            for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).abs() < 2e-4 * e.abs().max(1.0),
                    "codec {mode}, row {row}: GPU={a} CPU={e}"
                );
            }
        }
        assert!(gpu.gemv(&input[..cols - 1], &mut actual).is_err());
        assert!(CudaSqMatrix::upload(Arc::clone(&device), &bytes, usize::MAX).is_err());
        eprintln!(
            "validated codec {mode}, {rows}x{cols}, {} stored bytes",
            bytes.len()
        );
    }
}
