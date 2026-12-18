//! Compare two official serializations of the same weights, rather than two
//! implementations sharing an invented packing convention.
use spark::kernel::ternary::{gemv_ptq1_0, BlockPTQ1_0};

#[test]
fn released_ptq1_matches_released_pq2_for_every_column() {
    let ptq = include_bytes!("fixtures/bonsai25-PTQ1_0.bytes");
    let pq = include_bytes!("fixtures/bonsai25-PQ2_0.bytes");
    let mut blocks = Vec::new();
    let mut expected = Vec::new();
    for (packed, slots) in ptq
        .as_chunks::<28>()
        .0
        .iter()
        .zip(pq.as_chunks::<34>().0.iter())
    {
        let block = BlockPTQ1_0 {
            qs: packed[..24].try_into().unwrap(),
            qh: packed[24..26].try_into().unwrap(),
            d: u16::from_le_bytes(packed[26..28].try_into().unwrap()),
        };
        assert_eq!(
            { block.d },
            u16::from_le_bytes(slots[..2].try_into().unwrap())
        );
        for i in 0..128 {
            let code = (slots[2 + i / 4] >> (2 * (i % 4))) & 3;
            assert!(code < 3);
            assert_eq!(block.trit(i), code as i8 - 1, "column {i}");
        }
        let input: Vec<f32> = (0..128).map(|i| (i as f32 - 51.0) / 97.0).collect();
        expected.push(
            (0..128)
                .map(|i| {
                    let code = (slots[2 + i / 4] >> (2 * (i % 4))) & 3;
                    (code as f32 - 1.0) * input[i]
                })
                .sum::<f32>()
                * block.scale(),
        );
        blocks.push(block);
    }
    let input: Vec<f32> = (0..128).map(|i| (i as f32 - 51.0) / 97.0).collect();
    let mut output = vec![0.0; blocks.len()];
    gemv_ptq1_0(&blocks, &input, &mut output, 1);
    for (actual, expected) in output.iter().zip(expected) {
        assert!((actual - expected).abs() < 2e-5 * expected.abs().max(1.0));
    }
}
