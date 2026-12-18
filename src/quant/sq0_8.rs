//! SQ0_8 v1: experimental lossless, independently decodable 4096-trit tiles.
//! The identifier is a research target, not a claim of 0.8 actual bits/weight.
use super::analysis::block_from_bytes;
use std::io::{self, Write};

const MAGIC: &[u8; 8] = b"SPKSQ08\0";
const TILE: usize = 4096;
const HEADER: usize = 64;

fn align(n: usize, a: usize) -> Option<usize> {
    n.checked_add(a - 1).map(|v| v & !(a - 1))
}
fn io_error(e: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

/// One bounded tile is the only decoded-weight workspace used by conversion.
fn encode_tile(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut trits = Vec::with_capacity(TILE);
    let mut scales = Vec::new();
    for bytes in raw.as_chunks::<28>().0.iter() {
        let block = block_from_bytes(bytes)?;
        scales.extend_from_slice(&block.d.to_le_bytes());
        trits.extend((0..128).map(|i| block.trit(i)));
    }
    let n = trits.len();
    let nnz = trits.iter().filter(|&&v| v != 0).count();
    let mask = n.div_ceil(8);
    let dense = n.div_ceil(5);
    let sparse = mask + nnz.div_ceil(8);
    let (codec, len) = if nnz == 0 {
        (0, 0)
    } else if nnz == n {
        (1, mask)
    } else if sparse < dense {
        (3, sparse)
    } else {
        (2, dense)
    };
    let mut payload = vec![0u8; len];
    match codec {
        0 => {}
        1 => {
            for (i, &v) in trits.iter().enumerate() {
                if v == 1 {
                    payload[i / 8] |= 1 << (i % 8);
                }
            }
        }
        2 => {
            for (i, chunk) in trits.chunks(5).enumerate() {
                let mut power = 1u8;
                for &v in chunk {
                    payload[i] += (v + 1) as u8 * power;
                    power *= 3;
                }
            }
        }
        3 => {
            let mut j = 0;
            for (i, &v) in trits.iter().enumerate() {
                if v != 0 {
                    payload[i / 8] |= 1 << (i % 8);
                    if v == 1 {
                        payload[mask + j / 8] |= 1 << (j % 8);
                    }
                    j += 1;
                }
            }
        }
        _ => unreachable!(),
    }
    let mut out = Vec::new();
    out.extend_from_slice(&[codec, 0]);
    out.extend_from_slice(&(scales.len() as u16 / 2).to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend(scales);
    out.extend(payload);
    out.resize(align(out.len(), 32).ok_or("tile length overflow")?, 0);
    Ok(out)
}

fn shape(raw: &[u8], rows: usize, cols: usize) -> Result<(usize, usize), String> {
    let n = rows.checked_mul(cols).ok_or("matrix size overflow")?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(128) || n / 128 * 28 != raw.len() {
        return Err("invalid PTQ1 matrix shape or length".into());
    }
    let tiles = n.div_ceil(TILE);
    let start = align(
        HEADER
            .checked_add((tiles + 1).checked_mul(8).ok_or("directory overflow")?)
            .ok_or("directory overflow")?,
        256,
    )
    .ok_or("directory overflow")?;
    Ok((tiles, start))
}

pub fn encoded_size(raw: &[u8], rows: usize, cols: usize) -> Result<u64, String> {
    let (_, mut size) = shape(raw, rows, cols)?;
    for tile in raw.chunks(TILE / 128 * 28) {
        size = size
            .checked_add(encode_tile(tile)?.len())
            .ok_or("frame size overflow")?;
    }
    Ok(size as u64)
}

/// Two bounded passes allow an exact offset table without holding a tensor's
/// encoded payload or decoded matrix in RAM. Raw source is normally an mmap.
pub fn write_frame(mut out: impl Write, raw: &[u8], rows: usize, cols: usize) -> io::Result<u64> {
    let (tiles, start) = shape(raw, rows, cols).map_err(io_error)?;
    let mut offsets = Vec::with_capacity(tiles + 1);
    let mut cursor = start as u64;
    offsets.push(cursor);
    for tile in raw.chunks(TILE / 128 * 28) {
        cursor = cursor
            .checked_add(encode_tile(tile).map_err(io_error)?.len() as u64)
            .ok_or_else(|| io_error("frame overflow"))?;
        offsets.push(cursor);
    }
    out.write_all(MAGIC)?;
    out.write_all(&1u32.to_le_bytes())?;
    out.write_all(&(TILE as u32).to_le_bytes())?;
    for n in [
        rows as u64,
        cols as u64,
        tiles as u64,
        start as u64,
        cursor,
        0,
    ] {
        out.write_all(&n.to_le_bytes())?;
    }
    for offset in &offsets {
        out.write_all(&offset.to_le_bytes())?;
    }
    out.write_all(&vec![0; start - HEADER - offsets.len() * 8])?;
    for tile in raw.chunks(TILE / 128 * 28) {
        out.write_all(&encode_tile(tile).map_err(io_error)?)?;
    }
    Ok(cursor)
}

/// Validated frame view; no unsafe casts, allocation from untrusted counts, or
/// global dequantization buffer. Offsets are relative to this frame.
pub struct Frame<'a> {
    bytes: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    tiles: usize,
}

fn u64_at(b: &[u8], i: usize) -> Result<usize, String> {
    let v = u64::from_le_bytes(
        b.get(i..i + 8)
            .ok_or("truncated integer")?
            .try_into()
            .unwrap(),
    );
    usize::try_from(v).map_err(|_| "integer exceeds address space".into())
}
fn u32_at(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize
}

impl<'a> Frame<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < HEADER
            || &bytes[..8] != MAGIC
            || u32_at(bytes, 8) != 1
            || u32_at(bytes, 12) != TILE
            || u64_at(bytes, 56)? != 0
        {
            return Err("invalid SQ0_8 header or unsupported version".into());
        }
        let rows = u64_at(bytes, 16)?;
        let cols = u64_at(bytes, 24)?;
        let n = rows.checked_mul(cols).ok_or("matrix overflow")?;
        let tiles = u64_at(bytes, 32)?;
        if rows == 0
            || cols == 0
            || !cols.is_multiple_of(128)
            || tiles != n.div_ceil(TILE)
            || u64_at(bytes, 48)? != bytes.len()
        {
            return Err("invalid SQ0_8 dimensions or length".into());
        }
        let table_end = (tiles + 1)
            .checked_mul(8)
            .and_then(|v| HEADER.checked_add(v))
            .ok_or("directory overflow")?;
        let start = align(table_end, 256).ok_or("directory overflow")?;
        if start > bytes.len()
            || u64_at(bytes, 40)? != start
            || u64_at(bytes, HEADER)? != start
            || bytes[table_end..start].iter().any(|&b| b != 0)
        {
            return Err("invalid SQ0_8 directory".into());
        }
        let frame = Self {
            bytes,
            rows,
            cols,
            tiles,
        };
        for t in 0..tiles {
            let tile = frame.tile(t)?;
            validate_tile(tile, (n - t * TILE).min(TILE))?;
        }
        if u64_at(bytes, HEADER + tiles * 8)? != bytes.len() {
            return Err("unreferenced trailing bytes".into());
        }
        Ok(frame)
    }

    fn tile(&self, tile: usize) -> Result<&'a [u8], String> {
        let a = u64_at(self.bytes, HEADER + tile * 8)?;
        let b = u64_at(self.bytes, HEADER + (tile + 1) * 8)?;
        if !a.is_multiple_of(32) || b <= a || !b.is_multiple_of(32) {
            return Err("invalid tile offsets".into());
        }
        self.bytes
            .get(a..b)
            .ok_or_else(|| "tile outside frame".into())
    }

    /// Reference GEMV consumes encoded tiles directly. Scales stay FP16 exact;
    /// only a tile's sign/mask bits are read at a time.
    pub fn gemv(&self, input: &[f32], output: &mut [f32]) -> Result<(), String> {
        if input.len() != self.cols || output.len() != self.rows {
            return Err("GEMV shape mismatch".into());
        }
        output.fill(0.0);
        for t in 0..self.tiles {
            let tile = self.tile(t)?;
            let n = u32_at(tile, 4);
            let groups = n / 128;
            let payload = &tile[16 + groups * 2..16 + groups * 2 + u32_at(tile, 8)];
            let mut sparse_index = 0;
            for i in 0..n {
                let trit = decode_trit(tile[0], payload, n, i, &mut sparse_index);
                let scale = crate::kernel::f16::f16_to_f32(u16::from_le_bytes([
                    tile[16 + i / 128 * 2],
                    tile[17 + i / 128 * 2],
                ]));
                let global = t * TILE + i;
                output[global / self.cols] += trit as f32 * scale * input[global % self.cols];
            }
        }
        Ok(())
    }

    /// Compare every trit and every FP16 scale bit against the original,
    /// including zero-scale groups. This is stronger than GEMV agreement.
    pub fn verify_ptq1(&self, raw: &[u8]) -> Result<(), String> {
        shape(raw, self.rows, self.cols)?;
        for t in 0..self.tiles {
            let tile = self.tile(t)?;
            let n = u32_at(tile, 4);
            let start = 16 + n / 128 * 2;
            let payload = &tile[start..start + u32_at(tile, 8)];
            let mut sparse = 0;
            for group in 0..n / 128 {
                let block_offset = (t * TILE / 128 + group) * 28;
                let block = block_from_bytes(&raw[block_offset..block_offset + 28])?;
                let scale = u16::from_le_bytes([tile[16 + group * 2], tile[17 + group * 2]]);
                if scale != block.d {
                    return Err("lossless scale verification failed".into());
                }
                for column in 0..128 {
                    let i = group * 128 + column;
                    if decode_trit(tile[0], payload, n, i, &mut sparse) != block.trit(column) {
                        return Err(format!(
                            "lossless verification failed at trit {}",
                            t * TILE + i
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn decode_trit(codec: u8, p: &[u8], n: usize, i: usize, j: &mut usize) -> i8 {
    let bit = |bytes: &[u8], index: usize| ((bytes[index / 8] >> (index % 8)) & 1) as i8;
    match codec {
        0 => 0,
        1 => bit(p, i) * 2 - 1,
        2 => ((p[i / 5] / 3u8.pow((i % 5) as u32)) % 3) as i8 - 1,
        3 => {
            if bit(p, i) == 0 {
                0
            } else {
                let v = bit(&p[n.div_ceil(8)..], *j) * 2 - 1;
                *j += 1;
                v
            }
        }
        _ => unreachable!(),
    }
}

fn validate_tile(b: &[u8], expected: usize) -> Result<(), String> {
    if b.len() < 16
        || b[1] != 0
        || b[12..16] != [0; 4]
        || u32_at(b, 4) != expected
        || u16::from_le_bytes([b[2], b[3]]) as usize != expected / 128
    {
        return Err("invalid tile header".into());
    }
    let start = 16 + expected / 128 * 2;
    let len = u32_at(b, 8);
    let end = start.checked_add(len).ok_or("payload overflow")?;
    if align(end, 32) != Some(b.len()) || end > b.len() || b[end..].iter().any(|&v| v != 0) {
        return Err("invalid tile payload length or padding".into());
    }
    for scale in b[16..start].as_chunks::<2>().0.iter() {
        let x = crate::kernel::f16::f16_to_f32(u16::from_le_bytes(*scale));
        if !x.is_finite() || x < 0.0 {
            return Err("invalid tile scale".into());
        }
    }
    let p = &b[start..end];
    let expected_len = match b[0] {
        0 => 0,
        1 => expected.div_ceil(8),
        2 => expected.div_ceil(5),
        3 => {
            let mask = expected.div_ceil(8);
            if p.len() < mask {
                return Err("truncated sparse mask".into());
            }
            mask + p[..mask]
                .iter()
                .map(|v| v.count_ones() as usize)
                .sum::<usize>()
                .div_ceil(8)
        }
        _ => return Err("unknown SQ0_8 tile codec".into()),
    };
    if len != expected_len {
        return Err("codec payload length mismatch".into());
    }
    if b[0] == 2
        && p.iter().enumerate().any(|(i, &v)| {
            let digits = (expected - i * 5).min(5);
            v as u16 >= 3u16.pow(digits as u32)
        })
    {
        return Err("invalid dense trit code".into());
    }
    if b[0] == 3 {
        let nnz = p[..expected.div_ceil(8)]
            .iter()
            .map(|v| v.count_ones() as usize)
            .sum::<usize>();
        if !nnz.is_multiple_of(8) && p.last().copied().unwrap_or(0) >> (nnz % 8) != 0 {
            return Err("noncanonical sparse sign padding".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn packed(mode: usize, groups: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for g in 0..groups {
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
                        if i == 4 {
                            -1
                        } else if i == 67 {
                            1
                        } else {
                            0
                        }
                    }
                })
                .collect();
            for by in 0..26 {
                let (base, stride, digits) = if by < 16 {
                    (by, 16, 5)
                } else if by < 24 {
                    (80 + by - 16, 8, 5)
                } else {
                    (120 + by - 24, 2, 4)
                };
                let mut q = 0u32;
                for j in 0..digits {
                    q = q * 3 + (trits[base + j * stride] + 1) as u32;
                }
                out.push((q * 256).div_ceil(3u32.pow(digits as u32)) as u8);
            }
            out.extend_from_slice(&[0x3c00u16, 0x3800, 0][g % 3].to_le_bytes());
        }
        out
    }
    #[test]
    fn every_codec_and_cross_row_tile_matches_ptq_reference() {
        for mode in 0..4 {
            // 3 rows of 1408 columns crosses both row and tile boundaries.
            let raw = packed(mode, 33);
            let mut encoded = Vec::new();
            let size = write_frame(&mut encoded, &raw, 3, 1408).unwrap();
            assert_eq!(size, encoded_size(&raw, 3, 1408).unwrap());
            assert_eq!(size, encoded.len() as u64);
            let frame = Frame::parse(&encoded).unwrap();
            assert_eq!(frame.tile(0).unwrap()[0], [0, 1, 2, 3][mode]);
            let input: Vec<f32> = (0..1408).map(|i| ((i % 37) as f32 - 19.0) / 11.0).collect();
            let mut actual = [0.0; 3];
            frame.gemv(&input, &mut actual).unwrap();
            let blocks: Vec<_> = raw
                .as_chunks::<28>()
                .0
                .iter()
                .map(|b| block_from_bytes(b).unwrap())
                .collect();
            let mut expected = [0.0; 3];
            crate::kernel::ternary::gemv_ptq1_0(&blocks, &input, &mut expected, 11);
            for (a, e) in actual.iter().zip(expected) {
                assert!((a - e).abs() < 5e-4 * e.abs().max(1.0), "{a} != {e}");
            }
        }
    }
    #[test]
    fn rejects_every_truncation_and_corrupted_header_or_tile() {
        let mut b = Vec::new();
        write_frame(&mut b, &packed(2, 1), 1, 128).unwrap();
        for end in 0..b.len() {
            assert!(Frame::parse(&b[..end]).is_err());
        }
        for index in [
            0, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 256, 257, 258, 260, 264, 268,
        ] {
            let mut corrupt = b.clone();
            corrupt[index] = 255;
            assert!(Frame::parse(&corrupt).is_err(), "offset {index}");
        }
        let mut invalid_scale = b.clone();
        invalid_scale[273] = 0x7f;
        assert!(Frame::parse(&invalid_scale).is_err());
        assert!(encoded_size(&[], usize::MAX, 256).is_err());
    }
    #[test]
    fn real_weights_match_direct_compressed_reference() {
        let raw = include_bytes!("../../tests/fixtures/bonsai25-PTQ1_0.bytes");
        let mut bytes = Vec::new();
        write_frame(&mut bytes, raw, 4, 4096).unwrap();
        let f = Frame::parse(&bytes).unwrap();
        let x: Vec<_> = (0..4096).map(|i| ((i % 83) as f32 - 40.0) / 41.0).collect();
        let mut actual = [0.0; 4];
        f.gemv(&x, &mut actual).unwrap();
        let blocks: Vec<_> = raw
            .as_chunks::<28>()
            .0
            .iter()
            .map(|b| block_from_bytes(b).unwrap())
            .collect();
        let mut expected = [0.0; 4];
        crate::kernel::ternary::gemv_ptq1_0(&blocks, &x, &mut expected, 32);
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 2e-5);
        }
    }
}
