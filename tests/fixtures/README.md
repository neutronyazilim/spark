# PrismML packing regression fixture

The `.bytes` files contain the first 128 blocks of `output.weight` from the
official PTQ1_0 and PQ2_0 exports of Ternary Bonsai 2.5 27B. Both represent
the same 16,384 signed trits and 128 FP16 scales in different layouts.

Source: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF
Revision: `28a7093cc25bc151cc2b284c5570f12ce343fdcf`.
Tensor data starts at byte 11,120,992 in each file. Fixture lengths are
3,584 and 4,352 bytes respectively. They are real weights, not calibration
data or an end-to-end inference validation.

Copyright 2026-present Prism ML, Inc.; Apache-2.0. Model built from Qwen3.8-27B,
Copyright 2026 Alibaba Cloud, Apache-2.0. See `research/upstream/LICENSE` and
`research/upstream/NOTICE.txt`. Created using Bonsai by Prism ML.
