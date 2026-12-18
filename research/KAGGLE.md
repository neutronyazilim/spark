# Native Kaggle compression experiments

The private destination is `naevui/notebook7f46d35264`. Use normal authenticated
Kaggle CLI commands. Do not embed credentials in notebooks or source archives.
The original notebook and metadata are preserved under the ignored
`research/work/kaggle/original` directory.

`tools/kaggle_prepare.py` embeds a `git archive HEAD` snapshot in a notebook;
it excludes uncommitted changes, model files and credentials. The notebook
records the commit and source archive SHA256. Only committed changes reach the
cloud. Prepare and submit with:

```sh
python3 tools/kaggle_prepare.py \
  --metadata research/work/kaggle/original/kernel-metadata.json \
  --output research/work/kaggle/job
kaggle kernels push -p research/work/kaggle/job --accelerator NvidiaTeslaT4
kaggle kernels logs naevui/notebook7f46d35264 --follow
```

The job builds Spark, runs native CUDA vector and ternary fixtures, downloads
the pinned original model and verifies its exact size and SHA256. It evaluates
the original teacher before capturing calibration activations. Four candidates
are measured: learned five-bit-per-eight-weight vector books, affine projection
reconstruction, sensitivity-ranked six-bit upgrades within the complete
3,300,000,000-byte budget, and original precision in boundary blocks.
The last candidate restores precision from the affine candidate independently
of the six-bit sweep. Calibration inputs and independent held-out texts are
included in output for reproducibility. Capture is capped at 128 records per
projection, so later calibration tokens may not enter the fit.

All model computation, fitting, serialization and GPU kernels are native
Rust/PTX. Python only orchestrates processes, downloads and files. Affine
projection reconstruction is not full nonlinear transformer-layer training.
The small held-out corpus is a smoke evaluation, not a general quality benchmark.
Codebook training runs on the CPU; projection evaluation uses CUDA. Device 0
alone is used; the two T4 memories are not combined.

An explicit `SPARK_GPU_WEIGHT_BUDGET_BYTES=8000000000` permits the original
packed projection weights to reside on a T4 during calibration. Actual available
VRAM and the separate default 256 MiB reserve still bound allocation. Deployment
retains the 3 GB default. Cloud residency does not establish 4 GB deployment
compatibility or accepted decoding throughput.

Model/build/capture files live under `/kaggle/temp/spark`; logs, per-candidate
full-vocabulary comparisons, generations and the best retained archive live
under `/kaggle/working/spark-results`. Phase failures write `status.json` before
raising. The lowest measured perplexity does not imply acceptable model quality.
No 40–45 tok/s, nonlinear layer reconstruction, native MTP or 262K-context result
is asserted by this job.

Retrieve metrics without downloading multi-gigabyte archives:

```sh
kaggle kernels output naevui/notebook7f46d35264 \
  -p research/work/kaggle/output --file-pattern '.*(json|log)$'
```

For a pinned version, wait and collect a compact result summary:

```sh
python3 tools/kaggle_collect.py --version 2 \
  --output research/work/kaggle/output-v2
```

The collector downloads JSON and logs, excluding full-vocabulary JSONL traces
and model archives. It fails on a failed worker, missing status artifact or
reported experiment error. Updated jobs print phase heartbeats, print candidate
metrics as they are measured, and also profile original-model generation.
Changes committed after a submission affect only subsequently prepared jobs.

Subsequent balanced-capture jobs set `SPARK_CAPTURE_TAIL_TOKENS=16` for eight
independent training sequences. Spark warms each full original prefix without
recording, then records its last 16 tokens. The recurrent/KV state is preserved
between prefix and tail, and reset between sequences. Native validation bounds
`tail * sequence_count` to 128. Each projection's actual record count is checked
against the selected total. This keeps storage bounded while representing all
training sequences rather than only the first sequences before a global cap.
These jobs also compare a refitted boundary-protected model and sensitivity
upgrades within its remaining serialized budget. Additional affine fitting and
six-bit allocation must still pass the independent full-model quality checks.

The native vector calibration evaluator batches at most 32 input vectors per
launch using grid Y as the sample index. Workspace remains bounded independently
of corpus size. Legacy-stream HtoD upload completion is explicitly ordered
before nonblocking-stream computation. Tests span 33 distinct samples, all
4/5/6-bit formats and original/composed affine frames. Cloud phase timing changes
between runs with different calibration policies do not isolate kernel speedup.
