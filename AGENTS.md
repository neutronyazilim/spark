# Spark contributor instructions

Spark is a serious native Rust/PTX inference project. Keep implementation,
documentation, tests and research reports professional and numerically honest.
Do not represent experimental size, quality or performance as established success.

Every new commit must have an absurd, humorous Turkish subject related accurately
to its staged changes. Use lowercase ASCII Turkish, without Turkish-specific
characters or conventional prefixes such as `feat:`, `fix:` or `refactor:`.
Inspect the actual staged diff first. Invent original jokes and do not reuse a
message. Put detailed technical explanations in the body when useful.

The user requested Codex co-author attribution on new commits. Include the Git
trailer `Co-authored-by: Codex <codex@openai.com>`; this standard attribution
trailer is separate from the lowercase Turkish subject.

Do not rewrite existing commits or push without explicit authorization. Preserve
pre-existing uncommitted changes when staging and committing new work.

The complete serialized model must not exceed 3,300,000,000 bytes, including
metadata, protected tensors, scales, codebooks and auxiliary corrections. Spend
the available budget on quality recovery; do not pursue 2 GB or mobile targets.
Immediate quality milestone: perplexity below 100, then below 50, with preferred
perplexity within 10% of the original on identical independent data. Generation
quality and premature EOS checks are mandatory. Preserve 4 GB GPU compatibility
and CPU fallback. Compressed inference must not require original model weights.

For the active PTQ/VQ research backend, retain separate default VRAM headroom of
256 MiB (268,435,456 bytes). Query available VRAM after context, modules and
execution buffers exist. Record actual layer residency
and competing resource usage rather than treating partial offload as full GPU
residency. Do not disrupt unrelated applications to improve benchmark results.
