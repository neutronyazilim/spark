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

For the active PTQ/VQ research backend, keep VRAM headroom within 200–300 MB
(decimal bytes), defaulting to 256 MiB (268,435,456 bytes). Query available VRAM
after context, modules and execution buffers exist. Record actual layer residency
and competing resource usage rather than treating partial offload as full GPU
residency. Do not disrupt unrelated applications to improve benchmark results.
