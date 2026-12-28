# qwen3-vl

Local reference-versus-render feedback from a dense Qwen3-VL-Instruct checkpoint. One native Rust
process runs on CPU using mistralrs or on Vulkan using MAGE. No Python, server, or
remote model ID is needed.

```sh
export CARGO_BUILD_JOBS=2 CARGO_PROFILE_DEV_DEBUG=0
cargo build --locked
target/debug/qwen3-vl --weights "$HOME/models/vision/Qwen3-VL-2B-Instruct" \
  --reference reference.png --candidate candidate.png --task geometry
```

Use `geometry` for silhouette, pose, parts and proportions or `texture` for materials, colors,
patterns and markings. The reference is image 1 and the candidate is image 2 in one model request.
Each PNG is scaled down proportionally if its longest edge exceeds 512 pixels.

On success stdout is a single JSON object: `accepted` (boolean), `score` (integer 0–100) and
`reason` (nonempty string). The verdict and similarity score are model judgments, not calibrated
measurements. The reason is limited to 160 characters and can end mid-sentence. Schema-constrained
decoding is followed by validation. Failures return nonzero; there is no fallback score.

## Checkpoint

Point `--weights` to a local Hugging Face checkpoint directory, not a GGUF, a prequantized
checkpoint, or a repository name. Keep `config.json`, `tokenizer.json`, `tokenizer_config.json`,
`preprocessor_config.json`, the supplied chat template and generation config, and either
`model.safetensors` or the index and all safetensors shards together.

On CPU, mistralrs applies Q4K (4-bit) in-situ quantization to eligible language-model
linear layers. The vision tower, embeddings, and other non-quantized tensors use F32. Allow time
and memory for loading and conversion; this is not a 4-bit on-disk checkpoint. Even a 256×256
pair can take several minutes in a debug build. For repeated use, prefer
`cargo build --release --locked` and the binary under `target/release/`.

## Vulkan

Build with `cargo build --release --locked --features vulkan`. Set `MAGE_BACKEND=vulkan`
and a positive `ARCANA_VRAM_GIB` lease when invoking the same CLI. `MAGE_BACKEND=cpu`
keeps the original mistral.rs path. A Vulkan request fails rather than silently falling back.

The native path targets the dense Qwen3-VL-2B-Instruct checkpoint. It uses MAGE Candle09
projections and attention for the vision tower and cached text decoder. F32 weights and
intermediate tensors live in host memory; allow more RAM than for CPU Q4K. Token selection
is greedy under the same feedback JSON schema as the CPU worker.

## Tests

```sh
cargo test --locked
QWEN3_VL_WEIGHTS="$HOME/models/vision/Qwen3-VL-2B-Instruct" \
  cargo test --locked --test cli -- --ignored --nocapture
MAGE_BACKEND=vulkan ARCANA_VRAM_GIB=4 MAGE_TRACE=1 \
  QWEN3_VL_WEIGHTS="$HOME/models/vision/Qwen3-VL-2B-Instruct" \
  cargo test --locked --features vulkan --test cli -- --ignored --nocapture
```

Both checkpoint tests run inference twice on a generated red circle and blue rectangle,
once per task. They check the stdout contract, not specific model opinions. Keep `Cargo.lock`:
the tokenizer bridge and llguidance versions must be compatible with mistralrs.
