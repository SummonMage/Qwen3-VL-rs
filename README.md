# qwen3-vl

Local reference-versus-render feedback from a dense Qwen3-VL-Instruct checkpoint. One native Rust
process runs the vision encoder and language model on CPU using mistralrs. No Python, server, or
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

At each startup, mistralrs applies Q4K (4-bit) in-situ quantization to eligible language-model
linear layers. The vision tower, embeddings, and other non-quantized tensors use F32. Allow time
and memory for loading and conversion; this is not a 4-bit on-disk checkpoint. Even a 256×256
pair can take several minutes in a debug build. For repeated use, prefer
`cargo build --release --locked` and the binary under `target/release/`.

## Tests

```sh
cargo test --locked
QWEN3_VL_WEIGHTS="$HOME/models/vision/Qwen3-VL-2B-Instruct" \
  cargo test --locked --test cli -- --ignored --nocapture
```

The second command runs real CPU inference twice on a generated red circle and blue rectangle,
once per task. It checks the stdout contract, not specific model opinions. Keep `Cargo.lock`:
the tokenizer bridge and llguidance versions must be compatible with mistralrs.
