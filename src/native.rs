//! Single-request Qwen3-VL Instruct inference. Candle holds host tensors; MAGE
//! dispatches the patch, attention, MLP and vocabulary projections.
use super::{Feedback, Task, schema};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{VarBuilder, kv_cache::KvCache, rms_norm, rotary_emb::rope};
use image::DynamicImage;
use llguidance::{Matcher, ParserFactory, api::TopLevelGrammar};
use mage_inference::candle09::{self as compute, Linear, linear_no_bias};
use serde::Deserialize;
use std::{collections::BTreeSet, fs, path::Path};
use tokenizers::Tokenizer;
use toktrie_hf_tokenizers::ByteTokenizer;

mod vision;

const LIMIT: usize = 256;

#[derive(Deserialize)]
struct Config {
    text_config: Text,
    vision_config: vision::Config,
    image_token_id: u32,
    tie_word_embeddings: bool,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    rope_scaling: Scaling,
    vocab_size: usize,
    eos_token_id: u32,
}

#[derive(Deserialize)]
struct Scaling {
    mrope_section: [usize; 3],
    mrope_interleaved: bool,
}

struct Phases(Tensor, Tensor);

impl Phases {
    fn new(angles: Vec<f32>, dim: usize) -> Result<Self> {
        let angles = Tensor::from_vec(angles, ((), dim / 2), &Device::Cpu)?;
        Ok(Self(angles.cos()?, angles.sin()?))
    }

    fn text(pos: &[[usize; 3]], cfg: &Text) -> Result<Self> {
        let mut angles = Vec::new();
        for p in pos {
            for i in 0..cfg.head_dim / 2 {
                // Height and width replace every third temporal frequency.
                let axis = i % 3;
                let axis = if i / 3 < cfg.rope_scaling.mrope_section[axis] {
                    axis
                } else {
                    0
                };
                angles.push(
                    (p[axis] as f64 / cfg.rope_theta.powf((2 * i) as f64 / cfg.head_dim as f64))
                        as f32,
                );
            }
        }
        Self::new(angles, cfg.head_dim)
    }

    fn rotate(&self, x: &Tensor) -> Result<Tensor> {
        Ok(rope(&x.contiguous()?, &self.0, &self.1)?)
    }
}

fn heads(x: &Tensor, n: usize, d: usize) -> Result<Tensor> {
    Ok(x.reshape((1, (), n, d))?.transpose(1, 2)?.contiguous()?)
}

fn attend(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    let (_, n, seq, d) = q.dims4()?;
    let expanded = |x: &Tensor| -> candle_core::Result<Tensor> {
        let (_, kv, len, _) = x.dims4()?;
        x.unsqueeze(2)?
            .expand((1, kv, n / kv, len, d))?
            .contiguous()?
            .reshape((n, len, d))
    };
    let out = compute::attention(
        &q.squeeze(0)?,
        &expanded(k)?,
        &expanded(v)?,
        1. / (d as f64).sqrt(),
        None,
        causal,
    )?;
    Ok(out.transpose(0, 1)?.reshape((seq, n * d))?)
}

struct Layer {
    input: candle_nn::RmsNorm,
    post: candle_nn::RmsNorm,
    q_norm: candle_nn::RmsNorm,
    k_norm: candle_nn::RmsNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    cache: KvCache,
}

impl Layer {
    fn load(vb: VarBuilder, cfg: &Text, max_len: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let d = cfg.head_dim;
        let mid = cfg.intermediate_size;
        let a = vb.pp("self_attn");
        let m = vb.pp("mlp");
        let norm = |size, vb| rms_norm(size, cfg.rms_norm_eps, vb);
        Ok(Self {
            input: norm(h, vb.pp("input_layernorm"))?,
            post: norm(h, vb.pp("post_attention_layernorm"))?,
            q_norm: norm(d, a.pp("q_norm"))?,
            k_norm: norm(d, a.pp("k_norm"))?,
            q: linear_no_bias(h, d * cfg.num_attention_heads, a.pp("q_proj"))?,
            k: linear_no_bias(h, d * cfg.num_key_value_heads, a.pp("k_proj"))?,
            v: linear_no_bias(h, d * cfg.num_key_value_heads, a.pp("v_proj"))?,
            out: linear_no_bias(d * cfg.num_attention_heads, h, a.pp("o_proj"))?,
            gate: linear_no_bias(h, mid, m.pp("gate_proj"))?,
            up: linear_no_bias(h, mid, m.pp("up_proj"))?,
            down: linear_no_bias(mid, h, m.pp("down_proj"))?,
            cache: KvCache::new(2, max_len),
        })
    }

    fn step(&mut self, x: Tensor, cfg: &Text, phase: &Phases) -> Result<Tensor> {
        let y = self.input.forward(&x)?;
        let project = |p: &Linear, n| heads(&p.forward(&y)?, n, cfg.head_dim);
        let q = phase.rotate(
            &self
                .q_norm
                .forward(&project(&self.q, cfg.num_attention_heads)?)?,
        )?;
        let k = phase.rotate(
            &self
                .k_norm
                .forward(&project(&self.k, cfg.num_key_value_heads)?)?,
        )?;
        let v = project(&self.v, cfg.num_key_value_heads)?;
        let (k, v) = self.cache.append(&k, &v)?;
        let x = (x + self.out.forward(&attend(&q, &k, &v, true)?)?)?;
        let y = self.post.forward(&x)?;
        let gate = candle_nn::ops::silu(&self.gate.forward(&y)?)?;
        Ok((x + self.down.forward(&(gate * self.up.forward(&y)?)?)?)?)
    }
}

fn matcher(tokenizer: &Tokenizer, eos: u32) -> Result<Matcher> {
    let mut byte = ByteTokenizer::from_tokenizer(tokenizer.clone())?;
    byte.set_eos_token(eos);
    let factory = ParserFactory::new_simple(&byte.into_tok_env(None)?)?;
    let grammar = TopLevelGrammar::from_json_schema(schema());
    Ok(Matcher::new(factory.create_parser(grammar)))
}

fn weights(root: &Path) -> Result<VarBuilder<'static>> {
    let single = root.join("model.safetensors");
    let paths = if single.is_file() {
        vec![single]
    } else {
        let index: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("model.safetensors.index.json"))?)?;
        index["weight_map"]
            .as_object()
            .context("missing weight map")?
            .values()
            .map(|v| {
                let path = root
                    .join(v.as_str().context("invalid shard name")?)
                    .canonicalize()?;
                ensure!(path.starts_with(root), "shard outside checkpoint");
                Ok(path)
            })
            .collect::<Result<BTreeSet<_>>>()?
            .into_iter()
            .collect()
    };
    // SAFETY: as for the CPU loader, checkpoint files must remain unchanged during inference.
    Ok(unsafe { VarBuilder::from_mmaped_safetensors(&paths, DType::F32, &Device::Cpu)? })
}

pub(super) fn compare(root: &Path, task: Task, images: [DynamicImage; 2]) -> Result<Feedback> {
    compute::device_for("vulkan")?;
    let config: Config = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    let cfg = &config.text_config;
    ensure!(
        cfg.num_key_value_heads > 0
            && cfg
                .num_attention_heads
                .is_multiple_of(cfg.num_key_value_heads)
            && cfg.head_dim > 0
            && cfg.rope_scaling.mrope_interleaved
            && cfg.rope_scaling.mrope_section.iter().sum::<usize>() * 2 == cfg.head_dim,
        "unsupported Qwen3-VL head or RoPE configuration"
    );
    let tokenizer =
        Tokenizer::from_file(root.join("tokenizer.json")).map_err(anyhow::Error::from_boxed)?;
    let mut constraint = matcher(&tokenizer, cfg.eos_token_id)?;
    let vb = weights(root)?;
    let encode = |s: &str| -> Result<Vec<u32>> {
        Ok(tokenizer
            .encode(s, false)
            .map_err(anyhow::Error::from_boxed)?
            .get_ids()
            .to_vec())
    };
    let mut ids = encode("<|im_start|>user\n<|vision_start|>")?;
    let mut positions: Vec<_> = (0..ids.len()).map(|i| [i; 3]).collect();
    let mut pos = ids.len();
    let mut spans = Vec::new();
    for (i, image) in images.into_iter().enumerate() {
        let features = vision::encode(image, &config.vision_config, vb.pp("model.visual"))?;
        let start = ids.len();
        for row in 0..features.rows {
            for col in 0..features.cols {
                ids.push(config.image_token_id);
                positions.push([pos, pos + row, pos + col]);
            }
        }
        pos += features.rows.max(features.cols);
        spans.push((start, features));
        let after = if i == 0 {
            encode("<|vision_end|><|vision_start|>")?
        } else {
            encode(&format!(
                "<|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n",
                task.prompt()
            ))?
        };
        positions.extend((pos..pos + after.len()).map(|p| [p; 3]));
        pos += after.len();
        ids.extend(after);
    }
    let language = vb.pp("model.language_model");
    let embed = candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, language.pp("embed_tokens"))?;
    let output = if config.tie_word_embeddings {
        Linear::new(embed.embeddings().clone(), None)
    } else {
        linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
    };
    let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, language.pp("norm"))?;
    let mut layers = (0..cfg.num_hidden_layers)
        .map(|i| Layer::load(language.pp("layers").pp(i), cfg, ids.len() + LIMIT))
        .collect::<Result<Vec<_>>>()?;
    let mut generated = Vec::new();
    for step in 0..LIMIT {
        let phase = Phases::text(&positions, cfg)?;
        let mut x = embed.forward(&Tensor::new(ids.as_slice(), &Device::Cpu)?)?;
        if step == 0 {
            for (start, image) in &spans {
                x = x.slice_assign(
                    &[*start..*start + image.rows * image.cols, 0..cfg.hidden_size],
                    &image.main,
                )?;
            }
        }
        for (i, layer) in layers.iter_mut().enumerate() {
            x = layer.step(x, cfg, &phase)?;
            if step == 0 {
                for (start, image) in &spans {
                    if let Some(extra) = image.deep.get(i) {
                        let n = image.rows * image.cols;
                        let sum = (x.narrow(0, *start, n)? + extra)?;
                        x = x.slice_assign(&[*start..*start + n, 0..cfg.hidden_size], &sum)?;
                    }
                }
            }
        }
        let last = norm.forward(&x.narrow(0, ids.len() - 1, 1)?)?;
        let logits = output.forward(&last)?.flatten_all()?.to_vec1::<f32>()?;
        let mut best = None;
        constraint.compute_mask()?.iter_set_entries(|id| {
            if id < logits.len()
                && logits[id].is_finite()
                && best.is_none_or(|prev| logits[id] > logits[prev])
            {
                best = Some(id);
            }
        });
        let token = best.context("no legal token for feedback schema")? as u32;
        constraint.consume_token(token)?;
        generated.push(token);
        if constraint.is_accepting()? {
            let text = tokenizer
                .decode(&generated, true)
                .map_err(anyhow::Error::from_boxed)?;
            return Feedback::parse(&text);
        }
        ids = vec![token];
        positions = vec![[pos; 3]];
        pos += 1;
    }
    anyhow::bail!("Qwen3-VL feedback exceeded {LIMIT} tokens")
}
