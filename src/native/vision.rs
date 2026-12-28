//! Each still image is an independent vision sequence, in merged-tile order.
use super::{Phases, attend, heads};
use anyhow::{Result, ensure};
use candle_core::{Device, Module, Tensor};
use candle_nn::{VarBuilder, layer_norm};
use image::{DynamicImage, imageops::FilterType};
use mage_inference::candle09::{Linear, linear};
use serde::Deserialize;

#[derive(Deserialize)]
pub(super) struct Config {
    depth: usize,
    deepstack_visual_indexes: Vec<usize>,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_position_embeddings: usize,
    out_hidden_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
}

pub(super) struct Features {
    pub rows: usize,
    pub cols: usize,
    pub main: Tensor,
    pub deep: Vec<Tensor>,
}

// The learned square position table is bilinearly interpolated with aligned endpoints.
fn axis(index: usize, count: usize, side: usize) -> [(usize, f32); 2] {
    let f = (index * (side - 1)) as f32 / (count - 1) as f32;
    [
        (f.floor() as usize, 1. - f.fract()),
        (f.ceil() as usize, f.fract()),
    ]
}

fn merge(x: &Tensor, c: &Config, vb: VarBuilder, post_shuffle: bool) -> Result<Tensor> {
    let width = c.hidden_size * c.spatial_merge_size.pow(2);
    let norm = layer_norm(
        if post_shuffle { width } else { c.hidden_size },
        1e-6,
        vb.pp("norm"),
    )?;
    let x = if post_shuffle {
        norm.forward(&x.reshape(((), width))?)?
    } else {
        norm.forward(x)?.reshape(((), width))?
    };
    let y = linear(width, width, vb.pp("linear_fc1"))?
        .forward(&x)?
        .gelu_erf()?;
    Ok(linear(width, c.out_hidden_size, vb.pp("linear_fc2"))?.forward(&y)?)
}

pub(super) fn encode(image: DynamicImage, c: &Config, vb: VarBuilder) -> Result<Features> {
    let p = c.patch_size;
    let m = c.spatial_merge_size;
    let h = c.hidden_size;
    let side = c.num_position_embeddings.isqrt();
    ensure!(
        p == 16
            && m == 2
            && c.temporal_patch_size == 2
            && c.num_heads > 0
            && h > 0
            && h.is_multiple_of(c.num_heads * 4)
            && side > 0
            && side * side == c.num_position_embeddings,
        "unsupported Qwen3-VL patch or head configuration"
    );
    let d = h / c.num_heads;
    let scale = |pixels: u32| ((pixels as f32 / (p * m) as f32).round_ties_even() as usize).max(1);
    let rows = scale(image.height());
    let cols = scale(image.width());
    let rgb = image
        .resize_exact(
            (cols * p * m) as u32,
            (rows * p * m) as u32,
            FilterType::CatmullRom,
        )
        .into_rgb8();
    let table = vb
        .get((c.num_position_embeddings, h), "pos_embed.weight")?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut pos = vec![0f32; rows * cols * m * m * h];
    let mut pixels = Vec::with_capacity(rows * cols * m * m * 6 * p * p);
    let mut angles = Vec::new();
    for (tile, values) in pos.chunks_exact_mut(h).enumerate() {
        let group = tile / (m * m);
        let y = group / cols * m + (tile / m) % m;
        let x = group % cols * m + tile % m;
        for (r, ry) in axis(y, rows * m, side) {
            for (s, sx) in axis(x, cols * m, side) {
                let offset = (r * side + s) * h;
                for (dst, &src) in values.iter_mut().zip(&table[offset..offset + h]) {
                    *dst += ry * sx * src;
                }
            }
        }
        for index in [y, x] {
            for j in 0..d / 4 {
                angles.push(index as f32 / 10000f32.powf((4 * j) as f32 / d as f32));
            }
        }
        // Flatten Conv3d (channel, time, height, width), repeating stills in time.
        for channel in 0..3 {
            for _ in 0..2 {
                for r in y * p..(y + 1) * p {
                    for s in x * p..(x + 1) * p {
                        pixels.push(rgb.get_pixel(s as u32, r as u32)[channel] as f32 / 127.5 - 1.);
                    }
                }
            }
        }
    }
    let patch = vb.pp("patch_embed.proj");
    let conv = Linear::new(
        patch.get((h, 3, 2, p, p), "weight")?.flatten_from(1)?,
        Some(patch.get(h, "bias")?),
    );
    let tokens = conv.forward(&Tensor::from_vec(pixels, ((), 6 * p * p), &Device::Cpu)?)?;
    let mut x = (tokens + Tensor::from_vec(pos, ((), h), &Device::Cpu)?)?;
    let phase = Phases::new(angles, d)?;
    let mut deep = Vec::new();
    for i in 0..c.depth {
        let b = vb.pp("blocks").pp(i);
        let norm = |name| layer_norm(h, 1e-6, b.pp(name));
        let y = norm("norm1")?.forward(&x)?;
        let qkv = linear(h, h * 3, b.pp("attn.qkv"))?
            .forward(&y)?
            .chunk(3, 1)?;
        let split = |i: usize| heads(&qkv[i], c.num_heads, d);
        let a = attend(
            &phase.rotate(&split(0)?)?,
            &phase.rotate(&split(1)?)?,
            &split(2)?,
            false,
        )?;
        x = (x + linear(h, h, b.pp("attn.proj"))?.forward(&a)?)?;
        let y = norm("norm2")?.forward(&x)?;
        let mid = c.intermediate_size;
        let y = linear(h, mid, b.pp("mlp.linear_fc1"))?
            .forward(&y)?
            .gelu()?;
        x = (x + linear(mid, h, b.pp("mlp.linear_fc2"))?.forward(&y)?)?;
        if c.deepstack_visual_indexes.contains(&i) {
            deep.push(merge(
                &x,
                c,
                vb.pp("deepstack_merger_list").pp(deep.len()),
                true,
            )?);
        }
    }
    Ok(Features {
        rows,
        cols,
        main: merge(&x, c, vb.pp("merger"), false)?,
        deep,
    })
}
