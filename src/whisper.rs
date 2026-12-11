//! Whisper encoder/decoder with a self-attention KV cache.
//!
//! candle-transformers' Whisper re-runs the decoder over every token at each
//! step and materializes attention scores explicitly. This version keeps the
//! same weights (Hugging Face layout) but caches self-attention keys/values,
//! computes cross-attention keys/values once per utterance, and uses the
//! fused SDPA kernel, so a step costs one token through four decoder layers.

use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Embedding, LayerNorm, Linear, VarBuilder};
use candle_transformers::models::whisper::Config;

fn layer_norm(size: usize, vb: VarBuilder) -> Result<LayerNorm> {
    Ok(LayerNorm::new(vb.get(size, "weight")?, vb.get(size, "bias")?, 1e-5))
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
    scale: f32,
    /// Self-attention `(k, v)` `[1, H, T, D]` accumulated across steps.
    cache: Option<(Tensor, Tensor)>,
}

impl Attention {
    fn load(n: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: candle_nn::linear(n, n, vb.pp("q_proj"))?,
            k: candle_nn::linear_no_bias(n, n, vb.pp("k_proj"))?,
            v: candle_nn::linear(n, n, vb.pp("v_proj"))?,
            out: candle_nn::linear(n, n, vb.pp("out_proj"))?,
            heads,
            scale: ((n / heads) as f32).powf(-0.5),
            cache: None,
        })
    }

    /// `[B, T, C]` -> `[B, H, T, D]`.
    fn split(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        x.reshape((b, t, self.heads, c / self.heads))?
            .transpose(1, 2)?
            .contiguous()
    }

    fn merge(x: &Tensor) -> Result<Tensor> {
        x.transpose(1, 2)?.flatten_from(2)
    }

    fn kv(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((self.split(&self.k.forward(x)?)?, self.split(&self.v.forward(x)?)?))
    }

    /// Self-attention. `causal` masks future positions within `x` (prefill
    /// from an empty cache); `cached` appends to and attends over the cache.
    fn self_attn(&mut self, x: &Tensor, causal: bool, cached: bool) -> Result<Tensor> {
        let q = self.split(&self.q.forward(x)?)?;
        let (mut k, mut v) = self.kv(x)?;
        if cached {
            if let Some((pk, pv)) = &self.cache {
                k = Tensor::cat(&[pk, &k], 2)?;
                v = Tensor::cat(&[pv, &v], 2)?;
            }
            self.cache = Some((k.clone(), v.clone()));
        }
        let o = candle_nn::ops::sdpa(&q, &k, &v, None, causal, self.scale, 1.0)?;
        self.out.forward(&Self::merge(&o)?)
    }

    fn cross_attn(&self, x: &Tensor, kv: &(Tensor, Tensor)) -> Result<Tensor> {
        let q = self.split(&self.q.forward(x)?)?;
        let o = candle_nn::ops::sdpa(&q, &kv.0, &kv.1, None, false, self.scale, 1.0)?;
        self.out.forward(&Self::merge(&o)?)
    }
}

struct Mlp {
    fc1: Linear,
    fc2: Linear,
    ln: LayerNorm,
}

impl Mlp {
    fn load(n: usize, vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: candle_nn::linear(n, 4 * n, vb.pp("fc1"))?,
            fc2: candle_nn::linear(4 * n, n, vb.pp("fc2"))?,
            ln: layer_norm(n, vb.pp("final_layer_norm"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x + self.fc2.forward(&self.fc1.forward(&self.ln.forward(x)?)?.gelu_erf()?)?
    }
}

pub struct Encoder {
    conv1: Conv1d,
    conv2: Conv1d,
    positions: Tensor,
    blocks: Vec<(Attention, LayerNorm, Mlp)>,
    ln_post: LayerNorm,
}

impl Encoder {
    pub fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let n = cfg.d_model;
        let conv = |i: usize, cin: usize, stride: usize| -> Result<Conv1d> {
            let vb = vb.pp(format!("conv{i}"));
            Ok(Conv1d::new(
                vb.get((n, cin, 3), "weight")?,
                Some(vb.get(n, "bias")?),
                Conv1dConfig { padding: 1, stride, ..Default::default() },
            ))
        };
        let blocks = (0..cfg.encoder_layers)
            .map(|i| {
                let vb = vb.pp(format!("layers.{i}"));
                Ok((
                    Attention::load(n, cfg.encoder_attention_heads, vb.pp("self_attn"))?,
                    layer_norm(n, vb.pp("self_attn_layer_norm"))?,
                    Mlp::load(n, &vb)?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            conv1: conv(1, cfg.num_mel_bins, 1)?,
            conv2: conv(2, n, 2)?,
            positions: vb.get((cfg.max_source_positions, n), "embed_positions.weight")?,
            blocks,
            ln_post: layer_norm(n, vb.pp("layer_norm"))?,
        })
    }

    /// `mel` `[1, n_mels, frames]` (frames even, at most 3000) -> `[1, frames/2, C]`.
    pub fn forward(&mut self, mel: &Tensor) -> Result<Tensor> {
        let x = self.conv1.forward(mel)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?.transpose(1, 2)?;
        let t = x.dim(1)?;
        let mut x = x.broadcast_add(&self.positions.narrow(0, 0, t)?)?;
        for (attn, ln, mlp) in self.blocks.iter_mut() {
            x = (&x + attn.self_attn(&ln.forward(&x)?, false, false)?)?;
            x = mlp.forward(&x)?;
        }
        self.ln_post.forward(&x)
    }
}

struct DecoderBlock {
    attn: Attention,
    attn_ln: LayerNorm,
    cross: Attention,
    cross_ln: LayerNorm,
    mlp: Mlp,
    cross_kv: Option<(Tensor, Tensor)>,
}

pub struct Decoder {
    embed: Embedding,
    positions: Tensor,
    blocks: Vec<DecoderBlock>,
    ln: LayerNorm,
    /// Tokens already in the self-attention cache.
    offset: usize,
    max_positions: usize,
}

impl Decoder {
    pub fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let n = cfg.d_model;
        let heads = cfg.decoder_attention_heads;
        let blocks = (0..cfg.decoder_layers)
            .map(|i| {
                let vb = vb.pp(format!("layers.{i}"));
                Ok(DecoderBlock {
                    attn: Attention::load(n, heads, vb.pp("self_attn"))?,
                    attn_ln: layer_norm(n, vb.pp("self_attn_layer_norm"))?,
                    cross: Attention::load(n, heads, vb.pp("encoder_attn"))?,
                    cross_ln: layer_norm(n, vb.pp("encoder_attn_layer_norm"))?,
                    mlp: Mlp::load(n, &vb)?,
                    cross_kv: None,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            embed: candle_nn::embedding(cfg.vocab_size, n, vb.pp("embed_tokens"))?,
            positions: vb.get((cfg.max_target_positions, n), "embed_positions.weight")?,
            blocks,
            ln: layer_norm(n, vb.pp("layer_norm"))?,
            offset: 0,
            max_positions: cfg.max_target_positions,
        })
    }

    /// Start a new utterance: cross-attention keys/values from the encoder
    /// output, empty self-attention cache.
    pub fn reset(&mut self, features: &Tensor) -> Result<()> {
        for b in self.blocks.iter_mut() {
            b.cross_kv = Some(b.cross.kv(features)?);
            b.attn.cache = None;
        }
        self.offset = 0;
        Ok(())
    }

    /// Feed `tokens` after those already cached; returns the final hidden
    /// states `[1, T, C]` for the new positions. A multi-token call must
    /// start from an empty cache (causal prefill).
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        let t = tokens.len();
        if t == 0 || self.offset + t > self.max_positions || (t > 1 && self.offset > 0) {
            candle_core::bail!("whisper decoder: invalid step of {t} tokens at {}", self.offset);
        }
        let device = self.positions.device();
        let ids = Tensor::new(tokens, device)?.unsqueeze(0)?;
        let mut x = self
            .embed
            .forward(&ids)?
            .broadcast_add(&self.positions.narrow(0, self.offset, t)?)?;
        for b in self.blocks.iter_mut() {
            x = (&x + b.attn.self_attn(&b.attn_ln.forward(&x)?, t > 1, true)?)?;
            let kv = b.cross_kv.as_ref().expect("reset() before forward()");
            x = (&x + b.cross.cross_attn(&b.cross_ln.forward(&x)?, kv)?)?;
            x = b.mlp.forward(&x)?;
        }
        self.offset += t;
        self.ln.forward(&x)
    }

    /// Vocabulary logits (F32) for hidden states `[1, T, C]` -> `[T, V]`.
    pub fn logits(&self, h: &Tensor) -> Result<Tensor> {
        let h = h.squeeze(0)?;
        h.matmul(&self.embed.embeddings().t()?)?.to_dtype(DType::F32)
    }
}

/// Number of mel frames (≤ 3000) to encode for `samples` of audio when
/// trimming the 30 s window: the speech plus at least `pad_frames` of the
/// silence padding Whisper was trained to see after it, and never fewer
/// than `min_frames` in total. With too little padding Whisper tends not to
/// end the transcript and repeats it instead, mostly on short clips.
pub fn trimmed_frames(samples: usize, pad_frames: usize, min_frames: usize) -> usize {
    // Rounded to 64 frames (32 encoder positions) so matmul shapes stay
    // tile-aligned and reuse the same specialized kernels.
    let frames = (samples.div_ceil(160) + pad_frames).max(min_frames);
    (frames.div_ceil(64) * 64).min(3000)
}
