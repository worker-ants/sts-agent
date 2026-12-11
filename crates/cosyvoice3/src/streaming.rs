//! Incremental audio streaming, mirroring the official
//! `CosyVoice3Model.tts`/`token2wav` orchestration (commit 074ca6dc).
//!
//! Two layers:
//!
//! * [`TokenStreamDecoder`] owns flow + HiFT and the official chunk
//!   schedule. It is token-source agnostic: fixed tokens (parity probes)
//!   or an incrementally sampling LLM both drive it.
//! * [`StreamingTts`] adds the LLM with its KV cache and the official
//!   silent-token cap, producing a pull-based stream: [`StreamingTts::next_pcm`]
//!   performs enough LLM steps to reach the next hop, then one flow + HiFT
//!   decode. Audio buffers stay bounded because nothing is produced ahead
//!   of the consumer; dropping the session cancels generation.
//!
//! Official behavior reproduced here:
//!
//! * token hop starts at 25 and doubles per emitted chunk, capped at 100
//!   (`stream_scale_factor = 2`). The official code mutates this state on
//!   the shared model object so it leaks across requests; we keep it
//!   per-session, matching a freshly constructed model.
//! * the first chunk's hop is padded so that
//!   `prompt_tokens + first_hop` lands on a 25-token boundary.
//! * a chunk is emitted once `tokens - offset >= hop + pre_lookahead(3)`;
//!   the chunk solve always includes the 3 pre-lookahead tokens as context
//!   (`finalize = false`), so each chunk's mel covers exactly its hop.
//! * per chunk the flow re-solves the full prompt+token prefix with the
//!   static-chunk attention mask (`streaming = true`), the mel cache
//!   accumulates the whole mel so far, and HiFT re-decodes the whole
//!   accumulated mel with `finalize = false`, emitting only the tail
//!   beyond `speech_offset`. This O(n²) recompute is intentional in the
//!   official implementation; do not "optimize" it into incremental
//!   caches without re-validating seam continuity.
//! * silent/breath FSQ tokens are capped: after five of them without an
//!   intervening speech token, further silent tokens are dropped.
//! * `speed != 1.0` is only available on the non-streaming path; this
//!   module does not expose it (official asserts the same).
//! * hitting the LLM length limit ends the stream with
//!   [`StreamChunk::hit_token_limit`] set — never as plain success.

use candle_core::{DType, Result, Tensor};
use std::time::Instant;

use crate::config::SamplingConfig;
use crate::flow::CausalMaskedDiffWithDiT;
use crate::llm::{CosyVoice3Lm, IncrementalState};
use crate::vocoder::CausalHiFtGenerator;
use crate::vocoder::source_module::SourceWindow;

/// Official `token_hop_len` — "must match training static_chunk_size".
pub const TOKEN_HOP_LEN: usize = 25;
/// Official `token_max_hop_len = 4 * token_hop_len`.
pub const TOKEN_MAX_HOP_LEN: usize = 100;
/// Official `stream_scale_factor`.
pub const STREAM_SCALE_FACTOR: usize = 2;
/// Official `max_silent_token_num` in `llm_job`.
pub const MAX_SILENT_TOKENS: u32 = 5;
/// Official CV3 FSQ silent/breath token list.
pub const SILENT_TOKENS: [u32; 11] = [1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323];

/// Wall-clock stage attribution for one streaming session, enabled by
/// `CV3_STREAM_PROFILE=1`. The pipeline is strictly sequential (LLM step →
/// flow re-solve → HiFT re-decode), so per-stage wall time attributes
/// without overlap. Zero cost when disabled: no `Instant` is taken and
/// nothing is printed. Diagnostics only — never part of the timing contract.
#[derive(Debug, Default)]
pub(crate) struct StageProfile {
    enabled: bool,
    /// `StreamingTts` construction: LLM prefill of text+speech prompt.
    prefill_ms: f64,
    /// LLM decode steps (one token each).
    llm_ms: f64,
    /// Per-chunk flow solves (whole prefix each time).
    flow_ms: f64,
    /// Per-chunk HiFT decodes (whole accumulated mel each time) including
    /// the PCM copy to CPU.
    hift_ms: f64,
    /// Everything else inside `next_pcm` (schedule, cat, narrow, sampling).
    other_ms: f64,
    chunks: usize,
    tokens: usize,
}

impl StageProfile {
    fn from_env() -> Self {
        Self {
            enabled: std::env::var("CV3_STREAM_PROFILE").is_ok_and(|v| v != "0"),
            ..Default::default()
        }
    }

    #[inline]
    fn ms(start: Instant) -> f64 {
        start.elapsed().as_secs_f64() * 1e3
    }

    fn chunk_line(&self, tokens_generated: usize, samples: usize) {
        if !self.enabled {
            return;
        }
        eprintln!(
            "[cv3-stream] chunk {} tokens {tokens_generated} new_samples {samples} | prefill {:.0} llm {:.0} flow {:.0} hift {:.0} other {:.1} (cumulative ms)",
            self.chunks, self.prefill_ms, self.llm_ms, self.flow_ms, self.hift_ms, self.other_ms,
        );
    }

    fn summary_line(&self) {
        if !self.enabled {
            return;
        }
        let total = self.prefill_ms + self.llm_ms + self.flow_ms + self.hift_ms + self.other_ms;
        let pct = |v: f64| if total > 0.0 { v / total * 100.0 } else { 0.0 };
        eprintln!(
            "[cv3-stream] TOTAL {total:.0} ms | prefill {:.0} ({:.0}%) llm {:.0} ({:.0}%) flow {:.0} ({:.0}%) hift {:.0} ({:.0}%) other {:.0} ({:.0}%) | chunks {} llm_tokens {}",
            self.prefill_ms,
            pct(self.prefill_ms),
            self.llm_ms,
            pct(self.llm_ms),
            self.flow_ms,
            pct(self.flow_ms),
            self.hift_ms,
            pct(self.hift_ms),
            self.other_ms,
            pct(self.other_ms),
            self.chunks,
            self.tokens,
        );
    }
}

/// One consumable PCM block.
#[derive(Debug, Clone)]
pub struct StreamChunk {
    /// f32 samples at 24 kHz, mono.
    pub samples: Vec<f32>,
    /// True for the final chunk of the stream.
    pub final_chunk: bool,
    /// The LLM hit its length limit; audio is truncated, not complete.
    pub hit_token_limit: bool,
    /// Tokens consumed so far (progress reporting).
    pub tokens_generated: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Open,
    Draining,
    Complete,
    Failed,
}

#[derive(Debug, Clone, Copy)]
struct ChunkPlan {
    take: usize,
    offset: usize,
    finalize: bool,
}

/// Token ownership and scheduling are independent of model execution, so
/// boundary and terminal-state behavior can be tested without model files.
struct ChunkSchedule {
    tokens: Vec<u32>,
    offset: usize,
    hop: usize,
    prompt_pad: usize,
    lookahead: usize,
    max_tokens: usize,
    state: StreamState,
}

impl ChunkSchedule {
    fn new(prompt_len: usize, lookahead: usize, ratio: usize) -> Result<Self> {
        if ratio == 0 || prompt_len >= crate::flow::flow_matching::MAX_MEL_FRAMES / ratio {
            candle_core::bail!("prompt exceeds the flow noise table capacity");
        }
        Ok(Self {
            tokens: Vec::new(),
            offset: 0,
            hop: TOKEN_HOP_LEN,
            prompt_pad: (TOKEN_HOP_LEN - prompt_len % TOKEN_HOP_LEN) % TOKEN_HOP_LEN,
            lookahead,
            max_tokens: crate::flow::flow_matching::MAX_MEL_FRAMES / ratio - prompt_len,
            state: StreamState::Open,
        })
    }

    fn next_hop(&self) -> usize {
        self.hop + if self.offset == 0 { self.prompt_pad } else { 0 }
    }

    fn extend(&mut self, tokens: &[u32]) -> Result<()> {
        if self.state != StreamState::Open {
            candle_core::bail!("cannot append tokens after source end, completion or failure");
        }
        if tokens.len() > self.max_tokens - self.tokens.len()
            || tokens
                .iter()
                .any(|&t| t >= crate::config::SPEECH_TOKEN_SIZE as u32)
        {
            candle_core::bail!("speech tokens exceed the vocabulary or flow noise capacity");
        }
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }

    fn next(&mut self, source_done: bool) -> Result<Option<ChunkPlan>> {
        match self.state {
            StreamState::Complete => return Ok(None),
            StreamState::Failed => candle_core::bail!("stream has failed; create a new session"),
            _ => {}
        }
        if source_done {
            self.state = StreamState::Draining;
        }
        if self.tokens.len() - self.offset >= self.next_hop() + self.lookahead {
            return Ok(Some(ChunkPlan {
                take: self.offset + self.next_hop() + self.lookahead,
                offset: self.offset,
                finalize: false,
            }));
        }
        if self.state == StreamState::Draining {
            if self.tokens.is_empty() {
                self.state = StreamState::Failed;
                candle_core::bail!("token source ended without any speech tokens");
            }
            return Ok(Some(ChunkPlan {
                take: self.tokens.len(),
                offset: self.offset,
                finalize: true,
            }));
        }
        Ok(None)
    }

    fn commit(&mut self, plan: ChunkPlan) {
        if plan.finalize {
            self.state = StreamState::Complete;
        } else {
            self.offset += self.next_hop();
            self.hop = (self.hop * STREAM_SCALE_FACTOR).min(TOKEN_MAX_HOP_LEN);
        }
    }
}

// Owned sessions remain available to probes; backend sessions borrow the
// already-loaded components so weights and KV state never need copying.
enum ModelOwner<'a, T> {
    Owned(Box<T>),
    Borrowed(&'a mut T),
}
impl<T> std::ops::Deref for ModelOwner<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Self::Owned(value) => value,
            Self::Borrowed(value) => value,
        }
    }
}
impl<T> std::ops::DerefMut for ModelOwner<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        match self {
            Self::Owned(value) => value,
            Self::Borrowed(value) => value,
        }
    }
}

/// Flow + HiFT side of the official streaming schedule. Output is pulled
/// one block at a time; cumulative tokens/mel remain bounded by the fixed
/// 300-second flow noise table, not by the PCM consumer's queue size.
pub struct TokenStreamDecoder<'a> {
    flow: ModelOwner<'a, CausalMaskedDiffWithDiT>,
    hift: ModelOwner<'a, CausalHiFtGenerator>,
    flow_prompt_token: Tensor,
    prompt_feat: Tensor,
    embedding: Tensor,
    schedule: ChunkSchedule,
    mel_cache: Option<Tensor>,
    last_new_mel: Option<Tensor>,
    speech_offset: usize,
    device: candle_core::Device,
    pub(crate) profile: StageProfile,
    window: WindowConfig,
    /// Harmonic phase/noise state carried between windowed HiFT decodes.
    source: SourceWindow,
    /// Absolute mel frame where the last HiFT decode window started.
    source_start: usize,
    pub(crate) pacer: Pacer,
}

/// Buffer-aware chunk sizing for real-time playback.
///
/// Every chunk pays a fixed flow cost for its prompt and context frames, so
/// larger chunks are cheaper per second of audio, but holding tokens back
/// lets the listener's buffer run dry. After the first chunk the pacer keeps
/// collecting tokens while the audio already sent (assumed to play from the
/// moment it was emitted) covers one more LLM step plus the predicted
/// decode time of the chunk, and emits just before that stops being true.
#[derive(Debug, Clone)]
pub(crate) struct Pacer {
    pub enabled: bool,
    pub first_hop: usize,
    pub min_hop: usize,
    pub max_hop: usize,
    /// Safety margin for playback jitter, ms.
    pub margin_ms: f64,
    /// Measured LLM step time, ms per token.
    pub llm_ms: f64,
    /// Measured flow+HiFT time per window token (prompt+context+chunk), ms.
    decode_ms_per_token: Option<f64>,
    first_emit: Option<Instant>,
    emitted_secs: f64,
}

impl Pacer {
    fn from_env() -> Self {
        let env = |k: &str, d: f64| {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        Self {
            enabled: false,
            first_hop: env("CV3_FIRST_HOP", 30.0) as usize,
            min_hop: 12,
            max_hop: env("CV3_MAX_HOP", TOKEN_MAX_HOP_LEN as f64) as usize,
            margin_ms: env("CV3_PACER_MARGIN_MS", 250.0),
            llm_ms: 12.0,
            decode_ms_per_token: None,
            first_emit: None,
            emitted_secs: 0.0,
        }
    }

    /// Hop to emit now, or `None` to keep collecting tokens.
    /// `available`: committed-able tokens past the offset (lookahead
    /// excluded); `overhead`: prompt+context+lookahead window tokens.
    fn hop(&self, available: usize, overhead: usize) -> Option<usize> {
        let Some(first) = self.first_emit else {
            return (available >= self.first_hop).then_some(self.first_hop);
        };
        if available >= self.max_hop {
            return Some(self.max_hop);
        }
        if available < self.min_hop {
            return None;
        }
        let rate = self.decode_ms_per_token.unwrap_or(8.0);
        let cost = |h: usize| rate * (overhead + h) as f64;
        let buffered = self.emitted_secs * 1e3 - first.elapsed().as_secs_f64() * 1e3;
        if buffered - self.llm_ms - cost(available + 1) >= self.margin_ms {
            // Another token still fits before the buffer runs dry.
            return None;
        }
        // Must emit now to avoid a gap, but only if the chunk yields clearly
        // more audio than it takes to make (LLM + decode). Otherwise a gap is
        // unavoidable anyway and a few more tokens make the next chunk pay
        // for itself instead of starting a spiral of tiny chunks.
        let audio_ms = available as f64 * 40.0;
        let make_ms = cost(available) + self.llm_ms * available as f64;
        (audio_ms >= 1.25 * make_ms).then_some(available)
    }

    fn record(&mut self, window_tokens: usize, ms: f64, secs: f64) {
        let rate = ms / window_tokens.max(1) as f64;
        self.decode_ms_per_token = Some(match self.decode_ms_per_token {
            Some(r) => 0.5 * r + 0.5 * rate,
            None => rate,
        });
        self.first_emit.get_or_insert_with(Instant::now);
        self.emitted_secs += secs;
    }
}

/// Bounded re-decode windows for long streams.
///
/// The official schedule re-solves flow over the whole token prefix and
/// re-decodes HiFT over the whole mel for every chunk, so the cost of a
/// chunk grows with everything said so far (quadratic in total). With
/// windows, flow sees the speaker prompt plus the last `flow_context`
/// committed tokens (their already generated mel acts as extra prompt), and
/// HiFT decodes from `hift_context` frames before the splice point with the
/// harmonic phase and noise position carried over. Both are local in
/// practice: the streaming DiT attends chunk-causally and HiFT/its f0
/// predictor are causal convolutions with short receptive fields.
#[derive(Debug, Clone, Copy)]
pub struct WindowConfig {
    /// Minimum committed tokens kept as flow context; `0` = whole prefix.
    pub flow_context: usize,
    /// Mel frames decoded before the splice point; `0` = whole mel.
    pub hift_context: usize,
    /// Flow uses only the last this-many prompt tokens (the speaker
    /// embedding still conditions every frame); `0` = whole prompt.
    pub flow_prompt: usize,
}

impl Default for WindowConfig {
    fn default() -> Self {
        let env = |k: &str, d: usize| {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        Self {
            flow_context: env("CV3_FLOW_CONTEXT_TOKENS", 25),
            hift_context: env("CV3_HIFT_CONTEXT_FRAMES", 24),
            flow_prompt: env("CV3_FLOW_PROMPT_TOKENS", 50),
        }
    }
}

impl<'a> TokenStreamDecoder<'a> {
    pub fn new(
        flow: CausalMaskedDiffWithDiT,
        hift: CausalHiFtGenerator,
        flow_prompt_token: &Tensor,
        prompt_feat: &Tensor,
        embedding: &Tensor,
    ) -> Result<Self> {
        Self::from_models(
            ModelOwner::Owned(Box::new(flow)),
            ModelOwner::Owned(Box::new(hift)),
            flow_prompt_token,
            prompt_feat,
            embedding,
        )
    }

    fn from_models(
        flow: ModelOwner<'a, CausalMaskedDiffWithDiT>,
        hift: ModelOwner<'a, CausalHiFtGenerator>,
        flow_prompt_token: &Tensor,
        prompt_feat: &Tensor,
        embedding: &Tensor,
    ) -> Result<Self> {
        let device = flow.device().clone();
        let pre_lookahead = flow.pre_lookahead_len();
        let plen = flow_prompt_token.dim(1)?;
        if flow_prompt_token.dims() != [1, plen]
            || flow_prompt_token.dtype() != DType::U32
            || prompt_feat.dims() != [1, plen * flow.token_mel_ratio(), 80]
            || embedding.dims() != [1, 192]
        {
            candle_core::bail!("invalid streaming prompt token, mel or speaker shape/dtype");
        }
        let window = WindowConfig::default();
        let ratio = flow.token_mel_ratio();
        // Keep the end of the prompt: it is what the generated speech continues.
        let (flow_prompt_token, prompt_feat) = match window.flow_prompt {
            n if n > 0 && n < plen => (
                flow_prompt_token.narrow(1, plen - n, n)?,
                prompt_feat.narrow(1, (plen - n) * ratio, n * ratio)?,
            ),
            _ => (flow_prompt_token.clone(), prompt_feat.clone()),
        };
        let plen = flow_prompt_token.dim(1)?;
        let mut schedule = ChunkSchedule::new(plen, pre_lookahead, ratio)?;
        if window.flow_context > 0 {
            // Windowed flow aligns later chunks through its context, so the
            // first chunk need not be padded to an attention-chunk boundary
            // of the prompt: first audio needs fewer tokens.
            schedule.prompt_pad = 0;
        }
        Ok(Self {
            flow,
            hift,
            flow_prompt_token: flow_prompt_token.to_device(&device)?,
            prompt_feat: prompt_feat.to_device(&device)?,
            embedding: embedding.to_device(&device)?,
            schedule,
            mel_cache: None,
            speech_offset: 0,
            last_new_mel: None,
            device,
            profile: StageProfile::from_env(),
            window,
            source: SourceWindow::default(),
            source_start: 0,
            pacer: Pacer::from_env(),
        })
    }

    pub fn set_window(&mut self, window: WindowConfig) {
        self.window = window;
    }

    /// Append validated speech tokens before source end. Rejected batches
    /// do not partially modify the buffer.
    pub fn extend_tokens(&mut self, more: &[u32]) -> Result<()> {
        self.schedule.extend(more)
    }

    pub fn token_count(&self) -> usize {
        self.schedule.tokens.len()
    }

    /// Mel slice produced by the most recent successful emit (diagnostics).
    pub fn last_new_mel(&self) -> Option<&Tensor> {
        self.last_new_mel.as_ref()
    }

    /// `source_done` latches source exhaustion. `None` means either more
    /// tokens are needed or the final block has already been returned.
    /// A decoding error permanently fails this session.
    pub fn next_pcm(&mut self, source_done: bool) -> Result<Option<StreamChunk>> {
        if self.pacer.enabled && self.schedule.state == StreamState::Open && !source_done {
            let look = self.schedule.lookahead;
            let available = (self.schedule.tokens.len() - self.schedule.offset).saturating_sub(look);
            let overhead = self.flow_prompt_token.dim(1)? + self.window.flow_context + look;
            // An unreachable hop makes the schedule wait (or, once the
            // source ends, flush everything as the final chunk).
            self.schedule.hop = self.pacer.hop(available, overhead).unwrap_or(usize::MAX / 4);
        }
        let Some(plan) = self.schedule.next(source_done)? else {
            return Ok(None);
        };
        let t = Instant::now();
        let window_tokens = self.flow_prompt_token.dim(1)?
            + (plan.take - plan.offset)
            + if plan.offset > 0 { self.window.flow_context.min(plan.offset) } else { 0 };
        match self.emit(plan) {
            Ok(chunk) => {
                let ms = t.elapsed().as_secs_f64() * 1e3;
                self.pacer
                    .record(window_tokens, ms, chunk.samples.len() as f64 / 24_000.0);
                Ok(Some(chunk))
            }
            Err(error) => {
                self.schedule.state = StreamState::Failed;
                self.last_new_mel = None;
                Err(error)
            }
        }
    }

    /// Official `token2wav`: re-solve flow on the prefix, re-decode HiFT on
    /// the whole accumulated mel, emit the tail past `speech_offset`.
    fn emit(&mut self, plan: ChunkPlan) -> Result<StreamChunk> {
        let ratio = self.flow.token_mel_ratio();
        let t_flow = Instant::now();
        // Flow window: committed tokens before `plan.offset` beyond the
        // context are dropped; the kept ones join the prompt with the mel
        // already generated for them.
        let ctx_start = match (&self.mel_cache, self.window.flow_context) {
            (Some(_), n) if n > 0 && plan.offset > 0 => {
                // Grow the context so the new tokens start on a DiT
                // attention-chunk boundary (25 tokens = 50 frames).
                let plen = self.flow_prompt_token.dim(1)?;
                let mut ctx = n.min(plan.offset);
                // (alignment only matters for the DiT chunk mask)
                while ctx < plan.offset && (plen + ctx) % TOKEN_HOP_LEN != 0 {
                    ctx += 1;
                }
                plan.offset - ctx
            }
            _ => 0,
        };
        let (prompt_token, prompt_feat) = match &self.mel_cache {
            Some(cache) if ctx_start > 0 => {
                let ctx = plan.offset - ctx_start;
                let ctx_token = Tensor::from_slice(
                    &self.schedule.tokens[ctx_start..plan.offset],
                    (1, ctx),
                    &self.device,
                )?;
                let ctx_mel = cache
                    .narrow(2, ctx_start * ratio, ctx * ratio)?
                    .transpose(1, 2)?
                    .to_dtype(self.prompt_feat.dtype())?;
                (
                    Tensor::cat(&[&self.flow_prompt_token, &ctx_token], 1)?,
                    Tensor::cat(&[&self.prompt_feat, &ctx_mel], 1)?,
                )
            }
            _ => (self.flow_prompt_token.clone(), self.prompt_feat.clone()),
        };
        let first = if ctx_start > 0 { plan.offset } else { 0 };
        let token_t = Tensor::from_slice(
            &self.schedule.tokens[first..plan.take],
            (1, plan.take - first),
            &self.device,
        )?;
        let mel = self.flow.inference(
            &token_t,
            &prompt_token,
            &prompt_feat,
            &self.embedding,
            self.flow.n_timesteps(),
            !plan.finalize,
            plan.finalize,
        )?;
        let from = (plan.offset - first) * ratio;
        let mel = mel.narrow(2, from, mel.dim(2)? - from)?;
        let mel_all = match &self.mel_cache {
            Some(c) => Tensor::cat(&[c, &mel], 2)?,
            None => mel.clone(),
        };
        if self.profile.enabled {
            // Sync first: flow leaves its GPU work queued; without this the
            // drain lands in the next stage's CPU transfer and flow is
            // under-counted (observed ~0.6s/chunk absorbed into hift f0).
            self.device.synchronize().ok();
            self.profile.flow_ms += StageProfile::ms(t_flow);
        }
        let t_hift = Instant::now();
        // HiFT window: start `hift_context` frames before the splice point,
        // continuing the harmonic phase recorded by the previous decode.
        let spf = self.hift.samples_per_frame();
        let splice = self.speech_offset / spf;
        // The accumulator value at the last emitted frame, from the decode
        // that produced it: the new window is shifted to match it there, so
        // the phase stays continuous across the splice even though the
        // window's first frames see truncated f0 context.
        let recorded = match &self.source.phase {
            Some(p) if splice > self.source_start && splice - 1 - self.source_start < p.dim(1)? => {
                Some(p.narrow(1, splice - 1 - self.source_start, 1)?)
            }
            _ => None,
        };
        let start = match recorded {
            Some(_)
                if self.window.hift_context > 0
                    && self.speech_offset % spf == 0
                    && splice > self.window.hift_context =>
            {
                splice - self.window.hift_context
            }
            _ => 0,
        };
        let mut source = SourceWindow {
            anchor: None,
            sample_offset: start * spf,
            phase: None,
        };
        if start > 0 {
            source.anchor = recorded.map(|at| (splice - 1 - start, at));
        }
        let mel_window = mel_all.narrow(2, start, mel_all.dim(2)? - start)?;
        let pcm = self.hift.inference_window(
            &mel_window.to_dtype(DType::F32)?,
            plan.finalize,
            &mut source,
        )?;
        let pcm = pcm.to_dtype(DType::F32)?.flatten_all()?;
        let total = start * spf + pcm.dim(0)?;
        let new_len = total.checked_sub(self.speech_offset).ok_or_else(|| {
            candle_core::Error::Msg("HiFT output shrank behind the emitted sample offset".into())
        })?;
        let samples = pcm
            .narrow(0, self.speech_offset - start * spf, new_len)?
            .to_vec1::<f32>()?;
        if self.profile.enabled {
            self.profile.hift_ms += StageProfile::ms(t_hift);
            self.profile.chunks += 1;
            self.profile
                .chunk_line(self.schedule.tokens.len(), samples.len());
        }
        // Commit only after every fallible synthesis/copy operation succeeded.
        self.last_new_mel = Some(mel);
        self.mel_cache = Some(mel_all);
        self.speech_offset = total;
        self.source_start = start;
        self.source = source;
        self.schedule.commit(plan);
        Ok(StreamChunk {
            samples,
            final_chunk: plan.finalize,
            hit_token_limit: false,
            tokens_generated: self.schedule.tokens.len(),
        })
    }
}

/// Full streaming session: LLM token generation + [`TokenStreamDecoder`].
pub struct StreamingTts<'a> {
    llm: ModelOwner<'a, CosyVoice3Lm>,
    llm_state: IncrementalState,
    decoder: TokenStreamDecoder<'a>,
    silent_run: u32,
    llm_done: bool,
    hit_token_limit: bool,
    failed: bool,
}

impl<'a> StreamingTts<'a> {
    /// Start a streaming request from pre-encoded inputs. The prompt-side
    /// tensors must come from the same preparation as non-streaming
    /// synthesis (`pipeline::extract_prompt_features` + text tokenizer).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        llm: CosyVoice3Lm,
        flow: CausalMaskedDiffWithDiT,
        hift: CausalHiFtGenerator,
        text_token: &Tensor,
        prompt_text_token: &Tensor,
        llm_prompt_speech_token: &Tensor,
        flow_prompt_token: &Tensor,
        prompt_feat: &Tensor,
        embedding: &Tensor,
        sampling: &SamplingConfig,
    ) -> Result<Self> {
        Self::from_models(
            ModelOwner::Owned(Box::new(llm)),
            ModelOwner::Owned(Box::new(flow)),
            ModelOwner::Owned(Box::new(hift)),
            text_token,
            prompt_text_token,
            llm_prompt_speech_token,
            flow_prompt_token,
            prompt_feat,
            embedding,
            sampling,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn borrowed(
        llm: &'a mut CosyVoice3Lm,
        flow: &'a mut CausalMaskedDiffWithDiT,
        hift: &'a mut CausalHiFtGenerator,
        text_token: &Tensor,
        prompt_text_token: &Tensor,
        llm_prompt_speech_token: &Tensor,
        flow_prompt_token: &Tensor,
        prompt_feat: &Tensor,
        embedding: &Tensor,
        sampling: &SamplingConfig,
    ) -> Result<Self> {
        Self::from_models(
            ModelOwner::Borrowed(llm),
            ModelOwner::Borrowed(flow),
            ModelOwner::Borrowed(hift),
            text_token,
            prompt_text_token,
            llm_prompt_speech_token,
            flow_prompt_token,
            prompt_feat,
            embedding,
            sampling,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_models(
        mut llm: ModelOwner<'a, CosyVoice3Lm>,
        flow: ModelOwner<'a, CausalMaskedDiffWithDiT>,
        hift: ModelOwner<'a, CausalHiFtGenerator>,
        text_token: &Tensor,
        prompt_text_token: &Tensor,
        llm_prompt_speech_token: &Tensor,
        flow_prompt_token: &Tensor,
        prompt_feat: &Tensor,
        embedding: &Tensor,
        sampling: &SamplingConfig,
    ) -> Result<Self> {
        let device = flow.device().clone();
        let mut decoder =
            TokenStreamDecoder::from_models(flow, hift, flow_prompt_token, prompt_feat, embedding)?;
        let t_prefill = Instant::now();
        let llm_state = llm.start_incremental(
            &text_token.to_device(&device)?,
            &prompt_text_token.to_device(&device)?,
            &llm_prompt_speech_token.to_device(&device)?,
            sampling,
        )?;
        if decoder.profile.enabled {
            decoder.profile.prefill_ms += StageProfile::ms(t_prefill);
        }
        Ok(Self {
            llm,
            llm_state,
            decoder,
            silent_run: 0,
            llm_done: false,
            hit_token_limit: false,
            failed: false,
        })
    }

    /// Advance the LLM by one token, applying the official silent-token
    /// cap. Completion and limits are recorded once in the session.
    fn llm_step(&mut self) -> Result<()> {
        if self.llm_done {
            return Ok(());
        }
        let Some(t) = self.llm.next_token(&mut self.llm_state)? else {
            self.llm_done = true;
            self.hit_token_limit = self.llm_state.hit_limit();
            return Ok(());
        };
        if self.llm_state.is_done() {
            // The returned token consumed the length budget.
            self.llm_done = true;
            self.hit_token_limit = self.llm_state.hit_limit();
        }
        if SILENT_TOKENS.contains(&t) {
            self.silent_run += 1;
            if self.silent_run > MAX_SILENT_TOKENS {
                return Ok(());
            }
        } else {
            self.silent_run = 0;
        }
        self.decoder.extend_tokens(&[t])?;
        Ok(())
    }

    /// Produce the next PCM chunk. One call = at most one flow+HiFT decode;
    /// LLM steps run only until the next hop is reachable. `None` follows
    /// the one final chunk; errors are terminal and cannot be retried.
    pub fn next_pcm(&mut self) -> Result<Option<StreamChunk>> {
        if self.failed {
            candle_core::bail!("stream has failed; create a new session");
        }
        let result = self.next_pcm_inner();
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    fn next_pcm_inner(&mut self) -> Result<Option<StreamChunk>> {
        let t_call = Instant::now();
        let before = self
            .decoder
            .profile
            .enabled
            .then_some((self.decoder.profile.flow_ms, self.decoder.profile.hift_ms));
        let mut llm_ms = 0f64;
        let result = loop {
            if let Some(mut chunk) = self.decoder.next_pcm(self.llm_done)? {
                chunk.hit_token_limit = chunk.final_chunk && self.hit_token_limit;
                break Ok(Some(chunk));
            }
            if self.llm_done {
                self.decoder.profile.summary_line();
                break Ok(None);
            }
            let t_llm = Instant::now();
            let step = self.llm_step();
            if self.decoder.profile.enabled {
                let d = StageProfile::ms(t_llm);
                llm_ms += d;
                self.decoder.profile.llm_ms += d;
                self.decoder.profile.tokens += 1;
            }
            step?;
        };
        if let Some((f0, h0)) = before {
            let p = &mut self.decoder.profile;
            let wall = StageProfile::ms(t_call);
            p.other_ms += wall - llm_ms - ((p.flow_ms - f0) + (p.hift_ms - h0));
        }
        result
    }

    /// Whether the LLM side has finished producing tokens.
    pub fn llm_done(&self) -> bool {
        self.llm_done
    }

    /// Tokens accepted so far (after the silent-token cap).
    pub fn token_count(&self) -> usize {
        self.decoder.token_count()
    }
}

impl Drop for StreamingTts<'_> {
    fn drop(&mut self) {
        self.llm.clear_cache();
    }
}

/// Progress of one [`BistreamTts::poll`] call.
#[derive(Debug)]
pub enum BistreamPoll {
    /// A PCM block (24 kHz mono f32) is ready.
    Pcm(StreamChunk),
    /// One unit of work was done (an LLM step); call `poll` again.
    Progress,
    /// The LLM is blocked until more text arrives or the text ends.
    NeedText,
    /// The stream is complete.
    Done,
}

/// Bidirectional streaming session: text tokens go in as they arrive,
/// PCM comes out on the official chunk schedule. Each `poll` performs at
/// most one LLM step or one flow+HiFT decode, so callers can interleave
/// text ingestion and cancellation at token granularity.
pub struct BistreamTts<'a> {
    llm: ModelOwner<'a, CosyVoice3Lm>,
    state: crate::llm::BistreamState,
    decoder: TokenStreamDecoder<'a>,
    silent_run: u32,
    llm_done: bool,
    hit_token_limit: bool,
    finished: bool,
    failed: bool,
}

impl<'a> BistreamTts<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn borrowed(
        llm: &'a mut CosyVoice3Lm,
        flow: &'a mut CausalMaskedDiffWithDiT,
        hift: &'a mut CausalHiFtGenerator,
        prompt_text_token: &[u32],
        llm_prompt_speech_token: &[u32],
        flow_prompt_token: &Tensor,
        prompt_feat: &Tensor,
        embedding: &Tensor,
        sampling: &SamplingConfig,
    ) -> Result<Self> {
        let decoder = TokenStreamDecoder::from_models(
            ModelOwner::Borrowed(flow),
            ModelOwner::Borrowed(hift),
            flow_prompt_token,
            prompt_feat,
            embedding,
        )?;
        let mut decoder = decoder;
        decoder.pacer.enabled = std::env::var("CV3_PACER").map_or(true, |v| v != "0");
        let mut llm = ModelOwner::Borrowed(llm);
        let state = llm.start_bistream(prompt_text_token, llm_prompt_speech_token, sampling)?;
        Ok(Self {
            llm,
            state,
            decoder,
            silent_run: 0,
            llm_done: false,
            hit_token_limit: false,
            finished: false,
            failed: false,
        })
    }

    /// Append target-text tokens.
    pub fn push_text(&mut self, tokens: &[u32]) {
        self.state.push_text(tokens);
    }

    /// Mark the end of the target text.
    pub fn end_text(&mut self) {
        self.state.end_text();
    }

    pub fn text_ended(&self) -> bool {
        self.state.text_ended()
    }

    pub fn hit_token_limit(&self) -> bool {
        self.hit_token_limit
    }

    pub fn token_count(&self) -> usize {
        self.decoder.token_count()
    }

    /// Run queued LLM input through the model while idle (waiting for text).
    pub fn prefill(&mut self) -> Result<()> {
        if self.failed || self.llm_done {
            return Ok(());
        }
        let r = self.llm.bistream_prefill(&mut self.state);
        if r.is_err() {
            self.failed = true;
        }
        r
    }

    pub fn poll(&mut self) -> Result<BistreamPoll> {
        if self.failed {
            candle_core::bail!("bistream session has failed; create a new session");
        }
        let r = self.poll_inner();
        if r.is_err() {
            self.failed = true;
        }
        r
    }

    fn poll_inner(&mut self) -> Result<BistreamPoll> {
        if self.finished {
            return Ok(BistreamPoll::Done);
        }
        if self.llm_done && self.decoder.token_count() == 0 {
            // Nothing to vocalize (e.g. text was empty).
            self.finished = true;
            return Ok(BistreamPoll::Done);
        }
        if let Some(mut chunk) = self.decoder.next_pcm(self.llm_done)? {
            chunk.hit_token_limit = chunk.final_chunk && self.hit_token_limit;
            if chunk.final_chunk {
                self.finished = true;
            }
            return Ok(BistreamPoll::Pcm(chunk));
        }
        if self.llm_done {
            self.finished = true;
            return Ok(BistreamPoll::Done);
        }
        let t_step = Instant::now();
        match self.llm.bistream_step(&mut self.state)? {
            crate::llm::BistreamStep::Token(t) => {
                let ms = t_step.elapsed().as_secs_f64() * 1e3;
                self.decoder.pacer.llm_ms = 0.8 * self.decoder.pacer.llm_ms + 0.2 * ms;
                if self.decoder.profile.enabled {
                    self.decoder.profile.llm_ms += ms;
                    self.decoder.profile.tokens += 1;
                }
                if SILENT_TOKENS.contains(&t) {
                    self.silent_run += 1;
                    if self.silent_run > MAX_SILENT_TOKENS {
                        return Ok(BistreamPoll::Progress);
                    }
                } else {
                    self.silent_run = 0;
                }
                self.decoder.extend_tokens(&[t])?;
                Ok(BistreamPoll::Progress)
            }
            crate::llm::BistreamStep::NeedText => Ok(BistreamPoll::NeedText),
            crate::llm::BistreamStep::Finished { hit_limit } => {
                self.llm_done = true;
                self.hit_token_limit = hit_limit;
                Ok(BistreamPoll::Progress)
            }
        }
    }
}

impl Drop for BistreamTts<'_> {
    fn drop(&mut self) {
        self.decoder.profile.summary_line();
        self.llm.clear_cache();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_arrival_batching_does_not_change_prefixes_or_lookahead_ownership() -> Result<()> {
        for prompt in 0..=25 {
            for count in [1, 27, 28, 29, 77, 78, 79, 177, 178, 179, 283] {
                let tokens: Vec<u32> = (0..count).map(|i| i as u32 + 100).collect();
                let plans = |batch: usize| -> Result<Vec<(Vec<u32>, usize, bool)>> {
                    let mut schedule = ChunkSchedule::new(prompt, 3, 2)?;
                    let mut plans = Vec::new();
                    for more in tokens.chunks(batch) {
                        schedule.extend(more)?;
                        while let Some(plan) = schedule.next(false)? {
                            plans.push((
                                schedule.tokens[..plan.take].to_vec(),
                                plan.offset,
                                plan.finalize,
                            ));
                            schedule.commit(plan);
                        }
                    }
                    while let Some(plan) = schedule.next(true)? {
                        plans.push((
                            schedule.tokens[..plan.take].to_vec(),
                            plan.offset,
                            plan.finalize,
                        ));
                        schedule.commit(plan);
                    }
                    Ok(plans)
                };
                let single = plans(1)?;
                assert_eq!(single, plans(17)?, "prompt={prompt}, count={count}");
                assert_eq!(single, plans(count)?, "prompt={prompt}, count={count}");
                let mut committed = 0;
                for (prefix, offset, finalize) in single {
                    assert_eq!(offset, committed);
                    assert_eq!(prefix, tokens[..prefix.len()]);
                    committed = prefix.len() - if finalize { 0 } else { 3 };
                }
                assert_eq!(committed, count);
            }
        }
        Ok(())
    }

    #[test]
    fn chunk_boundaries_cover_every_token_once_and_finish_once() -> Result<()> {
        for prompt in [0, 1, 25, 87, 100] {
            for n in [
                1, 2, 3, 24, 25, 26, 27, 28, 29, 38, 40, 41, 42, 75, 100, 250,
            ] {
                let mut schedule = ChunkSchedule::new(prompt, 3, 2)?;
                schedule.extend(&vec![7; n])?;
                let mut consumed = 0;
                while let Some(plan) = schedule.next(true)? {
                    assert_eq!(plan.offset, consumed);
                    let count = plan.take - plan.offset - if plan.finalize { 0 } else { 3 };
                    assert!(count > 0);
                    consumed += count;
                    schedule.commit(plan);
                }
                assert_eq!(consumed, n, "prompt={prompt}, tokens={n}");
                assert!(schedule.next(false)?.is_none());
                assert!(schedule.extend(&[7]).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn source_end_stays_latched_while_pending_hops_drain() -> Result<()> {
        let mut schedule = ChunkSchedule::new(87, 3, 2)?;
        schedule.extend(&[7; 200])?;
        let first = schedule.next(true)?.unwrap();
        assert_eq!(first.take, 41);
        assert!(!first.finalize);
        schedule.commit(first);
        assert!(schedule.extend(&[8]).is_err());
        let second = schedule.next(false)?.unwrap();
        assert_eq!(second.take - second.offset - 3, 50);
        schedule.commit(second);
        let third = schedule.next(false)?.unwrap();
        assert_eq!(third.take - third.offset - 3, 100);
        schedule.commit(third);
        let final_plan = schedule.next(false)?.unwrap();
        assert!(final_plan.finalize);
        assert_eq!(final_plan.take, 200);
        Ok(())
    }

    #[test]
    fn incomplete_input_waits_then_finalizes_short_tail() -> Result<()> {
        let mut schedule = ChunkSchedule::new(0, 3, 2)?;
        schedule.extend(&[7; 27])?;
        assert!(schedule.next(false)?.is_none());
        let final_plan = schedule.next(true)?.unwrap();
        assert!(final_plan.finalize);
        assert_eq!(final_plan.take, 27);
        Ok(())
    }

    #[test]
    fn token_validation_is_atomic_and_capacity_is_bounded() -> Result<()> {
        let mut schedule = ChunkSchedule::new(87, 3, 2)?;
        schedule.extend(&[7])?;
        assert!(
            schedule
                .extend(&[8, crate::config::SPEECH_TOKEN_SIZE as u32])
                .is_err()
        );
        assert_eq!(schedule.tokens, [7]);
        assert!(schedule.extend(&vec![7; schedule.max_tokens]).is_err());
        assert_eq!(schedule.tokens, [7]);
        assert!(ChunkSchedule::new(7_500, 3, 2).is_err());
        Ok(())
    }

    #[test]
    fn empty_source_and_failed_stream_never_report_completion() -> Result<()> {
        let mut schedule = ChunkSchedule::new(0, 3, 2)?;
        assert!(schedule.next(true).is_err());
        assert_eq!(schedule.state, StreamState::Failed);
        assert!(schedule.next(false).is_err());
        assert!(schedule.extend(&[7]).is_err());
        Ok(())
    }
}
