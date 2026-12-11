//! Whisper speech-to-text on Candle, running on a dedicated worker thread.

use anyhow::{Context, Result};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper as m;
use rustfft::{FftPlanner, num_complex::Complex};
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::oneshot;

use crate::config::SttConfig;
use crate::whisper::{Decoder, Encoder, trimmed_frames};

/// Smallest trimmed encoder window (10 s): shorter windows make Whisper
/// loop on short utterances ("네" -> "네 네 네 ...").
const MIN_TRIMMED_FRAMES: usize = 1000;

pub struct Transcript {
    pub text: String,
    pub encode_ms: u64,
    pub decode_ms: u64,
}

struct Job {
    audio: Vec<f32>,
    reply: oneshot::Sender<Result<Transcript>>,
}

#[derive(Clone)]
pub struct Stt {
    tx: mpsc::Sender<Job>,
}

impl Stt {
    /// Load the model on a worker thread; returns once it is ready.
    pub fn spawn(dir: &Path, cfg: &SttConfig, device: Device) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        let dir = dir.to_path_buf();
        let cfg = cfg.clone();
        std::thread::Builder::new()
            .name("stt".into())
            .spawn(move || {
                let mut engine = match Engine::load(&dir, &cfg, device) {
                    Ok(e) => {
                        let _ = ready_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    let r = engine.transcribe(&job.audio);
                    let _ = job.reply.send(r);
                }
            })?;
        ready_rx.recv().context("STT worker exited")??;
        Ok(Self { tx })
    }

    /// Transcribe 16 kHz mono audio (at most 30 s).
    pub async fn transcribe(&self, audio: Vec<f32>) -> Result<Transcript> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(Job { audio, reply })
            .map_err(|_| anyhow::anyhow!("STT worker stopped"))?;
        rx.await.context("STT worker dropped the job")?
    }
}

struct Engine {
    encoder: Encoder,
    decoder: Decoder,
    /// Encode only the speech (plus some padding) instead of the full 30 s
    /// window; `None` = full window.
    trim_pad_frames: Option<usize>,
    tokenizer: Tokenizer,
    mel: LogMel,
    device: Device,
    sot: u32,
    eot: u32,
    transcribe: u32,
    no_timestamps: u32,
    no_speech: Option<u32>,
    language: Option<u32>,
    suppress: Vec<f32>,
    blank: Vec<u32>,
}

impl Engine {
    fn load(dir: &Path, cfg: &SttConfig, device: Device) -> Result<Self> {
        let config: m::Config =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)
                .context("parse whisper config.json")?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("whisper tokenizer: {e}"))?;
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], m::DTYPE, &device)?
        };
        let encoder = Encoder::load(vb.pp("model.encoder"), &config)?;
        let decoder = Decoder::load(vb.pp("model.decoder"), &config)?;
        let id = |t: &str| -> Result<u32> {
            tokenizer
                .token_to_id(t)
                .with_context(|| format!("whisper tokenizer has no {t}"))
        };
        let sot = id(m::SOT_TOKEN)?;
        let eot = id(m::EOT_TOKEN)?;
        let transcribe = id(m::TRANSCRIBE_TOKEN)?;
        let no_timestamps = id(m::NO_TIMESTAMPS_TOKEN)?;
        let no_speech = m::NO_SPEECH_TOKENS.iter().find_map(|t| tokenizer.token_to_id(t));
        let language = match cfg.language.as_str() {
            "auto" | "" => None,
            code => Some(id(&format!("<|{code}|>")).with_context(|| {
                format!("STT_LANGUAGE={code:?} is not a Whisper language code")
            })?),
        };
        // Suppress the configured tokens, every special token after
        // <|notimestamps|> (timestamps) and the task/language control tokens.
        let mut suppress = vec![0f32; config.vocab_size];
        for &t in &config.suppress_tokens {
            if let Some(s) = suppress.get_mut(t as usize) {
                *s = f32::NEG_INFINITY;
            }
        }
        for t in [sot, transcribe, no_timestamps]
            .into_iter()
            .chain(no_speech)
            .chain(tokenizer.token_to_id(m::TRANSLATE_TOKEN))
        {
            suppress[t as usize] = f32::NEG_INFINITY;
        }
        for s in suppress.iter_mut().skip(no_timestamps as usize + 1) {
            *s = f32::NEG_INFINITY;
        }
        let blank = tokenizer
            .encode(" ", false)
            .map(|e| e.get_ids().to_vec())
            .unwrap_or_default();
        let mut engine = Self {
            encoder,
            decoder,
            trim_pad_frames: cfg.trim_pad_frames,
            tokenizer,
            mel: LogMel::new(config.num_mel_bins),
            device,
            sot,
            eot,
            transcribe,
            no_timestamps,
            no_speech,
            language,
            suppress,
            blank,
        };
        // Warm-up: compiles the Metal kernels so the first request is fast.
        let t = Instant::now();
        engine.warm_up()?;
        tracing::info!("STT ready (warm-up {} ms)", t.elapsed().as_millis());
        Ok(engine)
    }

    /// Run every kernel shape class once (encoder, prefill, single step).
    fn warm_up(&mut self) -> Result<()> {
        let frames = trimmed_frames(m::SAMPLE_RATE, self.trim_pad_frames.unwrap_or(0), MIN_TRIMMED_FRAMES);
        let mel = Tensor::zeros((1, self.mel.n_mels, frames), candle_core::DType::F32, &self.device)?;
        let features = self.encoder.forward(&mel)?;
        self.decoder.reset(&features)?;
        let h = self.decoder.forward(&[self.sot, self.transcribe, self.no_timestamps])?;
        self.decoder.logits(&h)?.to_vec2::<f32>()?;
        let h = self.decoder.forward(&[self.eot])?;
        self.decoder.logits(&h)?.to_vec2::<f32>()?;
        Ok(())
    }

    fn transcribe(&mut self, audio: &[f32]) -> Result<Transcript> {
        let t0 = Instant::now();
        let audio = &audio[..audio.len().min(m::N_SAMPLES)];
        let mel = self.mel.compute(audio);
        let n_mels = self.mel.n_mels;
        let frames = match self.trim_pad_frames {
            Some(pad) => trimmed_frames(audio.len(), pad, MIN_TRIMMED_FRAMES),
            None => m::N_FRAMES,
        };
        let mel = Tensor::from_vec(mel, (1, n_mels, m::N_FRAMES), &self.device)?
            .narrow(2, 0, frames)?
            .contiguous()?;
        let features = self.encoder.forward(&mel)?;
        self.decoder.reset(&features)?;
        // Metal runs asynchronously: wait here so the timings are honest.
        self.device.synchronize()?;
        let encode_ms = t0.elapsed().as_millis() as u64;

        let t1 = Instant::now();
        let softmax = |row: &Tensor| -> Result<Vec<f32>> {
            Ok(candle_nn::ops::softmax_last_dim(row)?.to_vec1::<f32>()?)
        };
        let mut tokens = vec![self.sot];
        let mut no_speech_prob = 0f32;
        let mut logits = match self.language {
            Some(lang) => {
                tokens.extend([lang, self.transcribe, self.no_timestamps]);
                let h = self.decoder.forward(&tokens)?;
                let lg = self.decoder.logits(&h)?;
                if let Some(ns) = self.no_speech {
                    no_speech_prob = softmax(&lg.i(0)?)?[ns as usize];
                }
                lg.i(tokens.len() - 1)?.to_vec1::<f32>()?
            }
            None => {
                let h = self.decoder.forward(&tokens)?;
                let lg = self.decoder.logits(&h)?.i(0)?;
                if let Some(ns) = self.no_speech {
                    no_speech_prob = softmax(&lg)?[ns as usize];
                }
                // Let the model pick the language among the language tokens
                // (after <|startoftranscript|>, before <|translate|>).
                let mut lg = lg.to_vec1::<f32>()?;
                let lo = self.sot as usize + 1;
                let hi = self
                    .tokenizer
                    .token_to_id(m::TRANSLATE_TOKEN)
                    .map_or(lg.len(), |t| t as usize);
                for (i, l) in lg.iter_mut().enumerate() {
                    if i < lo || i >= hi {
                        *l = f32::NEG_INFINITY;
                    }
                }
                let lang = argmax(&lg);
                let mut last = None;
                for t in [lang, self.transcribe, self.no_timestamps] {
                    tokens.push(t);
                    last = Some(self.decoder.forward(&[t])?);
                }
                self.decoder.logits(&last.expect("three steps"))?.i(0)?.to_vec1::<f32>()?
            }
        };
        let prefix = tokens.len();

        let audio_secs = audio.len() as f32 / m::SAMPLE_RATE as f32;
        let max_new = ((audio_secs * 12.0) as usize + 24).min(220 - prefix);
        let mut sum_logprob = 0f32;
        for step in 0..max_new {
            for (l, s) in logits.iter_mut().zip(&self.suppress) {
                *l += s;
            }
            if step == 0 {
                for &b in self.blank.iter().chain([&self.eot]) {
                    logits[b as usize] = f32::NEG_INFINITY;
                }
            }
            let next = argmax(&logits);
            sum_logprob += log_softmax_at(&logits, next);
            if next == self.eot {
                break;
            }
            tokens.push(next);
            if let Some(keep) = repetition(&tokens[prefix..]) {
                tracing::debug!(
                    "STT cut a repetition loop ({:.1} s audio): {}",
                    audio_secs,
                    self.tokenizer.decode(&tokens[prefix..], true).unwrap_or_default()
                );
                tokens.truncate(prefix + keep);
                break;
            }
            let h = self.decoder.forward(&[next])?;
            logits = self.decoder.logits(&h)?.i(0)?.to_vec1::<f32>()?;
        }
        let generated = &tokens[prefix..];
        let avg_logprob = sum_logprob / (generated.len() + 1) as f32;
        let mut text = self
            .tokenizer
            .decode(generated, true)
            .map_err(|e| anyhow::anyhow!("whisper decode: {e}"))?
            .trim()
            .to_owned();
        if no_speech_prob > m::NO_SPEECH_THRESHOLD as f32 && avg_logprob < m::LOGPROB_THRESHOLD as f32
        {
            tracing::debug!("STT: no speech ({no_speech_prob:.2}, {avg_logprob:.2}): {text}");
            text.clear();
        }
        if is_known_hallucination(&text) {
            tracing::debug!("STT: dropped a known hallucination: {text}");
            text.clear();
        }
        Ok(Transcript {
            text,
            encode_ms,
            decode_ms: t1.elapsed().as_millis() as u64,
        })
    }
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn log_softmax_at(v: &[f32], i: u32) -> f32 {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = v.iter().map(|x| (x - max).exp()).sum();
    v[i as usize] - max - sum.ln()
}

/// A short n-gram repeated many times at the tail (a classic Whisper loop).
/// If so, returns how many tokens to keep: everything up to and including
/// the first copy of the repeated n-gram (a loop usually repeats what was
/// actually said once, e.g. a short "좋네요." becoming "좋네요. 좋네요. ...").
fn repetition(t: &[u32]) -> Option<usize> {
    for n in 1..=8 {
        let reps = if n <= 2 { 12 } else { 4 };
        if t.len() < n * reps {
            continue;
        }
        let tail = &t[t.len() - n..];
        let copies = (1..)
            .take_while(|k| k * n <= t.len() && &t[t.len() - k * n..t.len() - (k - 1) * n] == tail)
            .count();
        if copies >= reps {
            return Some(t.len() - (copies - 1) * n);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::repetition;

    #[test]
    fn a_loop_is_cut_back_to_its_first_copy() {
        let mut t = vec![7, 8];
        for _ in 0..5 {
            t.extend([1, 2, 3]);
        }
        assert_eq!(repetition(&t), Some(5));
        assert_eq!(repetition(&[1, 2, 3, 1, 2, 3, 4]), None);
        assert_eq!(repetition(&[5; 12]), Some(1));
    }
}

/// Phrases Whisper tends to invent on noise or silence (Korean subtitles).
fn is_known_hallucination(text: &str) -> bool {
    const PATTERNS: [&str; 6] = [
        "시청해주셔서 감사합니다",
        "시청해 주셔서 감사합니다",
        "구독과 좋아요",
        "MBC 뉴스",
        "다음 영상에서 만나요",
        "자막 제공",
    ];
    let t = text.trim_matches(|c: char| c.is_ascii_punctuation() || c.is_whitespace());
    !t.is_empty() && t.chars().count() < 30 && PATTERNS.iter().any(|p| t.contains(p))
}

/// Whisper log-mel spectrogram (`whisper.log_mel_spectrogram`, 30 s window).
struct LogMel {
    n_mels: usize,
    filters: Vec<f32>,
    window: Vec<f32>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

impl LogMel {
    fn new(n_mels: usize) -> Self {
        let n_fft = m::N_FFT;
        let window = (0..n_fft)
            .map(|i| {
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_fft as f64).cos()) as f32
            })
            .collect();
        Self {
            n_mels,
            filters: slaney_mel_filters(m::SAMPLE_RATE, n_fft, n_mels),
            window,
            fft: FftPlanner::new().plan_fft_forward(n_fft),
        }
    }

    /// `[n_mels, N_FRAMES]` row-major, audio zero-padded to 30 s.
    fn compute(&self, audio: &[f32]) -> Vec<f32> {
        let (n_fft, hop) = (m::N_FFT, m::HOP_LENGTH);
        let mut x = audio.to_vec();
        x.resize(m::N_SAMPLES, 0.0);
        // torch.stft(center=True, pad_mode="reflect")
        let pad = n_fft / 2;
        let mut padded = Vec::with_capacity(x.len() + 2 * pad);
        padded.extend((1..=pad).rev().map(|i| x[i]));
        padded.extend_from_slice(&x);
        padded.extend((0..pad).map(|i| x[x.len() - 2 - i]));

        let n_freqs = n_fft / 2 + 1;
        let frames = m::N_FRAMES;
        let mut mel = vec![0f32; self.n_mels * frames];
        let mut buf = vec![Complex::new(0f32, 0f32); n_fft];
        let mut power = vec![0f32; n_freqs];
        for f in 0..frames {
            let s = &padded[f * hop..f * hop + n_fft];
            for (b, (&v, &w)) in buf.iter_mut().zip(s.iter().zip(&self.window)) {
                *b = Complex::new(v * w, 0.0);
            }
            self.fft.process(&mut buf);
            for (p, c) in power.iter_mut().zip(&buf) {
                *p = c.norm_sqr();
            }
            for m_i in 0..self.n_mels {
                let row = &self.filters[m_i * n_freqs..(m_i + 1) * n_freqs];
                let e: f32 = row.iter().zip(&power).map(|(a, b)| a * b).sum();
                mel[m_i * frames + f] = e.max(1e-10).log10();
            }
        }
        let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for v in mel.iter_mut() {
            *v = ((*v).max(max - 8.0) + 4.0) / 4.0;
        }
        mel
    }
}

/// `librosa.filters.mel(sr, n_fft, n_mels)` with Slaney scale and norm.
fn slaney_mel_filters(sr: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    let hz_to_mel = |f: f64| {
        if f < min_log_hz {
            f / f_sp
        } else {
            min_log_mel + (f / min_log_hz).ln() / logstep
        }
    };
    let mel_to_hz = |m: f64| {
        if m < min_log_mel {
            m * f_sp
        } else {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        }
    };
    let n_freqs = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_freqs).map(|k| k as f64 * sr as f64 / n_fft as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sr as f64 / 2.0));
    let pts: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut w = vec![0f32; n_mels * n_freqs];
    for i in 0..n_mels {
        let enorm = 2.0 / (pts[i + 2] - pts[i]);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - pts[i]) / (pts[i + 1] - pts[i]);
            let upper = (pts[i + 2] - f) / (pts[i + 2] - pts[i + 1]);
            w[i * n_freqs + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}
