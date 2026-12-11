//! CosyVoice3 text-to-speech worker: one dedicated thread owns the model
//! and serves bidirectional-streaming jobs one at a time.

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device};
use cosyvoice3::{BistreamPoll, CosyVoice3, DEFAULT_PROMPT_PREFIX, Mode, PromptFeatures, SamplingConfig};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc as tmpsc;

pub const SAMPLE_RATE: u32 = 24_000;

pub enum TextMsg {
    Text(String),
    End,
}

pub enum TtsEvent {
    /// 24 kHz mono PCM.
    Audio(Vec<f32>),
    /// The job finished (normally, by cancellation, or with an error).
    Done { error: Option<String> },
}

pub struct TtsJob {
    pub text: mpsc::Receiver<TextMsg>,
    pub events: tmpsc::UnboundedSender<TtsEvent>,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Clone)]
pub struct Tts {
    tx: mpsc::Sender<TtsJob>,
}

pub struct Voice {
    pub features: PromptFeatures,
    pub mode: Mode,
}

impl Tts {
    pub fn spawn(
        model_dir: PathBuf,
        device: Device,
        voice: Voice,
        cfg: crate::config::TtsConfig,
    ) -> Result<Self> {
        let seed = cfg.seed;
        let (tx, rx) = mpsc::channel::<TtsJob>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        std::thread::Builder::new()
            .name("tts".into())
            .spawn(move || {
                let t = Instant::now();
                // The speech LLM decodes one token at a time and is bound by
                // weight bandwidth, so it runs in F16 on the GPU; flow and
                // HiFT stay F32 (compute-bound; fused F32 kernels).
                let llm_dtype = if device.is_metal() { DType::F16 } else { DType::F32 };
                let model = match CosyVoice3::load_mixed(&model_dir, &device, llm_dtype, DType::F32, 0) {
                    Ok(mut m) => {
                        m.set_flow_steps(cfg.flow_steps);
                        m
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(anyhow::anyhow!("load CosyVoice3: {e}")));
                        return;
                    }
                };
                tracing::info!("CosyVoice3 loaded in {} ms", t.elapsed().as_millis());
                let tokenizer = model.tokenizer().clone();
                let mut worker = Worker { model, tokenizer, voice, seed };
                match worker.warm_up() {
                    Ok(()) => {
                        let _ = ready_tx.send(Ok(()));
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                }
                while let Ok(job) = rx.recv() {
                    let events = job.events.clone();
                    let error = worker.run(job).err().map(|e| {
                        tracing::error!("TTS: {e:#}");
                        format!("{e:#}")
                    });
                    let _ = events.send(TtsEvent::Done { error });
                }
            })?;
        ready_rx.recv().context("TTS worker exited")??;
        Ok(Self { tx })
    }

    pub fn submit(&self, job: TtsJob) -> Result<()> {
        self.tx
            .send(job)
            .map_err(|_| anyhow::anyhow!("TTS worker stopped"))
    }
}

struct Worker {
    model: CosyVoice3,
    tokenizer: tokenizers::Tokenizer,
    voice: Voice,
    seed: Option<u64>,
}

impl Worker {
    fn sampling(&self) -> SamplingConfig {
        SamplingConfig {
            seed: self.seed,
            ..SamplingConfig::default()
        }
    }

    fn warm_up(&mut self) -> Result<()> {
        let t = Instant::now();
        let (text_tx, text_rx) = mpsc::channel();
        let (ev_tx, mut ev_rx) = tmpsc::unbounded_channel();
        text_tx.send(TextMsg::Text("안녕하세요, 음성 합성을 준비하고 있습니다.".into()))?;
        text_tx.send(TextMsg::End)?;
        self.run(TtsJob {
            text: text_rx,
            events: ev_tx,
            cancel: Arc::new(AtomicBool::new(false)),
        })?;
        let mut samples = 0;
        while let Ok(TtsEvent::Audio(a)) = ev_rx.try_recv() {
            samples += a.len();
        }
        tracing::info!(
            "TTS ready (warm-up: {:.1} s audio in {} ms)",
            samples as f32 / SAMPLE_RATE as f32,
            t.elapsed().as_millis()
        );
        Ok(())
    }

    fn run(&mut self, job: TtsJob) -> Result<()> {
        let sampling = self.sampling();
        let cancelled = || job.cancel.load(Ordering::Relaxed);
        let tokenizer = &self.tokenizer;
        let mut queued: Vec<u32> = Vec::new();
        let mut ended = false;
        let ingest = |msg: TextMsg, queued: &mut Vec<u32>, ended: &mut bool| -> Result<()> {
            match msg {
                TextMsg::Text(t) => {
                    let enc = tokenizer
                        .encode(t.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
                    queued.extend_from_slice(enc.get_ids());
                }
                TextMsg::End => *ended = true,
            }
            Ok(())
        };
        // Wait for the first text so the KV cache is not held while idle.
        match job.text.recv() {
            Ok(msg) => ingest(msg, &mut queued, &mut ended)?,
            Err(_) => return Ok(()),
        }
        let mut session = self
            .model
            .start_bistream(&self.voice.features, self.voice.mode, None, &sampling)
            .map_err(|e| anyhow::anyhow!("start TTS stream: {e}"))?;
        let t0 = Instant::now();
        let mut first_audio = true;
        loop {
            if cancelled() {
                return Ok(());
            }
            // Ingest all text that is already available.
            loop {
                match job.text.try_recv() {
                    Ok(msg) => ingest(msg, &mut queued, &mut ended)?,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        ended = true;
                        break;
                    }
                }
            }
            if !queued.is_empty() {
                session.push_text(&queued);
                queued.clear();
            }
            if ended && !session.text_ended() {
                session.end_text();
            }
            match session.poll().map_err(|e| anyhow::anyhow!("TTS: {e}"))? {
                BistreamPoll::Pcm(chunk) => {
                    if first_audio {
                        first_audio = false;
                        tracing::debug!("TTS first audio after {} ms", t0.elapsed().as_millis());
                    }
                    if chunk.hit_token_limit {
                        tracing::warn!("TTS hit the speech-token limit; audio is truncated");
                    }
                    if job.events.send(TtsEvent::Audio(chunk.samples)).is_err() {
                        return Ok(());
                    }
                }
                BistreamPoll::Progress => {}
                BistreamPoll::NeedText => {
                    // Use the idle time to run the queued prefix through the LLM.
                    session.prefill().map_err(|e| anyhow::anyhow!("TTS prefill: {e}"))?;
                    match job.text.recv_timeout(Duration::from_millis(20)) {
                        Ok(msg) => ingest(msg, &mut queued, &mut ended)?,
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => ended = true,
                    }
                }
                BistreamPoll::Done => return Ok(()),
            }
        }
    }
}

/// Voice prompt: the default voice shipped with the converted weights, or
/// features extracted from `TTS_PROMPT_WAV` (cached under `data_dir`).
pub async fn load_voice(
    hub: &crate::models::Hub,
    data_dir: &Path,
    cfg: &crate::config::TtsConfig,
) -> Result<Voice> {
    let mode = if cfg.prompt_text.is_some() {
        Mode::ZeroShot
    } else {
        Mode::CrossLingual
    };
    let text = format!(
        "{DEFAULT_PROMPT_PREFIX}{}",
        cfg.prompt_text.as_deref().unwrap_or_default()
    );
    let Some(wav) = &cfg.prompt_wav else {
        let path = hub
            .file(
                crate::models::COSYVOICE_REPO,
                Some(crate::models::COSYVOICE_REV),
                "prompt_features.safetensors",
            )
            .await?;
        let t = candle_core::safetensors::load(&path, &Device::Cpu)?;
        let get = |k: &str| t.get(k).with_context(|| format!("prompt_features.safetensors: missing {k}"));
        let tokens: Vec<u32> = get("prompt_speech_tokens")?
            .to_dtype(DType::I64)?
            .to_vec1::<i64>()?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let mel: Vec<f32> = get("prompt_mel")?.flatten_all()?.to_vec1()?;
        let embedding: Vec<f32> = get("speaker_embedding")?.flatten_all()?.to_vec1()?;
        let frames = mel.len() / 80;
        let n = tokens.len().min(frames / 2);
        tracing::info!("TTS voice: default ({:.1} s reference, cross-lingual)", n as f32 / 25.0);
        return Ok(Voice {
            features: PromptFeatures {
                text,
                speech_tokens: tokens[..n].to_vec(),
                mel: mel[..n * 2 * 80].to_vec(),
                mel_frames: n * 2,
                embedding,
            },
            mode: Mode::CrossLingual,
        });
    };

    let bytes = std::fs::read(wav).with_context(|| format!("read {}", wav.display()))?;
    let key = format!("{:016x}", fnv1a(&bytes));
    let cache = data_dir.join("voices").join(format!("{key}.safetensors"));
    let (tokens, mel, embedding) = if cache.exists() {
        let t = candle_core::safetensors::load(&cache, &Device::Cpu)?;
        (
            t["tokens"].to_vec1::<u32>()?,
            t["mel"].to_vec1::<f32>()?,
            t["embedding"].to_vec1::<f32>()?,
        )
    } else {
        let (samples, sr) = read_wav(wav)?;
        let secs = samples.len() as f32 / sr as f32;
        if !(1.0..=30.0).contains(&secs) {
            bail!("TTS_PROMPT_WAV must be 1-30 s long (got {secs:.1} s)");
        }
        let frontend_dir = hub.cosyvoice_frontend_dir(data_dir).await?;
        tracing::info!("extracting voice features from {}", wav.display());
        let pf = tokio::task::spawn_blocking(move || -> Result<PromptFeatures> {
            let mut frontend = cosyvoice3::frontend::ort_models::FrontendOnnx::load(&frontend_dir, 4)?;
            Ok(cosyvoice3::pipeline::extract_prompt_features(&mut frontend, &samples, sr, "")?)
        })
        .await??;
        std::fs::create_dir_all(cache.parent().unwrap())?;
        let dev = Device::Cpu;
        let tensors = std::collections::HashMap::from([
            ("tokens".to_string(), candle_core::Tensor::new(pf.speech_tokens.as_slice(), &dev)?),
            ("mel".to_string(), candle_core::Tensor::new(pf.mel.as_slice(), &dev)?),
            ("embedding".to_string(), candle_core::Tensor::new(pf.embedding.as_slice(), &dev)?),
        ]);
        candle_core::safetensors::save(&tensors, &cache)?;
        (pf.speech_tokens, pf.mel, pf.embedding)
    };
    tracing::info!(
        "TTS voice: {} ({:.1} s reference, {})",
        wav.display(),
        tokens.len() as f32 / 25.0,
        if mode == Mode::ZeroShot { "zero-shot" } else { "cross-lingual" }
    );
    Ok(Voice {
        features: PromptFeatures {
            text,
            mel_frames: tokens.len() * 2,
            speech_tokens: tokens,
            mel,
            embedding,
        },
        mode,
    })
}

pub(crate) fn read_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<std::result::Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<std::result::Result<_, _>>()?
        }
    };
    let mono = raw.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
    Ok((mono, spec.sample_rate))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
