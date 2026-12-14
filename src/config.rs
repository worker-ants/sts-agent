//! Runtime configuration, read from the environment (`.env` is loaded first).

use anyhow::{Context, Result, bail};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub data_dir: PathBuf,
    pub device: DeviceKind,

    pub llm: LlmConfig,
    pub stt: SttConfig,
    pub vad: VadConfig,
    pub tts: TtsConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Metal,
}

#[derive(Clone)]
pub struct LlmConfig {
    pub api_key: String,
    pub model: String,
    pub max_tokens: u32,
    /// `output_config.effort` (`low`..`max`); empty to omit.
    pub effort: String,
    /// `off` (lowest latency: whichever of `disabled` / `between_tools` /
    /// omitted the model accepts), `disabled`, `between_tools`, `adaptive`
    /// or `omit`.
    pub thinking: String,
    pub system_prompt: String,
}

impl std::fmt::Debug for LlmConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmConfig")
            .field("model", &self.model)
            .field("max_tokens", &self.max_tokens)
            .field("effort", &self.effort)
            .field("thinking", &self.thinking)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
pub struct SttConfig {
    /// Hugging Face repo with `config.json`, `tokenizer.json`, `model.safetensors`.
    pub model: String,
    /// Whisper language code (`ko`, `en`, ...) or `auto`.
    pub language: String,
    /// `STT_AUDIO_CTX`: `full` encodes Whisper's whole 30 s window; `trim`
    /// (or a number of padding frames, 10 ms each) encodes only the speech
    /// plus that much padding, which is several times faster for short
    /// utterances.
    pub trim_pad_frames: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Speech probability that starts / continues speech.
    pub threshold: f32,
    /// Trailing silence that ends an utterance (the main latency knob).
    pub min_silence_ms: u32,
    /// Speech shorter than this is ignored.
    pub min_speech_ms: u32,
    /// Audio kept before the detected start and after the end.
    pub speech_pad_ms: u32,
    /// Confirmed speech needed to interrupt the assistant while it talks.
    pub barge_in_ms: u32,
    /// Silence after which transcription starts speculatively, while the
    /// endpointer still waits for `min_silence_ms` (0 = off). Hides most of
    /// the STT time inside that wait.
    pub speculative_ms: u32,
}

#[derive(Debug, Clone)]
pub struct TtsConfig {
    /// Reference voice WAV. Unset: the bundled default voice.
    pub prompt_wav: Option<PathBuf>,
    /// Exact transcript of `prompt_wav`. Set: zero-shot mode; unset:
    /// cross-lingual mode (voice only, no transcript conditioning).
    pub prompt_text: Option<String>,
    /// Fixed sampling seed (reproducible voices); unset: random per reply.
    pub seed: Option<u64>,
    /// Flow-matching Euler steps (model default 10). Fewer is faster: each
    /// step re-runs the 22-layer DiT over the chunk window.
    pub flow_steps: usize,
}

fn env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

fn env_parse<T: std::str::FromStr>(name: &str, default: T) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    match env(name) {
        Some(v) => v
            .parse()
            .map_err(|e| anyhow::anyhow!("{name}={v:?} is invalid: {e}")),
        None => Ok(default),
    }
}

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
당신은 음성으로 대화하는 친절한 한국어 AI 비서입니다. 사용자의 말은 음성 인식으로 받아쓴 텍스트라서 \
오타나 잘못 인식된 단어가 있을 수 있으니 문맥으로 의도를 추론하세요. 당신의 답변은 그대로 음성 합성되어 \
스피커로 재생됩니다. 따라서 다음을 지키세요.
- 평소에는 한두 문장으로 짧고 자연스러운 구어체로 답하고, 사용자가 자세히 요청할 때만 길게 말하세요.
- 마크다운, 목록 기호, 표, 이모지, 코드, URL, 괄호 속 부연 설명을 쓰지 마세요.
- 숫자, 단위, 기호, 영어 약어는 소리 내어 읽는 한글로 적으세요. 예: 3.5kg → 삼 점 오 킬로그램, 2026년 → 이천이십육 년.
- 첫 문장은 바로 핵심으로 시작하세요.";

impl Config {
    pub fn from_env() -> Result<Self> {
        let port: u16 = env_parse("LISTEN_PORT", 59000)?;
        let host = env("LISTEN_HOST").unwrap_or_else(|| "127.0.0.1".into());
        let api_key = env("ANTHROPIC_API_KEY").context("ANTHROPIC_API_KEY is not set")?;
        let model = env("ANTHROPIC_LLM_MODEL").context("ANTHROPIC_LLM_MODEL is not set")?;
        let thinking = env("LLM_THINKING").unwrap_or_else(|| "off".into());
        if !matches!(thinking.as_str(), "off" | "disabled" | "between_tools" | "adaptive" | "omit") {
            bail!("LLM_THINKING must be `off`, `disabled`, `between_tools`, `adaptive` or `omit`");
        }
        let device = match env("DEVICE").as_deref() {
            Some("cpu") => DeviceKind::Cpu,
            Some("metal") => DeviceKind::Metal,
            None => {
                if cfg!(feature = "metal") {
                    DeviceKind::Metal
                } else {
                    DeviceKind::Cpu
                }
            }
            Some(other) => bail!("DEVICE={other:?}: expected `cpu` or `metal`"),
        };
        let prompt_wav = env("TTS_PROMPT_WAV").map(PathBuf::from);
        let prompt_text = env("TTS_PROMPT_TEXT");
        if prompt_text.is_some() && prompt_wav.is_none() {
            bail!("TTS_PROMPT_TEXT requires TTS_PROMPT_WAV");
        }
        Ok(Self {
            host,
            port,
            data_dir: PathBuf::from(env("DATA_DIR").unwrap_or_else(|| "data".into())),
            device,
            llm: LlmConfig {
                api_key,
                model,
                max_tokens: env_parse("LLM_MAX_TOKENS", 1024)?,
                effort: env("LLM_EFFORT").unwrap_or_else(|| "low".into()),
                thinking,
                system_prompt: env("LLM_SYSTEM_PROMPT")
                    .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.into()),
            },
            stt: SttConfig {
                model: env("STT_MODEL").unwrap_or_else(|| "openai/whisper-large-v3-turbo".into()),
                language: env("STT_LANGUAGE").unwrap_or_else(|| "ko".into()),
                trim_pad_frames: match env("STT_AUDIO_CTX").as_deref() {
                    None | Some("trim") => Some(300),
                    Some("full") => None,
                    Some(n) => Some(n.parse().with_context(|| {
                        format!("STT_AUDIO_CTX={n:?}: expected full, trim or a frame count")
                    })?),
                },
            },
            vad: VadConfig {
                threshold: env_parse("VAD_THRESHOLD", 0.5)?,
                min_silence_ms: env_parse("VAD_MIN_SILENCE_MS", 500)?,
                min_speech_ms: env_parse("VAD_MIN_SPEECH_MS", 250)?,
                speech_pad_ms: env_parse("VAD_SPEECH_PAD_MS", 300)?,
                barge_in_ms: env_parse("VAD_BARGE_IN_MS", 400)?,
                speculative_ms: env_parse("VAD_SPECULATIVE_MS", 160)?,
            },
            tts: TtsConfig {
                prompt_wav,
                prompt_text,
                seed: env("TTS_SEED").map(|s| s.parse()).transpose()?,
                flow_steps: env_parse("TTS_FLOW_STEPS", 5)?,
            },
        })
    }
}
