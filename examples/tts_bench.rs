//! Offline benchmark of the streaming TTS path used by the server.
//!
//! Feeds a fixed Korean text through `CosyVoice3::start_bistream` in small
//! deltas (as the LLM would), then reports first-audio latency, total time,
//! the real-time factor, and writes the audio to a WAV file.
//!
//! cargo run --release --example tts_bench -- <model_dir> <prompt_features.safetensors> [out.wav] [f32|f16|bf16] [flow_steps]
//!
//! Set `CV3_STREAM_PROFILE=1` for a per-stage breakdown.

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use cosyvoice3::{BistreamPoll, CosyVoice3, DEFAULT_PROMPT_PREFIX, Mode, PromptFeatures, SamplingConfig};
use std::time::Instant;

const TEXT: &str = "겨울 주말이라면 경복궁을 추천해요. 눈이 내린 궁궐은 정말 아름답고, 근처 북촌 한옥마을과 삼청동 카페 거리도 함께 둘러볼 수 있어요. \
지하철 삼호선 경복궁역에서 내리면 바로 앞이라 찾아가기도 쉬워요. 추운 날에는 따뜻한 차 한잔과 함께 천천히 걸어 보세요.";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).context("model_dir")?;
    let features = args.get(2).context("prompt_features.safetensors")?;
    let out = args.get(3).map(String::as_str).unwrap_or("tts_bench.wav");
    let dtype = match args.get(4).map(String::as_str).unwrap_or("f32") {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        _ => DType::F32,
    };
    let device = Device::new_metal(0)?;

    let t = candle_core::safetensors::load(features, &Device::Cpu)?;
    let tokens: Vec<u32> = t["prompt_speech_tokens"]
        .to_dtype(DType::I64)?
        .to_vec1::<i64>()?
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let mel: Vec<f32> = t["prompt_mel"].flatten_all()?.to_vec1()?;
    let embedding: Vec<f32> = t["speaker_embedding"].flatten_all()?.to_vec1()?;
    let n = tokens.len().min(mel.len() / 160);
    let prompt = PromptFeatures {
        text: DEFAULT_PROMPT_PREFIX.to_string(),
        speech_tokens: tokens[..n].to_vec(),
        mel: mel[..n * 160].to_vec(),
        mel_frames: n * 2,
        embedding,
    };

    let tl = Instant::now();
    // LLM in `dtype`, flow always F32 (compute-bound, fused kernels).
    let mut model = CosyVoice3::load_mixed(model_dir.as_ref(), &device, dtype, DType::F32, 0)?;
    if let Some(steps) = args.get(5).and_then(|s| s.parse().ok()) {
        model.set_flow_steps(steps);
    }
    println!("loaded {dtype:?} in {} ms", tl.elapsed().as_millis());
    let tokenizer = model.tokenizer().clone();
    let sampling = SamplingConfig { seed: Some(1234), ..SamplingConfig::default() };

    let mut pcm = Vec::new();
    for round in 0..2 {
        let text = if round == 0 { "안녕하세요, 준비 중입니다." } else { TEXT };
        let ids = tokenizer
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec();
        let t0 = Instant::now();
        let mut first = None;
        let mut samples = Vec::new();
        // Simulated real-time playback from the first chunk on: time the
        // player would have spent waiting for audio.
        let mut stall = 0.0f64;
        let mut stalls = 0;
        let mut s = model.start_bistream(&prompt, Mode::CrossLingual, None, &sampling)?;
        // All text available up front, pushed in 4-token deltas.
        for c in ids.chunks(4) {
            s.push_text(c);
        }
        s.end_text();
        loop {
            match s.poll()? {
                BistreamPoll::Pcm(c) => {
                    let now = t0.elapsed().as_secs_f64();
                    let start = *first.get_or_insert(now);
                    let due = start + stall + samples.len() as f64 / 24000.0;
                    if now > due + 1e-3 && !samples.is_empty() {
                        stall += now - due;
                        stalls += 1;
                    }
                    samples.extend_from_slice(&c.samples);
                }
                BistreamPoll::Done => break,
                BistreamPoll::Progress | BistreamPoll::NeedText => {}
            }
        }
        let total = t0.elapsed().as_secs_f64();
        let secs = samples.len() as f64 / 24000.0;
        println!(
            "{}: first audio {:.0} ms, {secs:.1} s audio in {total:.2} s (RTF {:.2}), playback stalls {stalls} totalling {:.0} ms",
            if round == 0 { "warm-up" } else { "bench" },
            first.unwrap_or(0.0) * 1e3,
            total / secs.max(1e-6),
            stall * 1e3
        );
        pcm = samples;
    }

    let mut w = hound::WavWriter::create(
        out,
        hound::WavSpec { channels: 1, sample_rate: 24000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int },
    )?;
    for s in pcm {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    w.finalize()?;
    Ok(())
}
