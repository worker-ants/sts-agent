//! Speech-to-speech voice agent: browser ⇄ WebSocket ⇄ VAD → Whisper →
//! Claude → CosyVoice3, all model runtimes in-process.

mod config;
mod llm;
mod models;
mod session;
mod stt;
mod text;
mod tts;
mod vad;
mod whisper;

use anyhow::{Context, Result};
use axum::extract::{State, WebSocketUpgrade};
use axum::http::header;
use axum::response::{Html, IntoResponse};
use axum::routing::get;
use candle_core::Device;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

pub struct AppState {
    pub stt: stt::Stt,
    pub tts: tts::Tts,
    pub llm: llm::Claude,
    pub vad_model: PathBuf,
    pub vad_cfg: config::VadConfig,
    pub stt_model: String,
}

fn device(kind: config::DeviceKind) -> Result<Device> {
    Ok(match kind {
        config::DeviceKind::Cpu => Device::Cpu,
        config::DeviceKind::Metal => Device::new_metal(0).context("Metal device unavailable (set DEVICE=cpu)")?,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "sts_agent=info,cosyvoice3=info,warn".into()),
        )
        .init();

    let cfg = config::Config::from_env()?;
    tracing::info!("device {:?}, LLM {}, STT {} ({})", cfg.device, cfg.llm.model, cfg.stt.model, cfg.stt.language);
    std::fs::create_dir_all(&cfg.data_dir)?;
    let t0 = Instant::now();

    // Models (downloaded once into the Hugging Face cache).
    let hub = models::Hub::new()?;
    let vad_model = hub
        .file(models::SILERO_REPO, Some(models::SILERO_REV), "onnx/model.onnx")
        .await?;
    let stt_dir = {
        let mut dir = None;
        for f in ["config.json", "tokenizer.json", "model.safetensors"] {
            let p = hub.file(&cfg.stt.model, None, f).await?;
            dir = p.parent().map(PathBuf::from);
        }
        dir.context("whisper snapshot dir")?
    };
    // `sts-agent transcribe a.wav ...`: STT only (16 kHz mono WAVs), for
    // checking accuracy and speed without the server.
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("transcribe") {
        let stt = stt::Stt::spawn(&stt_dir, &cfg.stt, device(cfg.device)?)?;
        for path in &args[1..] {
            let (audio, rate) = tts::read_wav(path.as_ref())?;
            anyhow::ensure!(rate == 16_000, "{path}: expected 16 kHz audio, got {rate} Hz");
            for _ in 0..2 {
                let t = Instant::now();
                let tr = stt.transcribe(audio.clone()).await?;
                println!(
                    "{path}: {} ms (encode {} / decode {}): {}",
                    t.elapsed().as_millis(),
                    tr.encode_ms,
                    tr.decode_ms,
                    tr.text
                );
            }
        }
        return Ok(());
    }
    let tts_dir = hub.cosyvoice_dir(&cfg.data_dir).await?;
    let voice = tts::load_voice(&hub, &cfg.data_dir, &cfg.tts).await?;

    // Load STT and TTS in parallel on their own worker threads.
    let llm = llm::Claude::new(cfg.llm.clone())?;
    let (stt, tts, warm) = tokio::join!(
        {
            let (dir, sc, dev) = (stt_dir.clone(), cfg.stt.clone(), device(cfg.device)?);
            tokio::task::spawn_blocking(move || stt::Stt::spawn(&dir, &sc, dev))
        },
        {
            let (dir, dev, tc) = (tts_dir.clone(), device(cfg.device)?, cfg.tts.clone());
            tokio::task::spawn_blocking(move || tts::Tts::spawn(dir, dev, voice, tc))
        },
        llm.warm_up(),
    );
    let stt = stt??;
    let tts = tts??;
    warm.context("Claude API check failed (ANTHROPIC_API_KEY / ANTHROPIC_LLM_MODEL)")?;
    // Make sure the VAD loads before accepting clients.
    vad::SileroVad::load(&vad_model)?;

    let state = Arc::new(AppState {
        stt,
        tts,
        llm,
        vad_model,
        vad_cfg: cfg.vad.clone(),
        stt_model: cfg.stt.model.clone(),
    });
    let app = axum::Router::new()
        .route("/", get(|| async { Html(include_str!("../static/index.html")) }))
        .route("/app.js", get(|| async { js(include_str!("../static/app.js")) }))
        .route("/worklets.js", get(|| async { js(include_str!("../static/worklets.js")) }))
        .route("/ws", get(ws))
        .with_state(state);

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    let shown = if cfg.host == "0.0.0.0" { "localhost" } else { &cfg.host };
    tracing::info!(
        "ready in {:.1} s — open http://{shown}:{}",
        t0.elapsed().as_secs_f32(),
        cfg.port
    );
    axum::serve(listener, app).await?;
    Ok(())
}

fn js(body: &'static str) -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "text/javascript; charset=utf-8")], body)
}

async fn ws(ws: WebSocketUpgrade, State(app): State<Arc<AppState>>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| session::handle(socket, app))
}
