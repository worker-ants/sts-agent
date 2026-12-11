//! Headless client for end-to-end checks: streams a WAV file to `/ws` in
//! real time (like the browser does), prints the server events with
//! timestamps and saves the spoken reply.
//!
//! cargo run --release --example ws_client -- input.wav [reply.wav] [ws://127.0.0.1:59000/ws]

use futures_util::{SinkExt, StreamExt};
use std::time::{Duration, Instant};
use tokio_tungstenite::tungstenite::Message;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _ = dotenvy::dotenv();
    let args: Vec<String> = std::env::args().collect();
    let input = args.get(1).expect("usage: ws_client input.wav [reply.wav] [url]");
    let output = args.get(2).cloned().unwrap_or_else(|| "reply.wav".into());
    let port = std::env::var("LISTEN_PORT").unwrap_or_else(|_| "59000".into());
    let url = args.get(3).cloned().unwrap_or_else(|| format!("ws://127.0.0.1:{port}/ws"));

    let mut r = hound::WavReader::open(input)?;
    let spec = r.spec();
    anyhow::ensure!(spec.sample_rate == 16_000 && spec.channels == 1, "input must be 16 kHz mono");
    let mut pcm: Vec<i16> = r.samples::<i16>().collect::<Result<_, _>>()?;
    pcm.extend(std::iter::repeat_n(0i16, 16_000 * 6)); // trailing silence

    let (ws, _) = tokio_tungstenite::connect_async(&url).await?;
    let (mut tx, mut rx) = ws.split();
    let t0 = Instant::now();
    let speech_end = Duration::from_millis((pcm.len() as u64 - 16_000 * 6) * 1000 / 16_000);
    let sender = tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(32));
        for frame in pcm.chunks(512) {
            tick.tick().await;
            let bytes: Vec<u8> = frame.iter().flat_map(|s| s.to_le_bytes()).collect();
            if tx.send(Message::Binary(bytes.into())).await.is_err() {
                break;
            }
        }
        tx
    });

    let mut audio: Vec<i16> = Vec::new();
    let mut first_audio: Option<Duration> = None;
    let deadline = tokio::time::sleep(Duration::from_secs(90));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = &mut deadline => { println!("timeout"); break; }
            m = rx.next() => {
                let Some(m) = m else { break };
                match m? {
                    Message::Binary(b) => {
                        if first_audio.is_none() {
                            first_audio = Some(t0.elapsed());
                        }
                        audio.extend(b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
                    }
                    Message::Text(t) => {
                        let v: serde_json::Value = serde_json::from_str(&t)?;
                        if v["type"] != "assistant_delta" {
                            println!("{:>7.0} ms  {t}", t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        if v["type"] == "assistant_done" {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    sender.abort();
    if let Some(fa) = first_audio {
        println!(
            "first reply audio {:.0} ms after the input speech ended (incl. VAD silence wait)",
            (fa.saturating_sub(speech_end)).as_secs_f64() * 1000.0
        );
    }
    let mut w = hound::WavWriter::create(
        &output,
        hound::WavSpec { channels: 1, sample_rate: 24_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int },
    )?;
    for s in &audio {
        w.write_sample(*s)?;
    }
    w.finalize()?;
    println!("saved {:.1} s of reply audio to {output}", audio.len() as f32 / 24_000.0);
    Ok(())
}
