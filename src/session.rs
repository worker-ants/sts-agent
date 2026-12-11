//! One browser connection: microphone PCM in, VAD endpointing, then a
//! "turn" pipeline STT → Claude (streaming) → CosyVoice3 (bistream) with
//! audio streamed back. New speech interrupts the running turn.

use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

use crate::AppState;
use crate::llm::{Message as ChatMessage, Role};
use crate::text::SpeechChunker;
use crate::tts::{TextMsg, TtsEvent, TtsJob};
use crate::vad::{Endpointer, SileroVad, VadEvent};

type Out = mpsc::UnboundedSender<Message>;

fn send_json(out: &Out, v: serde_json::Value) {
    let _ = out.send(Message::Text(v.to_string().into()));
}

#[derive(Default)]
struct TurnShared {
    user_text: Mutex<Option<String>>,
    reply: Mutex<String>,
    audio_started: AtomicBool,
}

/// When the audio already sent to the client will have finished playing
/// (estimated: playback starts on arrival). The browser may still be
/// playing after a turn is over, so this lives per connection.
#[derive(Clone, Default)]
struct Playback(Arc<Mutex<Option<Instant>>>);

impl Playback {
    fn playing(&self) -> bool {
        self.0.lock().unwrap().is_some_and(|t| t > Instant::now())
    }

    fn queue(&self, secs: f64) {
        let mut end = self.0.lock().unwrap();
        let now = Instant::now();
        *end = Some(end.filter(|t| *t > now).unwrap_or(now) + Duration::from_secs_f64(secs));
    }

    fn stop(&self) {
        *self.0.lock().unwrap() = None;
    }
}

/// A transcription started at a pause, before the endpointer was sure the
/// utterance had ended.
struct Speculative {
    run: u64,
    carry_len: usize,
    task: SttTask,
}

type SttTask = tokio::task::JoinHandle<anyhow::Result<crate::stt::Transcript>>;

struct Turn {
    id: u64,
    /// The (possibly joined) utterance this turn answers.
    audio: Arc<Vec<f32>>,
    shared: Arc<TurnShared>,
    tts_cancel: Arc<AtomicBool>,
    task: tokio::task::JoinHandle<()>,
}

pub async fn handle(socket: WebSocket, app: Arc<AppState>) {
    let (mut sink, mut stream) = socket.split();
    let (out, mut out_rx) = mpsc::unbounded_channel::<Message>();
    let writer = tokio::spawn(async move {
        while let Some(m) = out_rx.recv().await {
            if sink.send(m).await.is_err() {
                break;
            }
        }
    });

    let vad = match SileroVad::load(&app.vad_model) {
        Ok(v) => v,
        Err(e) => {
            tracing::error!("VAD: {e:#}");
            send_json(&out, json!({"type": "error", "message": format!("VAD: {e:#}")}));
            return;
        }
    };
    let mut ep = Endpointer::new(vad, app.vad_cfg.clone());
    send_json(
        &out,
        json!({
            "type": "ready",
            "llm": app.llm.model(),
            "stt": app.stt_model,
            "vad_silence_ms": app.vad_cfg.min_silence_ms,
        }),
    );
    tracing::info!("client connected");

    let mut history: Vec<ChatMessage> = Vec::new();
    // Audio of an utterance that was cut off by more speech before its
    // answer became audible; it is joined with the next utterance.
    let mut carry: Vec<f32> = Vec::new();
    let mut current: Option<Turn> = None;
    let mut barged = false;
    let playback = Playback::default();
    let mut spec: Option<Speculative> = None;
    let mut next_id = 0u64;
    let (done_tx, mut done_rx) = mpsc::unbounded_channel::<u64>();

    loop {
        tokio::select! {
            msg = stream.next() => {
                let Some(Ok(msg)) = msg else { break };
                match msg {
                    Message::Binary(bytes) => {
                        let samples: Vec<f32> = bytes
                            .chunks_exact(2)
                            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                            .collect();
                        let events = match ep.push(&samples) {
                            Ok(ev) => ev,
                            Err(e) => {
                                tracing::error!("VAD: {e:#}");
                                continue;
                            }
                        };
                        for ev in events {
                            match ev {
                                VadEvent::SpeechStart => {
                                    barged = false;
                                    spec = None;
                                    send_json(&out, json!({"type": "vad", "speaking": true}));
                                    // Still thinking (nothing audible yet): the user just
                                    // kept talking, so restart with the joined utterance.
                                    if current.as_ref().is_some_and(|t| !t.shared.audio_started.load(Ordering::Relaxed)) {
                                        cancel_turn(&mut current, &mut history, &mut carry, &out);
                                    }
                                }
                                VadEvent::BargeIn => {
                                    barged = true;
                                    if current.is_some() || playback.playing() {
                                        if current.is_some() {
                                            cancel_turn(&mut current, &mut history, &mut carry, &out);
                                        }
                                        // Also stops audio the client is still playing.
                                        playback.stop();
                                        send_json(&out, json!({"type": "interrupt"}));
                                    }
                                }
                                VadEvent::Pause { audio, run } => {
                                    let audible = playback.playing()
                                        || current.as_ref().is_some_and(|t| t.shared.audio_started.load(Ordering::Relaxed));
                                    // While the assistant talks, a short utterance is ignored
                                    // anyway, and STT would slow down speech synthesis.
                                    if audible && !barged {
                                        continue;
                                    }
                                    let joined = join_audio(carry.clone(), audio);
                                    let stt = app.stt.clone();
                                    spec = Some(Speculative {
                                        run,
                                        carry_len: carry.len(),
                                        task: tokio::spawn(async move { stt.transcribe(joined).await }),
                                    });
                                }
                                VadEvent::SpeechEnd { audio, run } => {
                                    send_json(&out, json!({"type": "vad", "speaking": false}));
                                    let audible = playback.playing()
                                        || current.as_ref().is_some_and(|t| t.shared.audio_started.load(Ordering::Relaxed));
                                    if audible && !barged {
                                        // Too short to interrupt ("네", a cough, echo): the
                                        // assistant keeps talking.
                                        tracing::debug!("ignored a short utterance during playback");
                                        spec = None;
                                        continue;
                                    }
                                    if current.is_some() {
                                        cancel_turn(&mut current, &mut history, &mut carry, &out);
                                    }
                                    // The speculative transcript is valid if the speaker did not
                                    // resume after that pause (same silence run, same carry).
                                    let pre = spec.take().and_then(|s| {
                                        (run == Some(s.run) && s.carry_len == carry.len()).then_some(s.task)
                                    });
                                    let audio = join_audio(std::mem::take(&mut carry), audio);
                                    next_id += 1;
                                    current = Some(start_turn(
                                        next_id,
                                        app.clone(),
                                        audio,
                                        history.clone(),
                                        out.clone(),
                                        playback.clone(),
                                        pre,
                                        done_tx.clone(),
                                    ));
                                }
                            }
                        }
                    }
                    Message::Text(t) => {
                        let v: serde_json::Value = serde_json::from_str(&t).unwrap_or_default();
                        if v["type"] == "reset" {
                            if current.is_some() {
                                cancel_turn(&mut current, &mut history, &mut carry, &out);
                            }
                            history.clear();
                            carry.clear();
                            playback.stop();
                            send_json(&out, json!({"type": "interrupt"}));
                            send_json(&out, json!({"type": "state", "state": "listening"}));
                        }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
            Some(id) = done_rx.recv() => {
                if current.as_ref().is_some_and(|t| t.id == id) {
                    let turn = current.take().unwrap();
                    record(&turn.shared, &mut history, false);
                }
            }
        }
    }
    if let Some(t) = current.take() {
        t.tts_cancel.store(true, Ordering::Relaxed);
        t.task.abort();
    }
    writer.abort();
    tracing::info!("client disconnected");
}

/// Append a finished (or interrupted) exchange to the history.
fn record(shared: &TurnShared, history: &mut Vec<ChatMessage>, interrupted: bool) {
    let Some(user) = shared.user_text.lock().unwrap().clone() else {
        return;
    };
    let mut reply = shared.reply.lock().unwrap().clone();
    if interrupted {
        reply.push_str(" …(사용자가 말을 끊음)");
    }
    history.push(ChatMessage { role: Role::User, text: user });
    history.push(ChatMessage { role: Role::Assistant, text: reply });
    // Keep the context bounded for latency.
    if history.len() > 40 {
        history.drain(..history.len() - 40);
    }
}

fn cancel_turn(current: &mut Option<Turn>, history: &mut Vec<ChatMessage>, carry: &mut Vec<f32>, out: &Out) {
    let Some(turn) = current.take() else { return };
    turn.tts_cancel.store(true, Ordering::Relaxed);
    turn.task.abort();
    if turn.shared.audio_started.load(Ordering::Relaxed) {
        record(&turn.shared, history, true);
    } else {
        // Not answered yet: the user was still talking. Transcribe this
        // utterance again together with the continuation.
        *carry = turn.audio.to_vec();
        if turn.shared.user_text.lock().unwrap().is_some() {
            send_json(out, json!({"type": "user_retracted", "id": turn.id}));
        }
    }
    send_json(out, json!({"type": "turn_cancelled", "id": turn.id}));
}

/// Previous utterance + a short pause + the new one, capped to Whisper's
/// 30 s window (oldest audio dropped).
fn join_audio(prev: Vec<f32>, next: Vec<f32>) -> Vec<f32> {
    if prev.is_empty() {
        return next;
    }
    let gap = crate::vad::SAMPLE_RATE / 5;
    let mut joined = prev;
    joined.extend(std::iter::repeat_n(0.0, gap));
    joined.extend(next);
    let max = 30 * crate::vad::SAMPLE_RATE;
    if joined.len() > max {
        joined.drain(..joined.len() - max);
    }
    joined
}

fn start_turn(
    id: u64,
    app: Arc<AppState>,
    audio: Vec<f32>,
    history: Vec<ChatMessage>,
    out: Out,
    playback: Playback,
    pre: Option<SttTask>,
    done: mpsc::UnboundedSender<u64>,
) -> Turn {
    let audio = Arc::new(audio);
    let shared = Arc::new(TurnShared::default());
    let tts_cancel = Arc::new(AtomicBool::new(false));
    let task = {
        let shared = shared.clone();
        let tts_cancel = tts_cancel.clone();
        let audio = audio.clone();
        tokio::spawn(async move {
            if let Err(e) = run_turn(id, &app, audio.to_vec(), pre, history, &out, &playback, &shared, tts_cancel).await {
                tracing::error!("turn {id}: {e:#}");
                send_json(&out, json!({"type": "error", "message": format!("{e:#}")}));
            }
            send_json(&out, json!({"type": "state", "state": "listening"}));
            let _ = done.send(id);
        })
    };
    Turn { id, audio, shared, tts_cancel, task }
}

#[allow(clippy::too_many_arguments)]
async fn run_turn(
    id: u64,
    app: &AppState,
    audio: Vec<f32>,
    pre: Option<SttTask>,
    mut history: Vec<ChatMessage>,
    out: &Out,
    playback: &Playback,
    shared: &TurnShared,
    tts_cancel: Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let t_end = Instant::now();
    let audio_ms = audio.len() as u64 * 1000 / crate::vad::SAMPLE_RATE as u64;
    send_json(out, json!({"type": "state", "state": "transcribing"}));

    // 1. STT
    // Started at the pause before the endpoint, if the speaker did not
    // resume: usually finished by now.
    let speculative = pre.is_some();
    let tr = match pre {
        Some(task) => match task.await {
            Ok(Ok(tr)) => tr,
            _ => app.stt.transcribe(audio).await?,
        },
        None => app.stt.transcribe(audio).await?,
    };
    let stt_ms = t_end.elapsed().as_millis() as u64;
    let user_text = tr.text.trim().to_owned();
    tracing::info!(
        "turn {id}: STT {stt_ms} ms{} (enc {} / dec {}) for {audio_ms} ms audio: {user_text:?}",
        if speculative { " after endpoint, started at the pause" } else { "" },
        tr.encode_ms,
        tr.decode_ms
    );
    if user_text.is_empty() {
        return Ok(());
    }
    *shared.user_text.lock().unwrap() = Some(user_text.clone());
    send_json(out, json!({"type": "user", "id": id, "text": user_text, "stt_ms": stt_ms}));
    send_json(out, json!({"type": "state", "state": "thinking"}));

    // 2. TTS job first, so it is ready when text arrives.
    let (text_tx, text_rx) = std::sync::mpsc::channel::<TextMsg>();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<TtsEvent>();
    app.tts.submit(TtsJob {
        text: text_rx,
        events: ev_tx,
        cancel: tts_cancel,
    })?;

    // 3. LLM stream → client text + TTS text; TTS audio → client.
    history.push(ChatMessage { role: Role::User, text: user_text });
    let (delta_tx, mut delta_rx) = mpsc::unbounded_channel::<String>();
    let llm = app.llm.clone();
    let llm_task = tokio::spawn(async move { llm.stream(&history, delta_tx).await });
    let _abort_llm = AbortOnDrop(llm_task.abort_handle());

    let t_llm = Instant::now();
    let mut first_token_ms: Option<u64> = None;
    let mut first_audio_ms: Option<u64> = None;
    let mut audio_samples = 0usize;
    let mut chunker = SpeechChunker::default();
    let mut llm_open = true;
    let mut tts_error: Option<String> = None;
    loop {
        tokio::select! {
            d = delta_rx.recv(), if llm_open => match d {
                Some(d) => {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(t_llm.elapsed().as_millis() as u64);
                    }
                    shared.reply.lock().unwrap().push_str(&d);
                    send_json(out, json!({"type": "assistant_delta", "id": id, "text": d}));
                    if let Some(chunk) = chunker.push(&d) {
                        let _ = text_tx.send(TextMsg::Text(chunk));
                    }
                }
                None => {
                    llm_open = false;
                    if let Some(chunk) = chunker.finish() {
                        let _ = text_tx.send(TextMsg::Text(chunk));
                    }
                    let _ = text_tx.send(TextMsg::End);
                }
            },
            ev = ev_rx.recv() => match ev {
                Some(TtsEvent::Audio(pcm)) => {
                    if first_audio_ms.is_none() {
                        let ms = t_end.elapsed().as_millis() as u64;
                        first_audio_ms = Some(ms);
                        shared.audio_started.store(true, Ordering::Relaxed);
                        send_json(out, json!({"type": "state", "state": "speaking"}));
                        send_json(out, json!({
                            "type": "metrics", "id": id,
                            "stt_ms": stt_ms,
                            "llm_first_token_ms": first_token_ms,
                            "first_audio_ms": ms,
                            "vad_silence_ms": app.vad_cfg.min_silence_ms,
                        }));
                        tracing::info!(
                            "turn {id}: first audio {ms} ms after end of speech (+{} ms VAD silence; LLM first token {:?} ms)",
                            app.vad_cfg.min_silence_ms, first_token_ms
                        );
                    }
                    audio_samples += pcm.len();
                    let mut bytes = Vec::with_capacity(pcm.len() * 2);
                    for s in pcm {
                        bytes.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
                    }
                    playback.queue(bytes.len() as f64 / 2.0 / crate::tts::SAMPLE_RATE as f64);
                    let _ = out.send(Message::Binary(bytes.into()));
                }
                Some(TtsEvent::Done { error }) => {
                    tts_error = error;
                    break;
                }
                None => break,
            },
        }
    }
    // The LLM result (errors) once the stream is over.
    if let Ok(Err(e)) = llm_task.await {
        send_json(out, json!({"type": "error", "message": format!("LLM: {e:#}")}));
        tracing::error!("turn {id}: LLM: {e:#}");
    }
    if let Some(e) = tts_error {
        send_json(out, json!({"type": "error", "message": format!("TTS: {e}")}));
    }
    let total_ms = t_end.elapsed().as_millis() as u64;
    let audio_secs = audio_samples as f32 / crate::tts::SAMPLE_RATE as f32;
    tracing::info!("turn {id}: done in {total_ms} ms, {audio_secs:.1} s of speech");
    send_json(out, json!({"type": "assistant_done", "id": id, "audio_secs": audio_secs, "total_ms": total_ms}));
    Ok(())
}

struct AbortOnDrop(tokio::task::AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}
