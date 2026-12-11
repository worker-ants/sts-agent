//! Silero VAD (ONNX, in-process via ONNX Runtime) and an utterance
//! endpointer on top of it.

use anyhow::{Context, Result};
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use std::collections::VecDeque;
use std::path::Path;

use crate::config::VadConfig;

pub const SAMPLE_RATE: usize = 16_000;
/// Silero v5 frame at 16 kHz (32 ms).
pub const FRAME: usize = 512;
const CONTEXT: usize = 64;
const STATE_LEN: usize = 2 * 128;
const FRAME_MS: u32 = (FRAME * 1000 / SAMPLE_RATE) as u32;

pub struct SileroVad {
    session: Session,
    state: Vec<f32>,
    context: Vec<f32>,
}

impl SileroVad {
    pub fn load(model: &Path) -> Result<Self> {
        let session = Session::builder()
            .map_err(ort_err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort_err)?
            .with_intra_threads(1)
            .map_err(ort_err)?
            .commit_from_file(model)
            .map_err(ort_err)
            .with_context(|| format!("load Silero VAD from {}", model.display()))?;
        Ok(Self {
            session,
            state: vec![0.0; STATE_LEN],
            context: vec![0.0; CONTEXT],
        })
    }

    /// Speech probability of one 512-sample 16 kHz frame.
    pub fn prob(&mut self, frame: &[f32]) -> Result<f32> {
        debug_assert_eq!(frame.len(), FRAME);
        let mut input = Vec::with_capacity(CONTEXT + FRAME);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(frame);
        self.context.copy_from_slice(&frame[FRAME - CONTEXT..]);
        let outputs = self
            .session
            .run(ort::inputs![
                "input" => Tensor::from_array(([1usize, CONTEXT + FRAME], input)).map_err(ort_err)?,
                "state" => Tensor::from_array(([2usize, 1, 128], self.state.clone())).map_err(ort_err)?,
                "sr" => Tensor::from_array(((), vec![SAMPLE_RATE as i64])).map_err(ort_err)?
            ])
            .map_err(ort_err)?;
        let (_, prob) = outputs[0].try_extract_tensor::<f32>().map_err(ort_err)?;
        let (_, state) = outputs[1].try_extract_tensor::<f32>().map_err(ort_err)?;
        self.state.copy_from_slice(state);
        Ok(prob.first().copied().unwrap_or(0.0))
    }
}

fn ort_err(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("onnxruntime: {e}")
}

#[derive(Debug)]
pub enum VadEvent {
    /// Speech has lasted `min_speech_ms`: a real utterance has started.
    SpeechStart,
    /// Speech has lasted `barge_in_ms`: strong enough to interrupt playback.
    BargeIn,
    /// `speculative_ms` of silence after speech: the utterance may be over.
    /// Carries the audio so far, for transcribing while the endpointer is
    /// still waiting to be sure, and the id of this silence run.
    Pause { audio: Vec<f32>, run: u64 },
    /// The utterance ended; 16 kHz mono samples including padding. `run`
    /// is the silence run that ended it (`None`: cut at the length limit),
    /// matching the preceding [`VadEvent::Pause`] if the speaker did not
    /// resume in between.
    SpeechEnd { audio: Vec<f32>, run: Option<u64> },
}

/// Hysteresis endpointer following Silero's `VADIterator` rules: speech
/// starts at `threshold`, ends after `min_silence_ms` below
/// `threshold - 0.15`.
pub struct Endpointer {
    vad: SileroVad,
    cfg: VadConfig,
    pending: Vec<f32>,
    preroll: VecDeque<f32>,
    preroll_cap: usize,
    in_speech: bool,
    utterance: Vec<f32>,
    speech_frames: u32,
    silence_frames: u32,
    announced: bool,
    barged: bool,
    /// Id of the current run of silent frames (bumped when one starts).
    silence_run: u64,
    pub last_prob: f32,
}

impl Endpointer {
    pub fn new(vad: SileroVad, cfg: VadConfig) -> Self {
        let preroll_cap = cfg.speech_pad_ms as usize * SAMPLE_RATE / 1000;
        Self {
            vad,
            cfg,
            pending: Vec::with_capacity(FRAME * 4),
            preroll: VecDeque::with_capacity(preroll_cap + FRAME),
            preroll_cap,
            in_speech: false,
            utterance: Vec::new(),
            speech_frames: 0,
            silence_frames: 0,
            announced: false,
            barged: false,
            silence_run: 0,
            last_prob: 0.0,
        }
    }

    /// Feed 16 kHz mono samples; returns the events they produced.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<VadEvent>> {
        self.pending.extend_from_slice(samples);
        let mut events = Vec::new();
        let mut start = 0;
        while self.pending.len() - start >= FRAME {
            let frame: Vec<f32> = self.pending[start..start + FRAME].to_vec();
            start += FRAME;
            self.frame(&frame, &mut events)?;
        }
        self.pending.drain(..start);
        Ok(events)
    }

    fn frame(&mut self, frame: &[f32], events: &mut Vec<VadEvent>) -> Result<()> {
        let p = self.vad.prob(frame)?;
        self.last_prob = p;
        let min_speech = self.cfg.min_speech_ms.div_ceil(FRAME_MS);
        let barge_in = self.cfg.barge_in_ms.div_ceil(FRAME_MS);
        let min_silence = self.cfg.min_silence_ms.div_ceil(FRAME_MS);
        let max_frames = 30 * 1000 / FRAME_MS; // Whisper window

        if !self.in_speech {
            if p >= self.cfg.threshold {
                self.in_speech = true;
                self.utterance.clear();
                self.utterance.extend(self.preroll.iter().copied());
                self.utterance.extend_from_slice(frame);
                self.speech_frames = 1;
                self.silence_frames = 0;
                self.announced = false;
                self.barged = false;
            } else {
                self.preroll.extend(frame.iter().copied());
                while self.preroll.len() > self.preroll_cap {
                    self.preroll.pop_front();
                }
            }
            return Ok(());
        }

        self.utterance.extend_from_slice(frame);
        if p >= self.cfg.threshold {
            self.speech_frames += 1;
            self.silence_frames = 0;
        } else if p < (self.cfg.threshold - 0.15).max(0.01) {
            if self.silence_frames == 0 {
                self.silence_run += 1;
            }
            self.silence_frames += 1;
            let pause = self.cfg.speculative_ms.div_ceil(FRAME_MS);
            if self.announced && pause > 0 && self.silence_frames == pause && pause < min_silence {
                events.push(VadEvent::Pause {
                    audio: self.utterance.clone(),
                    run: self.silence_run,
                });
            }
        }
        if !self.announced && self.speech_frames >= min_speech {
            self.announced = true;
            events.push(VadEvent::SpeechStart);
        }
        if self.announced && !self.barged && self.speech_frames >= barge_in {
            self.barged = true;
            events.push(VadEvent::BargeIn);
        }

        let total_frames = (self.utterance.len() / FRAME) as u32;
        if self.silence_frames >= min_silence || total_frames >= max_frames {
            self.in_speech = false;
            self.preroll.clear();
            let audio = std::mem::take(&mut self.utterance);
            if self.announced {
                // Keep `speech_pad_ms` of the trailing silence, drop the rest.
                let trailing = self.silence_frames as usize * FRAME;
                let keep_tail = self.preroll_cap.min(trailing);
                let cut = audio.len() - trailing + keep_tail;
                let run = (self.silence_frames >= min_silence).then_some(self.silence_run);
                events.push(VadEvent::SpeechEnd { audio: audio[..cut].to_vec(), run });
            }
            self.announced = false;
            self.speech_frames = 0;
            self.silence_frames = 0;
        }
        Ok(())
    }
}
