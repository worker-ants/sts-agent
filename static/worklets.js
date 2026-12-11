// AudioWorklet processors: microphone capture (→ 16 kHz Int16) and
// streaming playback (24 kHz Int16 → speakers).

const OUT_RATE = 16000;
const FRAME = 512; // 32 ms at 16 kHz, one Silero VAD frame

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / OUT_RATE;
    this.acc = 0; // running sum for the current output sample
    this.n = 0; // input samples in the running sum
    this.pos = this.ratio; // input position of the next output boundary
    this.t = 0; // input samples consumed
    this.out = new Int16Array(FRAME);
    this.len = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      // Box-filter decimation: average the input samples that fall into
      // each output period (anti-aliasing for 48k/44.1k → 16k).
      this.acc += ch[i];
      this.n++;
      this.t++;
      if (this.t >= this.pos) {
        const v = this.acc / this.n;
        this.acc = 0;
        this.n = 0;
        this.pos += this.ratio;
        const s = Math.max(-1, Math.min(1, v));
        this.out[this.len++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.len === FRAME) {
          this.port.postMessage(this.out.buffer, [this.out.buffer]);
          this.out = new Int16Array(FRAME);
          this.len = 0;
        }
      }
    }
    return true;
  }
}

class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.playing = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'pcm') {
        const pcm = new Int16Array(m.data);
        const f = new Float32Array(pcm.length);
        for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
        this.queue.push(f);
      } else if (m.type === 'clear') {
        this.queue = [];
        this.offset = 0;
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const head = this.queue[0];
      const n = Math.min(out.length - i, head.length - this.offset);
      out.set(head.subarray(this.offset, this.offset + n), i);
      i += n;
      this.offset += n;
      if (this.offset >= head.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    for (; i < out.length; i++) out[i] = 0;
    const playing = this.queue.length > 0;
    if (playing !== this.playing) {
      this.playing = playing;
      this.port.postMessage({ type: playing ? 'started' : 'drained' });
    }
    return true;
  }
}

registerProcessor('capture', CaptureProcessor);
registerProcessor('player', PlayerProcessor);
