// Browser client: streams the microphone to /ws and plays the reply audio.

const $ = (id) => document.getElementById(id);
const STATE_LABEL = {
  idle: '대기',
  connecting: '연결 중',
  listening: '듣는 중',
  user: '말하는 중',
  transcribing: '인식 중',
  thinking: '생각 중',
  speaking: '답하는 중',
  closed: '연결 끊김',
};

let ws = null;
let micCtx = null;
let playCtx = null;
let player = null;
let micStream = null;
let assistantEl = null;
let assistantId = null;

function setState(s) {
  const el = $('state');
  el.textContent = STATE_LABEL[s] || s;
  el.dataset.state = s;
}

function addBubble(role, text) {
  const el = document.createElement('div');
  el.className = `msg ${role}`;
  el.textContent = text;
  $('log').appendChild(el);
  el.scrollIntoView({ block: 'end' });
  return el;
}

function addNote(text) {
  const el = document.createElement('div');
  el.className = 'note';
  el.textContent = text;
  $('log').appendChild(el);
  el.scrollIntoView({ block: 'end' });
}

function onEvent(m) {
  switch (m.type) {
    case 'ready':
      $('models').textContent = `LLM ${m.llm} · STT ${m.stt} · 침묵 판정 ${m.vad_silence_ms} ms`;
      setState('listening');
      break;
    case 'state':
      if (m.state === 'listening' && $('state').dataset.state === 'user') break;
      setState(m.state);
      break;
    case 'vad':
      if (m.speaking) setState('user');
      break;
    case 'user':
      addBubble('user', m.text).dataset.id = m.id;
      assistantEl = null;
      assistantId = m.id;
      break;
    case 'assistant_delta':
      if (!assistantEl || assistantId !== m.id) {
        assistantEl = addBubble('assistant', '');
        assistantId = m.id;
      }
      assistantEl.textContent += m.text;
      assistantEl.scrollIntoView({ block: 'end' });
      break;
    case 'metrics': {
      const parts = [
        `음성 끝 → 첫 소리 ${m.first_audio_ms} ms`,
        `STT ${m.stt_ms} ms`,
        `LLM 첫 토큰 ${m.llm_first_token_ms ?? '-'} ms`,
        `(+ 침묵 판정 ${m.vad_silence_ms} ms)`,
      ];
      addNote(parts.join(' · '));
      break;
    }
    case 'interrupt':
      player?.port.postMessage({ type: 'clear' });
      break;
    case 'user_retracted':
      // The user kept talking: this utterance is re-sent joined with the rest.
      document.querySelectorAll('.msg.user').forEach((el) => {
        if (el.dataset.id === String(m.id)) el.remove();
      });
      break;
    case 'turn_cancelled':
      if (assistantEl && assistantId === m.id) assistantEl.classList.add('cut');
      break;
    case 'error':
      addNote(`오류: ${m.message}`);
      break;
  }
}

async function start() {
  $('start').disabled = true;
  setState('connecting');
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (e) {
    addNote(`마이크를 사용할 수 없습니다: ${e.message} (localhost 또는 https에서 접속하세요)`);
    $('start').disabled = false;
    setState('idle');
    return;
  }

  micCtx = new AudioContext();
  playCtx = new AudioContext({ sampleRate: 24000, latencyHint: 'interactive' });
  await Promise.all([
    micCtx.audioWorklet.addModule('/worklets.js'),
    playCtx.audioWorklet.addModule('/worklets.js'),
  ]);
  player = new AudioWorkletNode(playCtx, 'player');
  player.connect(playCtx.destination);
  const capture = new AudioWorkletNode(micCtx, 'capture');
  micCtx.createMediaStreamSource(micStream).connect(capture);

  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onmessage = (e) => {
    if (e.data instanceof ArrayBuffer) {
      player.port.postMessage({ type: 'pcm', data: e.data }, [e.data]);
    } else {
      onEvent(JSON.parse(e.data));
    }
  };
  ws.onclose = () => {
    setState('closed');
    stop();
  };
  capture.port.onmessage = (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  $('stop').disabled = false;
  $('reset').disabled = false;
}

function stop() {
  ws?.close();
  ws = null;
  micStream?.getTracks().forEach((t) => t.stop());
  micCtx?.close();
  playCtx?.close();
  micCtx = playCtx = player = micStream = null;
  $('start').disabled = false;
  $('stop').disabled = true;
  $('reset').disabled = true;
  if ($('state').dataset.state !== 'closed') setState('idle');
}

$('start').onclick = start;
$('stop').onclick = stop;
$('reset').onclick = () => {
  ws?.send(JSON.stringify({ type: 'reset' }));
  $('log').innerHTML = '';
  assistantEl = null;
};
setState('idle');
