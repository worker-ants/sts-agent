# sts-agent

브라우저에서 음성으로 말하면 음성으로 답하는 저지연 음성 에이전트입니다.
모델 런타임은 전부 한 Rust 프로세스 안에서 돕니다(별도 Python/서버 프로세스 없음).

```
브라우저 마이크 ──16 kHz PCM──▶ WebSocket ──▶ Silero VAD (끝점 검출)
                                              │ 발화 끝
                                              ▼
                                         Whisper (STT, Candle/Metal)
                                              │ 텍스트
                                              ▼
                                         Claude (SSE 스트리밍)
                                              │ 토큰이 오는 즉시
                                              ▼
                       CosyVoice3 bistream (텍스트 스트리밍 입력 → 음성 스트리밍 출력)
브라우저 스피커 ◀──24 kHz PCM── WebSocket ◀────┘
```

| 단계 | 구현 | 런타임 |
| --- | --- | --- |
| VAD | Silero VAD v5 (`onnx-community/silero-vad`) | ONNX Runtime (in-process, `ort`) |
| STT | Whisper large-v3-turbo | Candle (Metal) |
| LLM | Claude Messages API 스트리밍 (`.env`의 모델) | HTTPS/SSE |
| TTS | Fun-CosyVoice3-0.5B | Candle (Metal); 음성 프롬프트 추출만 ONNX Runtime |

## 실행

```bash
cargo run --release
```

처음 실행하면 Hugging Face에서 모델(약 6 GB)을 받아 표준 HF 캐시(`~/.cache/huggingface`)에 저장합니다.
준비가 끝나면 `ready … open http://127.0.0.1:59000` 로그가 나오고, 그 주소를 브라우저로 열어 **대화 시작**을 누르면 됩니다.

- 마이크는 `localhost`/`127.0.0.1` 또는 https에서만 허용됩니다. 다른 기기에서 접속하려면 `LISTEN_HOST=0.0.0.0`과 https 프록시가 필요합니다.
- 스피커 소리가 마이크로 다시 들어가면 끼어들기(barge-in)로 오인될 수 있습니다. 헤드폰을 권장합니다.

## 설정 (`.env`)

필수: `LISTEN_PORT`, `ANTHROPIC_API_KEY`, `ANTHROPIC_LLM_MODEL`. 나머지는 [.env.example](.env.example) 참고.

지연 시간에 가장 큰 영향을 주는 값은 `VAD_MIN_SILENCE_MS`(말이 끝났다고 판단하기까지 기다리는 침묵, 기본 500 ms)입니다.
줄이면 더 빨리 답하지만 말 중간의 쉼에서 끊길 수 있습니다. 끊겨도 답을 들려주기 전에 다시 말을 이어가면 두 발화를 합쳐서 다시 처리합니다.

### 목소리 바꾸기

기본 목소리는 변환된 가중치에 포함된 참조 음성(중국어 화자)을 cross-lingual 모드로 씁니다.
원하는 목소리의 1–30초 WAV를 지정하면 그 목소리로 말합니다.

```
TTS_PROMPT_WAV="voices/me.wav"
TTS_PROMPT_TEXT="녹음한 문장을 정확히 받아쓴 텍스트"   # 있으면 zero-shot(더 자연스러움), 없으면 cross-lingual
```

처음 한 번 `campplus.onnx`/`speech_tokenizer_v3.onnx`(약 1 GB)를 받아 특징을 뽑고 `data/voices/`에 캐시합니다.

## 지연 시간을 줄이는 장치

- **TTS 양방향 스트리밍**: 공식 CosyVoice `inference_bistream`(텍스트 5 : 음성 15 토큰 교차)을 Rust로 이식했습니다. LLM이 단어를 내보내는 즉시 음성 토큰 생성을 시작합니다.
  텍스트가 아직 오지 않는 동안에는 대기 중인 프롬프트 접두부를 미리 LLM KV 캐시에 넣어 둡니다.
- **TTS 디코드 창(window)**: 공식 스트리밍은 청크마다 flow를 지금까지의 모든 토큰에 대해, HiFT를 지금까지의 모든 멜에 대해 다시 풀어서 말이 길어질수록 느려집니다(전체 비용이 제곱으로 증가).
  여기서는 flow가 화자 프롬프트 끝부분 + 직전 25토큰(이미 만든 멜을 프롬프트처럼 사용)만 보고,
  HiFT는 이어 붙일 지점 24프레임 앞부터만 디코드하되 하모닉 소스의 위상과 노이즈 위치를 이전 디코드에서 이어받아 이음매가 생기지 않게 했습니다.
  전체 재디코드와 비교해 HiFT 출력 SNR 28 dB(대부분 구간 45–65 dB), 클릭 없음.
- **재생 버퍼를 보는 청크 크기 조절(pacer)**: 청크마다 프롬프트·문맥 프레임에 대한 고정 비용이 있어 청크가 클수록 효율이 좋습니다.
  첫 청크(30토큰 = 1.2초)를 낸 뒤에는 이미 보낸 소리가 다 재생되기 전에 다음 청크를 만들 수 있는 한 토큰을 더 모으고, 그 직전에 내보냅니다.
  버퍼가 모자라도 손해 보는 작은 청크를 연달아 내지 않습니다.
- **혼합 정밀도**: 음성 토큰 LLM(Qwen2 0.5B)은 한 토큰씩 디코드하며 가중치 대역폭에 묶이므로 F16, flow(DiT)는 연산에 묶이고 F32 전용 fused 커널이 있으므로 F32.
  flow 스텝은 10 → 5(`TTS_FLOW_STEPS`).
- **STT**: Whisper 디코더를 KV 캐시와 fused SDPA로 다시 구현해 토큰당 한 번의 스텝만 계산합니다(1.8초 → 0.1초).
  30초 창 전체 대신 실제 음성 + 최소 3초 여백(창 최소 10초)만 인코딩합니다(1.05초 → 0.36초, `STT_AUDIO_CTX`).
  여백이 너무 짧으면 Whisper가 짧은 발화를 끝내지 못하고 반복하므로 이 최소값을 둡니다.
- **추측 STT**: 말이 멈추고 160 ms가 지나면 끝점 확정(500 ms)을 기다리지 않고 받아쓰기를 시작합니다.
  다시 말을 이어가면 그 결과는 버립니다. 그래서 끝점 확정 뒤 STT 대기는 보통 0–200 ms입니다.
- 시작할 때 STT/TTS를 한 번씩 돌려 Metal 커널을 미리 컴파일하고, Claude API에 짧은 요청을 보내 키·모델을 확인하면서 HTTPS 연결을 열어 둡니다.
- LLM은 기본으로 thinking을 끄고 `effort: low`로 호출합니다(`LLM_THINKING`, `LLM_EFFORT`로 변경).
  thinking을 끄는 방법은 모델마다 달라서(`disabled` / `between_tools` / 끌 수 없음), 시작할 때 모델이 받아들이는 방법을 찾아 씁니다.
- 각 턴마다 화면에 `음성 끝 → 첫 소리`, STT, LLM 첫 토큰 시간이 표시됩니다.

### 측정과 점검

```bash
# 받아쓰기만 (16 kHz WAV): 정확도와 속도 확인
cargo run --release -- transcribe input.wav

# 서버가 떠 있는 상태에서 WAV를 말하듯 흘려 보내고 지연·응답 음성 저장
cargo run --release --example ws_client -- input.wav reply.wav

# TTS 단독 (첫 소리, RTF, 재생 끊김)
cargo run --release --example tts_bench -- data/cosyvoice3 <prompt_features.safetensors> out.wav f16 5
```

## 구조

- [src/main.rs](src/main.rs) — 모델 준비, HTTP/WebSocket 서버
- [src/session.rs](src/session.rs) — 연결별 VAD → STT → LLM → TTS 파이프라인, 끼어들기
- [src/vad.rs](src/vad.rs) — Silero VAD와 발화 끝점 검출
- [src/stt.rs](src/stt.rs) — Whisper 로그 멜 + 그리디 디코딩
- [src/whisper.rs](src/whisper.rs) — KV 캐시를 쓰는 Whisper 인코더/디코더
- [src/llm.rs](src/llm.rs) — Claude SSE 스트리밍 클라이언트
- [src/tts.rs](src/tts.rs) — CosyVoice3 워커 스레드, 목소리 프롬프트
- [src/text.rs](src/text.rs) — LLM 출력 → 읽을 수 있는 텍스트 청크
- [crates/cosyvoice3](crates/cosyvoice3) — CosyVoice3 Candle 구현.
  [talechime-cosyvoice3](https://crates.io/crates/talechime-cosyvoice3) 0.1.1(Apache-2.0)을 가져와 bistream 경로(`llm.rs`의 `start_bistream`/`bistream_step`, `streaming.rs`의 `BistreamTts`, `pipeline.rs`의 `start_bistream`),
  디코드 창·pacer(`streaming.rs`), HiFT 위상 이어받기(`vocoder/source_module.rs`의 `SourceWindow`), 혼합 정밀도 로드(`CosyVoice3::load_mixed`)를 추가했습니다.
- [examples/ws_client.rs](examples/ws_client.rs) — WAV를 실시간으로 흘려 보내는 헤드리스 클라이언트(지연 측정)
- [examples/tts_bench.rs](examples/tts_bench.rs) — TTS 단독 벤치마크(첫 소리, RTF, 재생 끊김 시뮬레이션)
- [static/](static) — 브라우저 클라이언트(AudioWorklet 캡처/재생)

## 모델 출처와 라이선스

- CosyVoice3 가중치: [spensercai/CosyVoice3-0.5B-Candle](https://huggingface.co/spensercai/CosyVoice3-0.5B-Candle) (Apache-2.0, 원본 FunAudioLLM/Fun-CosyVoice3-0.5B-2512),
  HiFT·설정·토크나이저: [yexiyue/talechime-resources](https://huggingface.co/yexiyue/talechime-resources) `native/cosyvoice3-v3`
- Whisper: [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT)
- Silero VAD: [onnx-community/silero-vad](https://huggingface.co/onnx-community/silero-vad) (MIT)
