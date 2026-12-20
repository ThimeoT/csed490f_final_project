// Browser client: microphone -> 16 kHz float32 frames over WebSocket; shows captions, plays TTS audio.
// getUserMedia needs a secure context: open the page as http://localhost:8000
// (e.g. through `ssh -L 8000:localhost:8000 pi@<pi-ip>`) or over HTTPS.

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0][0];
    if (ch) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor('capture', Capture);`;

let ws, ctx, stream, playCtx, playHead = 0, pendingAudio = null;
const $ = (id) => document.getElementById(id);
const turns = {};

function setStatus(s) { $('status').textContent = s; }

// S3 only: is the cloud tier (Vast.ai) reachable from the Pi?
function showCloud(e) {
  const b = $('cloud');
  b.hidden = false;
  b.className = 'badge ' + (e.state === 'connected' ? 'on' : 'off');
  b.textContent = e.state === 'connected'
    ? `cloud: connected (${e.rtt_ms} ms)` : 'cloud: unavailable, edge only';
}

// Latencies measured on the Pi from the end of speech (VAD trigger), in seconds for the main ones
const sec = (ms) => (ms / 1000).toFixed(2) + ' s';
function showTiming(div, route, t) {
  const where = route.startsWith('cloud') ? route : 'edge (Raspberry Pi)';
  let main = `${where} · caption ${sec(t.caption_ms)}`;
  if (t.audio_ms !== undefined) main += ` · first audio ${sec(t.audio_ms)}`;
  const parts = [];
  if (t.queue_ms > 50) parts.push(`queue ${t.queue_ms}`);
  if (t.cloud_ms !== undefined) parts.push(`cloud ASR+MT ${t.cloud_ms}`);
  if (t.asr_ms !== undefined) {
    parts.push(t.enc_ms !== undefined ? `ASR ${t.asr_ms} (enc ${t.enc_ms} / dec ${t.dec_ms})` : `ASR ${t.asr_ms}`);
  }
  if (t.mt_ms !== undefined) parts.push(`MT ${t.mt_ms}`);
  if (t.tts_ms !== undefined) parts.push(`TTS ${t.tts_ms}`);
  div.querySelector('.tag').textContent = main;
  div.querySelector('.stages').textContent = parts.length ? parts.join(' · ') + ' ms' : '';
}

function onCaption(e) {
  const div = document.createElement('div');
  div.className = 'turn';
  div.innerHTML = `<div class="src"></div><div class="tgt"></div><div class="tag"></div><div class="stages"></div>`;
  div.querySelector('.src').textContent = `[${e.src_lang}] ${e.src_text}`;
  div.querySelector('.tgt').textContent = `[${e.tgt_lang}] ${e.tgt_text}`;
  div.dataset.route = e.route === 'cloud' ? `cloud (${e.reason})` : 'edge';
  showTiming(div, div.dataset.route, e.timing || {});
  $('log').prepend(div);
  turns[e.uid] = div;
  if (e.config) $('config').textContent = `config: ${e.config}`;
}

function onDone(e) {
  const div = turns[e.uid];
  if (div && e.timing) showTiming(div, div.dataset.route, e.timing);
  setStatus('listening');
}

function playPcm16(buf, sampleRate) {
  if (!$('speak').checked) return;
  playCtx = playCtx || new AudioContext();
  const i16 = new Int16Array(buf);
  const audio = playCtx.createBuffer(1, i16.length, sampleRate);
  const f32 = audio.getChannelData(0);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const src = playCtx.createBufferSource();
  src.buffer = audio;
  src.connect(playCtx.destination);
  playHead = Math.max(playHead, playCtx.currentTime);  // queue chunks back to back
  src.start(playHead);
  playHead += audio.duration;
}

async function start() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onmessage = (m) => {
    if (typeof m.data === 'string') {
      const e = JSON.parse(m.data);
      if (e.type === 'caption') onCaption(e);
      else if (e.type === 'audio') pendingAudio = e;
      else if (e.type === 'busy') setStatus('busy: last sentence dropped, please wait');
      else if (e.type === 'done') onDone(e);
      else if (e.type === 'cloud') showCloud(e);
    } else if (pendingAudio) {
      playPcm16(m.data, pendingAudio.sample_rate);
      pendingAudio = null;
    }
  };
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  sendLang();

  stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  ctx = new AudioContext({ sampleRate: 16000 });  // the browser resamples the mic to 16 kHz
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' })));
  const node = new AudioWorkletNode(ctx, 'capture');
  node.port.onmessage = (m) => { if (ws.readyState === 1) ws.send(m.data.buffer); };
  ctx.createMediaStreamSource(stream).connect(node);
  setStatus('listening');
  $('toggle').textContent = 'Stop';
}

function stop() {
  stream?.getTracks().forEach((t) => t.stop());
  ctx?.close();
  ws?.close();
  setStatus('idle');
  $('toggle').textContent = 'Start';
}

$('toggle').onclick = () => ($('toggle').textContent === 'Start' ? start().catch((e) => setStatus(e)) : stop());

// spoken language: "auto" (Whisper detects EN or KO) or forced; can be changed while running
function sendLang() {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'lang', value: document.getElementById('lang').value }));
}
document.getElementById('lang').addEventListener('change', sendLang);
