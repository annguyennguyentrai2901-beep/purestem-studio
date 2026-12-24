(function () {
  'use strict';

  const DSP = window.PureStemDSP;
  const LYRICS = window.PureStemLyrics;
  const CFG_KEY = 'purestem_studio_cfg_v1';

  let audioCtx = null;
  let analyser = null;
  let rafId = null;

  const state = {
    activeTab: 'import',
    sourceMode: 'file', // 'file' | 'youtube'
    aiConnected: false,
    aiServerUrl: '',
    aiModel: 'bs_roformer',
    aiResidual: true,
    bitDepth: 24,
    localEngine: 'browser-ai', // 'browser-ai' | 'dsp'
    browserAiModel: 'UVR_MDXNET_1_9703',
    aiDeBleed: true,
    dspMode: 'pro', // 'pro' | 'ultra' | 'gentle'
    dspStrength: 1.0,
    dspBassHz: 145,

    // Loaded audio state
    trackName: '',
    engineUsed: 'AI UVR5',
    lastFileBlob: null,
    pureBeatBuffer: null,
    originalBuffer: null,
    stems: null,          // Base stems: { vocal, drums, bass, other }
    renderedStems: null,  // Pitch/Tempo processed stems (or reference to stems when pitch=0 & tempo=1)
    duration: 0,
    sampleRate: 44100,
    bpm: null,
    keyObj: null,

    // Playback state
    isPlaying: false,
    playStartCtxTime: 0,
    playOffsetSec: 0,
    activeSources: {},
    gainNodes: {},
    stereoNodes: null,
    micPlaybackNode: null,

    // Mixer gains (0..1.5)
    gains: { vocal: 0, drums: 1, bass: 1, other: 1 },
    muted: { vocal: false, drums: false, bass: false, other: false },
    solo: null,
    stereoWidth: 1.0,

    // Pitch & Tempo
    pitchSemitones: 0,
    tempoRatio: 1.0,

    // A-B Loop / Trim
    loopA: null,
    loopB: null,
    loopEnabled: false,

    // Waveform cache
    wavePeaksBeat: null,
    wavePeaksVocal: null,

    // Live Karaoke Lyrics
    lyrics: [],
    lyricSynced: false,
    lyricTitle: '',
    lyricOffsetSec: 0,

    // Mic Recording & Smart Voice AI Studio
    recMode: 'auto', // 'auto' | 'manual'
    aiVocalStyle: 'studio', // 'natural' | 'studio' | 'stage'
    abCompareRaw: false,
    voiceProfile: null,
    isRecording: false,
    mediaRecorder: null,
    micStream: null,
    micAnalyser: null,
    micChunks: [],
    micBuffer: null,
    micProcessedBuffer: null,
    micStartSec: 0,
    micGain: 1.0,
    reverbAmount: 0.26,
    manualVocal: {
      warmthDb: 1.5,
      clarityDb: 2.5,
      compAmount: 0.50,
      delayMix: 0.08
    },
    micOffsetMs: 0,
    recStartTime: 0,
    recTimerInterval: null,
    reverbImpulse: null
  };

  let toastTimer = null;

  function showToast(msg) {
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
  }

  function loadCfg() {
    try {
      const saved = JSON.parse(localStorage.getItem(CFG_KEY) || '{}');
      if (saved.aiServerUrl) state.aiServerUrl = saved.aiServerUrl;
      if (saved.aiModel) state.aiModel = saved.aiModel;
      if (typeof saved.aiResidual === 'boolean') state.aiResidual = saved.aiResidual;
      if (saved.bitDepth) state.bitDepth = saved.bitDepth;
    } catch {
      // ignore
    }
  }

  function saveCfg() {
    try {
      localStorage.setItem(CFG_KEY, JSON.stringify({
        aiServerUrl: state.aiServerUrl,
        aiModel: state.aiModel,
        aiResidual: state.aiResidual,
        bitDepth: state.bitDepth
      }));
    } catch {
      // ignore
    }
  }

  function ensureAudioCtx() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.78;
      analyser.connect(audioCtx.destination);
      state.reverbImpulse = DSP.createReverbImpulse(audioCtx);
    }
    if (audioCtx.state === 'suspended') {
      audioCtx.resume();
    }
    return audioCtx;
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const d = Math.floor((sec % 1) * 10);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${d}`;
  }

  function setProgress(visible, label = '', pct = 0) {
    const box = document.getElementById('progress-box');
    const lbl = document.getElementById('progress-label');
    const pctEl = document.getElementById('progress-pct');
    const fill = document.getElementById('progress-fill');
    if (!box) return;
    box.classList.toggle('visible', visible);
    if (lbl) lbl.textContent = label;
    if (pctEl) pctEl.textContent = `${pct}%`;
    if (fill) fill.style.width = `${pct}%`;
  }

  function setImportAlert(msg = '', isWarning = false) {
    const el = document.getElementById('import-alert');
    if (!el) return;
    if (!msg) {
      el.style.display = 'none';
      el.textContent = '';
      return;
    }
    el.style.display = 'block';
    el.style.background = isWarning ? 'rgba(229, 154, 56, 0.14)' : 'rgba(232, 93, 74, 0.14)';
    el.style.borderColor = isWarning ? 'rgba(229, 154, 56, 0.45)' : 'rgba(232, 93, 74, 0.45)';
    el.textContent = msg;
  }

  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${tab}`));
    document.querySelectorAll('.nav-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
    if (tab === 'studio') drawWaveform();
    if (tab === 'studio' || tab === 'record') {
      syncKaraokeStages(getCurrentPlayheadSec());
    }
  }

  function updateEngineUI() {
    const dot = document.getElementById('engine-dot');
    const text = document.getElementById('engine-pill-text');
    const badge = document.getElementById('ai-badge');
    const hint = document.getElementById('yt-server-hint');
    const localTag = document.getElementById('local-engine-tag');
    if (state.aiConnected) {
      dot?.classList.add('ai');
      if (text) text.textContent = 'AI GPU ON';
      if (badge) { badge.textContent = 'Đã kết nối GPU/AI'; badge.className = 'tag emerald'; }
      if (hint) hint.style.display = 'none';
    } else if (state.localEngine === 'browser-ai') {
      dot?.classList.add('ai');
      if (text) text.textContent = 'AI UVR5';
      if (badge) { badge.textContent = 'Chưa kết nối'; badge.className = 'tag'; }
      if (hint) hint.style.display = 'flex';
    } else {
      dot?.classList.remove('ai');
      if (text) text.textContent = 'DSP Nhanh';
      if (badge) { badge.textContent = 'Chưa kết nối'; badge.className = 'tag'; }
      if (hint) hint.style.display = 'flex';
    }
    if (localTag) {
      localTag.textContent = state.localEngine === 'browser-ai' ? 'Mạng Nơ-ron UVR5' : 'Pro Center Cancel';
      localTag.className = state.localEngine === 'browser-ai' ? 'tag emerald' : 'tag amber';
    }
  }

  function getActiveStems() {
    return state.renderedStems || state.stems;
  }

  function computeEffectiveGain(stemKey) {
    if (state.solo && state.solo !== stemKey) return 0;
    if (state.muted[stemKey]) return 0;
    return state.gains[stemKey];
  }

  function updateMetadataUI() {
    const stems = getActiveStems();
    const curDur = stems && stems.other ? stems.other.duration : 0;
    state.duration = curDur;

    const titleEl = document.getElementById('studio-song-title');
    const hdrEl = document.getElementById('header-track-label');
    const srcTag = document.getElementById('studio-source-tag');
    if (titleEl) titleEl.textContent = state.trackName || 'Chưa tải bài nhạc';
    if (hdrEl) hdrEl.textContent = state.trackName ? `${state.trackName} • ${Math.round(state.sampleRate / 100) / 10}kHz` : 'v5.1 • AI Nhanh 5× & Sạch Giọng';
    if (srcTag) {
      srcTag.textContent = state.engineUsed;
      srcTag.className = state.engineUsed.includes('AI') ? 'tag emerald' : 'tag amber';
    }

    const effBpm = state.bpm ? Math.round(state.bpm * state.tempoRatio) : null;
    const origKey = state.keyObj ? state.keyObj.label : '—';
    const shiftedKey = state.keyObj ? DSP.transposeKey(state.keyObj, state.pitchSemitones) : '—';

    document.getElementById('meta-bpm').textContent = effBpm ? `${effBpm}` : '—';
    document.getElementById('meta-key').textContent = state.pitchSemitones !== 0 && state.keyObj ? `${origKey}→${shiftedKey}` : origKey;
    document.getElementById('meta-sr').textContent = state.sampleRate ? `${(state.sampleRate / 1000).toFixed(1)}k` : '—';
    document.getElementById('meta-mode').textContent = `${state.bitDepth}-bit`;
    document.getElementById('time-total').textContent = fmtTime(curDur);

    document.getElementById('pitch-readout').textContent = `${state.pitchSemitones > 0 ? '+' : ''}${state.pitchSemitones} nửa cung`;
    document.getElementById('pitch-key-preview').textContent = state.keyObj
      ? `Tone gốc: ${origKey} → Sau đổi: ${shiftedKey}`
      : 'Tải bài nhạc để nhận diện Tone tự động';

    document.getElementById('tempo-readout').textContent = `${state.tempoRatio.toFixed(2)}×`;
    document.getElementById('tempo-bpm-preview').textContent = state.bpm
      ? `BPM gốc: ${state.bpm} → Sau chỉnh: ${effBpm} BPM`
      : 'Tải bài nhạc để nhận diện BPM tự động';

    const loopTxt = document.getElementById('loop-status-text');
    if (loopTxt) {
      if (state.loopA !== null && state.loopB !== null) {
        loopTxt.textContent = `${state.loopEnabled ? '🔁 LOOP ' : 'A–B '}${fmtTime(state.loopA)} – ${fmtTime(state.loopB)}`;
      } else if (state.loopA !== null) {
        loopTxt.textContent = `A: ${fmtTime(state.loopA)} → Chọn B`;
      } else {
        loopTxt.textContent = '';
      }
    }

    document.getElementById('btn-loop-toggle')?.classList.toggle('active', state.loopEnabled);
    document.getElementById('btn-set-a')?.classList.toggle('active', state.loopA !== null);
    document.getElementById('btn-set-b')?.classList.toggle('active', state.loopB !== null);

    const hasSource = Boolean(state.lastFileBlob || state.originalBuffer);
    const reproDsp = document.getElementById('reprocess-dsp-btn');
    if (reproDsp) reproDsp.disabled = !hasSource;
    const reproAi = document.getElementById('reprocess-ai-btn');
    if (reproAi) reproAi.disabled = !hasSource;

    // Reflect 2-stem low-RAM iPhone mode cleanly on Drums/Bass rows
    const twoStemMode = Boolean(stems && !stems.drums && !stems.bass);
    const drumsRow = document.getElementById('stem-row-drums');
    const bassRow = document.getElementById('stem-row-bass');
    const otherLbl = document.getElementById('stem-label-other');
    if (drumsRow) drumsRow.style.display = twoStemMode ? 'none' : '';
    if (bassRow) bassRow.style.display = twoStemMode ? 'none' : '';
    if (otherLbl) otherLbl.textContent = twoStemMode ? 'Nhạc nền / Beat tổng (Full Stereo)' : 'Nhạc cụ & Hòa âm (Other)';
  }

  function buildWaveformCache() {
    const stems = getActiveStems();
    if (!stems || !stems.other) return;
    const bins = 180;
    const vData = stems.vocal ? stems.vocal.getChannelData(0) : null;
    const oData = stems.other.getChannelData(0);
    const bData = stems.bass ? stems.bass.getChannelData(0) : null;
    const dData = stems.drums ? stems.drums.getChannelData(0) : null;
    const totalLen = oData.length;
    const step = Math.max(1, Math.floor(totalLen / bins));

    const beatPeaks = new Float32Array(bins);
    const vocalPeaks = new Float32Array(bins);

    for (let i = 0; i < bins; i++) {
      let maxB = 0;
      let maxV = 0;
      const start = i * step;
      const stride = Math.max(1, Math.floor(step / 64));
      for (let j = 0; j < step; j += stride) {
        const idx = start + j;
        if (idx >= totalLen) break;
        const bv = Math.abs(oData[idx] + (bData ? bData[idx] : 0) + (dData ? dData[idx] : 0));
        const vv = vData && idx < vData.length ? Math.abs(vData[idx]) : 0;
        if (bv > maxB) maxB = bv;
        if (vv > maxV) maxV = vv;
      }
      beatPeaks[i] = Math.min(1, maxB);
      vocalPeaks[i] = Math.min(1, maxV);
    }

    state.wavePeaksBeat = beatPeaks;
    state.wavePeaksVocal = vocalPeaks;
  }

  function getCurrentPlayheadSec() {
    if (!state.isPlaying || !audioCtx) return state.playOffsetSec;
    const elapsed = audioCtx.currentTime - state.playStartCtxTime;
    let pos = state.playOffsetSec + elapsed;
    if (state.loopEnabled && state.loopA !== null && state.loopB !== null && state.loopB > state.loopA) {
      const span = state.loopB - state.loopA;
      if (pos >= state.loopB) {
        pos = state.loopA + ((pos - state.loopA) % span);
      }
    }
    return Math.min(state.duration, Math.max(0, pos));
  }

  function drawWaveform() {
    const canvas = document.getElementById('waveform-canvas');
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(280, Math.round(rect.width || 420));
    const h = 112;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Subtle center axis
    ctx.strokeStyle = 'rgba(255,255,255,0.07)';
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    if (!state.wavePeaksBeat || !state.duration) {
      ctx.fillStyle = '#707784';
      ctx.font = '600 12px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Chọn bài nhạc hoặc bấm "Thử bài nhạc mẫu" ở tab Nhập nhạc', w / 2, h / 2 + 4);
      return;
    }

    // Draw A-B Loop highlight region
    if (state.loopA !== null && state.loopB !== null && state.loopB > state.loopA) {
      const ax = (state.loopA / state.duration) * w;
      const bx = (state.loopB / state.duration) * w;
      ctx.fillStyle = state.loopEnabled ? 'rgba(46, 196, 134, 0.16)' : 'rgba(229, 154, 56, 0.12)';
      ctx.fillRect(ax, 0, bx - ax, h);
      ctx.fillStyle = state.loopEnabled ? '#2EC486' : '#E59A38';
      ctx.fillRect(ax, 0, 2, h);
      ctx.fillRect(bx - 2, 0, 2, h);
    }

    const bins = state.wavePeaksBeat.length;
    const barW = w / bins;
    const posSec = getCurrentPlayheadSec();
    const playFrac = state.duration > 0 ? posSec / state.duration : 0;
    const showVocal = computeEffectiveGain('vocal') > 0.02;

    for (let i = 0; i < bins; i++) {
      const x = i * barW;
      const passed = i / bins <= playFrac;
      const bh = Math.max(2, state.wavePeaksBeat[i] * (h * 0.44));
      ctx.fillStyle = passed ? '#E59A38' : 'rgba(229, 154, 56, 0.36)';
      ctx.fillRect(x, h / 2 - bh, Math.max(1.4, barW - 1), bh * 2);

      if (showVocal) {
        const vh = Math.max(1, state.wavePeaksVocal[i] * (h * 0.32));
        ctx.fillStyle = passed ? 'rgba(232, 93, 74, 0.85)' : 'rgba(232, 93, 74, 0.35)';
        ctx.fillRect(x, h / 2 - vh, Math.max(1.4, barW - 1), vh * 2);
      }
    }

    // Playhead cursor
    const px = playFrac * w;
    ctx.fillStyle = '#F3F4F6';
    ctx.fillRect(px - 1, 0, 2, h);
  }

  function drawSpectrum() {
    const canvas = document.getElementById('spectrum-canvas');
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(280, Math.round(rect.width || 420));
    const h = 36;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (!analyser || !state.isPlaying) {
      ctx.fillStyle = 'rgba(255,255,255,0.06)';
      for (let i = 0; i < 40; i++) {
        ctx.fillRect(i * (w / 40), h - 3, Math.max(2, w / 40 - 2), 3);
      }
      return;
    }

    const bins = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(bins);
    const count = 48;
    const bw = w / count;
    for (let i = 0; i < count; i++) {
      const val = bins[i] / 255;
      const bh = Math.max(2, val * (h - 2));
      ctx.fillStyle = val > 0.78 ? '#E85D4A' : val > 0.45 ? '#E59A38' : '#2EC486';
      ctx.fillRect(i * bw, h - bh, Math.max(2, bw - 2), bh);
    }
  }

  function stopPlayback(resetOffset = false) {
    Object.values(state.activeSources).forEach((src) => {
      try { src.stop(); src.disconnect(); } catch {}
    });
    state.activeSources = {};
    if (state.micPlaybackNode) {
      try { state.micPlaybackNode.stop(); state.micPlaybackNode.disconnect(); } catch {}
      state.micPlaybackNode = null;
    }
    if (state.isPlaying) {
      state.playOffsetSec = resetOffset ? 0 : getCurrentPlayheadSec();
    } else if (resetOffset) {
      state.playOffsetSec = 0;
    }
    state.isPlaying = false;
    cancelAnimationFrame(rafId);
    updatePlayIcon();
    drawWaveform();
    drawSpectrum();
    syncKaraokeStages(state.playOffsetSec);
    document.getElementById('time-current').textContent = fmtTime(state.playOffsetSec);
  }

  function updatePlayIcon() {
    const icon = document.getElementById('play-icon');
    if (!icon) return;
    if (state.isPlaying) {
      icon.innerHTML = '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>';
    } else {
      icon.innerHTML = '<polygon points="7 4 20 12 7 20 7 4"/>';
    }
  }

  function createStereoWidthChain(ctx) {
    // True Mid-Side stereo width matrix using ChannelSplitter + ChannelMerger
    const input = ctx.createGain();
    const splitter = ctx.createChannelSplitter(2);
    const merger = ctx.createChannelMerger(2);

    const midL = ctx.createGain(); midL.gain.value = 0.5;
    const midR = ctx.createGain(); midR.gain.value = 0.5;
    const sideL = ctx.createGain(); sideL.gain.value = 0.5 * state.stereoWidth;
    const sideR = ctx.createGain(); sideR.gain.value = -0.5 * state.stereoWidth;
    const sideInv = ctx.createGain(); sideInv.gain.value = -1;

    input.connect(splitter);
    // Mid sum -> both L & R
    splitter.connect(midL, 0);
    splitter.connect(midR, 1);
    midL.connect(merger, 0, 0);
    midR.connect(merger, 0, 0);
    midL.connect(merger, 0, 1);
    midR.connect(merger, 0, 1);

    // Side = (L - R) * 0.5 * width -> +Side to L, -Side to R
    splitter.connect(sideL, 0);
    splitter.connect(sideR, 1);
    sideL.connect(merger, 0, 0);
    sideR.connect(merger, 0, 0);
    sideL.connect(sideInv);
    sideR.connect(sideInv);
    sideInv.connect(merger, 0, 1);

    merger.connect(analyser);
    return { input, sideL, sideR };
  }

  function startPlayback(fromSec = null, includeMic = true) {
    const stems = getActiveStems();
    if (!stems) {
      showToast('Hãy chọn bài nhạc hoặc bấm "Thử bài nhạc mẫu" trước nhé');
      return;
    }
    const ctx = ensureAudioCtx();
    stopPlayback(false);

    let offset = fromSec !== null ? fromSec : state.playOffsetSec;
    if (offset >= state.duration - 0.05) offset = 0;
    if (state.loopEnabled && state.loopA !== null && state.loopB !== null && state.loopB > state.loopA) {
      if (offset < state.loopA || offset >= state.loopB) offset = state.loopA;
    }

    const stereoBus = createStereoWidthChain(ctx);
    state.stereoNodes = stereoBus;
    state.gainNodes = {};
    state.activeSources = {};

    const keys = ['vocal', 'drums', 'bass', 'other'];
    const useLoop = state.loopEnabled && state.loopA !== null && state.loopB !== null && state.loopB > state.loopA;

    keys.forEach((k) => {
      if (!stems[k]) return;
      const src = ctx.createBufferSource();
      src.buffer = stems[k];
      if (useLoop) {
        src.loop = true;
        src.loopStart = state.loopA;
        src.loopEnd = state.loopB;
      }
      const g = ctx.createGain();
      g.gain.value = computeEffectiveGain(k);
      src.connect(g);
      g.connect(stereoBus.input);
      src.start(0, offset);
      state.activeSources[k] = src;
      state.gainNodes[k] = g;
    });

    // Attach recorded vocal track (AI Mastered or Raw Mic for A/B compare)
    if (includeMic && state.micBuffer && !state.isRecording) {
      const useMaster = !state.abCompareRaw && Boolean(state.micProcessedBuffer);
      const micBuf = useMaster ? state.micProcessedBuffer : state.micBuffer;
      const mSrc = ctx.createBufferSource();
      mSrc.buffer = micBuf;
      const mGain = ctx.createGain();
      // In Auto AI mode, autoGain is already mastered inside micProcessedBuffer; in Manual/Raw use state.micGain
      mGain.gain.value = (useMaster && state.recMode === 'auto') ? 1.0 : state.micGain;
      mSrc.connect(mGain);
      mGain.connect(analyser);

      const relSec = (offset - state.micStartSec) + (state.micOffsetMs / 1000);
      if (relSec >= 0) {
        if (relSec < micBuf.duration) {
          mSrc.start(ctx.currentTime, relSec);
          state.micPlaybackNode = mSrc;
        }
      } else {
        // Playhead started before where recording began -> schedule vocal cleanly at the exact moment!
        const delaySec = -relSec;
        mSrc.start(ctx.currentTime + delaySec, 0);
        state.micPlaybackNode = mSrc;
      }
    }

    state.playStartCtxTime = ctx.currentTime;
    state.playOffsetSec = offset;
    state.isPlaying = true;
    updatePlayIcon();
    syncKaraokeStages(offset);

    const tick = () => {
      if (!state.isPlaying) return;
      const cur = getCurrentPlayheadSec();
      document.getElementById('time-current').textContent = fmtTime(cur);
      drawWaveform();
      drawSpectrum();
      syncKaraokeStages(cur);

      if (!useLoop && cur >= state.duration - 0.04) {
        stopPlayback(true);
        return;
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  }

  /* ============================================================================
   * LIVE KARAOKE LYRICS SYNC & LRCLIB AUTO-FETCH
   * ============================================================================ */
  function syncKaraokeStages(playheadSec) {
    if (!LYRICS) return;
    const songSec = (playheadSec * (state.tempoRatio || 1.0)) + (state.lyricOffsetSec || 0);
    LYRICS.updateStageTime(
      document.getElementById('mixer-karaoke-stage'),
      state.lyrics,
      songSec,
      document.getElementById('mixer-karaoke-countdown')
    );
    LYRICS.updateStageTime(
      document.getElementById('rec-karaoke-stage'),
      state.lyrics,
      songSec,
      document.getElementById('rec-karaoke-countdown')
    );
  }

  function updateLyricOffsetUI() {
    const label = `${state.lyricOffsetSec >= 0 ? '+' : ''}${state.lyricOffsetSec.toFixed(1)}s`;
    const el1 = document.getElementById('lyric-offset-val');
    const el2 = document.getElementById('rec-lyric-offset-val');
    if (el1) el1.textContent = label;
    if (el2) el2.textContent = label;
    syncKaraokeStages(getCurrentPlayheadSec());
  }

  function seekToLyricTime(lyricTimeSec) {
    if (!state.duration) return;
    const rawTarget = (lyricTimeSec - (state.lyricOffsetSec || 0)) / (state.tempoRatio || 1.0);
    const target = Math.max(0, Math.min(state.duration - 0.1, rawTarget));
    if (state.isPlaying) {
      startPlayback(target, !state.isRecording);
    } else {
      state.playOffsetSec = target;
      drawWaveform();
      document.getElementById('time-current').textContent = fmtTime(target);
      syncKaraokeStages(target);
    }
  }

  function setLoadedLyrics(lrcText, titleLabel = '', isSyncedHint = null) {
    if (!LYRICS) return;
    const parsed = LYRICS.parseLRC(lrcText, state.duration || 180);
    state.lyrics = parsed.lines;
    state.lyricSynced = isSyncedHint !== null ? isSyncedHint : parsed.synced;
    state.lyricTitle = titleLabel;
    state.lyricOffsetSec = 0;

    LYRICS.mountStageLines(document.getElementById('mixer-karaoke-stage'), state.lyrics, seekToLyricTime);
    LYRICS.mountStageLines(document.getElementById('rec-karaoke-stage'), state.lyrics, seekToLyricTime);

    const tagText = state.lyrics.length === 0
      ? 'Chưa có lời'
      : (parsed.synced ? 'Khớp giây ✓' : 'Tự chạy lời');
    const tagClass = state.lyrics.length === 0
      ? 'tag'
      : (parsed.synced ? 'tag emerald' : 'tag amber');

    const t1 = document.getElementById('lyric-sync-tag');
    const t2 = document.getElementById('rec-lyric-tag');
    if (t1) { t1.textContent = tagText; t1.className = tagClass; }
    if (t2) { t2.textContent = tagText; t2.className = tagClass; }

    updateLyricOffsetUI();
  }

  async function runLyricsSearch(query, autoPickFirst = false) {
    if (!LYRICS) return;
    const q = (query || '').trim();
    const listEl = document.getElementById('lyric-results-list');
    const t1 = document.getElementById('lyric-sync-tag');
    const t2 = document.getElementById('rec-lyric-tag');

    if (!q) {
      if (!autoPickFirst) showToast('Nhập tên bài hát để tìm lời Karaoke');
      return;
    }

    if (t1) { t1.textContent = 'Đang tìm lời...'; t1.className = 'tag amber'; }
    if (t2) { t2.textContent = 'Đang tìm lời...'; t2.className = 'tag amber'; }

    try {
      const results = await LYRICS.searchLRCLIB(q, state.duration || 0);
      if (results.length === 0) {
        if (!autoPickFirst) {
          showToast('Không tìm thấy lời — thử gõ ngắn gọn tên bài hát hoặc bấm "Dán lời"');
          if (listEl) { listEl.innerHTML = ''; listEl.classList.remove('open'); }
        }
        if (state.lyrics.length === 0) {
          if (t1) { t1.textContent = 'Nhập tên để tìm'; t1.className = 'tag'; }
          if (t2) { t2.textContent = 'Nhập tên để tìm'; t2.className = 'tag'; }
        }
        return;
      }

      if (autoPickFirst) {
        const best = results[0];
        const lrc = best.syncedLyrics || best.plainLyrics || '';
        setLoadedLyrics(lrc, `${best.trackName} — ${best.artistName}`);
        if (listEl) { listEl.innerHTML = ''; listEl.classList.remove('open'); }
        return;
      }

      // Render picker list so user chooses exact song version
      if (listEl) {
        listEl.innerHTML = '';
        results.forEach((item) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'lyric-result-item';
          const durStr = item.duration ? fmtTime(item.duration).slice(0, 5) : '--:--';
          const hasSync = Boolean(item.syncedLyrics && item.syncedLyrics.trim());
          btn.innerHTML = `
            <div style="min-width:0;flex:1;">
              <div style="font-size:12.5px;font-weight:700;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"></div>
              <div style="font-size:11px;color:var(--ink-secondary);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;"></div>
            </div>
            <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
              <span class="mono" style="font-size:11px;color:var(--ink-muted);">${durStr}</span>
              <span class="tag ${hasSync ? 'emerald' : 'amber'}">${hasSync ? 'Khớp giây' : 'Lời chữ'}</span>
            </div>
          `;
          btn.children[0].children[0].textContent = item.trackName || q;
          btn.children[0].children[1].textContent = item.artistName || 'Không rõ ca sĩ';
          btn.addEventListener('click', () => {
            setLoadedLyrics(item.syncedLyrics || item.plainLyrics || '', `${item.trackName} — ${item.artistName}`);
            listEl.classList.remove('open');
            showToast(`Đã nạp lời Karaoke: ${item.trackName}`);
          });
          listEl.appendChild(btn);
        });
        listEl.classList.add('open');
      }
    } catch {
      if (!autoPickFirst) showToast('Lỗi mạng khi tìm lời — bạn có thể bấm "Dán lời" thủ công');
      if (state.lyrics.length === 0) {
        if (t1) { t1.textContent = 'Chưa có lời'; t1.className = 'tag'; }
        if (t2) { t2.textContent = 'Chưa có lời'; t2.className = 'tag'; }
      }
    }
  }

  function autoLoadLyricsForTrack(trackName, durationSec) {
    if (!LYRICS) return;
    const inp = document.getElementById('lyric-search-input');
    const listEl = document.getElementById('lyric-results-list');
    if (listEl) { listEl.innerHTML = ''; listEl.classList.remove('open'); }

    if (trackName && trackName.includes('Bình An Ballad')) {
      if (inp) inp.value = 'Bình An Ballad';
      setLoadedLyrics(LYRICS.DEMO_LRC, 'Bình An Ballad (Demo)', true);
      return;
    }

    const cleaned = LYRICS.cleanQueryFromFilename(trackName);
    if (inp) inp.value = cleaned;
    setLoadedLyrics('', '');
    if (cleaned && cleaned.length >= 2) {
      runLyricsSearch(cleaned, true);
    } else {
      const t1 = document.getElementById('lyric-sync-tag');
      const t2 = document.getElementById('rec-lyric-tag');
      if (t1) { t1.textContent = 'Gõ tên bài để tìm'; t1.className = 'tag amber'; }
      if (t2) { t2.textContent = 'Gõ tên bài để tìm'; t2.className = 'tag amber'; }
    }
    void durationSec;
  }

  function updateLiveMixerGains() {
    ['vocal', 'drums', 'bass', 'other'].forEach((k) => {
      const g = computeEffectiveGain(k);
      if (state.gainNodes[k] && audioCtx) {
        state.gainNodes[k].gain.setTargetAtTime(g, audioCtx.currentTime, 0.02);
      }
      document.getElementById(`val-${k}`).textContent = `${Math.round(state.gains[k] * 100)}%`;
      document.querySelector(`[data-mute="${k}"]`)?.classList.toggle('on', state.muted[k]);
      document.querySelector(`[data-solo="${k}"]`)?.classList.toggle('on', state.solo === k);
    });
    if (state.stereoNodes && audioCtx) {
      state.stereoNodes.sideL.gain.setTargetAtTime(0.5 * state.stereoWidth, audioCtx.currentTime, 0.02);
      state.stereoNodes.sideR.gain.setTargetAtTime(-0.5 * state.stereoWidth, audioCtx.currentTime, 0.02);
    }
    document.getElementById('val-stereo').textContent = `${Math.round(state.stereoWidth * 100)}%`;
    drawWaveform();
  }

  function applyPreset(name) {
    state.solo = null;
    state.muted = { vocal: false, drums: false, bass: false, other: false };
    if (name === 'beat') state.gains = { vocal: 0, drums: 1, bass: 1, other: 1 };
    else if (name === 'karaoke') state.gains = { vocal: 0.18, drums: 1, bass: 1, other: 1 };
    else if (name === 'vocal') state.gains = { vocal: 1, drums: 0, bass: 0, other: 0 };
    else if (name === 'original') state.gains = { vocal: 1, drums: 1, bass: 1, other: 1 };

    ['vocal', 'drums', 'bass', 'other'].forEach((k) => {
      const sl = document.getElementById(`fader-${k}`);
      if (sl) sl.value = Math.round(state.gains[k] * 100);
    });
    document.querySelectorAll('[data-preset]').forEach((b) => b.classList.toggle('active', b.dataset.preset === name));
    updateLiveMixerGains();
  }

  async function finalizeLoadedStems(stems, originalBuf, name, engineLabel) {
    const refBuf = originalBuf || stems.other || stems.vocal;
    state.originalBuffer = originalBuf;
    state.stems = stems;
    state.renderedStems = stems;
    state.trackName = name;
    state.engineUsed = engineLabel;
    state.sampleRate = refBuf.sampleRate;
    state.pitchSemitones = 0;
    state.tempoRatio = 1.0;
    state.loopA = null;
    state.loopB = null;
    state.loopEnabled = false;
    state.playOffsetSec = 0;

    document.getElementById('pitch-slider').value = 0;
    document.getElementById('tempo-slider').value = 100;

    state.bpm = DSP.detectBPM(refBuf);
    state.keyObj = DSP.detectKey(refBuf);
    buildWaveformCache();
    applyPreset('beat');
    updateMetadataUI();
    autoLoadLyricsForTrack(name, refBuf.duration);
    const boostBar = document.getElementById('mixer-clean-boost');
    if (boostBar) {
      const isAi = engineLabel.includes('AI');
      const boostLbl = document.getElementById('mixer-boost-label');
      const btnExtra = document.getElementById('btn-extra-debleed');
      const btnQuickAi = document.getElementById('btn-quick-ai');
      const btnQuickUltra = document.getElementById('btn-quick-ultra');
      boostBar.style.display = 'flex';
      if (isAi) {
        if (boostLbl) boostLbl.textContent = 'Còn lẫn chút giọng bè/vang?';
        if (btnExtra) btnExtra.style.display = 'inline-flex';
        if (btnQuickAi) btnQuickAi.style.display = 'none';
        if (btnQuickUltra) btnQuickUltra.style.display = 'none';
      } else {
        if (boostLbl) boostLbl.textContent = 'Vẫn dính giọng ca sĩ?';
        if (btnExtra) btnExtra.style.display = 'none';
        if (btnQuickAi) btnQuickAi.style.display = 'inline-flex';
        if (btnQuickUltra) btnQuickUltra.style.display = 'inline-flex';
      }
    }
    setProgress(false);
    switchTab('studio');
    showToast(`Đã tách xong “${name}” (${state.bpm} BPM • ${state.keyObj.label})`);
  }

  // Offline STFT Separation Pipeline
  async function processBufferOffline(audioBuf, trackName) {
    const ctx = ensureAudioCtx();
    stopPlayback(true);
    const modeNames = { pro: 'Sạch chuẩn', ultra: 'Siêu sạch', gentle: 'Mềm mại' };
    setProgress(true, `Đang tách sạch giọng hát (${modeNames[state.dspMode] || 'Pro'})...`, 5);

    const stems = await DSP.separateStemsOffline(
      ctx,
      audioBuf,
      { mode: state.dspMode, vocalStrength: state.dspStrength, bassCutoffHz: state.dspBassHz },
      (pct) => setProgress(true, 'Đang triệt giọng giữa & giữ nguyên Bass/Stereo...', pct)
    );

    await finalizeLoadedStems(stems, audioBuf, trackName, `Offline ${modeNames[state.dspMode] || 'Pro'}`);
  }

  // AI Backend Separation (File or YouTube URL)
  async function pollAIJob(jobId, fallbackName) {
    const base = state.aiServerUrl.replace(/\/+$/, '');
    while (true) {
      const res = await fetch(`${base}/api/jobs/${jobId}`);
      if (!res.ok) throw new Error('Không đọc được tiến trình AI Server');
      const job = await res.json();
      if (job.status === 'error') throw new Error(job.error || 'AI tách nhạc thất bại');
      setProgress(true, job.message || 'AI đang tách bằng GPU...', job.progress || 50);
      if (job.status === 'done') {
        setProgress(true, 'Đang tải các track WAV Lossless về iPhone...', 92);
        // Free previous song buffers before decoding downloaded WAVs
        state.stems = null;
        state.renderedStems = null;
        state.pureBeatBuffer = null;
        state.originalBuffer = null;

        const ctx = ensureAudioCtx();
        const stemKeys = ['vocal', 'drums', 'bass', 'other'];
        const decoded = {};
        for (const k of stemKeys) {
          const url = job.stems[k] ? `${base}${job.stems[k]}` : null;
          if (url) {
            const arr = await (await fetch(url)).arrayBuffer();
            decoded[k] = await ctx.decodeAudioData(arr);
          }
        }
        // If BS-RoFormer returned 2 stems (vocal + beat), map beat directly into other with null drums/bass (saves ~250MB iOS RAM!)
        if (!decoded.other && job.stems.beat) {
          const arr = await (await fetch(`${base}${job.stems.beat}`)).arrayBuffer();
          decoded.other = await ctx.decodeAudioData(arr);
          state.pureBeatBuffer = decoded.other;
        }
        const finalStems = {
          vocal: decoded.vocal || null,
          drums: decoded.drums || null,
          bass: decoded.bass || null,
          other: decoded.other || null
        };
        await finalizeLoadedStems(finalStems, null, job.title || fallbackName, `AI ${state.aiModel}`);
        return;
      }
      await new Promise((r) => setTimeout(r, 1500));
    }
  }

  // Real On-Device Neural Network AI Separation (UVR5 MDX-Net via ONNX Runtime Web)
  async function processWithBrowserAI(fileOrAudioBuf, trackName) {
    const ctx = ensureAudioCtx();
    stopPlayback(true);
    switchTab('import');

    if (!window.PureStemBrowserAI) {
      await new Promise((r) => setTimeout(r, 400));
    }
    if (!window.PureStemBrowserAI) {
      throw new Error('Trình duyệt chưa nạp được mô-đun AI ONNX');
    }

    let sourceInput = fileOrAudioBuf;
    if (!sourceInput && state.originalBuffer) {
      sourceInput = state.originalBuffer;
    }
    if (!sourceInput && state.lastFileBlob) {
      sourceInput = state.lastFileBlob;
    }

    // CRITICAL iOS RAM FIX: Release all previous decoded buffers BEFORE starting ONNX WASM inference!
    state.stems = null;
    state.renderedStems = null;
    state.pureBeatBuffer = null;
    state.originalBuffer = null;
    state.wavePeaksBeat = null;
    state.wavePeaksVocal = null;

    setProgress(true, `Đang khởi tạo AI ${state.browserAiModel}...`, 4);
    const res = await window.PureStemBrowserAI.separateWithBrowserAI(
      ctx,
      sourceInput,
      state.browserAiModel,
      (msg, pct) => setProgress(true, msg, pct),
      { deBleed: state.aiDeBleed, deBleedStrength: 1.0 }
    );

    state.pureBeatBuffer = res.beatBuf;
    const isLowRamMode = window.PureStemBrowserAI.IS_IOS || res.beatBuf.duration > 90;

    let stems;
    if (isLowRamMode) {
      // Keep ONLY 2 lossless 32-bit float buffers (Beat + Vocal) instead of 7 buffers (~420MB RAM saved on iPhone!)
      stems = {
        vocal: res.vocalBuf,
        drums: null,
        bass: null,
        other: res.beatBuf
      };
    } else {
      const split = DSP.splitBeatForMixer(ctx, res.beatBuf, 155);
      stems = {
        vocal: res.vocalBuf,
        bass: split.bass,
        drums: split.drums,
        other: split.other
      };
    }

    setImportAlert('');
    const shortName = res.modelName.replace('UVR-MDX-NET-', '').replace('UVR_MDXNET_', '');
    const timeTag = res.elapsedSec ? ` • ${res.elapsedSec}s` : '';
    await finalizeLoadedStems(stems, null, trackName, `AI ${shortName}${res.deBleedApplied ? '+Sạch' : ''}${timeTag}`);
  }

  async function handleFileSelected(file) {
    if (!file) return;
    const cleanName = (file.name || 'Audio Track').replace(/\.[^.]+$/, '');
    const sizeMB = ((file.size || 0) / (1024 * 1024)).toFixed(1);
    state.lastFileBlob = file;
    state.pureBeatBuffer = null;

    // Immediately paint visible progress BEFORE any async work so iOS Safari never looks frozen/unresponsive!
    setImportAlert('');
    switchTab('import');
    setProgress(true, `Đã nhận “${file.name}” (${sizeMB} MB) — đang chuẩn bị...`, 3);
    await new Promise((r) => setTimeout(r, 40));

    const ctx = ensureAudioCtx();

    // Priority 1: Cloud / Colab GPU AI Server (BS-RoFormer / HTDemucs) if connected
    if (state.aiConnected && state.aiServerUrl) {
      try {
        stopPlayback(true);
        setProgress(true, `Đang gửi “${file.name}” lên AI Server GPU...`, 12);
        const fd = new FormData();
        fd.append('file', file);
        fd.append('model', state.aiModel);
        fd.append('residual', state.aiResidual ? 'true' : 'false');
        fd.append('bit_depth', String(state.bitDepth));
        const res = await fetch(`${state.aiServerUrl.replace(/\/+$/, '')}/api/separate-file`, {
          method: 'POST',
          body: fd
        });
        if (!res.ok) throw new Error('Lỗi gửi file tới AI Server');
        const data = await res.json();
        await pollAIJob(data.job_id, cleanName);
        return;
      } catch (err) {
        showToast(`AI Server lỗi (${err.message}) — chuyển sang tách trực tiếp trên máy`);
      }
    }

    // Step A: Universal MP4 / MOV / Audio decoding ONCE (Mediabunny streaming WebCodecs + native decodeAudioData)
    let decodedBuf = null;
    try {
      const targetRate = state.localEngine === 'browser-ai' ? 44100 : null;
      if (window.PureStemBrowserAI && typeof window.PureStemBrowserAI.decodeAudioFile === 'function') {
        decodedBuf = await window.PureStemBrowserAI.decodeAudioFile(
          ctx,
          file,
          (msg, pct) => setProgress(true, msg, pct),
          targetRate
        );
      } else {
        setProgress(true, 'Đang giải mã âm thanh gốc...', 10);
        const arr = await file.arrayBuffer();
        decodedBuf = await ctx.decodeAudioData(arr);
      }
    } catch (err) {
      console.error('File decode error:', err);
      setProgress(false);
      const errMsg = (err && err.message) ? err.message : String(err || 'EncodingError');
      setImportAlert(
        `Không thể đọc âm thanh từ tệp “${file.name}” (${sizeMB} MB, ${file.type || 'không rõ định dạng'}): ${errMsg}. ` +
        `Mẹo: Nếu video tải từ TikTok/iCloud chưa tải đủ về máy, hãy lưu hẳn video vào ứng dụng Ảnh/Tệp hoặc đổi sang M4A/MP3/WAV rồi thử lại nhé.`
      );
      showToast('Không thể giải mã tệp MP4/âm thanh này');
      return;
    }

    // Priority 2: Real On-Device UVR5 Neural Network AI (Default — 98% vocal removal, zero server!)
    if (state.localEngine === 'browser-ai') {
      try {
        await processWithBrowserAI(decodedBuf, cleanName);
        return;
      } catch (err) {
        console.error('Browser AI error:', err);
        const errMsg = (err && err.message) ? err.message : String(err || 'Lỗi AI');
        setImportAlert(`AI trên máy gặp lỗi (${errMsg}) — đang tự chuyển sang tách nhanh DSP...`, true);
        showToast(`AI lỗi (${errMsg}) — đang chuyển sang DSP Nhanh`);
      }
    }

    // Priority 3: Fast Offline STFT DSP (reuses decodedBuf without reading the MP4 a second time!)
    try {
      await processBufferOffline(decodedBuf, cleanName);
    } catch (err) {
      setProgress(false);
      setImportAlert(`Lỗi xử lý âm thanh: ${(err && err.message) || err}`);
      showToast('Lỗi khi xử lý tệp âm thanh');
    }
  }

  async function handleYouTubeSeparate() {
    const url = document.getElementById('yt-url-input').value.trim();
    if (!url || !/^https?:\/\//i.test(url)) {
      showToast('Vui lòng dán đường link YouTube hợp lệ');
      return;
    }
    if (!state.aiConnected || !state.aiServerUrl) {
      showToast('Cần kết nối AI Server miễn phí (Google Colab) ở tab Xuất & AI để dán link YouTube');
      switchTab('export');
      return;
    }

    try {
      stopPlayback(true);
      setProgress(true, 'AI Server đang tải âm thanh gốc chất lượng cao từ YouTube...', 10);
      const res = await fetch(`${state.aiServerUrl.replace(/\/+$/, '')}/api/separate-url`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url,
          model: state.aiModel,
          residual: state.aiResidual,
          bit_depth: state.bitDepth
        })
      });
      if (!res.ok) {
        const errObj = await res.json().catch(() => ({}));
        throw new Error(errObj.detail || 'Lỗi tải link YouTube');
      }
      const data = await res.json();
      await pollAIJob(data.job_id, 'YouTube Track');
    } catch (err) {
      setProgress(false);
      showToast(`Lỗi YouTube AI: ${err.message}`);
    }
  }

  // Pitch & Tempo WSOLA Apply
  async function applyPitchTempoRender() {
    if (!state.stems) { showToast('Hãy tải bài nhạc trước'); return; }
    stopPlayback(false);
    if (state.pitchSemitones === 0 && Math.abs(state.tempoRatio - 1.0) < 0.005) {
      state.renderedStems = state.stems;
      buildWaveformCache();
      updateMetadataUI();
      drawWaveform();
      showToast('Đã khôi phục Tone & Tốc độ nguyên gốc');
      return;
    }

    const ctx = ensureAudioCtx();
    const btn = document.getElementById('apply-pitch-tempo-btn');
    if (btn) { btn.disabled = true; btn.textContent = 'Đang xử lý WSOLA...'; }

    await new Promise((r) => setTimeout(r, 30));

    const out = {};
    for (const key of ['vocal', 'drums', 'bass', 'other']) {
      const b = state.stems[key];
      if (!b) {
        out[key] = null;
        continue;
      }
      const L = b.getChannelData(0);
      const R = b.numberOfChannels > 1 ? b.getChannelData(1) : L;
      const res = DSP.applyPitchAndTempo(L, R, b.sampleRate, state.pitchSemitones, state.tempoRatio);
      out[key] = DSP.createBufferFromPair(ctx, res.L, res.R, b.sampleRate);
    }

    state.renderedStems = out;
    state.playOffsetSec = 0;
    state.loopA = null;
    state.loopB = null;
    state.loopEnabled = false;
    buildWaveformCache();
    updateMetadataUI();
    drawWaveform();

    if (btn) { btn.disabled = false; btn.textContent = 'Áp dụng Tone / Tempo chuẩn WSOLA'; }
    showToast(`Đã đổi Tone (${state.pitchSemitones > 0 ? '+' : ''}${state.pitchSemitones} st) & Tốc độ (${state.tempoRatio.toFixed(2)}×)`);
    switchTab('studio');
  }

  /* ============================================================================
   * SMART VOICE AI STUDIO (AUTO PROFILING + 7-STAGE STUDIO MASTERING)
   * ============================================================================ */
  function getBeatRefBuffer() {
    if (state.pureBeatBuffer) return state.pureBeatBuffer;
    const stems = getActiveStems();
    return stems ? (stems.other || stems.drums || stems.bass || null) : null;
  }

  function renderVoiceProfileCard(profile) {
    const card = document.getElementById('voice-ai-profile-card');
    if (!card) return;
    if (!profile) {
      card.style.display = 'none';
      return;
    }
    card.style.display = 'block';
    document.getElementById('voice-type-label').textContent = profile.voiceType || 'Giọng Tự nhiên';
    document.getElementById('voice-pitch-badge').textContent = profile.medianHz
      ? `${profile.medianNote} • ${profile.medianHz} Hz`
      : 'Cân bằng';
    document.getElementById('voice-traits-text').textContent = `Nhận xét AI: ${(profile.traits || []).join(' • ')}`;

    const sc = profile.scores || { warmth: 75, clarity: 75, stability: 75 };
    document.getElementById('score-warmth-val').textContent = `${sc.warmth}%`;
    document.getElementById('score-warmth-bar').style.width = `${sc.warmth}%`;
    document.getElementById('score-clarity-val').textContent = `${sc.clarity}%`;
    document.getElementById('score-clarity-bar').style.width = `${sc.clarity}%`;
    document.getElementById('score-stability-val').textContent = `${sc.stability}%`;
    document.getElementById('score-stability-bar').style.width = `${sc.stability}%`;

    const tagsEl = document.getElementById('voice-tags-row');
    if (tagsEl) {
      tagsEl.innerHTML = '';
      (profile.summaryTags || []).forEach((t) => {
        const chip = document.createElement('span');
        chip.className = 'voice-chip';
        chip.textContent = t;
        tagsEl.appendChild(chip);
      });
    }

    document.getElementById('btn-ab-ai')?.classList.toggle('active', !state.abCompareRaw);
    document.getElementById('btn-ab-raw')?.classList.toggle('active', state.abCompareRaw);
  }

  function applyVocalMaster(silent = false) {
    if (!state.micBuffer) return;
    const ctx = ensureAudioCtx();

    if (state.recMode === 'auto') {
      const profile = DSP.analyzeVoiceProfile(state.micBuffer, getBeatRefBuffer(), state.bpm || 105);
      state.voiceProfile = profile;

      // Apply selected auto vibe style on top of the voice-tailored profile
      const p = { ...profile.params };
      const tags = [...profile.summaryTags];
      if (state.aiVocalStyle === 'natural') {
        p.clarityDb *= 0.72;
        p.compAmount *= 0.72;
        p.reverbMix *= 0.62;
        p.delayMix *= 0.55;
        tags.push('Phong cách Tự nhiên');
      } else if (state.aiVocalStyle === 'stage') {
        p.clarityDb = Math.min(5.0, p.clarityDb + 0.7);
        p.reverbMix = Math.min(0.48, p.reverbMix + 0.14);
        p.delayMix = Math.min(0.20, p.delayMix + 0.06);
        tags.push('Vang Sân khấu');
      } else {
        tags.push('Chuẩn Phòng thu');
      }

      state.micProcessedBuffer = DSP.renderVocalMaster(ctx, state.micBuffer, p);
      renderVoiceProfileCard({ ...profile, summaryTags: tags });

      // Also sync manual sliders to AI's chosen values so switching to Manual starts from a great baseline!
      state.reverbAmount = p.reverbMix;
      state.manualVocal.warmthDb = Math.round(p.warmthDb * 2) / 2;
      state.manualVocal.clarityDb = Math.round(p.clarityDb * 2) / 2;
      state.manualVocal.compAmount = Math.round(p.compAmount * 20) / 20;
      state.manualVocal.delayMix = p.delayMix;

      const syncSlider = (id, valId, val, fmt) => {
        const s = document.getElementById(id);
        const v = document.getElementById(valId);
        if (s) s.value = val;
        if (v) v.textContent = fmt;
      };
      syncSlider('fader-reverb', 'val-reverb', Math.round(p.reverbMix * 100), `${Math.round(p.reverbMix * 100)}%`);
      syncSlider('fader-vocal-warmth', 'val-vocal-warmth', state.manualVocal.warmthDb, `${state.manualVocal.warmthDb >= 0 ? '+' : ''}${state.manualVocal.warmthDb.toFixed(1)} dB`);
      syncSlider('fader-vocal-clarity', 'val-vocal-clarity', state.manualVocal.clarityDb, `${state.manualVocal.clarityDb >= 0 ? '+' : ''}${state.manualVocal.clarityDb.toFixed(1)} dB`);
      syncSlider('fader-vocal-comp', 'val-vocal-comp', Math.round(state.manualVocal.compAmount * 100), `${Math.round(state.manualVocal.compAmount * 100)}%`);
      syncSlider('fader-vocal-delay', 'val-vocal-delay', Math.round(p.delayMix * 100), `${Math.round(p.delayMix * 100)}%`);

      if (!silent) {
        showToast(`AI nhận diện: ${profile.voiceType} — đã tự chỉnh hay xong!`);
      }
    } else {
      // Manual studio chain using user's exact sliders
      const effBpm = (state.bpm && state.bpm >= 60 && state.bpm <= 190) ? state.bpm : 105;
      const eighthMs = (60000 / effBpm) * 0.5;
      const delayTimeMs = Math.round(Math.min(210, Math.max(105, eighthMs > 240 ? eighthMs * 0.5 : eighthMs)));
      const params = {
        hpHz: 88,
        gateThreshold: 0.004,
        mudCutDb: -1.4,
        warmthDb: state.manualVocal.warmthDb,
        clarityDb: state.manualVocal.clarityDb,
        deEssDb: -1.5,
        airDb: Math.max(0.5, state.manualVocal.clarityDb * 0.65),
        compAmount: state.manualVocal.compAmount,
        reverbMix: state.reverbAmount,
        delayMix: state.manualVocal.delayMix,
        delayTimeMs,
        autoGain: 1.0
      };
      state.micProcessedBuffer = DSP.renderVocalMaster(ctx, state.micBuffer, params);
      if (!silent) showToast('Đã áp dụng thông số chỉnh giọng thủ công');
    }
  }

  // Karaoke Mic Recording
  async function toggleMicRecording() {
    const stems = getActiveStems();
    if (!stems) {
      showToast('Hãy tải 1 bài nhạc để phát Beat trước khi thu âm');
      return;
    }
    const recBtn = document.getElementById('btn-record-toggle');
    const tag = document.getElementById('rec-state-tag');
    const pitchEl = document.getElementById('live-pitch-readout');

    if (state.isRecording) {
      state.isRecording = false;
      clearInterval(state.recTimerInterval);
      stopPlayback(false);
      if (state.mediaRecorder && state.mediaRecorder.state !== 'inactive') {
        state.mediaRecorder.stop();
      }
      if (state.micStream) {
        state.micStream.getTracks().forEach((t) => t.stop());
      }
      recBtn.classList.remove('recording');
      recBtn.textContent = 'REC';
      tag.textContent = state.recMode === 'auto' ? 'AI đang phân tích giọng...' : 'Đang xử lý...';
      tag.className = 'tag amber';
      if (pitchEl) pitchEl.textContent = 'Đang xử lý bản thu...';
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast('Trình duyệt không hỗ trợ micro (cần HTTPS trên Safari iPhone)');
      return;
    }

    try {
      const ctx = ensureAudioCtx();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      });
      state.micStream = stream;
      state.micChunks = [];

      // Live VU & Pitch detector from mic (2048 samples needed for clean vocal F0 autocorrelation)
      const mSrc = ctx.createMediaStreamSource(stream);
      const mAn = ctx.createAnalyser();
      mAn.fftSize = 2048;
      mSrc.connect(mAn);
      state.micAnalyser = mAn;

      // 3-2-1 Countdown
      recBtn.disabled = true;
      for (let c = 3; c >= 1; c--) {
        recBtn.textContent = String(c);
        tag.textContent = `Chuẩn bị hát... ${c}`;
        tag.className = 'tag amber';
        if (pitchEl) pitchEl.textContent = `Sẵn sàng sau ${c}...`;
        await new Promise((r) => setTimeout(r, 700));
      }
      recBtn.disabled = false;

      let mrOpts = {};
      if (typeof MediaRecorder.isTypeSupported === 'function') {
        if (MediaRecorder.isTypeSupported('audio/mp4')) mrOpts = { mimeType: 'audio/mp4' };
        else if (MediaRecorder.isTypeSupported('audio/webm;codecs=opus')) mrOpts = { mimeType: 'audio/webm;codecs=opus' };
      }
      const mr = Object.keys(mrOpts).length ? new MediaRecorder(stream, mrOpts) : new MediaRecorder(stream);
      state.mediaRecorder = mr;
      mr.ondataavailable = (e) => { if (e.data && e.data.size > 0) state.micChunks.push(e.data); };
      mr.onstop = async () => {
        try {
          const mime = mr.mimeType || 'audio/mp4';
          const blob = new Blob(state.micChunks, { type: mime });
          if (window.PureStemBrowserAI && typeof window.PureStemBrowserAI.decodeAudioFile === 'function') {
            state.micBuffer = await window.PureStemBrowserAI.decodeAudioFile(ctx, blob, null, null);
          } else {
            const arr = await blob.arrayBuffer();
            state.micBuffer = await ctx.decodeAudioData(arr);
          }

          state.abCompareRaw = false;
          applyVocalMaster(false);

          tag.textContent = state.recMode === 'auto'
            ? `✨ AI đã chỉnh (${fmtTime(state.micBuffer.duration)})`
            : `Đã thu (${fmtTime(state.micBuffer.duration)})`;
          tag.className = 'tag emerald';
          if (pitchEl) {
            pitchEl.textContent = state.voiceProfile && state.voiceProfile.medianHz
              ? `${state.voiceProfile.voiceType} (${state.voiceProfile.medianNote})`
              : `Hoàn tất (${fmtTime(state.micBuffer.duration)})`;
          }
          document.getElementById('btn-preview-rec').disabled = false;
          document.getElementById('btn-export-rec').disabled = false;
          document.getElementById('btn-clear-rec').disabled = false;
          document.getElementById('mic-vu-fill').style.width = '0%';
        } catch (err) {
          console.error('Mic decode/master error:', err);
          tag.textContent = 'Lỗi giải mã thu âm';
          tag.className = 'tag coral';
          if (pitchEl) pitchEl.textContent = 'Lỗi đọc bản thu — thử thu lại';
        }
      };

      const startFrom = state.loopA !== null ? state.loopA : (state.playOffsetSec > 0.5 && state.playOffsetSec < state.duration - 2 ? state.playOffsetSec : 0);
      state.micStartSec = startFrom;
      state.isRecording = true;
      state.recStartTime = performance.now();
      mr.start(250);
      startPlayback(startFrom, false);

      recBtn.classList.add('recording');
      recBtn.textContent = 'STOP';
      tag.textContent = state.recMode === 'auto' ? '🔴 Đang thu (AI lắng nghe)...' : '🔴 Đang thu (Thủ công)...';
      tag.className = 'tag coral';

      const floatArr = new Float32Array(mAn.fftSize);
      state.recTimerInterval = setInterval(() => {
        if (!state.isRecording) return;
        const sec = (performance.now() - state.recStartTime) / 1000;
        document.getElementById('rec-timer').textContent = fmtTime(sec);
        mAn.getFloatTimeDomainData(floatArr);
        let peak = 0;
        for (let i = 0; i < floatArr.length; i += 2) {
          const v = Math.abs(floatArr[i]);
          if (v > peak) peak = v;
        }
        document.getElementById('mic-vu-fill').style.width = `${Math.min(100, Math.round(peak * 220))}%`;

        if (pitchEl) {
          const p = DSP.detectLivePitch(floatArr, ctx.sampleRate);
          if (p) {
            const reg = p.hz < 140 ? 'Trầm' : p.hz < 210 ? 'Trung' : 'Cao';
            pitchEl.textContent = `${p.note} (${p.hz} Hz) • ${reg}`;
          }
        }
      }, 75);
    } catch (err) {
      showToast('Chưa được cấp quyền Micro trên iPhone');
    }
  }

  // Export Lossless WAV
  function exportWav(mode) {
    const stems = state.stems;
    if (!stems) {
      showToast('Chưa có bài nhạc để xuất file');
      return;
    }

    const useTrim = document.getElementById('export-trim-checkbox').checked && state.loopA !== null && state.loopB !== null && state.loopB > state.loopA;
    let gains = { vocal: 0, drums: 1, bass: 1, other: 1 };
    let suffix = 'BEAT';
    let includeMic = false;

    if (mode === 'vocal') {
      gains = { vocal: 1, drums: 0, bass: 0, other: 0 };
      suffix = 'VOCAL';
    } else if (mode === 'mix') {
      gains = {
        vocal: computeEffectiveGain('vocal'),
        drums: computeEffectiveGain('drums'),
        bass: computeEffectiveGain('bass'),
        other: computeEffectiveGain('other')
      };
      suffix = state.micBuffer ? (state.recMode === 'auto' ? 'KARAOKE_AI' : 'KARAOKE_MIX') : 'CUSTOM_MIX';
      includeMic = Boolean(state.micBuffer);
    }

    showToast(`Đang mã hóa WAV Lossless ${state.bitDepth}-bit...`);

    setTimeout(() => {
      let pair;
      if (mode === 'beat' && state.pureBeatBuffer && Math.abs(state.stereoWidth - 1.0) < 0.01) {
        pair = DSP.mixStemsToPair(
          { vocal: null, drums: null, bass: null, other: state.pureBeatBuffer },
          { vocal: 0, drums: 0, bass: 0, other: 1 },
          {
            trimStart: useTrim ? state.loopA : 0,
            trimEnd: useTrim ? state.loopB : state.pureBeatBuffer.duration
          }
        );
      } else {
        const useMaster = !state.abCompareRaw && Boolean(state.micProcessedBuffer);
        const exportMicBuf = includeMic ? (useMaster ? state.micProcessedBuffer : state.micBuffer) : null;
        const exportMicGain = includeMic ? ((useMaster && state.recMode === 'auto') ? 1.0 : state.micGain) : 0;

        pair = DSP.mixStemsToPair(stems, gains, {
          trimStart: useTrim ? state.loopA : 0,
          trimEnd: useTrim ? state.loopB : stems.other.duration,
          stereoWidth: mode === 'beat' || mode === 'mix' ? state.stereoWidth : 1.0,
          semitones: mode === 'mix' ? state.pitchSemitones : 0,
          tempo: mode === 'mix' ? state.tempoRatio : 1.0,
          micBuffer: exportMicBuf,
          micGain: exportMicGain,
          micStartSec: state.micStartSec || 0,
          micOffsetSec: state.micOffsetMs / 1000
        });
      }

      const blob = DSP.encodeWAV(pair.L, pair.R, pair.sampleRate, state.bitDepth);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const baseName = (state.trackName || 'PureStem').replace(/[^a-zA-Z0-9_\-\u00C0-\u024F\u1E00-\u1EFF]+/g, '_');
      a.href = url;
      a.download = `${baseName}_${suffix}_${state.bitDepth}bit.wav`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      showToast(`Đã xuất WAV ${state.bitDepth}-bit (${(blob.size / (1024 * 1024)).toFixed(1)} MB)`);
    }, 40);
  }

  // Test AI Backend Server Connection
  async function testAIServer(silent = false) {
    const inp = document.getElementById('ai-server-url');
    const raw = (inp ? inp.value : state.aiServerUrl || '').trim();
    const match = raw.match(/https?:\/\/[^\s"'<>]+/i);
    const url = match ? match[0].replace(/\/+$/, '') : '';
    if (inp && url && inp.value !== url) inp.value = url;

    if (!url) {
      state.aiConnected = false;
      state.aiServerUrl = '';
      saveCfg();
      updateEngineUI();
      if (!silent) showToast('Đã chuyển về chế độ Offline DSP');
      return false;
    }

    const btn = document.getElementById('test-ai-btn');
    if (btn) btn.textContent = 'Đang kiểm...';

    let lastErr = '';
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const ctrl = new AbortController();
        const tid = setTimeout(() => ctrl.abort(), 9000);
        const res = await fetch(`${url}/api/health`, { mode: 'cors', signal: ctrl.signal });
        clearTimeout(tid);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const info = await res.json();
        state.aiServerUrl = url;
        state.aiConnected = true;
        saveCfg();
        updateEngineUI();
        if (btn) btn.textContent = 'Kết nối';
        showToast(`Đã kết nối AI Server (${info.device || 'GPU'})`);
        return true;
      } catch (err) {
        lastErr = err && err.name === 'AbortError' ? 'Hết thời gian chờ (Colab bị tạm dừng)' : (err?.message || 'Lỗi mạng/DNS');
        if (attempt === 0) await new Promise((r) => setTimeout(r, 1500));
      }
    }

    state.aiConnected = false;
    state.aiServerUrl = url;
    saveCfg();
    updateEngineUI();
    if (btn) btn.textContent = 'Kết nối';
    if (!silent) {
      showToast(`Chưa nối được (${lastErr}). Đảm bảo ô số 2 trên Colab đang chạy và hiện ✅ SẴN SÀNG`);
    }
    return false;
  }

  function bindEvents() {
    // Bottom Navigation
    document.querySelectorAll('.nav-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll('[data-goto-tab]').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.gotoTab));
    });
    document.getElementById('engine-status-btn')?.addEventListener('click', () => switchTab('export'));

    // Source Switch (File vs YouTube)
    const srcFileBtn = document.getElementById('src-file-btn');
    const srcYtBtn = document.getElementById('src-yt-btn');
    const srcFilePane = document.getElementById('src-file-pane');
    const srcYtPane = document.getElementById('src-yt-pane');

    srcFileBtn?.addEventListener('click', () => {
      state.sourceMode = 'file';
      srcFileBtn.classList.add('active');
      srcYtBtn.classList.remove('active');
      srcFilePane.style.display = 'block';
      srcYtPane.style.display = 'none';
    });
    srcYtBtn?.addEventListener('click', () => {
      state.sourceMode = 'youtube';
      srcYtBtn.classList.add('active');
      srcFileBtn.classList.remove('active');
      srcYtPane.style.display = 'block';
      srcFilePane.style.display = 'none';
    });

    // File Upload & Drag/Drop (native <label> + iOS-safe value reset BEFORE picker opens, never inside change!)
    const fileInput = document.getElementById('audio-file-input');
    const anyFileInput = document.getElementById('audio-any-input');
    const dropZone = document.getElementById('drop-zone');

    const bindFileInput = (inp) => {
      if (!inp) return;
      inp.addEventListener('click', () => {
        // Clear BEFORE opening iOS picker so selecting the same file again still fires change,
        // without invalidating the iOS sandbox File handle right after selection!
        inp.value = '';
      });
      inp.addEventListener('change', (e) => {
        const f = e.target.files && e.target.files[0];
        if (f) handleFileSelected(f);
      });
    };
    bindFileInput(fileInput);
    bindFileInput(anyFileInput);

    dropZone?.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone?.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone?.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFileSelected(e.dataTransfer.files[0]);
      }
    });

    // YouTube Paste & Separate
    document.getElementById('yt-paste-btn')?.addEventListener('click', async () => {
      try {
        const txt = await navigator.clipboard.readText();
        document.getElementById('yt-url-input').value = txt;
        showToast('Đã dán đường link');
      } catch {
        showToast('Chạm giữ vào ô nhập để dán link trên iPhone');
      }
    });
    document.getElementById('yt-separate-btn')?.addEventListener('click', handleYouTubeSeparate);

    // Engine Switch (On-Device UVR5 AI vs Fast DSP)
    const engAiBtn = document.getElementById('eng-ai-btn');
    const engDspBtn = document.getElementById('eng-dsp-btn');
    const engAiPane = document.getElementById('eng-ai-pane');
    const engDspPane = document.getElementById('eng-dsp-pane');

    engAiBtn?.addEventListener('click', () => {
      state.localEngine = 'browser-ai';
      engAiBtn.classList.add('active');
      engDspBtn?.classList.remove('active');
      if (engAiPane) engAiPane.style.display = 'block';
      if (engDspPane) engDspPane.style.display = 'none';
      updateEngineUI();
      showToast('Đã bật AI UVR5 chạy trực tiếp trên iPhone (Sạch 98%)');
    });
    engDspBtn?.addEventListener('click', () => {
      state.localEngine = 'dsp';
      engDspBtn.classList.add('active');
      engAiBtn?.classList.remove('active');
      if (engDspPane) engDspPane.style.display = 'block';
      if (engAiPane) engAiPane.style.display = 'none';
      updateEngineUI();
      showToast('Đã chuyển sang chế độ DSP Nhanh (2 giây)');
    });
    document.getElementById('browser-ai-model')?.addEventListener('change', (e) => {
      state.browserAiModel = e.target.value;
    });
    document.getElementById('ai-debleed-checkbox')?.addEventListener('change', (e) => {
      state.aiDeBleed = !!e.target.checked;
    });
    const runQuickBrowserAI = async () => {
      if (!(state.lastFileBlob || state.originalBuffer)) {
        showToast('Hãy chọn bài nhạc trước');
        return;
      }
      state.localEngine = 'browser-ai';
      engAiBtn?.classList.add('active');
      engDspBtn?.classList.remove('active');
      if (engAiPane) engAiPane.style.display = 'block';
      if (engDspPane) engDspPane.style.display = 'none';
      updateEngineUI();
      try {
        setImportAlert('');
        await processWithBrowserAI(state.lastFileBlob || state.originalBuffer, state.trackName || 'Audio Track');
      } catch (err) {
        setProgress(false);
        const msg = (err && err.message) ? err.message : String(err);
        setImportAlert(`Lỗi AI trên máy (${msg}). Thử chọn model MDX 1_9703 (28 MB) hoặc dùng DSP Nhanh / Colab GPU.`);
        showToast(`Lỗi AI trên máy (${msg})`);
      }
    };
    document.getElementById('reprocess-ai-btn')?.addEventListener('click', runQuickBrowserAI);
    document.getElementById('btn-quick-ai')?.addEventListener('click', runQuickBrowserAI);

    // 1-tap Extra Deep Vocal/Reverb De-Bleed right on the Mixer screen (~1s, no re-running ONNX!)
    document.getElementById('btn-extra-debleed')?.addEventListener('click', async () => {
      if (!state.stems || !state.stems.vocal) {
        showToast('Chưa có bài nhạc AI để lọc thêm');
        return;
      }
      const beatSrc = state.pureBeatBuffer || state.stems.other;
      if (!beatSrc || typeof DSP.polishBeatRemoveVocalBleed !== 'function') return;
      const btn = document.getElementById('btn-extra-debleed');
      const wasPlaying = state.isPlaying;
      const savedPos = getCurrentPlayheadSec();
      stopPlayback(false);
      if (btn) {
        btn.disabled = true;
        btn.textContent = '⏳ Đang lọc sâu...';
      }
      try {
        const ctx = ensureAudioCtx();
        const polished = await DSP.polishBeatRemoveVocalBleed(ctx, beatSrc, state.stems.vocal, 1.35);
        state.pureBeatBuffer = polished;
        if (!state.stems.drums && !state.stems.bass) {
          state.stems.other = polished;
        } else {
          const split = DSP.splitBeatForMixer(ctx, polished, 155);
          state.stems.bass = split.bass;
          state.stems.drums = split.drums;
          state.stems.other = split.other;
        }
        if (state.pitchSemitones !== 0 || Math.abs(state.tempoRatio - 1.0) > 0.005) {
          await applyPitchTempoRender();
        } else {
          state.renderedStems = state.stems;
        }
        buildWaveformCache();
        drawWaveform();
        if (wasPlaying) startPlayback(savedPos);
        showToast('✨ Đã lọc sạch sâu hơn phần giọng bè & tiếng vang!');
      } catch (err) {
        showToast(`Lỗi lọc sâu: ${(err && err.message) || err}`);
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = '✨ Lọc sạch sâu hơn (1s)';
        }
      }
    });

    // DSP Settings & Demo Song
    document.querySelectorAll('[data-dsp-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.dspMode = btn.dataset.dspMode;
        document.querySelectorAll('[data-dsp-mode]').forEach((b) => b.classList.toggle('active', b.dataset.dspMode === state.dspMode));
        if (state.originalBuffer && !state.engineUsed.includes('AI')) {
          processBufferOffline(state.originalBuffer, state.trackName);
        } else {
          showToast(`Đã chọn chế độ tách: ${btn.textContent.trim()}`);
        }
      });
    });
    document.getElementById('btn-quick-ultra')?.addEventListener('click', () => {
      if (!state.originalBuffer) return;
      state.dspMode = 'ultra';
      state.dspStrength = Math.max(state.dspStrength, 1.15);
      document.getElementById('dsp-strength-slider').value = Math.round(state.dspStrength * 100);
      document.getElementById('dsp-strength-val').textContent = `${Math.round(state.dspStrength * 100)}%`;
      document.querySelectorAll('[data-dsp-mode]').forEach((b) => b.classList.toggle('active', b.dataset.dspMode === 'ultra'));
      processBufferOffline(state.originalBuffer, state.trackName);
    });
    document.getElementById('dsp-strength-slider')?.addEventListener('input', (e) => {
      state.dspStrength = Number(e.target.value) / 100;
      document.getElementById('dsp-strength-val').textContent = `${e.target.value}%`;
    });
    document.getElementById('dsp-bass-slider')?.addEventListener('input', (e) => {
      state.dspBassHz = Number(e.target.value);
      document.getElementById('dsp-bass-val').textContent = `< ${e.target.value} Hz`;
    });
    document.getElementById('reprocess-dsp-btn')?.addEventListener('click', async () => {
      if (state.originalBuffer) {
        processBufferOffline(state.originalBuffer, state.trackName);
      } else if (state.lastFileBlob) {
        try {
          setImportAlert('');
          setProgress(true, 'Đang giải mã âm thanh gốc cho DSP...', 10);
          const ctx = ensureAudioCtx();
          const decoded = window.PureStemBrowserAI && typeof window.PureStemBrowserAI.decodeAudioFile === 'function'
            ? await window.PureStemBrowserAI.decodeAudioFile(ctx, state.lastFileBlob, (m, p) => setProgress(true, m, p), null)
            : await ctx.decodeAudioData(await state.lastFileBlob.arrayBuffer());
          await processBufferOffline(decoded, state.trackName || 'Audio Track');
        } catch (err) {
          setProgress(false);
          setImportAlert(`Không thể giải mã tệp cho chế độ DSP: ${(err && err.message) || err}`);
          showToast('Không thể giải mã tệp cho chế độ DSP');
        }
      }
    });
    document.getElementById('load-demo-btn')?.addEventListener('click', async () => {
      const ctx = ensureAudioCtx();
      const demoBuf = DSP.generateDemoSong(ctx);
      await processBufferOffline(demoBuf, 'Bình An Ballad (Studio Demo)');
    });

    // Transport Controls
    document.getElementById('btn-play-pause')?.addEventListener('click', () => {
      if (state.isPlaying) stopPlayback(false);
      else startPlayback();
    });
    document.getElementById('btn-skip-back')?.addEventListener('click', () => {
      const target = Math.max(0, getCurrentPlayheadSec() - 5);
      if (state.isPlaying) startPlayback(target);
      else { state.playOffsetSec = target; drawWaveform(); syncKaraokeStages(target); document.getElementById('time-current').textContent = fmtTime(target); }
    });
    document.getElementById('btn-skip-fwd')?.addEventListener('click', () => {
      const target = Math.min(state.duration, getCurrentPlayheadSec() + 5);
      if (state.isPlaying) startPlayback(target);
      else { state.playOffsetSec = target; drawWaveform(); syncKaraokeStages(target); document.getElementById('time-current').textContent = fmtTime(target); }
    });

    // A-B Loop Controls
    document.getElementById('btn-set-a')?.addEventListener('click', () => {
      if (!state.duration) return;
      state.loopA = getCurrentPlayheadSec();
      if (state.loopB !== null && state.loopB <= state.loopA) state.loopB = null;
      updateMetadataUI();
      drawWaveform();
      showToast(`Đã đặt điểm A tại ${fmtTime(state.loopA)}`);
    });
    document.getElementById('btn-set-b')?.addEventListener('click', () => {
      if (!state.duration) return;
      const cur = getCurrentPlayheadSec();
      if (state.loopA === null) state.loopA = 0;
      if (cur <= state.loopA + 0.3) {
        showToast('Điểm B cần đứng sau điểm A');
        return;
      }
      state.loopB = cur;
      state.loopEnabled = true;
      updateMetadataUI();
      drawWaveform();
      if (state.isPlaying) startPlayback(state.loopA);
      showToast(`Bật lặp A–B (${fmtTime(state.loopA)} – ${fmtTime(state.loopB)})`);
    });
    document.getElementById('btn-loop-toggle')?.addEventListener('click', () => {
      if (state.loopA === null || state.loopB === null) {
        showToast('Bấm nút A và B để chọn đoạn điệp khúc cần lặp');
        return;
      }
      state.loopEnabled = !state.loopEnabled;
      updateMetadataUI();
      drawWaveform();
      if (state.isPlaying) startPlayback(getCurrentPlayheadSec());
    });
    document.getElementById('btn-reset-ab')?.addEventListener('click', () => {
      state.loopA = null;
      state.loopB = null;
      state.loopEnabled = false;
      updateMetadataUI();
      drawWaveform();
      if (state.isPlaying) startPlayback(getCurrentPlayheadSec());
      showToast('Đã xóa vùng chọn A–B');
    });

    // Interactive Waveform Scrubbing
    const waveCanvas = document.getElementById('waveform-canvas');
    function scrubWaveform(clientX) {
      if (!state.duration || !waveCanvas) return;
      const rect = waveCanvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const sec = frac * state.duration;
      if (state.isPlaying) startPlayback(sec);
      else {
        state.playOffsetSec = sec;
        document.getElementById('time-current').textContent = fmtTime(sec);
        drawWaveform();
        syncKaraokeStages(sec);
      }
    }
    waveCanvas?.addEventListener('click', (e) => scrubWaveform(e.clientX));
    waveCanvas?.addEventListener('touchstart', (e) => {
      if (e.touches[0]) scrubWaveform(e.touches[0].clientX);
    }, { passive: true });

    // Stem Faders, Mute, Solo, Presets, Stereo Width
    ['vocal', 'drums', 'bass', 'other'].forEach((k) => {
      document.getElementById(`fader-${k}`)?.addEventListener('input', (e) => {
        state.gains[k] = Number(e.target.value) / 100;
        document.querySelectorAll('[data-preset]').forEach((b) => b.classList.remove('active'));
        updateLiveMixerGains();
      });
    });
    document.getElementById('fader-stereo')?.addEventListener('input', (e) => {
      state.stereoWidth = Number(e.target.value) / 100;
      updateLiveMixerGains();
    });
    document.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
    });
    document.querySelectorAll('[data-mute]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const k = btn.dataset.mute;
        state.muted[k] = !state.muted[k];
        updateLiveMixerGains();
      });
    });
    document.querySelectorAll('[data-solo]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const k = btn.dataset.solo;
        state.solo = state.solo === k ? null : k;
        updateLiveMixerGains();
      });
    });

    // Pitch & Tempo Controls
    function setPitch(val) {
      state.pitchSemitones = Math.max(-6, Math.min(6, Math.round(val)));
      document.getElementById('pitch-slider').value = state.pitchSemitones;
      document.querySelectorAll('[data-pitch]').forEach((b) => b.classList.toggle('active', Number(b.dataset.pitch) === state.pitchSemitones));
      updateMetadataUI();
    }
    function setTempo(pct) {
      const clamped = Math.max(60, Math.min(140, Math.round(pct)));
      state.tempoRatio = clamped / 100;
      document.getElementById('tempo-slider').value = clamped;
      document.querySelectorAll('[data-tempo]').forEach((b) => b.classList.toggle('active', Number(b.dataset.tempo) === clamped));
      updateMetadataUI();
    }
    document.getElementById('pitch-slider')?.addEventListener('input', (e) => setPitch(Number(e.target.value)));
    document.getElementById('pitch-down-btn')?.addEventListener('click', () => setPitch(state.pitchSemitones - 1));
    document.getElementById('pitch-up-btn')?.addEventListener('click', () => setPitch(state.pitchSemitones + 1));
    document.querySelectorAll('[data-pitch]').forEach((b) => b.addEventListener('click', () => setPitch(Number(b.dataset.pitch))));

    document.getElementById('tempo-slider')?.addEventListener('input', (e) => setTempo(Number(e.target.value)));
    document.getElementById('tempo-down-btn')?.addEventListener('click', () => setTempo(Math.round(state.tempoRatio * 100) - 5));
    document.getElementById('tempo-up-btn')?.addEventListener('click', () => setTempo(Math.round(state.tempoRatio * 100) + 5));
    document.querySelectorAll('[data-tempo]').forEach((b) => b.addEventListener('click', () => setTempo(Number(b.dataset.tempo))));

    document.getElementById('apply-pitch-tempo-btn')?.addEventListener('click', applyPitchTempoRender);
    document.getElementById('reset-pitch-tempo-btn')?.addEventListener('click', () => {
      setPitch(0);
      setTempo(100);
      applyPitchTempoRender();
    });

    // =========================================================================
    // LIVE KARAOKE LYRICS CONTROLS (Mixer & Recording Studio)
    // =========================================================================
    const lyricSearchInput = document.getElementById('lyric-search-input');
    document.getElementById('btn-lyric-search')?.addEventListener('click', () => {
      runLyricsSearch(lyricSearchInput?.value || state.trackName || '', false);
    });
    lyricSearchInput?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        runLyricsSearch(lyricSearchInput.value, false);
      }
    });
    document.getElementById('btn-lyric-paste-toggle')?.addEventListener('click', () => {
      const box = document.getElementById('lyric-paste-box');
      if (!box) return;
      const open = box.style.display !== 'block';
      box.style.display = open ? 'block' : 'none';
    });
    document.getElementById('btn-lyric-apply-paste')?.addEventListener('click', () => {
      const txt = document.getElementById('lyric-paste-textarea')?.value || '';
      if (!txt.trim()) {
        showToast('Hãy dán lời bài hát vào ô trước nhé');
        return;
      }
      setLoadedLyrics(txt, state.trackName || 'Lời tự nhập');
      const box = document.getElementById('lyric-paste-box');
      if (box) box.style.display = 'none';
      showToast(`Đã áp dụng ${state.lyrics.length} dòng lời Karaoke!`);
    });
    const lrcInput = document.getElementById('lrc-file-input');
    lrcInput?.addEventListener('click', () => { lrcInput.value = ''; });
    lrcInput?.addEventListener('change', async (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      try {
        const txt = await f.text();
        setLoadedLyrics(txt, f.name.replace(/\.[^.]+$/, ''));
        const box = document.getElementById('lyric-paste-box');
        if (box) box.style.display = 'none';
        showToast(`Đã nhập file lời ${f.name} (${state.lyrics.length} dòng)`);
      } catch {
        showToast('Không đọc được file .LRC/.TXT này');
      }
    });

    const nudgeLyrics = (deltaSec) => {
      state.lyricOffsetSec = Math.round((state.lyricOffsetSec + deltaSec) * 10) / 10;
      updateLyricOffsetUI();
    };
    document.getElementById('btn-lyric-earlier')?.addEventListener('click', () => nudgeLyrics(-0.5));
    document.getElementById('btn-lyric-later')?.addEventListener('click', () => nudgeLyrics(0.5));
    document.getElementById('btn-rec-lyric-earlier')?.addEventListener('click', () => nudgeLyrics(-0.5));
    document.getElementById('btn-rec-lyric-later')?.addEventListener('click', () => nudgeLyrics(0.5));
    document.getElementById('btn-rec-find-lyrics')?.addEventListener('click', () => {
      switchTab('studio');
      setTimeout(() => {
        const card = document.getElementById('mixer-lyrics-card');
        card?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        document.getElementById('lyric-search-input')?.focus();
      }, 60);
    });

    // =========================================================================
    // SMART VOICE AI STUDIO CONTROLS (AUTO AI vs MANUAL)
    // =========================================================================
    const recAutoBtn = document.getElementById('rec-mode-auto-btn');
    const recManualBtn = document.getElementById('rec-mode-manual-btn');
    const recAutoPane = document.getElementById('rec-auto-pane');
    const recManualPane = document.getElementById('rec-manual-pane');

    const setRecMode = (mode) => {
      state.recMode = mode;
      recAutoBtn?.classList.toggle('active', mode === 'auto');
      recManualBtn?.classList.toggle('active', mode === 'manual');
      recAutoBtn?.setAttribute('aria-selected', mode === 'auto' ? 'true' : 'false');
      recManualBtn?.setAttribute('aria-selected', mode === 'manual' ? 'true' : 'false');
      if (recAutoPane) recAutoPane.style.display = mode === 'auto' ? 'block' : 'none';
      if (recManualPane) recManualPane.style.display = mode === 'manual' ? 'block' : 'none';
      if (state.micBuffer) {
        state.abCompareRaw = false;
        applyVocalMaster(true);
        if (state.isPlaying) startPlayback(getCurrentPlayheadSec(), true);
      }
      showToast(mode === 'auto' ? 'Đã bật chế độ Tự động AI chỉnh giọng hay ngay' : 'Đã chuyển sang chế độ chỉnh giọng Thủ công');
    };
    recAutoBtn?.addEventListener('click', () => setRecMode('auto'));
    recManualBtn?.addEventListener('click', () => setRecMode('manual'));

    document.querySelectorAll('[data-ai-style]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.aiVocalStyle = btn.dataset.aiStyle;
        document.querySelectorAll('[data-ai-style]').forEach((b) => b.classList.toggle('active', b.dataset.aiStyle === state.aiVocalStyle));
        if (state.micBuffer && state.recMode === 'auto') {
          state.abCompareRaw = false;
          applyVocalMaster(true);
          if (state.isPlaying) startPlayback(getCurrentPlayheadSec(), true);
          showToast(`Đã đổi phong cách AI: ${btn.textContent.trim()}`);
        }
      });
    });

    // Instant A/B Compare (AI Mastered vs Raw Mic)
    const setABCompare = (rawMode) => {
      state.abCompareRaw = rawMode;
      document.getElementById('btn-ab-ai')?.classList.toggle('active', !rawMode);
      document.getElementById('btn-ab-raw')?.classList.toggle('active', rawMode);
      if (state.isPlaying && state.micBuffer) {
        startPlayback(getCurrentPlayheadSec(), true);
      }
      showToast(rawMode ? '🎙 Đang nghe giọng Mic gốc (chưa chỉnh)' : '✨ Đang nghe giọng đã được AI chỉnh hay');
    };
    document.getElementById('btn-ab-ai')?.addEventListener('click', () => setABCompare(false));
    document.getElementById('btn-ab-raw')?.addEventListener('click', () => setABCompare(true));

    // Debounced re-master for Manual Sliders
    let manualMasterTimer = null;
    const scheduleManualRemaster = () => {
      if (!state.micBuffer || state.recMode !== 'manual') return;
      clearTimeout(manualMasterTimer);
      manualMasterTimer = setTimeout(() => {
        applyVocalMaster(true);
        if (state.isPlaying) startPlayback(getCurrentPlayheadSec(), true);
      }, 180);
    };

    document.getElementById('btn-record-toggle')?.addEventListener('click', toggleMicRecording);
    document.getElementById('fader-mic-gain')?.addEventListener('input', (e) => {
      state.micGain = Number(e.target.value) / 100;
      document.getElementById('val-mic-gain').textContent = `${e.target.value}%`;
      if (state.isPlaying && state.micBuffer && state.recMode === 'manual') {
        startPlayback(getCurrentPlayheadSec(), true);
      }
    });
    document.getElementById('fader-vocal-warmth')?.addEventListener('input', (e) => {
      const v = Number(e.target.value);
      state.manualVocal.warmthDb = v;
      document.getElementById('val-vocal-warmth').textContent = `${v >= 0 ? '+' : ''}${v.toFixed(1)} dB`;
      scheduleManualRemaster();
    });
    document.getElementById('fader-vocal-clarity')?.addEventListener('input', (e) => {
      const v = Number(e.target.value);
      state.manualVocal.clarityDb = v;
      document.getElementById('val-vocal-clarity').textContent = `${v >= 0 ? '+' : ''}${v.toFixed(1)} dB`;
      scheduleManualRemaster();
    });
    document.getElementById('fader-vocal-comp')?.addEventListener('input', (e) => {
      state.manualVocal.compAmount = Number(e.target.value) / 100;
      document.getElementById('val-vocal-comp').textContent = `${e.target.value}%`;
      scheduleManualRemaster();
    });
    document.getElementById('fader-reverb')?.addEventListener('input', (e) => {
      state.reverbAmount = Number(e.target.value) / 100;
      document.getElementById('val-reverb').textContent = `${e.target.value}%`;
      scheduleManualRemaster();
    });
    document.getElementById('fader-vocal-delay')?.addEventListener('input', (e) => {
      state.manualVocal.delayMix = Number(e.target.value) / 100;
      document.getElementById('val-vocal-delay').textContent = `${e.target.value}%`;
      scheduleManualRemaster();
    });
    document.getElementById('fader-mic-offset')?.addEventListener('input', (e) => {
      state.micOffsetMs = Number(e.target.value);
      document.getElementById('val-mic-offset').textContent = `${e.target.value} ms`;
    });
    document.getElementById('btn-preview-rec')?.addEventListener('click', () => {
      if (!state.micBuffer) return;
      if (state.isPlaying) {
        stopPlayback(false);
        return;
      }
      startPlayback(state.micStartSec || (state.loopA !== null ? state.loopA : 0), true);
      showToast(state.abCompareRaw ? 'Đang phát giọng gốc ghép với Beat' : '✨ Đang phát giọng đã chỉnh AI ghép với Beat');
    });
    document.getElementById('btn-export-rec')?.addEventListener('click', () => {
      if (!state.micBuffer) return;
      exportWav('mix');
    });
    document.getElementById('btn-clear-rec')?.addEventListener('click', () => {
      stopPlayback(false);
      state.micBuffer = null;
      state.micProcessedBuffer = null;
      state.voiceProfile = null;
      state.abCompareRaw = false;
      renderVoiceProfileCard(null);
      document.getElementById('rec-timer').textContent = '00:00.0';
      document.getElementById('rec-state-tag').textContent = 'Chưa thu';
      document.getElementById('rec-state-tag').className = 'tag';
      const pitchEl = document.getElementById('live-pitch-readout');
      if (pitchEl) pitchEl.textContent = 'Sẵn sàng thu...';
      document.getElementById('btn-preview-rec').disabled = true;
      document.getElementById('btn-export-rec').disabled = true;
      document.getElementById('btn-clear-rec').disabled = true;
      showToast('Đã xóa bản thu âm');
    });

    // Export Controls
    document.getElementById('bit-24-btn')?.addEventListener('click', () => {
      state.bitDepth = 24;
      saveCfg();
      document.getElementById('bit-24-btn').classList.add('active');
      document.getElementById('bit-16-btn').classList.remove('active');
      updateMetadataUI();
    });
    document.getElementById('bit-16-btn')?.addEventListener('click', () => {
      state.bitDepth = 16;
      saveCfg();
      document.getElementById('bit-16-btn').classList.add('active');
      document.getElementById('bit-24-btn').classList.remove('active');
      updateMetadataUI();
    });
    document.querySelectorAll('[data-export]').forEach((btn) => {
      btn.addEventListener('click', () => exportWav(btn.dataset.export));
    });

    // AI Backend Controls
    document.getElementById('test-ai-btn')?.addEventListener('click', () => testAIServer(false));
    document.getElementById('ai-model-select')?.addEventListener('change', (e) => {
      state.aiModel = e.target.value;
      saveCfg();
    });
    document.getElementById('ai-residual-checkbox')?.addEventListener('change', (e) => {
      state.aiResidual = e.target.checked;
      saveCfg();
    });
  }

  // Init
  loadCfg();
  const params = new URLSearchParams(window.location.search);
  const aiFromQuery = params.get('ai');
  if (aiFromQuery && /^https?:\/\//i.test(aiFromQuery.trim())) {
    state.aiServerUrl = aiFromQuery.trim().replace(/\/+$/, '');
    saveCfg();
  }
  const urlInp = document.getElementById('ai-server-url');
  if (urlInp && state.aiServerUrl) urlInp.value = state.aiServerUrl;
  const modSel = document.getElementById('ai-model-select');
  if (modSel) modSel.value = state.aiModel;
  const bAiSel = document.getElementById('browser-ai-model');
  if (bAiSel) bAiSel.value = state.browserAiModel;
  const deBleedChk = document.getElementById('ai-debleed-checkbox');
  if (deBleedChk) deBleedChk.checked = state.aiDeBleed;
  const resChk = document.getElementById('ai-residual-checkbox');
  if (resChk) resChk.checked = state.aiResidual;
  if (state.bitDepth === 16) {
    document.getElementById('bit-16-btn')?.classList.add('active');
    document.getElementById('bit-24-btn')?.classList.remove('active');
  }

  bindEvents();
  updateEngineUI();
  updateMetadataUI();
  drawWaveform();
  drawSpectrum();

  if (aiFromQuery && state.aiServerUrl) {
    switchTab('export');
    testAIServer(false);
  }
})();
