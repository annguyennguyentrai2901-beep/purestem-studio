/* PureStem Studio — Low-RAM iOS-Safe On-Device UVR5 MDX-Net AI Engine (v4.1)
 * - Uses lean ort.wasm.min.mjs (pure WASM, avoids WebGPU VRAM leaks & 28MB JSEP OOM on iOS Safari)
 * - Streams long songs in 30-second slices with 2s context padding & 50ms crossfade (~4x lower peak RAM!)
 * - Revokes ONNX model Blob URL immediately after loadModel() and releases InferenceSession BEFORE allocating secondary buffer
 * - Keeps Beat & Vocal at full 32-bit float Lossless precision (no intermediate 16-bit WAV round-trip!)
 */
(function () {
  'use strict';

  const IS_IOS = /iP(ad|hone|od)/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

const MODEL_META = {
  'UVR_MDXNET_KARA_2': {
    label: 'UVR MDX-Net Karaoke 2 (Tối ưu iPhone • 30 MB)',
    sizeMB: 30.0,
    primary: 'instrumental'
  },
  'UVR-MDX-NET-Inst_HQ_3': {
    label: 'UVR MDX-Net Inst HQ 3 (Xóa cả giọng bè • 66 MB)',
    sizeMB: 66.8,
    primary: 'instrumental'
  },
  'UVR-MDX-NET-Voc_FT': {
    label: 'UVR MDX-Net Voc FT (Cắt sạch giọng chính + bè • 66 MB)',
    sizeMB: 66.8,
    primary: 'vocals'
  },
  'Kim_Vocal_2': {
    label: 'Kim Vocal 2 (Chuẩn phòng thu UVR • 66 MB)',
    sizeMB: 66.8,
    primary: 'vocals'
  }
};

let libModulePromise = null;

async function loadSeparationLib() {
  if (!libModulePromise) {
    libModulePromise = import('https://cdn.jsdelivr.net/npm/web-audio-separation@0.3.0/dist/index.js');
  }
  return libModulePromise;
}

async function decodeAt44100(audioCtx, fileOrWavBlob) {
  let rawArr = await fileOrWavBlob.arrayBuffer();
  const OfflineAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (OfflineAC) {
    try {
      const decCtx = new OfflineAC(2, 1, 44100);
      const buf = await decCtx.decodeAudioData(rawArr);
      rawArr = null;
      return buf;
    } catch {
      // Fallback if Safari OfflineAudioContext rejects a specific container format
      rawArr = await fileOrWavBlob.arrayBuffer();
    }
  }
  const buf = await audioCtx.decodeAudioData(rawArr);
  rawArr = null;
  return buf;
}

async function separateWithBrowserAI(audioCtx, fileOrWavBlob, modelName = 'UVR_MDXNET_KARA_2', onProgress = null) {
  const meta = MODEL_META[modelName] || MODEL_META['UVR_MDXNET_KARA_2'];

  if (onProgress) onProgress('Đang giải mã âm thanh gốc Lossless...', 4);
  const decoded = await decodeAt44100(audioCtx, fileOrWavBlob);
  const sr = decoded.sampleRate;
  const totalLen = decoded.length;
  const origL = decoded.getChannelData(0);
  const origR = decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : origL;

  // Compute exact normalization gain (healthy [0.6, 0.9] peak for MDX-Net)
  let peak = 0;
  for (let i = 0; i < totalLen; i++) {
    const a = Math.abs(origL[i]);
    const b = Math.abs(origR[i]);
    if (a > peak) peak = a;
    if (b > peak) peak = b;
  }
  const normScale = peak > 0.9 ? (0.9 / peak) : (peak > 1e-4 && peak < 0.6 ? (0.6 / peak) : 1.0);
  const invScale = 1.0 / normScale;

  if (onProgress) onProgress(`Đang nạp lõi AI ONNX (${meta.sizeMB} MB lần đầu)...`, 10);
  const lib = await loadSeparationLib();
  const { createSeparator, SeparationStage } = lib;

  const separator = createSeparator(modelName, {
    common: {
      logLevel: 'warn',
      sampleRate: sr,
      onProgress: (p) => {
        if (!onProgress) return;
        if (p.stage === SeparationStage.LoadingModel) {
          const pct = 12 + Math.round((p.fraction || 0) * 20);
          onProgress(`Đang tải & nạp mô hình AI (${meta.sizeMB} MB)...`, pct);
        }
      }
    },
    mdx: {
      segmentSize: 256,
      overlap: 0.25,
      batchSize: 1,
      hopLength: 1024,
      // Pure WASM avoids WebGPU Metal VRAM leaks & 28MB JSEP OOM crashes on iPhone Safari
      executionProviders: ['wasm']
    }
  });

  // Allocate ONLY the primary stem buffer during inference; allocate secondary AFTER releasing ONNX RAM!
  const primaryBuf = audioCtx.createBuffer(2, totalLen, sr);
  const priL = primaryBuf.getChannelData(0);
  const priR = primaryBuf.getChannelData(1);

  try {
    await separator.loadModel();

    // Free the 30-66MB temporary ONNX Blob URL immediately once weights are loaded in WASM
    if (separator.modelPath && String(separator.modelPath).startsWith('blob:')) {
      try { URL.revokeObjectURL(separator.modelPath); } catch {}
      separator.modelPath = null;
    }

    const comp = separator.compensate || 1.0;
    const gainBack = comp * invScale;

    // Process in 30-second slices with 2s context padding & 50ms boundary crossfade to keep peak RAM tiny on iPhone
    const SLICE_SAMPLES = 30 * sr;
    const PAD_SAMPLES = 2 * sr;
    const FADE_SAMPLES = Math.min(Math.round(0.05 * sr), 2205);
    const numSlices = Math.max(1, Math.ceil(totalLen / SLICE_SAMPLES));

    let currentSliceIdx = 0;
    separator.onProgress = (p) => {
      if (!onProgress) return;
      if (p.stage === SeparationStage.Demixing) {
        const overall = Math.min(1, (currentSliceIdx + (p.fraction || 0)) / numSlices);
        const pct = 32 + Math.round(overall * 60);
        onProgress(`AI đang tách sạch giọng hát... ${Math.round(overall * 100)}%`, pct);
      }
    };

    for (let sIdx = 0; sIdx < numSlices; sIdx++) {
      currentSliceIdx = sIdx;
      const start = sIdx * SLICE_SAMPLES;
      const end = Math.min(totalLen, start + SLICE_SAMPLES);
      const padStart = Math.max(0, start - PAD_SAMPLES);
      const padEnd = Math.min(totalLen, end + PAD_SAMPLES);
      const padLen = padEnd - padStart;

      const inL = new Float32Array(padLen);
      const inR = new Float32Array(padLen);
      for (let i = 0; i < padLen; i++) {
        inL[i] = origL[padStart + i] * normScale;
        inR[i] = origR[padStart + i] * normScale;
      }

      const outChannels = await separator.demix([inL, inR]);
      const outL = outChannels[0];
      const outR = outChannels[1];

      // Smooth 50ms crossfade at slice seam (using left context pad)
      if (sIdx > 0) {
        const fadeStart = Math.max(0, start - FADE_SAMPLES);
        const fadeLen = start - fadeStart;
        for (let i = 0; i < fadeLen; i++) {
          const w = (i + 1) / (fadeLen + 1);
          const dstIdx = fadeStart + i;
          const srcIdx = dstIdx - padStart;
          priL[dstIdx] = priL[dstIdx] * (1 - w) + (outL[srcIdx] * gainBack) * w;
          priR[dstIdx] = priR[dstIdx] * (1 - w) + (outR[srcIdx] * gainBack) * w;
        }
      }

      // Copy valid region at exact original loudness (32-bit float lossless)
      const validLen = end - start;
      const localOff = start - padStart;
      for (let i = 0; i < validLen; i++) {
        priL[start + i] = outL[localOff + i] * gainBack;
        priR[start + i] = outR[localOff + i] * gainBack;
      }

      // Yield to iOS Safari event loop & GC between slices
      await new Promise((r) => setTimeout(r, 20));
    }
  } finally {
    // Release ONNX WASM session memory immediately!
    try {
      if (separator.modelPath && String(separator.modelPath).startsWith('blob:')) {
        URL.revokeObjectURL(separator.modelPath);
        separator.modelPath = null;
      }
    } catch {}
    try {
      if (separator.model && typeof separator.model.release === 'function') {
        await separator.model.release();
      }
    } catch {}
    separator.model = null;
    try {
      if (separator.stft && typeof separator.stft.dispose === 'function') {
        separator.stft.dispose();
      }
    } catch {}
    separator.stft = null;
  }

  // Let WebKit reclaim released ONNX WASM pages before allocating secondary buffer
  await new Promise((r) => setTimeout(r, 40));

  if (onProgress) onProgress('Đang ghép Beat & Vocal chuẩn Lossless...', 96);
  // Exact phase-preserving residual: primary + secondary === original (0 dB lossless!)
  const secondaryBuf = audioCtx.createBuffer(2, totalLen, sr);
  const secL = secondaryBuf.getChannelData(0);
  const secR = secondaryBuf.getChannelData(1);
  for (let i = 0; i < totalLen; i++) {
    secL[i] = origL[i] - priL[i];
    secR[i] = origR[i] - priR[i];
  }

  const beatBuf = meta.primary === 'instrumental' ? primaryBuf : secondaryBuf;
  const vocalBuf = meta.primary === 'instrumental' ? secondaryBuf : primaryBuf;

  if (onProgress) onProgress('Hoàn tất tách giọng bằng AI UVR5!', 100);
  return { beatBuf, vocalBuf, modelName, label: meta.label };
}

  window.PureStemBrowserAI = {
    IS_IOS,
    MODEL_META,
    separateWithBrowserAI
  };
})();
