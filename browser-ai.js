/* PureStem Studio — Universal iOS MP4/MOV Audio Extractor & Low-RAM UVR5 AI Engine (v4.3)
 * - Streams audio directly out of MP4/MOV/M4V/MKV/WebM videos via Mediabunny (WebCodecs BlobSource)
 *   without loading hundreds of MB of video frames into iPhone Safari RAM, fixing QuickTime v1 mp4a & Opus-in-MP4!
 * - Uses lean ort.wasm.min.mjs (pure WASM) + 30-second slices with immediate ONNX release to prevent iOS Safari OOM.
 * - Keeps Beat & Vocal at full 32-bit float Lossless precision (no intermediate 16-bit WAV round-trip).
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
  let mediabunnyPromise = null;

  async function loadSeparationLib() {
    if (!libModulePromise) {
      libModulePromise = import('https://cdn.jsdelivr.net/npm/web-audio-separation@0.3.0/dist/index.js');
    }
    return libModulePromise;
  }

  async function loadMediabunny() {
    if (!mediabunnyPromise) {
      mediabunnyPromise = import('https://cdn.jsdelivr.net/npm/mediabunny@1.66.8/dist/bundles/mediabunny.min.mjs');
    }
    return mediabunnyPromise;
  }

  // Spec-compliant, Safari-safe resampler using OfflineAudioContext.startRendering()
  async function resampleAudioBuffer(audioCtx, srcBuf, targetRate) {
    if (!targetRate || srcBuf.sampleRate === targetRate) return srcBuf;
    const OfflineAC = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const targetLen = Math.max(1, Math.round((srcBuf.length * targetRate) / srcBuf.sampleRate));
    if (OfflineAC) {
      try {
        const off = new OfflineAC(2, targetLen, targetRate);
        const src = off.createBufferSource();
        src.buffer = srcBuf;
        src.connect(off.destination);
        src.start(0);
        return await off.startRendering();
      } catch {
        // Fall back to lightweight linear resampler below if OfflineAudioContext fails
      }
    }
    const out = audioCtx.createBuffer(2, targetLen, targetRate);
    const ratio = srcBuf.sampleRate / targetRate;
    const inL = srcBuf.getChannelData(0);
    const inR = srcBuf.numberOfChannels > 1 ? srcBuf.getChannelData(1) : inL;
    const outL = out.getChannelData(0);
    const outR = out.getChannelData(1);
    const maxIn = srcBuf.length - 1;
    for (let i = 0; i < targetLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const next = idx < maxIn ? idx + 1 : maxIn;
      outL[i] = inL[idx] * (1 - frac) + inL[next] * frac;
      outR[i] = inR[idx] * (1 - frac) + inR[next] * frac;
    }
    return out;
  }

  // Stream-extract audio track directly from MP4/MOV/M4V/MKV/WebM via Mediabunny + WebCodecs
  // Never reads full video bytes into RAM! Fixes iOS Safari QuickTime v1 mp4a & Opus-in-MP4 EncodingError.
  async function decodeWithMediabunny(audioCtx, fileOrBlob, onProgress = null) {
    if (onProgress) onProgress('Đang nạp bộ tách tiếng video MP4/MOV...', 4);
    const mb = await loadMediabunny();
    const input = new mb.Input({
      source: new mb.BlobSource(fileOrBlob),
      formats: mb.ALL_FORMATS
    });

    try {
      const track = await input.getPrimaryAudioTrack();
      if (!track) {
        throw new Error('Video này không có rãnh âm thanh (Audio track)');
      }

      if (typeof track.canDecode === 'function') {
        const ok = await track.canDecode().catch(() => true);
        if (!ok) {
          throw new Error('Codec âm thanh không hỗ trợ WebCodecs — chuyển bộ giải mã gốc');
        }
      }

      let estDur = 0;
      if (typeof track.getDurationFromMetadata === 'function') {
        estDur = (await track.getDurationFromMetadata().catch(() => 0)) || 0;
      }
      if ((!estDur || !Number.isFinite(estDur)) && typeof input.computeDuration === 'function') {
        estDur = (await input.computeDuration().catch(() => 0)) || 0;
      }

      const sink = new mb.AudioBufferSink(track);
      let sr = 0;
      let outL = null;
      let outR = null;
      let cap = 0;
      let writePos = 0;
      let lastReport = 0;

      for await (const wrapped of sink.buffers()) {
        if (!wrapped || !wrapped.buffer) continue;
        const chunk = wrapped.buffer;
        const len = chunk.length;
        if (!len) continue;

        if (!sr) {
          sr = chunk.sampleRate || 44100;
          cap = estDur > 0 && estDur < 3600
            ? Math.ceil((estDur + 2) * sr)
            : (60 * sr);
          outL = new Float32Array(cap);
          outR = new Float32Array(cap);
        }

        if (writePos + len > cap) {
          const newCap = Math.max(Math.ceil(cap * 1.5), writePos + len + 15 * sr);
          const nextL = new Float32Array(newCap);
          const nextR = new Float32Array(newCap);
          nextL.set(outL.subarray(0, writePos));
          nextR.set(outR.subarray(0, writePos));
          outL = nextL;
          outR = nextR;
          cap = newCap;
        }

        const cL = chunk.getChannelData(0);
        const cR = chunk.numberOfChannels > 1 ? chunk.getChannelData(1) : cL;
        outL.set(cL, writePos);
        outR.set(cR, writePos);
        writePos += len;

        const now = performance.now();
        if (onProgress && now - lastReport > 220) {
          lastReport = now;
          const sec = writePos / sr;
          const frac = estDur > 0 ? Math.min(0.99, sec / estDur) : 0.5;
          const pct = 5 + Math.round(frac * 10);
          onProgress(`Đang tách tiếng từ video (${Math.round(frac * 100)}%)...`, pct);
        }
      }

      if (!writePos || !sr || !outL) {
        throw new Error('Không đọc được dữ liệu âm thanh từ tệp video này');
      }

      const decoded = audioCtx.createBuffer(2, writePos, sr);
      decoded.getChannelData(0).set(outL.subarray(0, writePos));
      decoded.getChannelData(1).set(outR.subarray(0, writePos));
      outL = null;
      outR = null;
      return decoded;
    } finally {
      try { input.dispose(); } catch {}
    }
  }

  async function decodeNativeAudio(audioCtx, fileOrBlob, onProgress = null) {
    if (onProgress) onProgress('Đang đọc và giải mã âm thanh gốc...', 6);
    let rawArr = await fileOrBlob.arrayBuffer();
    if (!rawArr || rawArr.byteLength === 0) {
      throw new Error('Tệp rỗng hoặc Safari chưa đọc được tệp từ máy');
    }
    const decoded = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new Error('Hết thời gian giải mã trên trình duyệt'));
      }, 30000);
      try {
        const p = audioCtx.decodeAudioData(
          rawArr,
          (buf) => { clearTimeout(timer); resolve(buf); },
          (err) => { clearTimeout(timer); reject(err || new Error('EncodingError')); }
        );
        if (p && typeof p.then === 'function') {
          p.then(
            (buf) => { clearTimeout(timer); resolve(buf); },
            (err) => { clearTimeout(timer); reject(err || new Error('EncodingError')); }
          );
        }
      } catch (err) {
        clearTimeout(timer);
        reject(err);
      }
    });
    rawArr = null;
    return decoded;
  }

  /**
   * Universal Audio & Video Decoder for iPhone Safari + Desktop:
   * - Video containers (.mp4/.mov/.m4v/.mkv/.webm): tries streaming Mediabunny (WebCodecs) FIRST
   *   to avoid reading 150MB video into RAM and bypass iOS Safari QuickTime/Opus decodeAudioData bugs,
   *   then falls back to native decodeAudioData if needed.
   * - Audio files (.wav/.mp3/.m4a/.flac/.ogg): tries native decodeAudioData FIRST (supports ALAC/FLAC),
   *   then falls back to Mediabunny if Safari rejects the container.
   */
  async function decodeAudioFile(audioCtx, fileOrBlob, onProgress = null, targetSampleRate = 44100) {
    const nameLower = (fileOrBlob && fileOrBlob.name ? fileOrBlob.name : '').toLowerCase();
    const mimeLower = (fileOrBlob && fileOrBlob.type ? fileOrBlob.type : '').toLowerCase();
    const isVideo = mimeLower.startsWith('video/') || /\.(mp4|mov|m4v|mkv|webm|3gp)$/i.test(nameLower);
    const hasWebCodecs = typeof window.AudioDecoder === 'function';

    let decoded = null;
    let firstErr = null;

    if (isVideo && hasWebCodecs) {
      try {
        decoded = await decodeWithMediabunny(audioCtx, fileOrBlob, onProgress);
      } catch (err) {
        firstErr = err;
        console.warn('Mediabunny video decode fallback to native:', err);
      }
      if (!decoded) {
        try {
          decoded = await decodeNativeAudio(audioCtx, fileOrBlob, onProgress);
        } catch (err2) {
          const msg = (firstErr && firstErr.message) || (err2 && err2.message) || 'Không giải mã được video MP4/MOV';
          throw new Error(msg);
        }
      }
    } else {
      try {
        decoded = await decodeNativeAudio(audioCtx, fileOrBlob, onProgress);
      } catch (err) {
        firstErr = err;
        console.warn('Native decodeAudioData fallback to Mediabunny:', err);
        if (hasWebCodecs) {
          try {
            decoded = await decodeWithMediabunny(audioCtx, fileOrBlob, onProgress);
          } catch (err2) {
            const msg = (err2 && err2.message) || (firstErr && firstErr.message) || 'Không giải mã được định dạng tệp này';
            throw new Error(msg);
          }
        } else {
          throw new Error((firstErr && firstErr.message) || 'Trình duyệt không giải mã được định dạng tệp này');
        }
      }
    }

    if (targetSampleRate && decoded.sampleRate !== targetSampleRate) {
      if (onProgress) onProgress(`Đang chuẩn hóa tần số ${targetSampleRate / 1000}kHz Lossless...`, 16);
      decoded = await resampleAudioBuffer(audioCtx, decoded, targetSampleRate);
    }

    return decoded;
  }

  async function separateWithBrowserAI(audioCtx, fileOrDecodedBuf, modelName = 'UVR_MDXNET_KARA_2', onProgress = null) {
    const meta = MODEL_META[modelName] || MODEL_META['UVR_MDXNET_KARA_2'];

    let decoded;
    if (fileOrDecodedBuf && typeof fileOrDecodedBuf.getChannelData === 'function') {
      decoded = fileOrDecodedBuf.sampleRate === 44100
        ? fileOrDecodedBuf
        : await resampleAudioBuffer(audioCtx, fileOrDecodedBuf, 44100);
    } else {
      decoded = await decodeAudioFile(audioCtx, fileOrDecodedBuf, onProgress, 44100);
    }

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

    if (onProgress) onProgress(`Đang nạp lõi AI ONNX (${meta.sizeMB} MB lần đầu)...`, 18);
    const lib = await loadSeparationLib();
    const { createSeparator, SeparationStage } = lib;

    const separator = createSeparator(modelName, {
      common: {
        logLevel: 'warn',
        sampleRate: sr,
        onProgress: (p) => {
          if (!onProgress) return;
          if (p.stage === SeparationStage.LoadingModel) {
            const pct = 18 + Math.round((p.fraction || 0) * 16);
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
          const pct = 34 + Math.round(overall * 58);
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
    decodeAudioFile,
    separateWithBrowserAI
  };
})();
