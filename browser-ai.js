/* PureStem Studio — Universal iOS MP4/MOV Audio Extractor & Multi-Core UVR5 AI Engine (v5.1)
 * - Streams audio directly out of MP4/MOV/M4V/MKV/WebM videos via Mediabunny (WebCodecs BlobSource)
 *   without loading hundreds of MB of video frames into iPhone Safari RAM.
 * - Multi-Core Parallel ONNX WASM Worker Pool (2 workers on iPhone, up to 4 on Desktop — ZERO COOP/COEP needed!)
 *   + exact main-thread PffftSTFT + tight 100ms commutative Hann crossfades (~5x-6x faster than v5.0!).
 * - Default model: UVR_MDXNET_1_9703 (28.3 MB, removes BOTH lead & backing vocals) paired with
 *   AI-Guided Residual Vocal & Reverb De-Bleed for crystal-clear beats.
 */
(function () {
  'use strict';

  const IS_IOS = /iP(ad|hone|od)/i.test(navigator.userAgent) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

  const DEFAULT_MODEL = 'UVR_MDXNET_1_9703';

  const MODEL_META = {
    'UVR_MDXNET_1_9703': {
      label: 'UVR MDX-Net 1_9703 (Nhanh 5× • Sạch cả giọng chính & bè • 28 MB)',
      sizeMB: 28.3,
      primary: 'vocals',
      isKaraoke: false,
      downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR_MDXNET_1_9703.onnx',
      modelData: {
        compensate: 1.03,
        mdx_dim_f_set: 2048,
        mdx_dim_t_set: 8,
        mdx_n_fft_scale_set: 6144,
        primary_stem: 'Vocals'
      }
    },
    'UVR-MDX-NET-Inst_HQ_4': {
      label: 'UVR MDX-Net Inst HQ 4 (Beat cực sạch chuẩn phòng thu • 56 MB)',
      sizeMB: 56.3,
      primary: 'instrumental',
      isKaraoke: false,
      downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR-MDX-NET-Inst_HQ_4.onnx',
      modelData: {
        compensate: 1.019,
        mdx_dim_f_set: 2560,
        mdx_dim_t_set: 8,
        mdx_n_fft_scale_set: 5120,
        primary_stem: 'Instrumental'
      }
    },
    'UVR-MDX-NET-Voc_FT': {
      label: 'UVR MDX-Net Voc FT (Cắt sâu giọng chính + bè • 64 MB)',
      sizeMB: 63.7,
      primary: 'vocals',
      isKaraoke: false,
      downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR-MDX-NET-Voc_FT.onnx',
      modelData: {
        compensate: 1.021,
        mdx_dim_f_set: 3072,
        mdx_dim_t_set: 8,
        mdx_n_fft_scale_set: 7680,
        primary_stem: 'Vocals'
      }
    },
    'Kim_Vocal_2': {
      label: 'Kim Vocal 2 (Chuẩn phòng thu UVR • 64 MB)',
      sizeMB: 63.7,
      primary: 'vocals',
      isKaraoke: false,
      downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/Kim_Vocal_2.onnx',
      modelData: {
        compensate: 1.009,
        mdx_dim_f_set: 3072,
        mdx_dim_t_set: 8,
        mdx_n_fft_scale_set: 7680,
        primary_stem: 'Vocals'
      }
    },
    'UVR_MDXNET_KARA_2': {
      label: 'Karaoke 2 (Chỉ tách giọng chính, cố tình giữ lại bè • 50 MB)',
      sizeMB: 50.3,
      primary: 'instrumental',
      isKaraoke: true,
      downloadUrl: 'https://huggingface.co/AI4future/RVC/resolve/main/UVR_MDXNET_KARA_2.onnx',
      modelData: {
        compensate: 1.065,
        mdx_dim_f_set: 2048,
        mdx_dim_t_set: 8,
        mdx_n_fft_scale_set: 5120,
        primary_stem: 'Instrumental',
        is_karaoke: true
      }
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

  // Stream-download ONNX model once into web-demix2-models Cache Storage with live MB progress
  async function ensureModelCached(url, sizeMB, onProgress) {
    if (typeof caches === 'undefined') return false;
    try {
      const cache = await caches.open('web-demix2-models');
      const hit = await cache.match(url);
      if (hit) {
        if (onProgress) onProgress(`Đã nạp sẵn AI từ bộ nhớ máy (${sizeMB} MB)...`, 26);
        return true;
      }

      if (onProgress) onProgress(`Đang tải AI lần đầu (0 / ${sizeMB} MB)...`, 16);
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const totalBytes = Number(resp.headers.get('content-length')) || Math.round(sizeMB * 1048576);

      if (resp.body && typeof resp.body.getReader === 'function') {
        const reader = resp.body.getReader();
        const chunks = [];
        let loaded = 0;
        let lastTick = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          loaded += value.byteLength;
          const now = performance.now();
          if (onProgress && now - lastTick > 160) {
            lastTick = now;
            const frac = Math.min(0.99, loaded / totalBytes);
            const pct = 16 + Math.round(frac * 13);
            onProgress(
              `Đang tải AI lần đầu (${(loaded / 1048576).toFixed(1)} / ${(totalBytes / 1048576).toFixed(1)} MB — chỉ 1 lần)...`,
              pct
            );
          }
        }
        const blob = new Blob(chunks, { type: 'application/octet-stream' });
        chunks.length = 0;
        await cache.put(url, new Response(blob, {
          status: 200,
          headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(blob.size) }
        }));
        return true;
      }

      await cache.put(url, resp);
      return true;
    } catch (err) {
      console.warn('Model pre-cache skipped:', err);
      return false;
    }
  }

  function formatEta(remSec) {
    if (remSec <= 0) return '';
    return remSec >= 60
      ? ` • còn ~${Math.floor(remSec / 60)}p${String(remSec % 60).padStart(2, '0')}s`
      : ` • còn ~${remSec}s`;
  }

  // Run MDX-Net chunks in parallel across dedicated ONNX Web Workers (zero COOP/COEP needed!)
  async function runParallelWorkerInference({
    lib,
    meta,
    origL,
    origR,
    totalLen,
    normScale,
    invScale,
    priL,
    priR,
    isCached,
    onProgress
  }) {
    const { PffftSTFT } = lib;
    const hopLength = 1024;
    const segmentSize = 256;
    const nFft = meta.modelData.mdx_n_fft_scale_set || 6144;
    const dimF = meta.modelData.mdx_dim_f_set || 2048;
    const dimT = 2 ** (meta.modelData.mdx_dim_t_set || 8);
    const comp = meta.modelData.compensate || 1.0;
    const gainBack = comp * invScale;

    const trim = Math.floor(nFft / 2);
    const chunkSize = hopLength * (segmentSize - 1);
    const genSize = chunkSize - 2 * trim;
    const fadeLen = Math.min(4410, Math.floor(genSize / 8));
    const step = genSize - fadeLen;
    const totalChunks = totalLen <= genSize ? 1 : (1 + Math.ceil((totalLen - genSize) / step));

    const fadeWin = new Float32Array(fadeLen);
    for (let i = 0; i < fadeLen; i++) {
      fadeWin[i] = 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / fadeLen);
    }

    const cores = navigator.hardwareConcurrency || 2;
    const maxWorkers = IS_IOS
      ? (meta.sizeMB <= 35 ? 2 : 1)
      : (meta.sizeMB <= 35 ? Math.min(4, Math.max(2, cores - 1)) : Math.min(2, Math.max(1, cores - 1)));
    const numWorkers = Math.max(1, Math.min(maxWorkers, totalChunks));

    const stft = new PffftSTFT(nFft, hopLength, dimF);
    await stft.init();

    // If Cache Storage was unavailable (e.g. Private Browsing), download once and pass buffer to workers
    let fallbackBytes = null;
    if (!isCached) {
      if (onProgress) onProgress(`Đang tải mô hình AI (${meta.sizeMB} MB)...`, 22);
      const r = await fetch(meta.downloadUrl);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      fallbackBytes = await r.arrayBuffer();
    }

    const workerUrl = new URL('./onnx-worker.js?v=9', window.location.href).href;
    const workers = [];

    const cleanup = () => {
      for (const w of workers) {
        try { w.postMessage({ type: 'dispose' }); } catch {}
        setTimeout(() => { try { w.terminate(); } catch {} }, 80);
      }
      workers.length = 0;
      try { stft.dispose(); } catch {}
    };

    try {
      // Boot workers sequentially to avoid doubling temporary protobuf parsing RAM on iPhone
      for (let wIdx = 0; wIdx < numWorkers; wIdx++) {
        if (onProgress) {
          onProgress(`Đang khởi động lõi AI đa luồng (${wIdx + 1}/${numWorkers} nhân CPU)...`, 27 + Math.round(((wIdx + 1) / numWorkers) * 5));
        }
        const worker = new Worker(workerUrl, { type: 'module' });
        workers.push(worker);

        await new Promise((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error('Worker init timeout')), 45000);
          worker.onmessage = (ev) => {
            if (ev.data && ev.data.type === 'ready') {
              clearTimeout(timer);
              resolve();
            } else if (ev.data && ev.data.type === 'error') {
              clearTimeout(timer);
              reject(new Error(ev.data.message || 'Worker init error'));
            }
          };
          worker.onerror = (err) => {
            clearTimeout(timer);
            reject(new Error((err && err.message) || 'Worker load failed'));
          };

          if (fallbackBytes) {
            const copy = fallbackBytes.slice(0);
            worker.postMessage({ type: 'init', workerId: wIdx, modelUrl: meta.downloadUrl, modelBuffer: copy }, [copy]);
          } else {
            worker.postMessage({ type: 'init', workerId: wIdx, modelUrl: meta.downloadUrl });
          }
        });
      }
      fallbackBytes = null;

      // Single reusable 2MB scratch buffer on main thread for fast PffftSTFT forward (~15ms/chunk)
      let chunkIn = new Float32Array(2 * chunkSize);
      const dims = [1, 4, dimF, dimT];
      let nextChunk = 0;
      let doneChunks = 0;
      const tLoopStart = performance.now();

      if (onProgress) {
        onProgress(`AI (${numWorkers} nhân CPU) đang tách... 0% (0/${totalChunks} đoạn)`, 32);
      }

      const dispatchNext = (worker) => {
        if (nextChunk >= totalChunks) return false;
        const cIdx = nextChunk++;
        const outPos = cIdx * step;
        const inStart = outPos - trim;

        chunkIn.fill(0);
        const srcStart = Math.max(0, inStart);
        const srcEnd = Math.min(totalLen, inStart + chunkSize);
        const dstOff = srcStart - inStart;
        const copyN = srcEnd - srcStart;
        for (let i = 0; i < copyN; i++) {
          chunkIn[dstOff + i] = origL[srcStart + i] * normScale;
          chunkIn[chunkSize + dstOff + i] = origR[srcStart + i] * normScale;
        }

        const spec = stft.forward(chunkIn, 1, chunkSize);
        const specBuf = (spec.byteOffset === 0 && spec.byteLength === spec.buffer.byteLength)
          ? spec.buffer
          : spec.slice().buffer;
        worker.postMessage({ type: 'run', chunkIdx: cIdx, specBuffer: specBuf, dims }, [specBuf]);
        return true;
      };

      await new Promise((resolve, reject) => {
        let failed = false;
        const failAll = (err) => {
          if (failed) return;
          failed = true;
          reject(err);
        };

        for (const worker of workers) {
          worker.onmessage = (ev) => {
            if (failed) return;
            const msg = ev.data;
            if (!msg) return;
            if (msg.type === 'error') {
              failAll(new Error(msg.message || 'ONNX worker inference error'));
              return;
            }
            if (msg.type !== 'result') return;

            try {
              const cIdx = msg.chunkIdx;
              const chunkOut = stft.inverse(new Float32Array(msg.outBuffer), 1);

              // Commutative Hann-tapered overlap-add (order-independent across parallel workers!)
              const outPos = cIdx * step;
              const validLen = Math.min(genSize, totalLen - outPos);
              const hasLeft = cIdx > 0;
              const hasRight = cIdx < totalChunks - 1;
              const leftEnd = hasLeft ? Math.min(fadeLen, validLen) : 0;
              const rightStart = hasRight ? step : validLen;

              for (let i = 0; i < validLen; i++) {
                let w = 1.0;
                if (i < leftEnd) w = fadeWin[i];
                else if (i >= rightStart) w = 1.0 - fadeWin[i - rightStart];
                const dst = outPos + i;
                priL[dst] += (chunkOut[trim + i] * gainBack) * w;
                priR[dst] += (chunkOut[chunkSize + trim + i] * gainBack) * w;
              }

              doneChunks++;
              const frac = doneChunks / totalChunks;
              const pct = 32 + Math.round(frac * 59);
              if (onProgress) {
                const elapsedSec = (performance.now() - tLoopStart) / 1000;
                const remSec = Math.max(0, Math.round((elapsedSec / doneChunks) * (totalChunks - doneChunks)));
                const eta = doneChunks < totalChunks ? formatEta(remSec) : '';
                onProgress(`AI (${numWorkers} nhân CPU) đang tách... ${Math.round(frac * 100)}%${eta}`, pct);
              }

              if (doneChunks >= totalChunks) {
                resolve();
              } else {
                dispatchNext(worker);
              }
            } catch (err) {
              failAll(err);
            }
          };

          worker.onerror = (err) => {
            failAll(new Error((err && err.message) || 'ONNX worker crashed'));
          };

          dispatchNext(worker);
        }
      });

      chunkIn = null;
      return { totalChunks, workersUsed: numWorkers };
    } finally {
      cleanup();
    }
  }

  // Safe single-threaded fallback if module Web Workers are blocked in a restricted webview
  async function runSingleThreadFallback({
    lib,
    resolvedKey,
    meta,
    sr,
    origL,
    origR,
    totalLen,
    normScale,
    invScale,
    priL,
    priR,
    onProgress
  }) {
    const { MDXSeparator } = lib;
    const primaryStemName = meta.primary === 'vocals' ? 'vocals' : 'instrumental';
    const secondaryStemName = meta.primary === 'vocals' ? 'instrumental' : 'vocals';

    const separator = new MDXSeparator(
      {
        logLevel: 'warn',
        sampleRate: sr,
        modelName: resolvedKey,
        modelUrl: meta.downloadUrl,
        modelPath: meta.downloadUrl,
        modelData: meta.modelData,
        primaryStemName,
        secondaryStemName
      },
      {
        segmentSize: 256,
        overlap: 0,
        batchSize: 1,
        hopLength: 1024,
        executionProviders: ['wasm']
      }
    );

    let totalChunks = 1;
    try {
      await separator.loadModel();
      if (separator.modelPath && String(separator.modelPath).startsWith('blob:')) {
        try { URL.revokeObjectURL(separator.modelPath); } catch {}
        separator.modelPath = null;
      }

      const chunkSize = separator.chunkSize;
      const trim = separator.trim;
      const genSize = separator.genSize;
      const comp = separator.compensate || 1.0;
      const gainBack = comp * invScale;
      const fadeLen = Math.min(4410, Math.floor(genSize / 8));
      const step = genSize - fadeLen;
      const fadeWin = new Float32Array(fadeLen);
      for (let i = 0; i < fadeLen; i++) {
        fadeWin[i] = 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / fadeLen);
      }

      totalChunks = totalLen <= genSize ? 1 : (1 + Math.ceil((totalLen - genSize) / step));
      let chunkIn = new Float32Array(2 * chunkSize);
      const tLoopStart = performance.now();

      for (let cIdx = 0; cIdx < totalChunks; cIdx++) {
        const outPos = cIdx * step;
        const inStart = outPos - trim;

        chunkIn.fill(0);
        const srcStart = Math.max(0, inStart);
        const srcEnd = Math.min(totalLen, inStart + chunkSize);
        const dstOff = srcStart - inStart;
        const copyN = srcEnd - srcStart;
        for (let i = 0; i < copyN; i++) {
          chunkIn[dstOff + i] = origL[srcStart + i] * normScale;
          chunkIn[chunkSize + dstOff + i] = origR[srcStart + i] * normScale;
        }

        const chunkOut = await separator.runModel(chunkIn, 1, chunkSize, false);
        const validLen = Math.min(genSize, totalLen - outPos);
        const crossLen = cIdx > 0 ? Math.min(fadeLen, validLen) : 0;

        for (let i = 0; i < crossLen; i++) {
          const w = fadeWin[i];
          const dst = outPos + i;
          priL[dst] = priL[dst] * (1 - w) + (chunkOut[trim + i] * gainBack) * w;
          priR[dst] = priR[dst] * (1 - w) + (chunkOut[chunkSize + trim + i] * gainBack) * w;
        }
        for (let i = crossLen; i < validLen; i++) {
          const dst = outPos + i;
          priL[dst] = chunkOut[trim + i] * gainBack;
          priR[dst] = chunkOut[chunkSize + trim + i] * gainBack;
        }

        const doneChunks = cIdx + 1;
        const frac = doneChunks / totalChunks;
        const pct = 32 + Math.round(frac * 59);
        if (onProgress) {
          const elapsedSec = (performance.now() - tLoopStart) / 1000;
          const remSec = Math.max(0, Math.round((elapsedSec / doneChunks) * (totalChunks - doneChunks)));
          onProgress(`AI đang tách sạch giọng hát... ${Math.round(frac * 100)}%${doneChunks < totalChunks ? formatEta(remSec) : ''}`, pct);
        }
        await new Promise((r) => setTimeout(r, 12));
      }
      chunkIn = null;
      return { totalChunks, workersUsed: 1 };
    } finally {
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
  }

  /**
   * High-Speed Multi-Core UVR5 AI Separation (v5.1):
   * - Uses Parallel ONNX Web Workers + exact PffftSTFT + 28.3MB UVR_MDXNET_1_9703 default
   * - Applies AI-Guided Residual Vocal & Reverb De-Bleed post-filter to wipe out ghost vocals & echo tails.
   */
  async function separateWithBrowserAI(
    audioCtx,
    fileOrDecodedBuf,
    modelName = DEFAULT_MODEL,
    onProgress = null,
    options = {}
  ) {
    const resolvedKey = MODEL_META[modelName]
      ? modelName
      : (modelName === 'UVR-MDX-NET-Inst_HQ_3' ? 'UVR-MDX-NET-Inst_HQ_4' : DEFAULT_MODEL);
    const meta = MODEL_META[resolvedKey];
    const deBleedEnabled = options.deBleed !== false && !meta.isKaraoke;
    const deBleedStrength = typeof options.deBleedStrength === 'number' ? options.deBleedStrength : 1.0;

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

    const tInferStart = performance.now();
    const isCached = await ensureModelCached(meta.downloadUrl, meta.sizeMB, onProgress);

    if (onProgress) onProgress(`Đang nạp lõi STFT & AI ONNX (${meta.sizeMB} MB)...`, 27);
    const lib = await loadSeparationLib();

    // Allocate ONLY the primary stem buffer during inference; allocate secondary AFTER releasing ONNX RAM!
    const primaryBuf = audioCtx.createBuffer(2, totalLen, sr);
    const priL = primaryBuf.getChannelData(0);
    const priR = primaryBuf.getChannelData(1);

    let runStats;
    if (typeof Worker !== 'undefined') {
      try {
        runStats = await runParallelWorkerInference({
          lib,
          meta,
          origL,
          origR,
          totalLen,
          normScale,
          invScale,
          priL,
          priR,
          isCached,
          onProgress
        });
      } catch (workerErr) {
        console.warn('[PureStem Worker Pool fallback]', workerErr && workerErr.message ? workerErr.message : workerErr);
        priL.fill(0);
        priR.fill(0);
        runStats = await runSingleThreadFallback({
          lib,
          resolvedKey,
          meta,
          sr,
          origL,
          origR,
          totalLen,
          normScale,
          invScale,
          priL,
          priR,
          onProgress
        });
      }
    } else {
      runStats = await runSingleThreadFallback({
        lib,
        resolvedKey,
        meta,
        sr,
        origL,
        origR,
        totalLen,
        normScale,
        invScale,
        priL,
        priR,
        onProgress
      });
    }

    // Let WebKit reclaim released Worker WASM memory before allocating secondary buffer
    await new Promise((r) => setTimeout(r, 40));

    if (onProgress) onProgress('Đang ghép Beat & Vocal chuẩn Lossless...', 93);
    const secondaryBuf = audioCtx.createBuffer(2, totalLen, sr);
    const secL = secondaryBuf.getChannelData(0);
    const secR = secondaryBuf.getChannelData(1);
    for (let i = 0; i < totalLen; i++) {
      secL[i] = origL[i] - priL[i];
      secR[i] = origR[i] - priR[i];
    }

    let beatBuf = meta.primary === 'instrumental' ? primaryBuf : secondaryBuf;
    const vocalBuf = meta.primary === 'instrumental' ? secondaryBuf : primaryBuf;

    // Stage 2: AI-Guided Residual Vocal & Reverb De-Bleed
    if (deBleedEnabled && window.PureStemDSP && typeof window.PureStemDSP.polishBeatRemoveVocalBleed === 'function') {
      if (onProgress) onProgress('Đang khử sạch tàn dư giọng & tiếng vang ca sĩ...', 95);
      beatBuf = await window.PureStemDSP.polishBeatRemoveVocalBleed(
        audioCtx,
        beatBuf,
        vocalBuf,
        deBleedStrength,
        (f) => {
          if (onProgress) onProgress('Đang khử sạch tàn dư giọng & tiếng vang ca sĩ...', 95 + Math.round(f * 4));
        }
      );
    }

    const totalSec = ((performance.now() - tInferStart) / 1000).toFixed(1);
    if (onProgress) onProgress(`Hoàn tất tách sạch giọng trong ${totalSec}s!`, 100);
    return {
      beatBuf,
      vocalBuf,
      modelName: resolvedKey,
      label: meta.label,
      deBleedApplied: deBleedEnabled,
      chunks: runStats.totalChunks,
      workersUsed: runStats.workersUsed,
      elapsedSec: Number(totalSec)
    };
  }

  window.PureStemBrowserAI = {
    IS_IOS,
    DEFAULT_MODEL,
    MODEL_META,
    decodeAudioFile,
    separateWithBrowserAI
  };
})();
