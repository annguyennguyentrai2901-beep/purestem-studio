/* PureStem Studio — Parallel ONNX WASM Worker (v5.1)
 * Runs independent MDX-Net spectrogram chunks on dedicated CPU cores in parallel
 * (no SharedArrayBuffer / COOP-COEP needed — works natively on GitHub Pages & iOS Safari!).
 */
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.29.0/dist/ort.wasm.min.mjs';

let session = null;

async function loadModelBytes(modelUrl, fallbackBuffer) {
  if (fallbackBuffer) {
    return new Uint8Array(fallbackBuffer);
  }
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open('web-demix2-models');
      const hit = await cache.match(modelUrl);
      if (hit) {
        return new Uint8Array(await hit.arrayBuffer());
      }
    } catch {
      // Fall through to direct fetch
    }
  }
  const resp = await fetch(modelUrl);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return new Uint8Array(await resp.arrayBuffer());
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (!msg || !msg.type) return;

  try {
    if (msg.type === 'init') {
      const ver = (ort.env && ort.env.versions && ort.env.versions.web) || '1.29.0';
      ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ver}/dist/`;
      ort.env.wasm.numThreads = 1;

      let bytes = await loadModelBytes(msg.modelUrl, msg.modelBuffer || null);
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
        logSeverityLevel: 3
      });
      bytes = null;
      self.postMessage({ type: 'ready', workerId: msg.workerId });
      return;
    }

    if (msg.type === 'run') {
      if (!session) throw new Error('ONNX session not initialized');
      const inputTensor = new ort.Tensor('float32', new Float32Array(msg.specBuffer), msg.dims);
      const t0 = performance.now();
      const outputs = await session.run({ input: inputTensor });
      const outData = outputs.output.data;
      const ms = performance.now() - t0;

      // Ensure we transfer a clean tightly-sized ArrayBuffer back zero-copy
      let outBuf;
      if (outData.byteOffset === 0 && outData.byteLength === outData.buffer.byteLength) {
        outBuf = outData.buffer;
      } else {
        outBuf = outData.slice().buffer;
      }
      self.postMessage(
        { type: 'result', chunkIdx: msg.chunkIdx, outBuffer: outBuf, ms },
        [outBuf]
      );
      return;
    }

    if (msg.type === 'dispose') {
      if (session) {
        try { await session.release(); } catch {}
        session = null;
      }
      self.postMessage({ type: 'disposed' });
      self.close();
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      chunkIdx: msg.chunkIdx,
      message: (err && err.message) ? err.message : String(err)
    });
  }
};
