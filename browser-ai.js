/* PureStem Studio — Real On-Device Neural Network AI Engine (UVR5 MDX-Net)
 * Runs Ultimate Vocal Remover (UVR5) ONNX neural networks DIRECTLY inside iPhone Safari / Chrome
 * using ONNX Runtime Web (WebGPU + WASM SIMD) — ZERO server, ZERO Colab, ZERO upload!
 */
const CACHE_BUCKET = 'web-demix2-models';

const MODEL_META = {
  'UVR-MDX-NET-Inst_HQ_3': {
    label: 'UVR MDX-Net Inst HQ 3 (Beat siêu sạch #1)',
    sizeMB: 66.8,
    primary: 'instrumental',
    url: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR-MDX-NET-Inst_HQ_3.onnx'
  },
  'UVR-MDX-NET-Voc_FT': {
    label: 'UVR MDX-Net Voc FT (Cắt sạch giọng chính + bè)',
    sizeMB: 66.8,
    primary: 'vocals',
    url: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR-MDX-NET-Voc_FT.onnx'
  },
  'Kim_Vocal_2': {
    label: 'Kim Vocal 2 (Chuẩn phòng thu UVR)',
    sizeMB: 66.8,
    primary: 'vocals',
    url: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/Kim_Vocal_2.onnx'
  },
  'UVR_MDXNET_KARA_2': {
    label: 'UVR MDX-Net Karaoke 2 (Nhẹ & nhanh cho iPhone)',
    sizeMB: 30.0,
    primary: 'instrumental',
    url: 'https://huggingface.co/AI4future/RVC/resolve/main/UVR_MDXNET_KARA_2.onnx'
  }
};

let libModulePromise = null;

async function loadSeparationLib() {
  if (!libModulePromise) {
    libModulePromise = import('https://cdn.jsdelivr.net/npm/web-audio-separation@0.3.0/dist/index.js');
  }
  return libModulePromise;
}

async function ensureModelCachedWithProgress(modelName, onProgress) {
  const meta = MODEL_META[modelName];
  if (!meta) throw new Error(`Không tìm thấy mô hình AI: ${modelName}`);

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_BUCKET);
      const hit = await cache.match(meta.url);
      if (hit) {
        if (onProgress) onProgress('Đã có sẵn mô hình AI trong bộ nhớ iPhone...', 18);
        return;
      }

      if (onProgress) onProgress(`Đang tải AI ${modelName} (lần đầu ~${meta.sizeMB} MB)...`, 2);
      const res = await fetch(meta.url, { mode: 'cors' });
      if (!res.ok) throw new Error(`HTTP ${res.status} khi tải mô hình AI`);

      const totalBytes = Number(res.headers.get('content-length')) || Math.round(meta.sizeMB * 1024 * 1024);
      if (res.body && res.body.getReader) {
        const reader = res.body.getReader();
        const chunks = [];
        let loaded = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          loaded += value.byteLength;
          const mb = (loaded / (1024 * 1024)).toFixed(1);
          const totMb = (totalBytes / (1024 * 1024)).toFixed(1);
          const pct = Math.min(24, Math.max(2, Math.round((loaded / totalBytes) * 24)));
          if (onProgress) onProgress(`Đang tải AI lần đầu: ${mb} / ${totMb} MB`, pct);
        }
        const blob = new Blob(chunks, { type: 'application/octet-stream' });
        await cache.put(meta.url, new Response(blob, {
          status: 200,
          headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(blob.size) }
        }));
      } else {
        await cache.put(meta.url, res.clone());
      }
    } catch (err) {
      // If CacheStorage fails (e.g. private mode), let web-audio-separation fetch directly
      console.warn('Model pre-cache skipped:', err);
    }
  }
}

async function separateWithBrowserAI(audioCtx, fileOrWavBlob, modelName = 'UVR-MDX-NET-Inst_HQ_3', onProgress = null) {
  const meta = MODEL_META[modelName] || MODEL_META['UVR-MDX-NET-Inst_HQ_3'];

  // 1. Stream-download & cache ONNX model with real MB progress
  await ensureModelCachedWithProgress(modelName, onProgress);

  // 2. Load web-audio-separation + onnxruntime-web
  if (onProgress) onProgress('Đang khởi động lõi AI ONNX (WebGPU / WASM)...', 26);
  const lib = await loadSeparationLib();
  const { createSeparator, SeparationStage } = lib;

  const separator = createSeparator(modelName, {
    common: {
      logLevel: 'warn',
      onProgress: (p) => {
        if (!onProgress) return;
        if (p.stage === SeparationStage.LoadingModel) {
          const pct = 26 + Math.round(p.fraction * 10);
          onProgress('Đang nạp mạng nơ-ron UVR5 vào bộ nhớ...', pct);
        } else if (p.stage === SeparationStage.Demixing) {
          const pct = 36 + Math.round(p.fraction * 54);
          onProgress(`AI đang tách sạch giọng hát... ${Math.round(p.fraction * 100)}%`, pct);
        } else if (p.stage === SeparationStage.WritingOutput) {
          const pct = 90 + Math.round(p.fraction * 6);
          onProgress('Đang xuất 2 track WAV Lossless (Beat & Vocal)...', pct);
        }
      }
    },
    mdx: {
      segmentSize: 256,
      overlap: 0.25,
      batchSize: 1,
      hopLength: 1024,
      executionProviders: ['webgpu', 'wasm']
    }
  });

  await separator.loadModel();

  const objectUrl = URL.createObjectURL(fileOrWavBlob);
  let stemUrls = [];
  try {
    stemUrls = await separator.separate(objectUrl);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }

  if (!stemUrls || stemUrls.length < 2) {
    throw new Error('AI không trả về đủ 2 kênh Beat và Vocal');
  }

  // Exact return order in web-audio-separation:
  // stemUrls[0] = secondaryStemName, stemUrls[1] = primaryStemName
  const beatUrl = meta.primary === 'instrumental' ? stemUrls[1] : stemUrls[0];
  const vocalUrl = meta.primary === 'instrumental' ? stemUrls[0] : stemUrls[1];

  if (onProgress) onProgress('Đang giải mã Beat & Vocal chuẩn Lossless...', 97);
  try {
    const [beatArr, vocalArr] = await Promise.all([
      fetch(beatUrl).then((r) => r.arrayBuffer()),
      fetch(vocalUrl).then((r) => r.arrayBuffer())
    ]);
    const [beatBuf, vocalBuf] = await Promise.all([
      audioCtx.decodeAudioData(beatArr),
      audioCtx.decodeAudioData(vocalArr)
    ]);
    if (onProgress) onProgress('Hoàn tất tách giọng bằng AI UVR5!', 100);
    return { beatBuf, vocalBuf, modelName, label: meta.label };
  } finally {
    stemUrls.forEach((u) => { try { URL.revokeObjectURL(u); } catch {} });
  }
}

window.PureStemBrowserAI = {
  MODEL_META,
  separateWithBrowserAI
};
