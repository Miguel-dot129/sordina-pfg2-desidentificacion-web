/**
 * app.js — Paso 5 de Hito 1 (PFG 2 / SORDINA)
 * ===========================================
 * Controlador del hilo principal (interfaz de usuario):
 *   - Comprueba `crossOriginIsolated` y `SharedArrayBuffer`.
 *   - Arranca el Web Worker (`/worker.js`) para que la inferencia no congele la pantalla.
 *   - Mide un temporizador de latido en el hilo principal (adelanto de la métrica de bloqueo de UI).
 *   - Permite ejecutar un texto sintético individual o el lote completo de 20 textos de H1
 *     y descargar `h1_band3_browser.json` (sin texto original) para validarlo frente a Python.
 */

const statusEl = document.getElementById('status');
const threadsSelect = document.getElementById('threads-select');
const btnLoad = document.getElementById('btn-load');
const workerBadge = document.getElementById('worker-badge');
const loadMetricsEl = document.getElementById('load-metrics');
const heartbeatEl = document.getElementById('heartbeat-info');

const inputTextEl = document.getElementById('input-text');
const btnInfer = document.getElementById('btn-infer');
const inferMetricsEl = document.getElementById('infer-metrics');
const singleOutputEl = document.getElementById('single-output');

const btnBatch = document.getElementById('btn-batch');
const btnDownload = document.getElementById('btn-download');
const batchStatusEl = document.getElementById('batch-status');
const batchOutputEl = document.getElementById('batch-output');

// 1. Diagnóstico inicial del entorno aislado (H0)
const isolated = window.crossOriginIsolated;
const sab = typeof SharedArrayBuffer !== 'undefined';
const cores = navigator.hardwareConcurrency || '?';
statusEl.textContent = `crossOriginIsolated: ${isolated} | SharedArrayBuffer disponible: ${sab} | Núcleos lógicos: ${cores}`;

// 2. Temporizador de latido cada 100 ms en el hilo principal para observar si hay bloqueos de UI
let maxUiLagMs = 0;
let lastTick = performance.now();
setInterval(() => {
  const now = performance.now();
  const lag = Math.max(0, now - lastTick - 100);
  if (lag > maxUiLagMs) maxUiLagMs = lag;
  lastTick = now;
  heartbeatEl.textContent = `Latido del hilo principal activo · retraso instantáneo: ${lag.toFixed(1)} ms · pico observado: ${maxUiLagMs.toFixed(1)} ms`;
}, 100);

// 3. Comunicación por promesas con el Web Worker (`/worker.js`)
let worker = null;
let nextMsgId = 1;
const pending = new Map();
let lastBatchDocs = null;

function ensureWorker() {
  if (worker) return worker;
  worker = new Worker('/worker.js', { type: 'module' });
  worker.addEventListener('message', (event) => {
    const { id, type, payload, error } = event.data;
    if (type === 'progress') {
      batchStatusEl.textContent = `Procesando ${payload.current}/${payload.total} (${payload.docId})...`;
      return;
    }
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    if (type === 'error') {
      entry.reject(new Error(error));
    } else {
      entry.resolve(payload);
    }
  });
  worker.addEventListener('error', (err) => {
    console.error('Error en Web Worker:', err);
    setBadge('Error en Worker', 'err');
    loadMetricsEl.textContent = `Error del Worker: ${err.message || 'Fallo al cargar o inicializar el módulo (revisa F12 -> Console)'}`;
    btnLoad.disabled = false;
  });
  return worker;
}

function callWorker(type, payload) {
  const w = ensureWorker();
  const id = nextMsgId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    w.postMessage({ id, type, payload });
  });
}

function setBadge(text, cls = '') {
  workerBadge.textContent = text;
  workerBadge.className = `badge ${cls}`.trim();
}

// 4. Botón: Cargar modelo en el Web Worker
btnLoad.addEventListener('click', async () => {
  btnLoad.disabled = true;
  btnInfer.disabled = true;
  btnBatch.disabled = true;
  maxUiLagMs = 0;
  setBadge('Cargando modelo en Worker...', 'warn');
  loadMetricsEl.textContent = 'Descargando model.onnx local (~127 MiB) e inicializando ONNX Runtime Web...';

  try {
    const info = await callWorker('init', {
      modelSlug: 'clinical-e5-small-33m',
      requestedThreads: threadsSelect.value,
    });
    setBadge(`Listo (${info.numThreads} hilo${info.numThreads > 1 ? 's' : ''})`, 'ok');
    const mb = (info.onnxSizeBytes / (1024 * 1024)).toFixed(2);
    loadMetricsEl.textContent =
      `Modelo: ${info.modelId} (${mb} MiB) | ORT Web v${info.ortVersion} | ` +
      `Descarga local: ${info.timings.modelDownloadMs} ms | Sesión Wasm: ${info.timings.sessionCreateMs} ms | ` +
      `Total carga: ${info.timings.totalInitMs} ms`;
    btnInfer.disabled = false;
    btnBatch.disabled = false;
  } catch (err) {
    setBadge('Error al cargar', 'err');
    loadMetricsEl.textContent = `Error: ${err.message}`;
  } finally {
    btnLoad.disabled = false;
  }
});

// 5. Botón: Inferencia sobre un único texto sintético
btnInfer.addEventListener('click', async () => {
  btnInfer.disabled = true;
  inferMetricsEl.textContent = 'Ejecutando en Web Worker...';
  try {
    const res = await callWorker('infer', {
      docId: 'demo-single-0001',
      text: inputTextEl.value,
    });
    const t = res.timings;
    inferMetricsEl.textContent =
      `Spans: ${res.document.spans.length} | Tokenización: ${t.tokenizeMs} ms | ` +
      `Inferencia Wasm: ${t.inferMs} ms | Postprocesado: ${t.postprocessMs} ms | Total: ${t.totalMs} ms`;
    // Mostramos únicamente el JSON sordina-spans/0.1 (nunca texto original)
    singleOutputEl.textContent = JSON.stringify(res.document, null, 2);
  } catch (err) {
    inferMetricsEl.textContent = `Error: ${err.message}`;
  } finally {
    btnInfer.disabled = false;
  }
});

// 6. Botón: Ejecutar el lote completo de 20 textos sintéticos (Banda 3)
btnBatch.addEventListener('click', async () => {
  btnBatch.disabled = true;
  btnDownload.disabled = true;
  maxUiLagMs = 0;
  batchStatusEl.textContent = 'Cargando /shared/synthetic_20.json...';

  try {
    const res = await fetch('/shared/synthetic_20.json');
    if (!res.ok) throw new Error(`HTTP ${res.status} al leer synthetic_20.json`);
    const dataset = await res.json();

    const batchRes = await callWorker('inferBatch', {
      documents: dataset.documents,
    });

    lastBatchDocs = batchRes.documents;
    const totalSpans = lastBatchDocs.reduce((acc, d) => acc + d.spans.length, 0);
    batchStatusEl.textContent =
      `Completado: ${lastBatchDocs.length}/20 textos · ${totalSpans} spans totales · ${batchRes.totalBatchMs} ms · pico UI: ${maxUiLagMs.toFixed(1)} ms`;

    // Resumen seguro sin texto original
    const summary = {
      total_documents: lastBatchDocs.length,
      total_spans: totalSpans,
      total_batch_ms: batchRes.totalBatchMs,
      max_main_thread_lag_ms: Number(maxUiLagMs.toFixed(2)),
      per_document: batchRes.timings,
    };
    batchOutputEl.textContent = JSON.stringify(summary, null, 2);
    btnDownload.disabled = false;
  } catch (err) {
    batchStatusEl.textContent = `Error en lote: ${err.message}`;
  } finally {
    btnBatch.disabled = false;
  }
});

// 7. Botón: Descargar `h1_band3_browser.json` (solo metadatos y spans, cero texto original)
btnDownload.addEventListener('click', () => {
  if (!lastBatchDocs) return;
  const blob = new Blob([JSON.stringify(lastBatchDocs, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'h1_band3_browser.json';
  a.click();
  URL.revokeObjectURL(url);
});
