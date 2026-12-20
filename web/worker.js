/**
 * worker.js — Paso 5 de Hito 1 (PFG 2 / SORDINA)
 * ==============================================
 * Web Worker (módulo ES) que ejecuta TODA la carga del modelo, la tokenización
 * y la inferencia ONNX Runtime Web (WebAssembly en CPU) en un hilo secundario,
 * evitando bloquear la interfaz principal del navegador.
 *
 * Opera 100 % en local contra http://127.0.0.1:8080 (cero peticiones externas).
 * Nunca devuelve ni registra texto original en sus salidas `sordina-spans/0.1`.
 */

import * as ort from '/vendor/ort/ort.wasm.min.mjs';
import { AutoTokenizer, env } from '/vendor/transformers/transformers.min.js';
import {
  alignWordPieceOffsets,
  buildSordinaDocument,
  decodeBioSpans,
  normalizeNFC,
  stripAccentsNFC,
} from '/postprocess.js';

const BANK_VERSION = '0.1.0-h1';

// Estado en memoria dentro del Worker tras cargar el modelo
let state = {
  ready: false,
  modelSlug: null,
  meta: null,
  labelToClass: null,
  tokenizer: null,
  session: null,
  ortVersion: null,
  numThreads: 1,
};

/**
 * Convierte un tensor de Transformers.js (BigInt64Array o array numérico)
 * en un `ort.Tensor` de tipo `int64` listo para `session.run(...)`.
 */
function toOrtInt64Tensor(tfTensor, seqLen) {
  const raw = tfTensor.data;
  const bigArr = raw instanceof BigInt64Array ? raw : BigInt64Array.from(raw, (v) => BigInt(v));
  return new ort.Tensor('int64', bigArr, [1, seqLen]);
}

/**
 * Carga en local el tokenizador, metadatos, tabla de etiquetas y `model.onnx`.
 */
async function initModel({ modelSlug = 'clinical-e5-small-33m', requestedThreads = 'auto' }) {
  const tTotal0 = performance.now();

  // 1. Configuramos Transformers.js en modo ESTRICTAMENTE local (cero descargas externas)
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = '/models/';
  env.useBrowserCache = false;

  // 2. Configuramos ONNX Runtime Web (backend WebAssembly CPU, binarios servidos desde /vendor/ort/)
  ort.env.wasm.wasmPaths = '/vendor/ort/';
  ort.env.wasm.proxy = false; // Ya estamos dentro de nuestro propio Web Worker

  const maxHwThreads = self.navigator?.hardwareConcurrency || 1;
  let numThreads = 1;
  if (self.crossOriginIsolated) {
    if (requestedThreads === 'auto') {
      numThreads = Math.min(4, maxHwThreads);
    } else {
      numThreads = Math.max(1, Math.min(Number(requestedThreads) || 1, maxHwThreads));
    }
  }
  ort.env.wasm.numThreads = numThreads;

  // 3. Descargamos metadatos locales, tabla de mapeo y manifiesto de versiones
  const tMeta0 = performance.now();
  const [metaRes, labelRes, vendorRes] = await Promise.all([
    fetch(`/models/${modelSlug}/export_metadata.json`),
    fetch('/shared/label_map.json'),
    fetch('/vendor/vendor_manifest.json'),
  ]);
  if (!metaRes.ok || !labelRes.ok || !vendorRes.ok) {
    throw new Error('No se pudieron cargar los metadatos locales del modelo o vendor_manifest.json.');
  }
  const meta = await metaRes.json();
  const labelToClass = (await labelRes.json()).label_to_class;
  const vendorManifest = await vendorRes.json();
  const ortVersion = vendorManifest.packages['onnxruntime-web'] || 'unknown';
  const metaMs = performance.now() - tMeta0;

  // 4. Cargamos el tokenizador en JavaScript (leyendo /models/<slug>/tokenizer.json)
  const tTok0 = performance.now();
  const tokenizer = await AutoTokenizer.from_pretrained(modelSlug, { local_files_only: true });
  const tokLoadMs = performance.now() - tTok0;

  // 5. Descargamos el archivo model.onnx en local como ArrayBuffer (separando tiempo de descarga vs. creación de sesión)
  const tFetch0 = performance.now();
  const onnxRes = await fetch(`/models/${modelSlug}/${meta.onnx_file}`);
  if (!onnxRes.ok) {
    throw new Error(`Error HTTP ${onnxRes.status} al descargar ${meta.onnx_file}`);
  }
  const modelBuffer = await onnxRes.arrayBuffer();
  const downloadMs = performance.now() - tFetch0;

  // 6. Creamos la sesión de inferencia en WebAssembly CPU
  const tSess0 = performance.now();
  const session = await ort.InferenceSession.create(modelBuffer, {
    executionProviders: ['wasm'],
  });
  const sessionMs = performance.now() - tSess0;

  state = {
    ready: true,
    modelSlug,
    meta,
    labelToClass,
    tokenizer,
    session,
    ortVersion,
    numThreads,
  };

  return {
    modelId: meta.model_id,
    modelSha256: meta.model_sha256,
    quantization: meta.quantization,
    numParameters: meta.num_parameters,
    onnxSizeBytes: modelBuffer.byteLength,
    ortVersion,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    numThreads,
    timings: {
      metaMs: Number(metaMs.toFixed(2)),
      tokenizerLoadMs: Number(tokLoadMs.toFixed(2)),
      modelDownloadMs: Number(downloadMs.toFixed(2)),
      sessionCreateMs: Number(sessionMs.toFixed(2)),
      totalInitMs: Number((performance.now() - tTotal0).toFixed(2)),
    },
  };
}

/**
 * Ejecuta la tubería completa sobre un único texto sintético y devuelve
 * un documento `sordina-spans/0.1` + tiempos desglosados por fase.
 */
async function inferOne(docId, rawText) {
  if (!state.ready) {
    throw new Error('El modelo aún no está cargado en el Web Worker.');
  }

  const { meta, labelToClass, tokenizer, session, ortVersion } = state;
  const tTotal0 = performance.now();

  // 1. Normalización + tokenización + alineación de offsets en puntos de código Unicode
  const tTok0 = performance.now();
  const textNFC = normalizeNFC(rawText);
  const modelText = meta.requires_strip_accents ? stripAccentsNFC(textNFC) : textNFC;

  const encoded = tokenizer(modelText, {
    return_token_type_ids: true,
    truncation: true,
    max_length: 512,
  });

  const seqLen = encoded.input_ids.dims[1];
  const ids = Array.from(encoded.input_ids.data, Number);
  const tokens = tokenizer.model.convert_ids_to_tokens(ids);
  const offsets = alignWordPieceOffsets(modelText, tokens);

  const feeds = {};
  for (const name of meta.input_names) {
    feeds[name] = toOrtInt64Tensor(encoded[name], seqLen);
  }
  const tokenizeMs = performance.now() - tTok0;

  // 2. Inferencia en ONNX Runtime Web (WebAssembly CPU)
  const tInf0 = performance.now();
  const outputs = await session.run(feeds);
  const logitsTensor = outputs[meta.output_names[0]];
  const inferMs = performance.now() - tInf0;

  // 3. Decodificación BIO + mapeo + resolución de solapes + construcción JSON `sordina-spans/0.1`
  const tPost0 = performance.now();
  const spans = decodeBioSpans(
    logitsTensor.data,
    seqLen,
    meta.num_labels,
    offsets,
    meta.id2label,
    labelToClass
  );

  const producer = {
    component: 'pfg2-browser',
    version: BANK_VERSION,
    model_id: meta.model_id,
    model_sha256: meta.model_sha256,
    quantization: meta.quantization,
    runtime: 'ort-web-wasm',
    runtime_version: ortVersion,
  };

  const document = await buildSordinaDocument({
    docId,
    textNFC,
    spans,
    producer,
  });
  const postprocessMs = performance.now() - tPost0;

  return {
    document,
    timings: {
      tokenizeMs: Number(tokenizeMs.toFixed(2)),
      inferMs: Number(inferMs.toFixed(2)),
      postprocessMs: Number(postprocessMs.toFixed(2)),
      totalMs: Number((performance.now() - tTotal0).toFixed(2)),
    },
  };
}

// Manejador de mensajes desde el hilo principal (web/app.js)
self.addEventListener('message', async (event) => {
  const { id, type, payload } = event.data;
  try {
    if (type === 'init') {
      const info = await initModel(payload || {});
      self.postMessage({ id, type: 'ready', payload: info });
    } else if (type === 'infer') {
      const res = await inferOne(payload.docId, payload.text);
      self.postMessage({ id, type: 'result', payload: res });
    } else if (type === 'inferBatch') {
      const tBatch0 = performance.now();
      const docs = payload.documents;
      const results = [];
      const perDocTimings = [];

      for (let i = 0; i < docs.length; i += 1) {
        const item = docs[i];
        self.postMessage({
          id,
          type: 'progress',
          payload: { current: i + 1, total: docs.length, docId: item.doc_id },
        });
        const res = await inferOne(item.doc_id, item.text);
        results.push(res.document);
        perDocTimings.push({ doc_id: item.doc_id, ...res.timings, num_spans: res.document.spans.length });
      }

      self.postMessage({
        id,
        type: 'batchResult',
        payload: {
          documents: results,
          timings: perDocTimings,
          totalBatchMs: Number((performance.now() - tBatch0).toFixed(2)),
        },
      });
    } else {
      throw new Error(`Tipo de mensaje no soportado en worker: ${type}`);
    }
  } catch (err) {
    self.postMessage({
      id,
      type: 'error',
      error: err?.message || String(err),
    });
  }
});
