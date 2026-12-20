/**
 * copy_vendor.mjs — Paso 4 de Hito 1 (PFG 2 / SORDINA)
 * ====================================================
 * Copia ÚNICAMENTE los archivos de navegador (.mjs, .js, .wasm) necesarios desde
 * `web/node_modules/` hacia `web/vendor/` para que `web/server.mjs` los sirva
 * en local (http://127.0.0.1:8080/vendor/...) sin depender de CDNs externos
 * y cumpliendo la política estricta `CSP: connect-src 'self'`.
 *
 * Uso (desde `PFG - VSC/web/`):
 *     node scripts/copy_vendor.mjs
 */

import fs from 'node:fs';
import path from 'node:path';

// Rutas resueltas respecto a la ubicación de este script (funciona desde cualquier directorio)
const WEB_DIR = path.resolve(import.meta.dirname, '..');
const NODE_MODULES = path.join(WEB_DIR, 'node_modules');
const VENDOR_DIR = path.join(WEB_DIR, 'vendor');

const ORT_SRC = path.join(NODE_MODULES, 'onnxruntime-web', 'dist');
const ORT_DEST = path.join(VENDOR_DIR, 'ort');

const TFJS_SRC = path.join(NODE_MODULES, '@huggingface', 'transformers', 'dist');
const TFJS_DEST = path.join(VENDOR_DIR, 'transformers');

function ensureCleanDir(dirPath) {
  fs.rmSync(dirPath, { recursive: true, force: true });
  fs.mkdirSync(dirPath, { recursive: true });
}

function copyFiltered(srcDir, destDir, predicate) {
  ensureCleanDir(destDir);
  const copied = [];
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    if (!predicate(entry.name)) continue;
    const from = path.join(srcDir, entry.name);
    const to = path.join(destDir, entry.name);
    fs.copyFileSync(from, to);
    const size = fs.statSync(to).size;
    copied.push({ name: entry.name, bytes: size });
  }
  return copied;
}

// 1. Copiamos el runtime WebAssembly de ONNX Runtime Web (excluyendo bundles WebGPU/JSEP gigantes si no se usan en H1)
const ortCopied = copyFiltered(ORT_SRC, ORT_DEST, (name) => {
  // Necesitamos el módulo ESM principal (ort.wasm.min.mjs / ort.min.mjs) y los binarios .wasm/.mjs de Wasm CPU
  return (
    name === 'ort.wasm.min.mjs' ||
    name === 'ort.min.mjs' ||
    /^ort-wasm-simd-threaded\.(mjs|wasm)$/.test(name) ||
    /^ort-wasm-simd-threaded\.jsep\.(mjs|wasm)$/.test(name)
  );
});

// 2. Copiamos el bundle ESM de @huggingface/transformers (para reutilizar su tokenizador en local)
const tfjsCopied = copyFiltered(TFJS_SRC, TFJS_DEST, (name) => {
  return name === 'transformers.min.js' || name === 'transformers.web.min.js';
});

// 3. Guardamos un manifiesto JSON con las versiones exactas y los tamaños en bytes (útil para trazabilidad y medidas de descarga)
const ortPkg = JSON.parse(fs.readFileSync(path.join(NODE_MODULES, 'onnxruntime-web', 'package.json'), 'utf-8'));
const tfjsPkg = JSON.parse(fs.readFileSync(path.join(NODE_MODULES, '@huggingface', 'transformers', 'package.json'), 'utf-8'));

const manifest = {
  generated_at: new Date().toISOString(),
  packages: {
    'onnxruntime-web': ortPkg.version,
    '@huggingface/transformers': tfjsPkg.version,
  },
  files: {
    ort: ortCopied,
    transformers: tfjsCopied,
  },
};

fs.writeFileSync(path.join(VENDOR_DIR, 'vendor_manifest.json'), JSON.stringify(manifest, null, 2), 'utf-8');

console.log('=== RESUMEN COPY_VENDOR ===');
console.log(`onnxruntime-web v${ortPkg.version}: ${ortCopied.length} archivo(s) copiado(s) a web/vendor/ort/`);
for (const f of ortCopied) {
  console.log(`  - ${f.name} (${(f.bytes / (1024 * 1024)).toFixed(2)} MiB)`);
}
console.log(`@huggingface/transformers v${tfjsPkg.version}: ${tfjsCopied.length} archivo(s) copiado(s) a web/vendor/transformers/`);
for (const f of tfjsCopied) {
  console.log(`  - ${f.name} (${(f.bytes / (1024 * 1024)).toFixed(2)} MiB)`);
}
