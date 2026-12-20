import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

// Puerto local y carpeta raíz desde la que se sirven los archivos (siempre web/, independientemente de desde dónde se ejecute node)
const PORT = 8080;
const ROOT_DIR = import.meta.dirname;

// Tipos MIME para que el navegador interprete bien cada extensión (incluidos .wasm y .onnx)
const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

const server = http.createServer((req, res) => {
  // Cabeceras de aislamiento de origen necesarias para crossOriginIsolated y SharedArrayBuffer
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');

  // Política de seguridad: permite scripts/wasm locales, workers desde 'self' o blob:, y limita conexiones a 'self'
  res.setHeader(
    'Content-Security-Policy',
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline';"
  );

  // Limpia posibles parámetros (?...) de la URL y resuelve la ruta dentro de ROOT_DIR
  const reqPath = (req.url || '/').split('?')[0];
  let filePath = path.join(ROOT_DIR, reqPath === '/' ? 'index.html' : reqPath);
  const resolvedPath = path.resolve(filePath);

  // Bloquea intentos de salir de ROOT_DIR (por ejemplo con ../)
  if (!resolvedPath.startsWith(ROOT_DIR)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  // Comprueba que el archivo exista y sea un fichero normal
  fs.stat(resolvedPath, (err, stats) => {
    if (err || !stats.isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('No encontrado');
      return;
    }

    // Envía el contenido con su Content-Type correspondiente
    const ext = path.extname(resolvedPath).toLowerCase();
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
    });
    fs.createReadStream(resolvedPath).pipe(res);
  });
});

// Escucha únicamente en loopback local (127.0.0.1) en el puerto 8080
server.listen(PORT, '127.0.0.1', () => {
  console.log(`Servidor corriendo en http://127.0.0.1:${PORT}`);
});