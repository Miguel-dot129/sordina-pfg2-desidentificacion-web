# Carpeta `web/` — Servidor local y comprobación de aislamiento

Esta carpeta contiene el servidor HTTP local en Node.js y la base de comprobación en el navegador para el **PFG 2 (SORDINA / CHORUS)**.

---

## Archivos en `web/`

- **`server.mjs`:** levanta un servidor HTTP en `http://127.0.0.1:8080` sirviendo ficheros desde el directorio actual (`ROOT_DIR`), mapea extensiones como `.html`, `.js`, `.json`, `.wasm` y `.onnx`, bloquea rutas fuera de `ROOT_DIR` (`403`) y añade las cabeceras **COOP**, **COEP** y **CSP**.
- **`index.html`:** página base en español (`Banco de pruebas en navegador`) con un párrafo `<p id="status">` y la carga de `/app.js`.
- **`app.js`:** lee `window.crossOriginIsolated` y comprueba si `SharedArrayBuffer` está definido, actualizando el texto de `#status`.

---

## Qué ocurre paso a paso al ejecutarlo

1. **Arranque del servidor:** al ejecutar `node server.mjs` desde la carpeta `web/`, se inicia la escucha en `http://127.0.0.1:8080` y se muestra el mensaje por consola.
2. **Petición de la página:** al abrir `http://127.0.0.1:8080` en el navegador, el servidor responde con `index.html` y adjunta las cabeceras `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp` y `Content-Security-Policy`.
3. **Carga del script:** `index.html` solicita `/app.js`, que el servidor entrega con `Content-Type: application/javascript; charset=utf-8`.
4. **Comprobación del entorno:** `app.js` revisa `window.crossOriginIsolated` y `typeof SharedArrayBuffer !== 'undefined'` y escribe el resultado en `#status`.

---

## Cómo probarlo

1. Abrir una terminal en `web/` y ejecutar:
   `node server.mjs`
2. Abrir `http://127.0.0.1:8080` en el navegador.
3. Verificar que en pantalla aparece `crossOriginIsolated: true | SharedArrayBuffer disponible: true`.