# Carpeta `web/` — Servidor local y base del cliente

Esta carpeta contiene el servidor de desarrollo local y los archivos iniciales de prueba en el navegador para el **PFG 2 (SORDINA / CHORUS)**.

---

## Archivos en `web/`

- **`server.mjs`:** servidor HTTP local (en Node.js) encargado de servir los archivos estáticos de la carpeta y enviar las cabeceras de seguridad y aislamiento (**COOP**, **COEP** y **CSP** con `connect-src` restringido al origen).
- **`index.html`:** página base cargada por el servidor para ejecutar las pruebas y comprobaciones en el navegador.
- **`app.js`:** script del lado del cliente donde se realizan las comprobaciones iniciales (como verificar el contexto aislado) y donde irán integrándose las pruebas y la inferencia del navegador.

---

## Qué ocurre paso a paso al arrancar

1. **Inicio del servidor:** al ejecutar `node server.mjs` en una terminal dentro de `web/`, se levanta el servicio en el puerto configurado y se queda escuchando peticiones HTTP.
2. **Petición desde el navegador:** al abrir la URL local en el navegador, se solicita `index.html` y los recursos asociados (como `app.js`).
3. **Aplicación de cabeceras:** `server.mjs` responde con las cabeceras COOP, COEP y CSP necesarias para habilitar `crossOriginIsolated` y el uso de `SharedArrayBuffer` / WebAssembly multihilo.
4. **Ejecución en el cliente:** el navegador carga la página y ejecuta `app.js`, permitiendo comprobar desde la consola o la interfaz que el entorno está aislado y listo para las siguientes fases.

---

## Comprobación rápida

- Arrancar el servidor: `node server.mjs`
- Abrir la dirección local indicada en la consola.
- Verificar en la consola del navegador que `window.crossOriginIsolated` devuelve `true`.